//! Stage-4 Pass-2 and Pass-3 coordinate-ascent beam refinement around the
//! strongest current node sequence (`strict_splice` or `anchor`), sharing
//! [`TaperRefPath`] and [`WordPriorCache`] with Pass-1 reranking.

use std::collections::{HashMap, HashSet};

use crate::candidate::{SentencePath, SentenceRequest, SentenceReranker};
use crate::context::{
    base_right_transitions, segment_reading_spans, ConversionBias, CONTEXT_WORD_BONUS,
};
use crate::lattice::Lattice;

use super::lm_rerank::{
    compute_tapered_effective_base_cost, corrupts_interior_particle_to_content_word,
    effective_lm_alpha, extract_disjoint_word_span_edits, is_auxiliary_kanji_inflation,
    is_interior_attached_grammatical_particle, is_syntactic_compound_decomposition,
    period_vs_eos_gap, saturating_lm_penalty, should_clamp_to_base_score_with_context,
    TaperCandInput, TaperRefPath, WordPriorCache, LM_HETERONYM_PRIOR_GAMMA,
};
use super::splice::SplicedNodePath;
use super::{
    sentence_path, Engine, LOCAL_WORD1_PROBE_MARGIN, LOCAL_WORD1_SINGLE_CHAR_MARGIN,
    LOCAL_WORD2_PROBE_MARGIN, LOCAL_WORD3_PROBE_MARGIN, MAX_LOCAL_WORD2_PROBE_CHARS,
    MAX_LOCAL_WORD3_PROBE_CHARS,
};

pub(super) struct BeamBatchResult {
    pub(super) tested_splice: bool,
    pub(super) newly_scored: Vec<SplicedNodePath>,
    pub(super) promoted_in_new: Option<usize>,
}

pub(super) enum BeamRefineOutcome {
    SkippedOrTimedOut,
    ScoredBatch(BeamBatchResult),
}

impl Engine {
    /// Coordinate-ascent beam refinement (`K_2 <= max_batch_k`, Pass 2 & Pass 3)
    /// executed on multi-clause (`>= 3` segments, or `2` segments when Pass 1
    /// moved off `P_0`) sentences:
    /// 1. Directly scores multi-span spliced candidates (`strict` and `relaxed`)
    ///    with the causal LM so joint multi-clause coherence is verified exactly.
    /// 2. Probes fresh 1-word, 2-word, 3-word, and boundary-crossing bunsetsu
    ///    resegmentations around the strongest current node sequence (`strict_splice`
    ///    or `anchor`) that missed earlier passes or became reachable after
    ///    resegmentation, returning all newly scored candidates so subsequent
    ///    multi-span splicing can recombine disjoint single-clause wins.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_refine_stage4_beam(
        &self,
        reading_text: &str,
        lattice: &Lattice<'_>,
        paths: &[SentencePath],
        path_nodes: &[Vec<u32>],
        pre_lm_costs: &[i64],
        post_lm_costs: &[i64],
        scores: &[Option<f64>],
        anchor_idx: usize,
        strict_splice: Option<&SplicedNodePath>,
        relaxed_splice: Option<&SplicedNodePath>,
        bias: Option<&ConversionBias>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
        bos_period_anchor: bool,
        virtual_period: Option<u16>,
        max_batch_k: usize,
        rem_budget_ms: u32,
    ) -> BeamRefineOutcome {
        let scored_count = scores.iter().filter(|s| s.is_some()).count();
        if scored_count == 0 || max_batch_k <= 1 {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let Some(anchor_base_path) = paths.get(anchor_idx) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let Some(&anchor_post) = post_lm_costs.get(anchor_idx) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let Some((p0_idx, &p0_pre_raw)) = pre_lm_costs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
            .min_by_key(|&(idx, &c)| (c, idx))
        else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let view = self.dictionary.view();
        let has_left_ctx = lm_left_context.is_some_and(|c| !c.trim().is_empty());
        let allow_two_seg_refinement = anchor_base_path.segments.len() == 2
            && (anchor_idx != p0_idx || strict_splice.is_some());
        if anchor_base_path.segments.len() < 3 && !allow_two_seg_refinement {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let p0_path = &paths[p0_idx];
        let specials = *view.specials();
        let bos = Some(specials.bos_right);
        let eos = Some(specials.eos_left);

        let mut prior_cache = WordPriorCache::default();
        let p0_ref = TaperRefPath::new(view, p0_path, &mut prior_cache);

        let mut already_scored: HashSet<String> = HashSet::with_capacity(scored_count + 8);
        for (idx, sc) in scores.iter().enumerate() {
            if sc.is_some() {
                if let Some(p) = paths.get(idx) {
                    already_scored.insert(p.surface());
                }
            }
        }

        // Batch slot 0 is ALWAYS `paths[anchor_idx]` so Pass-2 / Pass-3 comparisons
        // share the exact same prefix tree and baseline cost offset `anchor_post`.
        let mut cands: Vec<(SentencePath, Vec<u32>)> = Vec::with_capacity(max_batch_k);
        let mut batch_seen: HashSet<String> = HashSet::with_capacity(max_batch_k + 4);
        batch_seen.insert(anchor_base_path.surface());
        let Some(anchor_nodes_vec) = path_nodes.get(anchor_idx).cloned() else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        cands.push((anchor_base_path.clone(), anchor_nodes_vec));

        let mut tested_splice = false;
        for sp in [strict_splice, relaxed_splice].into_iter().flatten() {
            if cands.len() >= max_batch_k {
                break;
            }
            let s = sp.path.surface();
            if !already_scored.contains(&s) && batch_seen.insert(s) {
                cands.push((sp.path.clone(), sp.nodes.clone()));
                tested_splice = true;
            }
        }

        let Some(probe_center_nodes): Option<&[u32]> = strict_splice
            .map(|sp| sp.nodes.as_slice())
            .or_else(|| path_nodes.get(anchor_idx).map(Vec::as_slice))
        else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let probe_center_path = strict_splice.map(|sp| &sp.path).unwrap_or(anchor_base_path);
        let n_w = probe_center_nodes.len();
        // `(sentence_path, path_nodes, span_bucket, is_bunsetsu_top3)`
        let mut fresh_pool: Vec<(SentencePath, Vec<u32>, usize, bool)> = Vec::new();
        let mut pool_lm_credits: HashMap<String, i64> = HashMap::new();
        let mut pool_seen = already_scored.clone();
        for (p, _) in &cands {
            pool_seen.insert(p.surface());
        }

        let reading_chars = reading_text.chars().count();
        let is_long_multi_clause = probe_center_path.segments.len() >= 5 || reading_chars >= 21;
        let is_long_5p_beam = probe_center_path.segments.len() >= 5 && reading_chars >= 25;
        if n_w >= 2 && cands.len() < max_batch_k {
            // 0. Include unscored paths already collected in `paths` and project
            // Pass-1 near-contenders onto `probe_center_nodes` when moved off `P_0`.
            let active_proj_bias = bias.filter(|b| b.has_ranking_bias());
            let p0_nodes_ref = path_nodes.get(p0_idx).map_or(&[][..], Vec::as_slice);
            let center_moved = (is_long_multi_clause || active_proj_bias.is_some())
                && !p0_nodes_ref.is_empty()
                && probe_center_nodes != p0_nodes_ref;
            let p0_score_opt = scores.get(p0_idx).copied().flatten();
            let alpha_sort = effective_lm_alpha(lm_left_context, p0_path.segments.len());
            for (p_idx, cand_p) in paths.iter().enumerate() {
                if p_idx == p0_idx || p_idx == anchor_idx {
                    continue;
                }
                let p_score = scores.get(p_idx).copied().flatten();
                if p_score.is_some() && !center_moved {
                    continue;
                }
                let Some(c_nodes) = path_nodes.get(p_idx) else {
                    continue;
                };
                let mut projected = false;
                if center_moved {
                    let has_active_bias_signal = active_proj_bias.is_some_and(|ab| {
                        ab.path_introduces_exact_context_term(p0_path, cand_p)
                            || ab.path_introduces_context_subterm(p0_path, cand_p)
                    });
                    let max_drop = if has_active_bias_signal && has_left_ctx {
                        3.5
                    } else {
                        0.8
                    };
                    let pass1_ok = match (p_score, p0_score_opt) {
                        (Some(sp_sc), Some(p0_sc)) => sp_sc >= p0_sc - max_drop,
                        _ => is_long_multi_clause || (has_active_bias_signal && has_left_ctx),
                    };
                    if pass1_ok {
                        let mut l_c = 0usize;
                        while l_c < p0_nodes_ref.len()
                            && l_c < c_nodes.len()
                            && p0_nodes_ref[l_c] == c_nodes[l_c]
                        {
                            l_c += 1;
                        }
                        let mut r_c = 0usize;
                        while r_c < p0_nodes_ref.len().saturating_sub(l_c)
                            && r_c < c_nodes.len().saturating_sub(l_c)
                            && p0_nodes_ref[p0_nodes_ref.len() - 1 - r_c]
                                == c_nodes[c_nodes.len() - 1 - r_c]
                        {
                            r_c += 1;
                        }
                        let needle = &p0_nodes_ref[l_c..p0_nodes_ref.len() - r_c];
                        let repl = &c_nodes[l_c..c_nodes.len() - r_c];
                        if !needle.is_empty()
                            && !repl.is_empty()
                            && needle.len() <= probe_center_nodes.len()
                        {
                            if let Some(pos) = probe_center_nodes
                                .windows(needle.len())
                                .position(|w| w == needle)
                            {
                                let mut spliced = Vec::with_capacity(
                                    probe_center_nodes.len() - needle.len() + repl.len(),
                                );
                                spliced.extend_from_slice(&probe_center_nodes[..pos]);
                                spliced.extend_from_slice(repl);
                                spliced
                                    .extend_from_slice(&probe_center_nodes[pos + needle.len()..]);
                                if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                    let sp = sentence_path(lattice, fc, &spliced);
                                    let surf = sp.surface();
                                    let all_dict = sp.words.iter().all(|w| w.from_dictionary);
                                    if pool_seen.insert(surf.clone()) {
                                        if let (Some(sp_sc), Some(p0_sc)) = (p_score, p0_score_opt)
                                        {
                                            let cred = (((sp_sc - p0_sc) * alpha_sort).round()
                                                as i64)
                                                .clamp(-300, 3_500);
                                            if cred != 0 {
                                                pool_lm_credits.insert(surf, cred);
                                            }
                                        }
                                        fresh_pool.push((sp, spliced, pos, all_dict));
                                    }
                                    projected = true;
                                }
                            }
                        }
                    }
                }
                if p_score.is_none() && !projected && pool_seen.insert(cand_p.surface()) {
                    let first_diff = c_nodes
                        .iter()
                        .zip(probe_center_nodes.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    fresh_pool.push((cand_p.clone(), c_nodes.clone(), first_diff, false));
                }
            }

            // 1. Single-word morpheme confusion-set & predicate-decomposition probes.
            for k in 0..n_w {
                if is_interior_attached_grammatical_particle(view, &probe_center_path.words, k) {
                    continue;
                }
                let Some(wn) = lattice.node(probe_center_nodes[k]) else {
                    continue;
                };
                let span = wn.start..wn.end;
                let raw_margin = if span.len() == 1 {
                    LOCAL_WORD1_SINGLE_CHAR_MARGIN
                } else if is_long_5p_beam {
                    6_800
                } else if is_long_multi_clause {
                    LOCAL_WORD1_PROBE_MARGIN
                } else {
                    5_000
                };
                let margin = if specials.path_cost_margin > 0 {
                    raw_margin.min(i64::from(specials.path_cost_margin))
                } else {
                    raw_margin
                };
                let l_id = if k == 0 {
                    bos
                } else {
                    lattice.node(probe_center_nodes[k - 1]).map(|n| n.right)
                };
                let r_id = if k + 1 == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[k + 1]).map(|n| n.left)
                };
                let allow_compound_decomp = span.len() >= 5 && wn.cost >= 6_500;
                let exact_cap = if is_long_5p_beam { 12 } else { 8 };
                let mut exact_added = 0usize;
                for exact_nid in
                    lattice.top_exact_span_nodes(span.clone(), l_id, r_id, margin, exact_cap)
                {
                    if exact_nid != probe_center_nodes[k] {
                        let mut spliced = Vec::with_capacity(n_w);
                        spliced.extend_from_slice(&probe_center_nodes[..k]);
                        spliced.push(exact_nid);
                        spliced.extend_from_slice(&probe_center_nodes[k + 1..]);
                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                            let sp = sentence_path(lattice, fc, &spliced);
                            if pool_seen.insert(sp.surface()) {
                                fresh_pool.push((sp, spliced, k, false));
                                exact_added += 1;
                            }
                        }
                    }
                }
                let max_sub_probes = 8usize.saturating_sub(exact_added).max(4);
                let mut sub_added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span.clone(),
                    l_id,
                    r_id,
                    Some(margin),
                    &mut |_sc, sub_nodes| {
                        visited += 1;
                        if sub_nodes.len() >= 2 && sub_nodes != &probe_center_nodes[k..=k] {
                            let mut spliced = Vec::with_capacity(n_w - 1 + sub_nodes.len());
                            spliced.extend_from_slice(&probe_center_nodes[..k]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&probe_center_nodes[k + 1..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                if pool_seen.insert(sp.surface()) {
                                    fresh_pool.push((sp, spliced, k, false));
                                    sub_added += 1;
                                }
                            }
                        }
                        sub_added < max_sub_probes && visited < 32
                    },
                );
                if allow_compound_decomp {
                    let base_sub_cost = l_id
                        .map_or(0, |r| i64::from(view.connection(r, wn.left)))
                        .saturating_add(i64::from(wn.cost))
                        .saturating_add(
                            r_id.map_or(0, |l| i64::from(view.connection(wn.right, l))),
                        );
                    let max_sub = base_sub_cost.saturating_add(margin);
                    for sub_nodes in
                        lattice.best_predicate_decomp_subspans(span, l_id, r_id, max_sub, 3)
                    {
                        let mut spliced = Vec::with_capacity(n_w - 1 + sub_nodes.len());
                        spliced.extend_from_slice(&probe_center_nodes[..k]);
                        spliced.extend_from_slice(&sub_nodes);
                        spliced.extend_from_slice(&probe_center_nodes[k + 1..]);
                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                            let sp = sentence_path(lattice, fc, &spliced);
                            if is_syntactic_compound_decomposition(view, probe_center_path, &sp)
                                && pool_seen.insert(sp.surface())
                            {
                                fresh_pool.push((sp, spliced, k, true));
                            }
                        }
                    }
                }
            }

            // 2. Adjacent 2-word window probes.
            let word2_margin_beam = if is_long_5p_beam {
                6_200
            } else {
                LOCAL_WORD2_PROBE_MARGIN
            };
            for k in 0..n_w - 1 {
                let (Some(n0), Some(n1)) = (
                    lattice.node(probe_center_nodes[k]),
                    lattice.node(probe_center_nodes[k + 1]),
                ) else {
                    continue;
                };
                let span = n0.start..n1.end;
                if span.len() > MAX_LOCAL_WORD2_PROBE_CHARS {
                    continue;
                }
                let orig_split = n0.end;
                let l_id = if k == 0 {
                    bos
                } else {
                    lattice.node(probe_center_nodes[k - 1]).map(|n| n.right)
                };
                let r_id = if k + 2 == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[k + 2]).map(|n| n.left)
                };
                for exact_nid in lattice.top_exact_span_nodes(
                    span.clone(),
                    l_id,
                    r_id,
                    word2_margin_beam,
                    if is_long_5p_beam { 6 } else { 4 },
                ) {
                    let mut spliced = Vec::with_capacity(n_w - 1);
                    spliced.extend_from_slice(&probe_center_nodes[..k]);
                    spliced.push(exact_nid);
                    spliced.extend_from_slice(&probe_center_nodes[k + 2..]);
                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                        let sp = sentence_path(lattice, fc, &spliced);
                        if pool_seen.insert(sp.surface()) {
                            fresh_pool.push((sp, spliced, k, false));
                        }
                    }
                }
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span,
                    l_id,
                    r_id,
                    Some(word2_margin_beam),
                    &mut |_sc, sub_nodes| {
                        visited += 1;
                        let changes_split = sub_nodes
                            .first()
                            .and_then(|&id| lattice.node(id))
                            .is_some_and(|first| first.end != orig_split);
                        let is_joint_two_word_change = sub_nodes.len() == 2
                            && sub_nodes[0] != probe_center_nodes[k]
                            && sub_nodes[1] != probe_center_nodes[k + 1];
                        if changes_split || is_joint_two_word_change {
                            let mut spliced = Vec::with_capacity(n_w - 2 + sub_nodes.len());
                            spliced.extend_from_slice(&probe_center_nodes[..k]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&probe_center_nodes[k + 2..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                if pool_seen.insert(sp.surface()) {
                                    fresh_pool.push((sp, spliced, k, false));
                                    added += 1;
                                }
                            }
                        }
                        added < 3 && visited < 16
                    },
                );
            }

            // 3. Full-bunsetsu, 2-bunsetsu, and 3-bunsetsu boundary-crossing probes.
            let bunsetsu_margin = if specials.path_cost_margin > 0 {
                i64::from(specials.path_cost_margin)
            } else {
                LOCAL_WORD2_PROBE_MARGIN
            };
            let center_segments = &probe_center_path.segments;
            for (seg_idx, seg_range) in center_segments.iter().enumerate() {
                let w_start = seg_range.start;
                let w_end = seg_range.end;
                if w_start >= w_end || w_end > n_w {
                    continue;
                }
                let (Some(first_node), Some(last_node)) = (
                    lattice.node(probe_center_nodes[w_start]),
                    lattice.node(probe_center_nodes[w_end - 1]),
                ) else {
                    continue;
                };
                let span = first_node.start..last_node.end;
                if span.len() < 2 {
                    continue;
                }
                let l_id = if w_start == 0 {
                    bos
                } else {
                    lattice
                        .node(probe_center_nodes[w_start - 1])
                        .map(|n| n.right)
                };
                let r_id = if w_end == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[w_end]).map(|n| n.left)
                };
                for exact_nid in
                    lattice.top_exact_span_nodes(span.clone(), l_id, r_id, bunsetsu_margin, 3)
                {
                    if [exact_nid] != probe_center_nodes[w_start..w_end] {
                        let mut spliced = Vec::with_capacity(n_w - (w_end - w_start) + 1);
                        spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                        spliced.push(exact_nid);
                        spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                            let sp = sentence_path(lattice, fc, &spliced);
                            if pool_seen.insert(sp.surface()) {
                                fresh_pool.push((sp, spliced, 10_000 + seg_idx, true));
                            }
                        }
                    }
                }
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span.clone(),
                    l_id,
                    r_id,
                    Some(bunsetsu_margin),
                    &mut |_sc, sub_nodes| {
                        visited += 1;
                        if sub_nodes != &probe_center_nodes[w_start..w_end] {
                            let mut spliced =
                                Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                            spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                if pool_seen.insert(sp.surface()) {
                                    fresh_pool.push((sp, spliced, 10_000 + seg_idx, true));
                                    added += 1;
                                }
                            }
                        }
                        added < 3 && visited < 24
                    },
                );
                if is_long_multi_clause && w_end - w_start >= 2 {
                    let tail_nid = probe_center_nodes[w_end - 1];
                    if let Some(tail_node) = lattice.node(tail_nid) {
                        if tail_node.start > span.start {
                            let stem_span = span.start..tail_node.start;
                            let mut stem_added = 0usize;
                            let mut stem_vis = 0usize;
                            lattice.next_best_subspan(
                                stem_span,
                                l_id,
                                Some(tail_node.left),
                                Some(bunsetsu_margin),
                                &mut |_sc, stem_sub| {
                                    stem_vis += 1;
                                    if stem_sub != &probe_center_nodes[w_start..w_end - 1] {
                                        let mut spliced = Vec::with_capacity(
                                            n_w - (w_end - 1 - w_start) + stem_sub.len(),
                                        );
                                        spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                                        spliced.extend_from_slice(stem_sub);
                                        spliced.extend_from_slice(&probe_center_nodes[w_end - 1..]);
                                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                            let sp = sentence_path(lattice, fc, &spliced);
                                            let all_dict =
                                                sp.words.iter().all(|w| w.from_dictionary);
                                            if pool_seen.insert(sp.surface()) {
                                                fresh_pool.push((
                                                    sp,
                                                    spliced,
                                                    10_000 + seg_idx,
                                                    all_dict,
                                                ));
                                                stem_added += 1;
                                            }
                                        }
                                    }
                                    stem_added < 3 && stem_vis < 20
                                },
                            );
                        }
                    }
                }
            }
            for pair in center_segments.windows(2) {
                let w_start = pair[0].start;
                let w_mid = pair[0].end;
                let w_end = pair[1].end;
                if w_start >= w_mid || w_mid >= w_end || w_end > n_w {
                    continue;
                }
                let (Some(first_node), Some(mid_prev), Some(last_node)) = (
                    lattice.node(probe_center_nodes[w_start]),
                    lattice.node(probe_center_nodes[w_mid - 1]),
                    lattice.node(probe_center_nodes[w_end - 1]),
                ) else {
                    continue;
                };
                let span = first_node.start..last_node.end;
                let max_c_pair_span = if is_long_5p_beam {
                    44
                } else if is_long_multi_clause {
                    32
                } else {
                    24
                };
                if span.len() > max_c_pair_span {
                    continue;
                }
                let mid_pos = mid_prev.end;
                let l_id = if w_start == 0 {
                    bos
                } else {
                    lattice
                        .node(probe_center_nodes[w_start - 1])
                        .map(|n| n.right)
                };
                let r_id = if w_end == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[w_end]).map(|n| n.left)
                };
                let mut cross_added = 0usize;
                for sub_nodes in lattice.best_boundary_crossing_subspans(
                    span.clone(),
                    &[mid_pos],
                    l_id,
                    r_id,
                    bunsetsu_margin,
                    if is_long_5p_beam { 4 } else { 3 },
                ) {
                    let mut spliced = Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                    spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                    spliced.extend_from_slice(&sub_nodes);
                    spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                        let sp = sentence_path(lattice, fc, &spliced);
                        if pool_seen.insert(sp.surface()) {
                            fresh_pool.push((sp, spliced, w_start, true));
                            cross_added += 1;
                        }
                    }
                }
                if cross_added < 3 && center_segments.len() >= 4 {
                    let mut vis = 0usize;
                    lattice.next_best_subspan(
                        span,
                        l_id,
                        r_id,
                        Some(bunsetsu_margin),
                        &mut |_sc, sub_nodes| {
                            vis += 1;
                            let splits_at_mid = sub_nodes
                                .iter()
                                .filter_map(|&id| lattice.node(id))
                                .any(|n| n.end == mid_pos);
                            if !splits_at_mid && cross_added < 3 {
                                let mut spliced =
                                    Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                                spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                                spliced.extend_from_slice(sub_nodes);
                                spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                                if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                    let sp = sentence_path(lattice, fc, &spliced);
                                    if pool_seen.insert(sp.surface()) {
                                        fresh_pool.push((sp, spliced, w_start, true));
                                        cross_added += 1;
                                    }
                                }
                            }
                            cross_added < 3 && vis < 20
                        },
                    );
                }
            }
            for triple in center_segments.windows(3) {
                let w_start = triple[0].start;
                let w_end = triple[2].end;
                if w_start >= w_end || w_end > n_w {
                    continue;
                }
                let (Some(first_node), Some(b1_last), Some(b2_last), Some(last_node)) = (
                    lattice.node(probe_center_nodes[w_start]),
                    lattice.node(probe_center_nodes[triple[0].end - 1]),
                    lattice.node(probe_center_nodes[triple[1].end - 1]),
                    lattice.node(probe_center_nodes[w_end - 1]),
                ) else {
                    continue;
                };
                let span = first_node.start..last_node.end;
                let max_triple_span = if is_long_5p_beam { 36 } else { 24 };
                if span.len() > max_triple_span {
                    continue;
                }
                let pos1 = b1_last.end;
                let pos2 = b2_last.end;
                let l_id = if w_start == 0 {
                    bos
                } else {
                    lattice
                        .node(probe_center_nodes[w_start - 1])
                        .map(|n| n.right)
                };
                let r_id = if w_end == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[w_end]).map(|n| n.left)
                };
                for sub_nodes in lattice.best_boundary_crossing_subspans(
                    span,
                    &[pos1, pos2],
                    l_id,
                    r_id,
                    bunsetsu_margin,
                    if is_long_5p_beam { 3 } else { 2 },
                ) {
                    let mut spliced = Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                    spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                    spliced.extend_from_slice(&sub_nodes);
                    spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                        let sp = sentence_path(lattice, fc, &spliced);
                        if pool_seen.insert(sp.surface()) {
                            fresh_pool.push((sp, spliced, w_start, false));
                        }
                    }
                }
            }

            // 4. Adjacent 3-word window merges.
            if n_w >= 3 {
                for k in 0..n_w - 2 {
                    let (Some(n0), Some(n2)) = (
                        lattice.node(probe_center_nodes[k]),
                        lattice.node(probe_center_nodes[k + 2]),
                    ) else {
                        continue;
                    };
                    let span = n0.start..n2.end;
                    if span.len() > MAX_LOCAL_WORD3_PROBE_CHARS {
                        continue;
                    }
                    let l_id = if k == 0 {
                        bos
                    } else {
                        lattice.node(probe_center_nodes[k - 1]).map(|n| n.right)
                    };
                    let r_id = if k + 3 == n_w {
                        eos
                    } else {
                        lattice.node(probe_center_nodes[k + 3]).map(|n| n.left)
                    };
                    let mut added = 0usize;
                    let mut visited = 0usize;
                    lattice.next_best_subspan(
                        span,
                        l_id,
                        r_id,
                        Some(LOCAL_WORD3_PROBE_MARGIN),
                        &mut |_sc, sub_nodes| {
                            visited += 1;
                            if sub_nodes.len() <= 2 && sub_nodes != &probe_center_nodes[k..k + 3] {
                                let mut spliced = Vec::with_capacity(n_w - 3 + sub_nodes.len());
                                spliced.extend_from_slice(&probe_center_nodes[..k]);
                                spliced.extend_from_slice(sub_nodes);
                                spliced.extend_from_slice(&probe_center_nodes[k + 3..]);
                                if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                    let sp = sentence_path(lattice, fc, &spliced);
                                    if pool_seen.insert(sp.surface()) {
                                        fresh_pool.push((sp, spliced, k, false));
                                        added += 1;
                                    }
                                }
                            }
                            added < 2 && visited < 16
                        },
                    );
                }
            }
        }

        if !fresh_pool.is_empty() && cands.len() < max_batch_k {
            let pool_paths: Vec<SentencePath> =
                fresh_pool.iter().map(|(p, _, _, _)| p.clone()).collect();
            let req = SentenceRequest {
                reading: reading_text,
                paths: &pool_paths,
            };
            let mut pool_costs = self.sentence_costs_with_left_context(&req, lm_left_context);
            if pool_costs.len() != pool_paths.len() {
                pool_costs = pool_paths.iter().map(|p| p.cost).collect();
            }
            let center_base_cost = strict_splice
                .map(|sp| sp.pre_cost)
                .or_else(|| pre_lm_costs.get(anchor_idx).copied())
                .unwrap_or(anchor_base_path.cost);
            let active_wc_bias = bias.filter(|b| b.has_ranking_bias());
            let center_spans = active_wc_bias
                .map(|_| segment_reading_spans(reading_text, probe_center_path))
                .unwrap_or_default();
            let center_transitions = active_wc_bias
                .map(|_| base_right_transitions(view, reading_text, probe_center_path))
                .unwrap_or_default();
            let mut eff_sort_costs = pool_costs.clone();
            let mut exact_ctx_flags = vec![false; fresh_pool.len()];
            if let Some(ab) = active_wc_bias {
                for (i, pp) in pool_paths.iter().enumerate() {
                    let is_exact_ctx = ab.path_introduces_exact_context_term(probe_center_path, pp);
                    let is_sub_ctx =
                        !is_exact_ctx && ab.path_introduces_context_subterm(probe_center_path, pp);
                    exact_ctx_flags[i] = is_exact_ctx || is_sub_ctx;
                    let bd = ab.sentence_bonus_breakdown(
                        view,
                        reading_text,
                        probe_center_path,
                        pp,
                        &center_spans,
                        &center_transitions,
                    );
                    let bonus = if is_exact_ctx {
                        bd.total
                    } else if is_sub_ctx {
                        bd.b2_passive.clamp(CONTEXT_WORD_BONUS, 2_500)
                    } else {
                        bd.b2_passive.min(2_500)
                    };
                    eff_sort_costs[i] = eff_sort_costs[i].saturating_sub(bonus);
                }
            }
            let post_bonus_costs = eff_sort_costs.clone();
            let center_ref = TaperRefPath::new(view, probe_center_path, &mut prior_cache);
            let max_ref_words_sort = p0_path
                .words
                .len()
                .max(anchor_base_path.words.len())
                .max(probe_center_path.words.len());
            let center_eff_sort = {
                let c_splits = should_clamp_to_base_score_with_context(
                    view,
                    p0_path,
                    probe_center_path,
                    lm_left_context,
                );
                let c_edits = extract_disjoint_word_span_edits(&p0_ref.words, probe_center_path);
                compute_tapered_effective_base_cost(
                    view,
                    &p0_ref,
                    p0_pre_raw,
                    max_ref_words_sort,
                    None,
                    TaperCandInput {
                        path: probe_center_path,
                        eff_cost: center_base_cost,
                        prior: center_ref.prior,
                        edits: &c_edits,
                        splits_clamped: c_splits,
                    },
                    lm_left_context,
                )
            };
            for (i, pp) in pool_paths.iter().enumerate() {
                let splits =
                    should_clamp_to_base_score_with_context(view, p0_path, pp, lm_left_context)
                        || should_clamp_to_base_score_with_context(
                            view,
                            probe_center_path,
                            pp,
                            lm_left_context,
                        );
                let raw_delta_center = eff_sort_costs[i] - center_base_cost;
                let center_edits = extract_disjoint_word_span_edits(&center_ref.words, pp);
                if is_long_multi_clause && center_edits.len() == 1 && raw_delta_center <= 8_500 {
                    let cand_from_center = center_eff_sort.saturating_add(raw_delta_center);
                    if splits {
                        eff_sort_costs[i] = cand_from_center;
                    } else {
                        let prior = prior_cache.path_prior(view, pp);
                        eff_sort_costs[i] = compute_tapered_effective_base_cost(
                            view,
                            &center_ref,
                            center_eff_sort,
                            max_ref_words_sort,
                            Some(probe_center_path),
                            TaperCandInput {
                                path: pp,
                                eff_cost: cand_from_center,
                                prior,
                                edits: &center_edits,
                                splits_clamped: false,
                            },
                            lm_left_context,
                        );
                    }
                } else if !splits && eff_sort_costs[i].saturating_sub(p0_pre_raw) <= 8_500 {
                    let prior = prior_cache.path_prior(view, pp);
                    let edits = extract_disjoint_word_span_edits(&p0_ref.words, pp);
                    eff_sort_costs[i] = compute_tapered_effective_base_cost(
                        view,
                        &p0_ref,
                        p0_pre_raw,
                        max_ref_words_sort,
                        Some(probe_center_path),
                        TaperCandInput {
                            path: pp,
                            eff_cost: eff_sort_costs[i],
                            prior,
                            edits: &edits,
                            splits_clamped: false,
                        },
                        lm_left_context,
                    );
                }
            }
            let margin_cap = if specials.path_cost_margin > 0 {
                i64::from(specials.path_cost_margin)
            } else {
                7_000
            };
            let is_long_5p = is_long_5p_beam;
            let mut c_surf_by_span: HashMap<(usize, usize), String> = HashMap::new();
            if is_long_5p {
                for wi in 0..center_ref.words.len() {
                    let mut s = String::new();
                    let st = center_ref.words[wi].0 .0;
                    for item in &center_ref.words[wi..(wi + 3).min(center_ref.words.len())] {
                        s.push_str(item.2);
                        c_surf_by_span.insert((st, item.0 .1), s.clone());
                    }
                }
            }
            let is_aux_pool: Vec<bool> = if is_long_5p {
                fresh_pool
                    .iter()
                    .map(|(pp, _, _, _)| {
                        if corrupts_interior_particle_to_content_word(view, probe_center_path, pp) {
                            return true;
                        }
                        let eds = extract_disjoint_word_span_edits(&center_ref.words, pp);
                        eds.len() == 1 && {
                            let (sp_r, ref c_s) = eds[0];
                            let r_sl = center_ref.reading.get(sp_r.0..sp_r.1).unwrap_or("");
                            let b_s = c_surf_by_span.get(&sp_r).map_or("", String::as_str);
                            is_auxiliary_kanji_inflation(r_sl, b_s, c_s)
                        }
                    })
                    .collect()
            } else {
                vec![false; fresh_pool.len()]
            };
            let mut order: Vec<usize> = (0..fresh_pool.len())
                .filter(|&i| {
                    let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                    let eff_gap = eff_sort_costs[i].saturating_sub(center_eff_sort);
                    let all_dict = fresh_pool[i].0.words.iter().all(|w| w.from_dictionary);
                    let max_raw_gap = if exact_ctx_flags[i] {
                        9_500.min(margin_cap)
                    } else if fresh_pool[i].3 && all_dict {
                        7_000.min(margin_cap)
                    } else if is_long_5p && all_dict {
                        6_800.min(margin_cap)
                    } else {
                        5_500.min(margin_cap)
                    };
                    let max_eff_gap = if exact_ctx_flags[i] || (fresh_pool[i].3 && all_dict) {
                        max_raw_gap
                    } else {
                        5_500.min(margin_cap)
                    };
                    raw_gap <= max_raw_gap && eff_gap <= max_eff_gap
                })
                .collect();
            order.sort_by_key(|&i| {
                let lm_cred = pool_lm_credits
                    .get(&fresh_pool[i].0.surface())
                    .copied()
                    .unwrap_or(0);
                (
                    !exact_ctx_flags[i],
                    is_aux_pool[i],
                    eff_sort_costs[i].saturating_sub(lm_cred),
                    !fresh_pool[i].3,
                    i,
                )
            });
            if has_left_ctx {
                let mut bucket_counts: HashMap<usize, usize> = HashMap::new();
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                    if is_aux_pool[i] || (raw_gap > 3_400 && !exact_ctx_flags[i]) {
                        continue;
                    }
                    let b_key = fresh_pool[i].2;
                    if !bucket_counts.contains_key(&b_key)
                        && batch_seen.insert(fresh_pool[i].0.surface())
                    {
                        bucket_counts.insert(b_key, 1);
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                    let all_dict = fresh_pool[i].0.words.iter().all(|w| w.from_dictionary);
                    if is_aux_pool[i] || !all_dict || (raw_gap > 2_400 && !exact_ctx_flags[i]) {
                        continue;
                    }
                    let b_key = fresh_pool[i].2;
                    let cnt = bucket_counts.get(&b_key).copied().unwrap_or(0);
                    if cnt < 3 && batch_seen.insert(fresh_pool[i].0.surface()) {
                        bucket_counts.insert(b_key, cnt + 1);
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let b_key = fresh_pool[i].2;
                    if !bucket_counts.contains_key(&b_key)
                        && batch_seen.insert(fresh_pool[i].0.surface())
                    {
                        bucket_counts.insert(b_key, 1);
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
            } else {
                let mut used_k: HashSet<usize> = HashSet::new();
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    if used_k.insert(fresh_pool[i].2)
                        && batch_seen.insert(fresh_pool[i].0.surface())
                    {
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
            }
            if cands.len() < max_batch_k {
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let s = fresh_pool[i].0.surface();
                    if batch_seen.insert(s) {
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
            }
        }

        if cands.len() <= 1 {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }

        let cand_paths: Vec<SentencePath> = cands.iter().map(|(p, _)| p.clone()).collect();
        let cand_req = SentenceRequest {
            reading: reading_text,
            paths: &cand_paths,
        };
        let mut raw_costs = self.sentence_costs_with_left_context(&cand_req, lm_left_context);
        if raw_costs.len() != cand_paths.len() {
            raw_costs = cand_paths.iter().map(|p| p.cost).collect();
        }

        let mut eff_base = raw_costs.clone();
        let mut p0_eff = p0_pre_raw;
        if let Some(period_left) = virtual_period {
            let p0_gap = p0_path
                .words
                .last()
                .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left));
            let mut min_gap = p0_gap;
            let gaps: Vec<i64> = cand_paths
                .iter()
                .map(|p| {
                    let g = p
                        .words
                        .last()
                        .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left));
                    if g < min_gap {
                        min_gap = g;
                    }
                    g
                })
                .collect();
            p0_eff = p0_eff.saturating_add(p0_gap.saturating_sub(min_gap).max(0));
            for (c, g) in eff_base.iter_mut().zip(gaps) {
                *c = c.saturating_add(g.saturating_sub(min_gap).max(0));
            }
        }

        let max_ref_words = p0_path.words.len().max(anchor_base_path.words.len());
        let eff_base_untapered = eff_base.clone();
        let anchor_ref = TaperRefPath::new(view, &cand_paths[0], &mut prior_cache);
        let mut cand_priors: Vec<f64> = Vec::with_capacity(cand_paths.len());
        cand_priors.push(anchor_ref.prior);
        for cp in &cand_paths[1..] {
            cand_priors.push(prior_cache.path_prior(view, cp));
        }

        {
            let cp0 = &cand_paths[0];
            let splits0 =
                should_clamp_to_base_score_with_context(view, p0_path, cp0, lm_left_context);
            let edits0 = extract_disjoint_word_span_edits(&p0_ref.words, cp0);
            eff_base[0] = compute_tapered_effective_base_cost(
                view,
                &p0_ref,
                p0_eff,
                max_ref_words,
                Some(probe_center_path),
                TaperCandInput {
                    path: cp0,
                    eff_cost: eff_base_untapered[0],
                    prior: cand_priors[0],
                    edits: &edits0,
                    splits_clamped: splits0,
                },
                lm_left_context,
            );
        }

        for (i, cp) in cand_paths.iter().enumerate().skip(1) {
            let prior = cand_priors[i];
            let splits =
                should_clamp_to_base_score_with_context(view, p0_path, cp, lm_left_context)
                    || should_clamp_to_base_score_with_context(
                        view,
                        anchor_ref.path,
                        cp,
                        lm_left_context,
                    );
            let anchor_edits = extract_disjoint_word_span_edits(&anchor_ref.words, cp);
            if is_long_multi_clause && anchor_idx != p0_idx && anchor_edits.len() == 1 {
                let raw_delta = eff_base_untapered[i] - eff_base_untapered[0];
                let cand_from_anchor = eff_base[0].saturating_add(raw_delta);
                eff_base[i] = compute_tapered_effective_base_cost(
                    view,
                    &anchor_ref,
                    eff_base[0],
                    max_ref_words,
                    Some(probe_center_path),
                    TaperCandInput {
                        path: cp,
                        eff_cost: cand_from_anchor,
                        prior,
                        edits: &anchor_edits,
                        splits_clamped: splits,
                    },
                    lm_left_context,
                );
            } else {
                let edits = extract_disjoint_word_span_edits(&p0_ref.words, cp);
                eff_base[i] = compute_tapered_effective_base_cost(
                    view,
                    &p0_ref,
                    p0_eff,
                    max_ref_words,
                    Some(probe_center_path),
                    TaperCandInput {
                        path: cp,
                        eff_cost: eff_base_untapered[i],
                        prior,
                        edits: &edits,
                        splits_clamped: splits,
                    },
                    lm_left_context,
                );
            }
        }

        let scoring_reading_owned = if virtual_period.is_some() {
            format!("{reading_text}。")
        } else {
            String::new()
        };
        let scoring_reading = if virtual_period.is_some() {
            scoring_reading_owned.as_str()
        } else {
            reading_text
        };
        let owned_surfaces: Vec<String> = cand_paths
            .iter()
            .map(|p| {
                if virtual_period.is_some() {
                    format!("{}。", p.surface())
                } else {
                    p.surface()
                }
            })
            .collect();
        let surf_refs: Vec<&str> = owned_surfaces.iter().map(String::as_str).collect();
        let scoring_left_ctx = if bos_period_anchor {
            Some("。")
        } else {
            lm_left_context
        };
        let Some(scores2) = reranker.score_candidates_with_reading(
            scoring_left_ctx,
            scoring_reading,
            &surf_refs,
            rem_budget_ms,
        ) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        if scores2.len() != cand_paths.len() || !scores2.iter().all(|s| s.is_finite()) {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }

        let alpha = effective_lm_alpha(lm_left_context, p0_path.segments.len());
        let mut adj2: Vec<f64> = scores2
            .iter()
            .zip(cand_priors.iter())
            .map(|(&s, &prior)| f64::from(s) + LM_HETERONYM_PRIOR_GAMMA * prior)
            .collect();
        let anchor_adj = adj2[0];
        for (i, cp) in cand_paths.iter().enumerate().skip(1) {
            if should_clamp_to_base_score_with_context(view, p0_path, cp, lm_left_context)
                || should_clamp_to_base_score_with_context(
                    view,
                    &cand_paths[0],
                    cp,
                    lm_left_context,
                )
            {
                adj2[i] = adj2[i].min(anchor_adj);
            }
        }
        let max_adj2 = adj2.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut totals2 = Vec::with_capacity(cands.len());
        let mut best_i = 0usize;
        let mut best_total = i64::MAX;
        for (i, (&eb, &a)) in eff_base.iter().zip(adj2.iter()).enumerate() {
            let total = eb.saturating_add(saturating_lm_penalty(max_adj2 - a, alpha));
            totals2.push(total);
            if total < best_total {
                best_total = total;
                best_i = i;
            }
        }
        let anchor_total = totals2[0];
        let batch_offset = scores
            .get(anchor_idx)
            .copied()
            .flatten()
            .map_or(0.0, |orig| orig - anchor_adj);
        let mut newly_scored = Vec::with_capacity(cands.len().saturating_sub(1));
        for ((path, nodes), i) in cands.into_iter().skip(1).zip(1..) {
            let delta = totals2[i].saturating_sub(anchor_total);
            let mut eff_cost = anchor_post.saturating_add(delta);
            if i == best_i && best_i > 0 {
                eff_cost = eff_cost.min(anchor_post.saturating_sub(1));
            } else if delta >= 0 {
                eff_cost = eff_cost.max(anchor_post);
            }
            newly_scored.push(SplicedNodePath {
                path,
                nodes,
                pre_cost: raw_costs[i],
                eff_cost,
                score: Some(adj2[i] + batch_offset),
            });
        }
        let promoted_in_new = (best_i > 0).then(|| best_i - 1);
        BeamRefineOutcome::ScoredBatch(BeamBatchResult {
            tested_splice,
            newly_scored,
            promoted_in_new,
        })
    }
}
