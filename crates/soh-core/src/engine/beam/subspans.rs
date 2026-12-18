//! Stage-4 beam candidate harvesting: Pass-1 moved-center projection (Step 0),
//! 1-word morpheme & predicate-decomposition probes (Step 1), and adjacent
//! 2-word window probes (Step 2).

use std::collections::{HashMap, HashSet};

use super::{push_beam_spliced, BeamHarvestCtx, FreshPoolItem};
use crate::engine::priors::is_interior_attached_grammatical_particle;
use crate::engine::scoring_ctx::effective_lm_alpha;
use crate::engine::segments::sentence_path;
use crate::engine::taper::is_syntactic_compound_decomposition;
use crate::engine::{
    Engine, LOCAL_WORD1_PROBE_MARGIN, LOCAL_WORD1_SINGLE_CHAR_MARGIN, LOCAL_WORD2_PROBE_MARGIN,
    MAX_LOCAL_WORD2_PROBE_CHARS,
};

impl Engine {
    pub(super) fn harvest_beam_word_subspans(
        &self,
        hctx: &BeamHarvestCtx<'_>,
        fresh_pool: &mut Vec<FreshPoolItem>,
        pool_lm_credits: &mut HashMap<String, i64>,
        pool_seen: &mut HashSet<String>,
    ) {
        let view = self.dictionary.view();
        let specials = *view.specials();
        let lattice = hctx.lattice;
        let paths = hctx.paths;
        let path_nodes = hctx.path_nodes;
        let scores = hctx.scores;
        let p0_idx = hctx.p0_idx;
        let p0_path = &paths[p0_idx];
        let probe_center_nodes = hctx.probe_center_nodes;
        let probe_center_path = hctx.probe_center_path;
        let n_w = probe_center_nodes.len();
        let (bos, eos) = (hctx.bos, hctx.eos);

        // 0. Include unscored paths already collected in `paths` and project
        // Pass-1 near-contenders onto `probe_center_nodes` when moved off `P_0`.
        let active_proj_bias = hctx.bias.filter(|b| b.has_ranking_bias());
        let p0_nodes_ref = path_nodes.get(p0_idx).map_or(&[][..], Vec::as_slice);
        let center_moved = (hctx.is_long_multi_clause || active_proj_bias.is_some())
            && !p0_nodes_ref.is_empty()
            && probe_center_nodes != p0_nodes_ref;
        let p0_score_opt = scores.get(p0_idx).copied().flatten();
        let alpha_sort = effective_lm_alpha(hctx.lm_left_context, p0_path.segments.len());
        for (p_idx, cand_p) in paths.iter().enumerate() {
            if p_idx == p0_idx || p_idx == hctx.anchor_idx {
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
                let max_drop = if has_active_bias_signal && hctx.has_left_ctx {
                    3.5
                } else {
                    0.8
                };
                let pass1_ok = match (p_score, p0_score_opt) {
                    (Some(sp_sc), Some(p0_sc)) => sp_sc >= p0_sc - max_drop,
                    _ => hctx.is_long_multi_clause || (has_active_bias_signal && hctx.has_left_ctx),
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
                            spliced.extend_from_slice(&probe_center_nodes[pos + needle.len()..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                let surf = sp.surface();
                                let all_dict = sp.words.iter().all(|w| w.from_dictionary);
                                if pool_seen.insert(surf.clone()) {
                                    if let (Some(sp_sc), Some(p0_sc)) = (p_score, p0_score_opt) {
                                        let cred = (((sp_sc - p0_sc) * alpha_sort).round() as i64)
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
            } else if hctx.is_long_5p_beam {
                6_800
            } else if hctx.is_long_multi_clause {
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
            let exact_cap = if hctx.is_long_5p_beam { 12 } else { 8 };
            let mut exact_added = 0usize;
            for exact_nid in
                lattice.top_exact_span_nodes(span.clone(), l_id, r_id, margin, exact_cap)
            {
                if exact_nid != probe_center_nodes[k]
                    && push_beam_spliced(
                        lattice,
                        probe_center_nodes,
                        k..k + 1,
                        &[exact_nid],
                        bos,
                        eos,
                        k,
                        false,
                        fresh_pool,
                        pool_seen,
                    )
                {
                    exact_added += 1;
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
                    if sub_nodes.len() >= 2
                        && sub_nodes != &probe_center_nodes[k..=k]
                        && push_beam_spliced(
                            lattice,
                            probe_center_nodes,
                            k..k + 1,
                            sub_nodes,
                            bos,
                            eos,
                            k,
                            false,
                            fresh_pool,
                            pool_seen,
                        )
                    {
                        sub_added += 1;
                    }
                    sub_added < max_sub_probes && visited < 32
                },
            );
            if allow_compound_decomp {
                let base_sub_cost = l_id
                    .map_or(0, |r| i64::from(view.connection(r, wn.left)))
                    .saturating_add(i64::from(wn.cost))
                    .saturating_add(r_id.map_or(0, |l| i64::from(view.connection(wn.right, l))));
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
        let word2_margin_beam = if hctx.is_long_5p_beam {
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
                if hctx.is_long_5p_beam { 6 } else { 4 },
            ) {
                push_beam_spliced(
                    lattice,
                    probe_center_nodes,
                    k..k + 2,
                    &[exact_nid],
                    bos,
                    eos,
                    k,
                    false,
                    fresh_pool,
                    pool_seen,
                );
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
                    if (changes_split || is_joint_two_word_change)
                        && push_beam_spliced(
                            lattice,
                            probe_center_nodes,
                            k..k + 2,
                            sub_nodes,
                            bos,
                            eos,
                            k,
                            false,
                            fresh_pool,
                            pool_seen,
                        )
                    {
                        added += 1;
                    }
                    added < 3 && visited < 16
                },
            );
        }
    }
}
