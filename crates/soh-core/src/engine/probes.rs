//! Stage-4 Pass-1 local morpheme-window confusion-set probe synthesis and
//! active-bias priority path selection (`B2`/`M3`/`M4`).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use crate::candidate::{SentencePath, SentenceRequest};
use crate::context::{
    base_right_transitions, segment_reading_spans, ConversionBias, CONTEXT_WORD_BONUS,
};
use crate::dict::View;
use crate::lattice::Lattice;

use super::lm_rerank::{
    is_interior_attached_grammatical_particle, is_syntactic_compound_decomposition,
};
use super::{
    sentence_path, Engine, LOCAL_WORD1_PROBE_MARGIN, LOCAL_WORD1_SINGLE_CHAR_MARGIN,
    LOCAL_WORD2_PROBE_MARGIN, LOCAL_WORD3_PROBE_MARGIN, MAX_LOCAL_PROBES_PER_WORD2,
    MAX_LOCAL_PROBES_PER_WORD3, MAX_LOCAL_WORD2_PROBE_CHARS, MAX_LOCAL_WORD3_PROBE_CHARS,
};

impl Engine {
    /// Enriches `paths` and `path_nodes` with local 1-word, 2-word, and 3-word
    /// morpheme-window confusion-set probes around the `PairRanker`-best base path.
    ///
    /// Probing at the morpheme-window level (holding surrounding inflectional
    /// auxiliaries and particles fixed) avoids both inter-clause and intra-bunsetsu
    /// combinatorial crowding (`居る` / `為て` / `事`) so genuine content-word
    /// homophones and compound merges in every clause reach Stage 4 LM scoring.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn expand_local_confusion_probes(
        &self,
        reading_text: &str,
        lm_left_context: Option<&str>,
        bias: Option<&ConversionBias>,
        lattice: &Lattice<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let specials = *self.dictionary.specials();
        let init_req = SentenceRequest {
            reading: reading_text,
            paths,
        };
        let mut init_costs = self.sentence_costs_with_left_context(&init_req, lm_left_context);
        if init_costs.len() != paths.len() {
            init_costs = paths.iter().map(|p| p.cost).collect();
        }
        let Some((p0_idx, _)) = init_costs
            .iter()
            .enumerate()
            .min_by_key(|&(idx, &cost)| (cost, idx))
        else {
            return;
        };
        let Some(p0_nodes) = path_nodes.get(p0_idx).cloned() else {
            return;
        };
        let n_words = p0_nodes.len();
        if n_words == 0 || (n_words == 1 && paths[p0_idx].words[0].reading.chars().count() > 12) {
            return;
        }
        let bos = Some(specials.bos_right);
        let eos = Some(specials.eos_left);

        // 0. Context-term & learned-term exact lattice anchoring: guarantees that
        // any word explicitly present in `WorkContext` (`terms` / `ephemeral`),
        // session adaptation (`M3`), or personal learning (`M4`) whose reading
        // occurs inside `reading_text` is synthesized into `paths` even across
        // base-path word-boundary mismatches (`dict_reseg`) or deep homophone ranks.
        if let Some(active_bias) = bias.filter(|b| b.has_ranking_bias()) {
            let matched_terms =
                active_bias.matching_context_terms(self.dictionary.view(), reading_text);
            if !matched_terms.is_empty() {
                let mut byte_to_char = HashMap::with_capacity(reading_text.len() + 1);
                let mut c_idx = 0usize;
                for (b_idx, _) in reading_text.char_indices() {
                    byte_to_char.insert(b_idx, c_idx);
                    c_idx += 1;
                }
                byte_to_char.insert(reading_text.len(), c_idx);

                let mut ctx_term_edits: Vec<(Range<usize>, Vec<u32>)> = Vec::new();
                for (t_read, t_subs) in matched_terms {
                    for (b_start, _) in reading_text.match_indices(&t_read) {
                        let b_end = b_start + t_read.len();
                        let (Some(&c_start), Some(&c_end)) =
                            (byte_to_char.get(&b_start), byte_to_char.get(&b_end))
                        else {
                            continue;
                        };
                        if c_start >= c_end {
                            continue;
                        }
                        let Some(w_start) = (0..n_words)
                            .find(|&i| lattice.node(p0_nodes[i]).is_some_and(|n| n.end > c_start))
                        else {
                            continue;
                        };
                        let w_end = (w_start..n_words)
                            .find(|&i| lattice.node(p0_nodes[i]).is_some_and(|n| n.start >= c_end))
                            .unwrap_or(n_words);
                        if w_start >= w_end {
                            continue;
                        }
                        let (Some(first_n), Some(last_n)) = (
                            lattice.node(p0_nodes[w_start]),
                            lattice.node(p0_nodes[w_end - 1]),
                        ) else {
                            continue;
                        };
                        let outer_start = first_n.start;
                        let outer_end = last_n.end;
                        let outer_left = if w_start == 0 {
                            bos
                        } else {
                            lattice.node(p0_nodes[w_start - 1]).map(|n| n.right)
                        };
                        let outer_right = if w_end == n_words {
                            eos
                        } else {
                            lattice.node(p0_nodes[w_end]).map(|n| n.left)
                        };
                        let mut term_nodes = Vec::with_capacity(t_subs.len());
                        let mut cur_c = c_start;
                        let mut ok_subs = true;
                        for (si, (sr, ss)) in t_subs.iter().enumerate() {
                            let next_c = cur_c + sr.chars().count();
                            let h_left = if si == 0 {
                                (outer_start == c_start).then_some(outer_left).flatten()
                            } else {
                                term_nodes
                                    .last()
                                    .and_then(|&pid| lattice.node(pid))
                                    .map(|n| n.right)
                            };
                            let h_right = (si + 1 == t_subs.len() && outer_end == c_end)
                                .then_some(outer_right)
                                .flatten();
                            if let Some(nid) =
                                lattice.best_exact_surface_node(cur_c..next_c, ss, h_left, h_right)
                            {
                                term_nodes.push(nid);
                                cur_c = next_c;
                            } else {
                                ok_subs = false;
                                break;
                            }
                        }
                        if !ok_subs || term_nodes.is_empty() || cur_c != c_end {
                            continue;
                        }
                        let (Some(first_tn), Some(last_tn)) = (
                            lattice.node(*term_nodes.first().unwrap()),
                            lattice.node(*term_nodes.last().unwrap()),
                        ) else {
                            continue;
                        };
                        let prefix_nodes = if outer_start < c_start {
                            let Some(pre) = lattice.best_subspan_1best(
                                outer_start..c_start,
                                outer_left,
                                Some(first_tn.left),
                            ) else {
                                continue;
                            };
                            pre
                        } else {
                            Vec::new()
                        };
                        let mut suffix_list: Vec<Vec<u32>> = Vec::new();
                        if c_end < outer_end {
                            let Some(suf) = lattice.best_subspan_1best(
                                c_end..outer_end,
                                Some(last_tn.right),
                                outer_right,
                            ) else {
                                continue;
                            };
                            suffix_list.push(suf);
                            if outer_end - c_end == 1 {
                                for exact_suf in lattice.top_exact_span_nodes(
                                    c_end..outer_end,
                                    Some(last_tn.right),
                                    outer_right,
                                    7_000,
                                    8,
                                ) {
                                    let v = vec![exact_suf];
                                    if !suffix_list.contains(&v) {
                                        suffix_list.push(v);
                                    }
                                }
                            } else if outer_end - c_end == 2 {
                                for exact_suf in lattice.top_exact_span_nodes(
                                    c_end..outer_end,
                                    Some(last_tn.right),
                                    outer_right,
                                    6_500,
                                    4,
                                ) {
                                    let v = vec![exact_suf];
                                    if !suffix_list.contains(&v) {
                                        suffix_list.push(v);
                                    }
                                }
                            }
                        } else {
                            suffix_list.push(Vec::new());
                        }
                        let mut recorded_first_edit = false;
                        for suffix_nodes in &suffix_list {
                            let mut repl = Vec::with_capacity(
                                prefix_nodes.len() + term_nodes.len() + suffix_nodes.len(),
                            );
                            repl.extend_from_slice(&prefix_nodes);
                            repl.extend_from_slice(&term_nodes);
                            repl.extend_from_slice(suffix_nodes);
                            if repl.as_slice() != &p0_nodes[w_start..w_end] {
                                let mut spliced =
                                    Vec::with_capacity(n_words - (w_end - w_start) + repl.len());
                                spliced.extend_from_slice(&p0_nodes[..w_start]);
                                spliced.extend_from_slice(&repl);
                                spliced.extend_from_slice(&p0_nodes[w_end..]);
                                if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                                    let sentence = sentence_path(lattice, full_cost, &spliced);
                                    if seen.insert(sentence.surface()) {
                                        paths.push(sentence);
                                        path_nodes.push(spliced);
                                    }
                                    if !recorded_first_edit {
                                        ctx_term_edits.push((w_start..w_end, repl));
                                        recorded_first_edit = true;
                                    }
                                }
                            }
                        }
                    }
                }
                // Synthesize a joint multi-term `WorkContext` candidate combining
                // non-overlapping in-context term matches across separate clauses.
                if ctx_term_edits.len() >= 2 {
                    ctx_term_edits.sort_by_key(|(r, _)| (r.start, r.end));
                    let mut chosen_edits: Vec<(Range<usize>, Vec<u32>)> = Vec::new();
                    for (r, repl) in ctx_term_edits {
                        if chosen_edits
                            .last()
                            .is_none_or(|(prev_r, _)| prev_r.end <= r.start)
                        {
                            chosen_edits.push((r, repl));
                        }
                    }
                    if chosen_edits.len() >= 2 {
                        let mut joint_nodes = Vec::with_capacity(n_words);
                        let mut cur = 0usize;
                        for (r, repl) in &chosen_edits {
                            joint_nodes.extend_from_slice(&p0_nodes[cur..r.start]);
                            joint_nodes.extend_from_slice(repl);
                            cur = r.end;
                        }
                        joint_nodes.extend_from_slice(&p0_nodes[cur..]);
                        if let Some(full_cost) = lattice.path_cost(&joint_nodes, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &joint_nodes);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(joint_nodes);
                            }
                        }
                    }
                }
            }
        }

        // 1. Single-word morpheme confusion-set probes (`w_k` replaced while holding
        // all other morphemes — including trailing auxiliaries/particles — fixed).
        let view = self.dictionary.view();
        let p0_words_snapshot = paths[p0_idx].words.clone();
        let p0_char_len: usize = p0_words_snapshot
            .iter()
            .map(|w| w.reading.chars().count())
            .sum();
        let left_ctx_chars_p0 = lm_left_context
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map_or(0, |c| c.chars().count());
        let is_multi_clause_p0 = (paths[p0_idx].segments.len() >= 3 && p0_char_len >= 21)
            || (left_ctx_chars_p0 >= 15
                && p0_char_len.saturating_add(left_ctx_chars_p0.div_ceil(2)) > 20);
        let is_long_5p_p0 = paths[p0_idx].segments.len() >= 5 && p0_char_len >= 25;
        for k in 0..n_words {
            if is_interior_attached_grammatical_particle(view, &p0_words_snapshot, k) {
                continue;
            }
            let Some(word_node) = lattice.node(p0_nodes[k]) else {
                continue;
            };
            let span = word_node.start..word_node.end;
            let raw_w1_margin = if span.len() == 1 {
                LOCAL_WORD1_SINGLE_CHAR_MARGIN
            } else if is_long_5p_p0 {
                6_800
            } else if is_multi_clause_p0 {
                LOCAL_WORD1_PROBE_MARGIN
            } else {
                5_000
            };
            let word1_margin = if specials.path_cost_margin > 0 {
                raw_w1_margin.min(i64::from(specials.path_cost_margin))
            } else {
                raw_w1_margin
            };
            let left_id = if k == 0 {
                bos
            } else {
                lattice.node(p0_nodes[k - 1]).map(|n| n.right)
            };
            let right_id = if k + 1 == n_words {
                eos
            } else {
                lattice.node(p0_nodes[k + 1]).map(|n| n.left)
            };
            let allow_compound_decomp = span.len() >= 5 && word_node.cost >= 6_500;
            let exact_w1_cap = if is_long_5p_p0 { 16 } else { 12 };
            let mut exact_added = 0usize;
            for exact_nid in lattice.top_exact_span_nodes(
                span.clone(),
                left_id,
                right_id,
                word1_margin,
                exact_w1_cap,
            ) {
                if exact_nid != p0_nodes[k] {
                    let mut spliced = Vec::with_capacity(n_words);
                    spliced.extend_from_slice(&p0_nodes[..k]);
                    spliced.push(exact_nid);
                    spliced.extend_from_slice(&p0_nodes[k + 1..]);
                    if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                        let sentence = sentence_path(lattice, full_cost, &spliced);
                        if seen.insert(sentence.surface()) {
                            paths.push(sentence);
                            path_nodes.push(spliced);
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
                left_id,
                right_id,
                Some(word1_margin),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    if sub_nodes.len() >= 2 && sub_nodes != &p0_nodes[k..=k] {
                        let mut spliced = Vec::with_capacity(n_words - 1 + sub_nodes.len());
                        spliced.extend_from_slice(&p0_nodes[..k]);
                        spliced.extend_from_slice(sub_nodes);
                        spliced.extend_from_slice(&p0_nodes[k + 1..]);
                        if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &spliced);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(spliced);
                                sub_added += 1;
                            }
                        }
                    }
                    sub_added < max_sub_probes && visited < 32
                },
            );
            if allow_compound_decomp {
                let base_sub_cost = left_id
                    .map_or(0, |r| i64::from(view.connection(r, word_node.left)))
                    .saturating_add(i64::from(word_node.cost))
                    .saturating_add(
                        right_id.map_or(0, |l| i64::from(view.connection(word_node.right, l))),
                    );
                let max_sub = base_sub_cost.saturating_add(word1_margin);
                for sub_nodes in
                    lattice.best_predicate_decomp_subspans(span, left_id, right_id, max_sub, 3)
                {
                    let mut spliced = Vec::with_capacity(n_words - 1 + sub_nodes.len());
                    spliced.extend_from_slice(&p0_nodes[..k]);
                    spliced.extend_from_slice(&sub_nodes);
                    spliced.extend_from_slice(&p0_nodes[k + 1..]);
                    if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                        let sentence = sentence_path(lattice, full_cost, &spliced);
                        if is_syntactic_compound_decomposition(view, &paths[p0_idx], &sentence)
                            && seen.insert(sentence.surface())
                        {
                            paths.push(sentence);
                            path_nodes.push(spliced);
                        }
                    }
                }
            }
        }

        // 2. Adjacent 2-word window probes (exact 1-word compound merges + boundary re-splits).
        let word2_margin_p0 = if is_long_5p_p0 {
            6_200
        } else {
            LOCAL_WORD2_PROBE_MARGIN
        };
        let exact_w2_cap_p0 = if is_long_5p_p0 { 6 } else { 4 };
        for k in 0..n_words.saturating_sub(1) {
            let (Some(n0), Some(n1)) = (lattice.node(p0_nodes[k]), lattice.node(p0_nodes[k + 1]))
            else {
                continue;
            };
            let span = n0.start..n1.end;
            if span.len() > MAX_LOCAL_WORD2_PROBE_CHARS {
                continue;
            }
            let orig_split = n0.end;
            let left_id = if k == 0 {
                bos
            } else {
                lattice.node(p0_nodes[k - 1]).map(|n| n.right)
            };
            let right_id = if k + 2 == n_words {
                eos
            } else {
                lattice.node(p0_nodes[k + 2]).map(|n| n.left)
            };
            for exact_nid in lattice.top_exact_span_nodes(
                span.clone(),
                left_id,
                right_id,
                word2_margin_p0,
                exact_w2_cap_p0,
            ) {
                let mut spliced = Vec::with_capacity(n_words - 1);
                spliced.extend_from_slice(&p0_nodes[..k]);
                spliced.push(exact_nid);
                spliced.extend_from_slice(&p0_nodes[k + 2..]);
                if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                    let sentence = sentence_path(lattice, full_cost, &spliced);
                    if seen.insert(sentence.surface()) {
                        paths.push(sentence);
                        path_nodes.push(spliced);
                    }
                }
            }
            let mut added = 0usize;
            let mut visited = 0usize;
            lattice.next_best_subspan(
                span,
                left_id,
                right_id,
                Some(word2_margin_p0),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    let changes_split = sub_nodes
                        .first()
                        .and_then(|&id| lattice.node(id))
                        .is_some_and(|first| first.end != orig_split);
                    let is_joint_two_word_change = sub_nodes.len() == 2
                        && sub_nodes[0] != p0_nodes[k]
                        && sub_nodes[1] != p0_nodes[k + 1];
                    if changes_split || is_joint_two_word_change {
                        let mut spliced = Vec::with_capacity(n_words - 2 + sub_nodes.len());
                        spliced.extend_from_slice(&p0_nodes[..k]);
                        spliced.extend_from_slice(sub_nodes);
                        spliced.extend_from_slice(&p0_nodes[k + 2..]);
                        if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &spliced);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(spliced);
                                added += 1;
                            }
                        }
                    }
                    added < MAX_LOCAL_PROBES_PER_WORD2 && visited < 16
                },
            );
        }

        // 3. Full-bunsetsu (including 1-word over-fused compound bunsetsus ->
        // multi-word `Composed`) and adjacent 2-bunsetsu boundary-crossing probes
        // so 2–5 morpheme intra-clause and cross-clause resegmentations are covered.
        let p0_segments = paths[p0_idx].segments.clone();
        let p0_bunsetsu_margin = if is_multi_clause_p0 && specials.path_cost_margin > 0 {
            i64::from(specials.path_cost_margin)
        } else {
            LOCAL_WORD2_PROBE_MARGIN
        };
        for seg_range in &p0_segments {
            let w_start = seg_range.start;
            let w_end = seg_range.end;
            let min_seg_words = if is_multi_clause_p0 { 1 } else { 2 };
            if w_end.saturating_sub(w_start) < min_seg_words || w_end > n_words {
                continue;
            }
            let (Some(first_node), Some(last_node)) = (
                lattice.node(p0_nodes[w_start]),
                lattice.node(p0_nodes[w_end - 1]),
            ) else {
                continue;
            };
            let span = first_node.start..last_node.end;
            if span.len() < 2 {
                continue;
            }
            let left_id = if w_start == 0 {
                bos
            } else {
                lattice.node(p0_nodes[w_start - 1]).map(|n| n.right)
            };
            let right_id = if w_end == n_words {
                eos
            } else {
                lattice.node(p0_nodes[w_end]).map(|n| n.left)
            };
            let mut added = 0usize;
            let mut visited = 0usize;
            let max_bunsetsu_added = if is_multi_clause_p0 { 3 } else { 2 };
            let max_bunsetsu_vis = if is_multi_clause_p0 { 24 } else { 16 };
            lattice.next_best_subspan(
                span.clone(),
                left_id,
                right_id,
                Some(p0_bunsetsu_margin),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    if sub_nodes != &p0_nodes[w_start..w_end] {
                        let mut spliced =
                            Vec::with_capacity(n_words - (w_end - w_start) + sub_nodes.len());
                        spliced.extend_from_slice(&p0_nodes[..w_start]);
                        spliced.extend_from_slice(sub_nodes);
                        spliced.extend_from_slice(&p0_nodes[w_end..]);
                        if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &spliced);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(spliced);
                                added += 1;
                            }
                        }
                    }
                    added < max_bunsetsu_added && visited < max_bunsetsu_vis
                },
            );
            // Hold trailing particle/auxiliary fixed on `>= 2`-word bunsetsus so stem
            // `Composed` alternatives are not crowded out by particle homophones.
            if is_multi_clause_p0 && w_end - w_start >= 2 {
                let tail_nid = p0_nodes[w_end - 1];
                if let Some(tail_node) = lattice.node(tail_nid) {
                    if tail_node.start > span.start {
                        let stem_span = span.start..tail_node.start;
                        let mut stem_added = 0usize;
                        let mut stem_vis = 0usize;
                        lattice.next_best_subspan(
                            stem_span,
                            left_id,
                            Some(tail_node.left),
                            Some(p0_bunsetsu_margin),
                            &mut |_sc, stem_sub| {
                                stem_vis += 1;
                                if stem_sub != &p0_nodes[w_start..w_end - 1] {
                                    let mut spliced = Vec::with_capacity(
                                        n_words - (w_end - 1 - w_start) + stem_sub.len(),
                                    );
                                    spliced.extend_from_slice(&p0_nodes[..w_start]);
                                    spliced.extend_from_slice(stem_sub);
                                    spliced.extend_from_slice(&p0_nodes[w_end - 1..]);
                                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                        let sentence = sentence_path(lattice, fc, &spliced);
                                        if seen.insert(sentence.surface()) {
                                            paths.push(sentence);
                                            path_nodes.push(spliced);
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
        for pair in p0_segments.windows(2) {
            let w_start = pair[0].start;
            let w_mid = pair[0].end;
            let w_end = pair[1].end;
            if w_start >= w_mid || w_mid >= w_end || w_end > n_words {
                continue;
            }
            let (Some(first_node), Some(mid_prev), Some(last_node)) = (
                lattice.node(p0_nodes[w_start]),
                lattice.node(p0_nodes[w_mid - 1]),
                lattice.node(p0_nodes[w_end - 1]),
            ) else {
                continue;
            };
            let span = first_node.start..last_node.end;
            let max_pair_span = if is_long_5p_p0 {
                44
            } else if is_multi_clause_p0 {
                32
            } else {
                24
            };
            if span.len() > max_pair_span {
                continue;
            }
            let mid_pos = mid_prev.end;
            let left_id = if w_start == 0 {
                bos
            } else {
                lattice.node(p0_nodes[w_start - 1]).map(|n| n.right)
            };
            let right_id = if w_end == n_words {
                eos
            } else {
                lattice.node(p0_nodes[w_end]).map(|n| n.left)
            };
            let cross_k = if is_long_5p_p0 { 4 } else { 3 };
            let mut cross_added = 0usize;
            for sub_nodes in lattice.best_boundary_crossing_subspans(
                span.clone(),
                &[mid_pos],
                left_id,
                right_id,
                p0_bunsetsu_margin,
                cross_k,
            ) {
                let mut spliced = Vec::with_capacity(n_words - (w_end - w_start) + sub_nodes.len());
                spliced.extend_from_slice(&p0_nodes[..w_start]);
                spliced.extend_from_slice(&sub_nodes);
                spliced.extend_from_slice(&p0_nodes[w_end..]);
                if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                    let sentence = sentence_path(lattice, full_cost, &spliced);
                    if seen.insert(sentence.surface()) {
                        paths.push(sentence);
                        path_nodes.push(spliced);
                        cross_added += 1;
                    }
                }
            }
            if cross_added < 3 && p0_segments.len() >= 4 {
                let mut vis = 0usize;
                lattice.next_best_subspan(
                    span,
                    left_id,
                    right_id,
                    Some(p0_bunsetsu_margin),
                    &mut |_sc, sub_nodes| {
                        vis += 1;
                        let splits_at_mid = sub_nodes
                            .iter()
                            .filter_map(|&id| lattice.node(id))
                            .any(|n| n.end == mid_pos);
                        if !splits_at_mid && cross_added < 3 {
                            let mut spliced =
                                Vec::with_capacity(n_words - (w_end - w_start) + sub_nodes.len());
                            spliced.extend_from_slice(&p0_nodes[..w_start]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&p0_nodes[w_end..]);
                            if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                                let sentence = sentence_path(lattice, full_cost, &spliced);
                                if seen.insert(sentence.surface()) {
                                    paths.push(sentence);
                                    path_nodes.push(spliced);
                                    cross_added += 1;
                                }
                            }
                        }
                        cross_added < 3 && vis < 20
                    },
                );
            }
        }

        // 4. Adjacent 3-word window probes (merging 3 short fragments into 1–2 words).
        if n_words >= 3 {
            for k in 0..n_words - 2 {
                let (Some(n0), Some(n2)) =
                    (lattice.node(p0_nodes[k]), lattice.node(p0_nodes[k + 2]))
                else {
                    continue;
                };
                let span = n0.start..n2.end;
                if span.len() > MAX_LOCAL_WORD3_PROBE_CHARS {
                    continue;
                }
                let left_id = if k == 0 {
                    bos
                } else {
                    lattice.node(p0_nodes[k - 1]).map(|n| n.right)
                };
                let right_id = if k + 3 == n_words {
                    eos
                } else {
                    lattice.node(p0_nodes[k + 3]).map(|n| n.left)
                };
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span,
                    left_id,
                    right_id,
                    Some(LOCAL_WORD3_PROBE_MARGIN),
                    &mut |_sub_cost, sub_nodes| {
                        visited += 1;
                        if sub_nodes.len() <= 2 && sub_nodes != &p0_nodes[k..k + 3] {
                            let mut spliced = Vec::with_capacity(n_words - 3 + sub_nodes.len());
                            spliced.extend_from_slice(&p0_nodes[..k]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&p0_nodes[k + 3..]);
                            if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                                let sentence = sentence_path(lattice, full_cost, &spliced);
                                if seen.insert(sentence.surface()) {
                                    paths.push(sentence);
                                    path_nodes.push(spliced);
                                    added += 1;
                                }
                            }
                        }
                        added < MAX_LOCAL_PROBES_PER_WORD3 && visited < 16
                    },
                );
            }
        }
    }

    /// Selects up to 3 active-bias-boosted path indices across `paths` (including
    /// local morpheme confusion-set probes within a bounded base-cost margin) so
    /// `B2` work-context, `M3` session-adaptation, and `M4` personal-learning
    /// contenders are guaranteed direct LM evaluation inside Stage 4 `top_k`
    /// without widening Stage 5's `natural_limit` override surface.
    pub(super) fn select_bias_priority_paths(
        view: View<'_>,
        reading_text: &str,
        paths: &[SentencePath],
        base_costs: &[i64],
        active_bias: &ConversionBias,
    ) -> (Vec<usize>, Vec<usize>) {
        let Some((p0_idx, &p0_cost)) = base_costs
            .iter()
            .enumerate()
            .min_by_key(|&(idx, &cost)| (cost, idx))
        else {
            return (Vec::new(), Vec::new());
        };
        let base_spans = segment_reading_spans(reading_text, &paths[p0_idx]);
        let base_transitions = base_right_transitions(view, reading_text, &paths[p0_idx]);
        let mut boosted: Vec<(i64, usize)> = Vec::new();
        let mut sub_boosted: Vec<(i64, usize)> = Vec::new();
        for (idx, path) in paths.iter().enumerate() {
            if idx == p0_idx {
                continue;
            }
            let raw = base_costs.get(idx).copied().unwrap_or(path.cost);
            let breakdown = active_bias.sentence_bonus_breakdown(
                view,
                reading_text,
                &paths[p0_idx],
                path,
                &base_spans,
                &base_transitions,
            );
            if breakdown.total > 0 {
                let max_passive_gap =
                    if active_bias.path_introduces_exact_context_term(&paths[p0_idx], path) {
                        7_500
                    } else {
                        4_000
                    };
                if breakdown.explicit_or_ephemeral > 0
                    || raw.saturating_sub(p0_cost) <= max_passive_gap
                {
                    boosted.push((raw.saturating_sub(breakdown.total), idx));
                    continue;
                }
            }
            if active_bias.path_introduces_context_subterm(&paths[p0_idx], path)
                && raw.saturating_sub(p0_cost) <= 9_500
            {
                sub_boosted.push((raw.saturating_sub(CONTEXT_WORD_BONUS), idx));
            }
        }
        boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        sub_boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        let has_exact_wc = boosted.iter().any(|&(_, idx)| {
            active_bias.path_introduces_exact_context_term(&paths[p0_idx], &paths[idx])
        });
        let stage5_prio: Vec<usize> = if !has_exact_wc {
            boosted.into_iter().take(3).map(|(_, idx)| idx).collect()
        } else {
            let mut selected_prio: Vec<usize> = Vec::with_capacity(8);
            let mut seen_diff_sigs: HashSet<Vec<String>> = HashSet::new();
            for &(_, idx) in &boosted {
                if selected_prio.len() >= 8 {
                    break;
                }
                let sig: Vec<String> = paths[idx]
                    .words
                    .iter()
                    .filter(|cw| !paths[p0_idx].words.iter().any(|bw| bw == *cw))
                    .map(|cw| cw.surface.clone())
                    .collect();
                if seen_diff_sigs.insert(sig) {
                    selected_prio.push(idx);
                }
            }
            for &(_, idx) in &boosted {
                if selected_prio.len() >= 8 {
                    break;
                }
                if !selected_prio.contains(&idx) {
                    selected_prio.push(idx);
                }
            }
            selected_prio
        };
        let mut shortlist_prio = stage5_prio.clone();
        if !sub_boosted.is_empty() && shortlist_prio.len() < 8 {
            let mut seen_sigs: HashSet<Vec<String>> = HashSet::new();
            let mut added = 0usize;
            for &(_, idx) in &sub_boosted {
                if shortlist_prio.len() >= 8 || added >= 5 {
                    break;
                }
                if shortlist_prio.contains(&idx) {
                    continue;
                }
                let sig: Vec<String> = paths[idx]
                    .words
                    .iter()
                    .filter(|cw| !paths[p0_idx].words.iter().any(|bw| bw == *cw))
                    .map(|cw| cw.surface.clone())
                    .collect();
                if seen_sigs.insert(sig) {
                    shortlist_prio.push(idx);
                    added += 1;
                }
            }
        }
        (shortlist_prio, stage5_prio)
    }
}
