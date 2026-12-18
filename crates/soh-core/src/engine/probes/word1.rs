//! Context-term / learned-term lattice anchoring (Step 0) and 1-word morpheme
//! confusion-set / predicate-decomposition probe synthesis (Step 1).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use crate::candidate::SentencePath;
use crate::context::ConversionBias;

use super::{push_spliced_probe, ProbeExpandCtx};
use crate::engine::priors::is_interior_attached_grammatical_particle;
use crate::engine::segments::sentence_path;
use crate::engine::taper::is_syntactic_compound_decomposition;
use crate::engine::{Engine, LOCAL_WORD1_PROBE_MARGIN, LOCAL_WORD1_SINGLE_CHAR_MARGIN};

impl Engine {
    /// Step 0: Context-term & learned-term exact lattice anchoring. Guarantees
    /// that any word explicitly present in `WorkContext` (`terms` / `ephemeral`),
    /// session adaptation (`M3`), or personal learning (`M4`) whose reading
    /// occurs inside `reading_text` is synthesized into `paths` even across
    /// base-path word-boundary mismatches or deep homophone ranks.
    pub(super) fn expand_context_term_probes(
        &self,
        reading_text: &str,
        active_bias: &ConversionBias,
        ctx: &ProbeExpandCtx<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let lattice = ctx.lattice;
        let p0_nodes = ctx.p0_nodes;
        let n_words = p0_nodes.len();
        let (bos, eos) = (ctx.bos, ctx.eos);
        let matched_terms =
            active_bias.matching_context_terms(self.dictionary.view(), reading_text);
        if matched_terms.is_empty() {
            return;
        }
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

    /// Step 1: Single-word morpheme confusion-set probes (`w_k` replaced while
    /// holding all other morphemes — including trailing auxiliaries/particles — fixed).
    pub(super) fn expand_word1_confusion_probes(
        &self,
        ctx: &ProbeExpandCtx<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let lattice = ctx.lattice;
        let view = self.dictionary.view();
        let specials = *view.specials();
        let p0_nodes = ctx.p0_nodes;
        let n_words = p0_nodes.len();
        let (bos, eos) = (ctx.bos, ctx.eos);
        let p0_words_snapshot = paths[ctx.p0_idx].words.clone();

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
            } else if ctx.is_long_5p_p0 {
                6_800
            } else if ctx.is_multi_clause_p0 {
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
            let exact_w1_cap = if ctx.is_long_5p_p0 { 16 } else { 12 };
            let mut exact_added = 0usize;
            for exact_nid in lattice.top_exact_span_nodes(
                span.clone(),
                left_id,
                right_id,
                word1_margin,
                exact_w1_cap,
            ) {
                if exact_nid != p0_nodes[k]
                    && push_spliced_probe(
                        lattice,
                        p0_nodes,
                        k..k + 1,
                        &[exact_nid],
                        bos,
                        eos,
                        paths,
                        path_nodes,
                        seen,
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
                left_id,
                right_id,
                Some(word1_margin),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    if sub_nodes.len() >= 2
                        && sub_nodes != &p0_nodes[k..=k]
                        && push_spliced_probe(
                            lattice,
                            p0_nodes,
                            k..k + 1,
                            sub_nodes,
                            bos,
                            eos,
                            paths,
                            path_nodes,
                            seen,
                        )
                    {
                        sub_added += 1;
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
                        if is_syntactic_compound_decomposition(view, &paths[ctx.p0_idx], &sentence)
                            && seen.insert(sentence.surface())
                        {
                            paths.push(sentence);
                            path_nodes.push(spliced);
                        }
                    }
                }
            }
        }
    }
}
