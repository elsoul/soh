//! Multi-word (2-word, full-bunsetsu, 2-bunsetsu boundary-crossing, and 3-word)
//! confusion-set probe synthesis around `P_0`.

use std::collections::HashSet;

use crate::candidate::SentencePath;

use super::{push_spliced_probe, ProbeExpandCtx};
use crate::engine::{
    Engine, LOCAL_WORD2_PROBE_MARGIN, LOCAL_WORD3_PROBE_MARGIN, MAX_LOCAL_PROBES_PER_WORD2,
    MAX_LOCAL_PROBES_PER_WORD3, MAX_LOCAL_WORD2_PROBE_CHARS, MAX_LOCAL_WORD3_PROBE_CHARS,
};

impl Engine {
    /// Step 2: Adjacent 2-word window probes (exact 1-word compound merges + boundary re-splits).
    pub(super) fn expand_word2_confusion_probes(
        &self,
        ctx: &ProbeExpandCtx<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let lattice = ctx.lattice;
        let p0_nodes = ctx.p0_nodes;
        let n_words = p0_nodes.len();
        let (bos, eos) = (ctx.bos, ctx.eos);
        let word2_margin_p0 = if ctx.is_long_5p_p0 {
            6_200
        } else {
            LOCAL_WORD2_PROBE_MARGIN
        };
        let exact_w2_cap_p0 = if ctx.is_long_5p_p0 { 6 } else { 4 };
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
                push_spliced_probe(
                    lattice,
                    p0_nodes,
                    k..k + 2,
                    &[exact_nid],
                    bos,
                    eos,
                    paths,
                    path_nodes,
                    seen,
                );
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
                    if (changes_split || is_joint_two_word_change)
                        && push_spliced_probe(
                            lattice,
                            p0_nodes,
                            k..k + 2,
                            sub_nodes,
                            bos,
                            eos,
                            paths,
                            path_nodes,
                            seen,
                        )
                    {
                        added += 1;
                    }
                    added < MAX_LOCAL_PROBES_PER_WORD2 && visited < 16
                },
            );
        }
    }

    /// Step 3: Full-bunsetsu and adjacent 2-bunsetsu boundary-crossing probes.
    pub(super) fn expand_bunsetsu_confusion_probes(
        &self,
        ctx: &ProbeExpandCtx<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let lattice = ctx.lattice;
        let specials = *self.dictionary.specials();
        let p0_nodes = ctx.p0_nodes;
        let n_words = p0_nodes.len();
        let (bos, eos) = (ctx.bos, ctx.eos);
        let p0_segments = paths[ctx.p0_idx].segments.clone();
        let p0_bunsetsu_margin = if ctx.is_multi_clause_p0 && specials.path_cost_margin > 0 {
            i64::from(specials.path_cost_margin)
        } else {
            LOCAL_WORD2_PROBE_MARGIN
        };

        for seg_range in &p0_segments {
            let w_start = seg_range.start;
            let w_end = seg_range.end;
            let min_seg_words = if ctx.is_multi_clause_p0 { 1 } else { 2 };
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
            let max_bunsetsu_added = if ctx.is_multi_clause_p0 { 3 } else { 2 };
            let max_bunsetsu_vis = if ctx.is_multi_clause_p0 { 24 } else { 16 };
            lattice.next_best_subspan(
                span.clone(),
                left_id,
                right_id,
                Some(p0_bunsetsu_margin),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    if sub_nodes != &p0_nodes[w_start..w_end]
                        && push_spliced_probe(
                            lattice,
                            p0_nodes,
                            w_start..w_end,
                            sub_nodes,
                            bos,
                            eos,
                            paths,
                            path_nodes,
                            seen,
                        )
                    {
                        added += 1;
                    }
                    added < max_bunsetsu_added && visited < max_bunsetsu_vis
                },
            );
            // Hold trailing particle/auxiliary fixed on `>= 2`-word bunsetsus so stem
            // `Composed` alternatives are not crowded out by particle homophones.
            if ctx.is_multi_clause_p0 && w_end - w_start >= 2 {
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
                                if stem_sub != &p0_nodes[w_start..w_end - 1]
                                    && push_spliced_probe(
                                        lattice,
                                        p0_nodes,
                                        w_start..w_end - 1,
                                        stem_sub,
                                        bos,
                                        eos,
                                        paths,
                                        path_nodes,
                                        seen,
                                    )
                                {
                                    stem_added += 1;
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
            let max_pair_span = if ctx.is_long_5p_p0 {
                44
            } else if ctx.is_multi_clause_p0 {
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
            let cross_k = if ctx.is_long_5p_p0 { 4 } else { 3 };
            let mut cross_added = 0usize;
            for sub_nodes in lattice.best_boundary_crossing_subspans(
                span.clone(),
                &[mid_pos],
                left_id,
                right_id,
                p0_bunsetsu_margin,
                cross_k,
            ) {
                if push_spliced_probe(
                    lattice,
                    p0_nodes,
                    w_start..w_end,
                    &sub_nodes,
                    bos,
                    eos,
                    paths,
                    path_nodes,
                    seen,
                ) {
                    cross_added += 1;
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
                        if !splits_at_mid
                            && cross_added < 3
                            && push_spliced_probe(
                                lattice,
                                p0_nodes,
                                w_start..w_end,
                                sub_nodes,
                                bos,
                                eos,
                                paths,
                                path_nodes,
                                seen,
                            )
                        {
                            cross_added += 1;
                        }
                        cross_added < 3 && vis < 20
                    },
                );
            }
        }
    }

    /// Step 4: Adjacent 3-word window probes (merging 3 short fragments into 1–2 words).
    pub(super) fn expand_word3_confusion_probes(
        &self,
        ctx: &ProbeExpandCtx<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let lattice = ctx.lattice;
        let p0_nodes = ctx.p0_nodes;
        let n_words = p0_nodes.len();
        if n_words < 3 {
            return;
        }
        let (bos, eos) = (ctx.bos, ctx.eos);
        for k in 0..n_words - 2 {
            let (Some(n0), Some(n2)) = (lattice.node(p0_nodes[k]), lattice.node(p0_nodes[k + 2]))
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
                    if sub_nodes.len() <= 2
                        && sub_nodes != &p0_nodes[k..k + 3]
                        && push_spliced_probe(
                            lattice,
                            p0_nodes,
                            k..k + 3,
                            sub_nodes,
                            bos,
                            eos,
                            paths,
                            path_nodes,
                            seen,
                        )
                    {
                        added += 1;
                    }
                    added < MAX_LOCAL_PROBES_PER_WORD3 && visited < 16
                },
            );
        }
    }
}
