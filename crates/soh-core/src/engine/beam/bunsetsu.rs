//! Stage-4 beam candidate harvesting: full-bunsetsu, stem-fixed bunsetsu,
//! 2-bunsetsu / 3-bunsetsu boundary-crossing probes (Step 3), and adjacent
//! 3-word window merges (Step 4).

use std::collections::HashSet;

use super::{push_beam_spliced, BeamHarvestCtx, FreshPoolItem};
use crate::engine::segments::sentence_path;
use crate::engine::{
    Engine, LOCAL_WORD2_PROBE_MARGIN, LOCAL_WORD3_PROBE_MARGIN, MAX_LOCAL_WORD3_PROBE_CHARS,
};

impl Engine {
    pub(super) fn harvest_beam_bunsetsu_and_word3_subspans(
        &self,
        hctx: &BeamHarvestCtx<'_>,
        fresh_pool: &mut Vec<FreshPoolItem>,
        pool_seen: &mut HashSet<String>,
    ) {
        let specials = *self.dictionary.specials();
        let lattice = hctx.lattice;
        let probe_center_nodes = hctx.probe_center_nodes;
        let probe_center_path = hctx.probe_center_path;
        let n_w = probe_center_nodes.len();
        let (bos, eos) = (hctx.bos, hctx.eos);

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
                    push_beam_spliced(
                        lattice,
                        probe_center_nodes,
                        w_start..w_end,
                        &[exact_nid],
                        bos,
                        eos,
                        10_000 + seg_idx,
                        true,
                        fresh_pool,
                        pool_seen,
                    );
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
                    if sub_nodes != &probe_center_nodes[w_start..w_end]
                        && push_beam_spliced(
                            lattice,
                            probe_center_nodes,
                            w_start..w_end,
                            sub_nodes,
                            bos,
                            eos,
                            10_000 + seg_idx,
                            true,
                            fresh_pool,
                            pool_seen,
                        )
                    {
                        added += 1;
                    }
                    added < 3 && visited < 24
                },
            );
            if hctx.is_long_multi_clause && w_end - w_start >= 2 {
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
                                        let all_dict = sp.words.iter().all(|w| w.from_dictionary);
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
            let max_c_pair_span = if hctx.is_long_5p_beam {
                44
            } else if hctx.is_long_multi_clause {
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
                if hctx.is_long_5p_beam { 4 } else { 3 },
            ) {
                if push_beam_spliced(
                    lattice,
                    probe_center_nodes,
                    w_start..w_end,
                    &sub_nodes,
                    bos,
                    eos,
                    w_start,
                    true,
                    fresh_pool,
                    pool_seen,
                ) {
                    cross_added += 1;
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
                        if !splits_at_mid
                            && cross_added < 3
                            && push_beam_spliced(
                                lattice,
                                probe_center_nodes,
                                w_start..w_end,
                                sub_nodes,
                                bos,
                                eos,
                                w_start,
                                true,
                                fresh_pool,
                                pool_seen,
                            )
                        {
                            cross_added += 1;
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
            let max_triple_span = if hctx.is_long_5p_beam { 36 } else { 24 };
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
                if hctx.is_long_5p_beam { 3 } else { 2 },
            ) {
                push_beam_spliced(
                    lattice,
                    probe_center_nodes,
                    w_start..w_end,
                    &sub_nodes,
                    bos,
                    eos,
                    w_start,
                    false,
                    fresh_pool,
                    pool_seen,
                );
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
                        if sub_nodes.len() <= 2
                            && sub_nodes != &probe_center_nodes[k..k + 3]
                            && push_beam_spliced(
                                lattice,
                                probe_center_nodes,
                                k..k + 3,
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
                        added < 2 && visited < 16
                    },
                );
            }
        }
    }
}
