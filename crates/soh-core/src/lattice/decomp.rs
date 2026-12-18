use std::ops::Range;

use super::{Lattice, Node, NONE, UNREACHABLE};

impl<'a> Lattice<'a> {
    /// Finds up to `max_results` lowest-cost multi-word sub-paths covering `span`
    /// that contain **at least one inflected predicate** (`POS_VERB` or `POS_ADJ`,
    /// distinct ending nodes at `span.end`), conditioned on `left` and `right`
    /// boundary context IDs and bounded by `max_total_cost`.
    ///
    /// Runs an exact 2-state (`has_pred in {false, true}`) Viterbi DP in
    /// `O(nodes in span)` without A* heap expansion, so syntactic clause
    /// decompositions of long single-word compounds (e.g. `高角砲` ->
    /// `こう + 書く + ほう` / `こう + 書く + 方`) cannot be shadowed by prefix+noun
    /// nominal splits (`高 + 角 + ほう`) or hundreds of 2-word homophone pairs.
    pub(crate) fn best_predicate_decomp_subspans(
        &self,
        span: Range<usize>,
        left: Option<u16>,
        right: Option<u16>,
        max_total_cost: i64,
        max_results: usize,
    ) -> Vec<Vec<u32>> {
        if span.end.saturating_sub(span.start) < 3 || span.end > self.len() || max_results == 0 {
            return Vec::new();
        }
        let Some(ranking) = self.dictionary.ranking() else {
            return Vec::new();
        };
        let is_pred_node = |node: &Node| -> bool {
            matches!(
                ranking.pos_class(node.left),
                crate::dict::ranking::POS_VERB | crate::dict::ranking::POS_ADJ
            )
        };

        let n = self.nodes.len();
        let mut c0 = vec![UNREACHABLE; n];
        let mut p0 = vec![NONE; n];
        let mut c1 = vec![UNREACHABLE; n];
        let mut p1: Vec<(u32, bool)> = vec![(NONE, false); n];

        if let Some(starting) = self.starts.get(span.start) {
            for &idx in starting {
                let Some(node) = self.nodes.get(idx as usize) else {
                    continue;
                };
                // Exclude full-span 1-word nodes; we want multi-word decompositions.
                if node.end < span.end {
                    let cost =
                        left.map_or(0, |r| self.connection(r, node.left)) + i64::from(node.cost);
                    if is_pred_node(node) {
                        c1[idx as usize] = cost;
                    } else {
                        c0[idx as usize] = cost;
                    }
                }
            }
        }

        for pos in (span.start + 1)..span.end {
            let Some(starting) = self.starts.get(pos) else {
                continue;
            };
            let prevs = self.ends.get(pos).map_or(&[][..], Vec::as_slice);
            if prevs.is_empty() {
                continue;
            }
            for &idx in starting {
                let Some(node) = self.nodes.get(idx as usize) else {
                    continue;
                };
                if node.end > span.end {
                    continue;
                }
                let node_pred = is_pred_node(node);
                let mut best0 = UNREACHABLE;
                let mut arg0 = NONE;
                let mut best1 = UNREACHABLE;
                let mut arg1 = (NONE, false);
                for &prev in prevs {
                    let Some(before) = self.nodes.get(prev as usize) else {
                        continue;
                    };
                    if before.start < span.start {
                        continue;
                    }
                    let conn_c = self.connection(before.right, node.left);
                    let v0 = c0[prev as usize];
                    if v0 < UNREACHABLE {
                        if node_pred {
                            if v0 + conn_c < best1 {
                                best1 = v0 + conn_c;
                                arg1 = (prev, false);
                            }
                        } else if v0 + conn_c < best0 {
                            best0 = v0 + conn_c;
                            arg0 = prev;
                        }
                    }
                    let v1 = c1[prev as usize];
                    if v1 < UNREACHABLE && v1 + conn_c < best1 {
                        best1 = v1 + conn_c;
                        arg1 = (prev, true);
                    }
                }
                if best0 < UNREACHABLE {
                    c0[idx as usize] = best0 + i64::from(node.cost);
                    p0[idx as usize] = arg0;
                }
                if best1 < UNREACHABLE {
                    c1[idx as usize] = best1 + i64::from(node.cost);
                    p1[idx as usize] = arg1;
                }
            }
        }

        let end_nodes = self.ends.get(span.end).map_or(&[][..], Vec::as_slice);
        let mut finals: Vec<(i64, u32)> = Vec::new();
        for &idx in end_nodes {
            let through = c1[idx as usize];
            if through >= UNREACHABLE {
                continue;
            }
            let Some(node) = self.nodes.get(idx as usize) else {
                continue;
            };
            let total = through + self.exit_cost(node, right);
            if total <= max_total_cost {
                finals.push((total, idx));
            }
        }
        finals.sort_by_key(|&(tot, idx)| (tot, idx));

        let mut out = Vec::with_capacity(max_results.min(finals.len()));
        for (_, end_idx) in finals.into_iter().take(max_results) {
            let mut rev = Vec::with_capacity(4);
            let mut cur = end_idx;
            let mut in_pred_state = true;
            let mut ok = true;
            loop {
                rev.push(cur);
                let Some(cur_node) = self.nodes.get(cur as usize) else {
                    ok = false;
                    break;
                };
                if cur_node.start == span.start {
                    break;
                }
                if in_pred_state {
                    let (prev, prev_pred) = p1[cur as usize];
                    if prev == NONE {
                        ok = false;
                        break;
                    }
                    cur = prev;
                    in_pred_state = prev_pred;
                } else {
                    let prev = p0[cur as usize];
                    if prev == NONE {
                        ok = false;
                        break;
                    }
                    cur = prev;
                }
                if rev.len() > 8 {
                    ok = false;
                    break;
                }
            }
            if ok && rev.len() >= 2 {
                rev.reverse();
                out.push(rev);
            }
        }
        out
    }
}
