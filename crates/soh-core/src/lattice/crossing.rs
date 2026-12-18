use std::collections::HashSet;
use std::ops::Range;

use super::{Lattice, NONE, UNREACHABLE};

impl<'a> Lattice<'a> {
    /// Finds up to `max_results` lowest-cost sub-paths covering `span` with
    /// distinct rendered surfaces that cross 1 (`boundaries = &[mid]`) or 2
    /// (`boundaries = &[pos1, pos2]`, `pos1 < pos2`) interior segment boundaries
    /// within `margin` of the cheapest unconstrained sub-path on `span`.
    ///
    /// Runs an exact forward-backward Viterbi pass in `O(edges in span)` and
    /// scores every boundary-straddling node directly before surface
    /// deduplication, so distinct straddling lexical compounds sharing the same
    /// trailing particle (`恒星日 + の`, `構成比 + の`) can never starve behind
    /// non-crossing Cartesian products or single-predecessor particle bottlenecks.
    pub(crate) fn best_boundary_crossing_subspans(
        &self,
        span: Range<usize>,
        boundaries: &[usize],
        left: Option<u16>,
        right: Option<u16>,
        margin: i64,
        max_results: usize,
    ) -> Vec<Vec<u32>> {
        if span.start >= span.end
            || span.end > self.len()
            || max_results == 0
            || boundaries.is_empty()
            || boundaries.len() > 2
            || boundaries.iter().any(|&b| b <= span.start || b >= span.end)
            || (boundaries.len() == 2 && boundaries[0] >= boundaries[1])
        {
            return Vec::new();
        }
        let pos1 = boundaries[0];
        let pos2_opt = boundaries.get(1).copied();
        let n = self.nodes.len();

        // Forward DP from `span.start`:
        // - `fwd0`: unconstrained shortest prefix ending at `idx` (including `idx.cost`)
        // - `fwd1`: shortest prefix ending at `idx` that contains a node straddling `pos1`
        let mut fwd0 = vec![UNREACHABLE; n];
        let mut prev0 = vec![NONE; n];
        let mut fwd1 = vec![UNREACHABLE; n];
        let mut prev1: Vec<(u32, bool)> = vec![(NONE, false); n];

        for pos in span.start..span.end {
            let Some(starting) = self.starts.get(pos) else {
                continue;
            };
            let incoming = if pos == span.start {
                &[][..]
            } else {
                self.ends.get(pos).map_or(&[][..], Vec::as_slice)
            };
            for &idx in starting {
                let Some(node) = self.nodes.get(idx as usize) else {
                    continue;
                };
                if node.end > span.end {
                    continue;
                }
                let straddles1 = node.start < pos1 && node.end > pos1;
                if pos == span.start {
                    let c =
                        left.map_or(0, |r| self.connection(r, node.left)) + i64::from(node.cost);
                    fwd0[idx as usize] = c;
                    if straddles1 {
                        fwd1[idx as usize] = c;
                    }
                } else {
                    let mut best0 = UNREACHABLE;
                    let mut arg0 = NONE;
                    let mut best1 = UNREACHABLE;
                    let mut arg1 = (NONE, false);
                    for &p in incoming {
                        let Some(before) = self.nodes.get(p as usize) else {
                            continue;
                        };
                        if before.start < span.start {
                            continue;
                        }
                        let conn = self.connection(before.right, node.left);
                        let v0 = fwd0[p as usize];
                        if v0 < UNREACHABLE {
                            if v0 + conn < best0 {
                                best0 = v0 + conn;
                                arg0 = p;
                            }
                            if straddles1 && v0 + conn < best1 {
                                best1 = v0 + conn;
                                arg1 = (p, false);
                            }
                        }
                        let v1 = fwd1[p as usize];
                        if v1 < UNREACHABLE && v1 + conn < best1 {
                            best1 = v1 + conn;
                            arg1 = (p, true);
                        }
                    }
                    if best0 < UNREACHABLE {
                        fwd0[idx as usize] = best0 + i64::from(node.cost);
                        prev0[idx as usize] = arg0;
                    }
                    if best1 < UNREACHABLE {
                        fwd1[idx as usize] = best1 + i64::from(node.cost);
                        prev1[idx as usize] = arg1;
                    }
                }
            }
        }

        let end_nodes = self.ends.get(span.end).map_or(&[][..], Vec::as_slice);
        let Some(best_unconstrained) = end_nodes
            .iter()
            .filter_map(|&idx| {
                let c = fwd0[idx as usize];
                let node = self.nodes.get(idx as usize)?;
                (c < UNREACHABLE && node.start >= span.start)
                    .then(|| c + self.exit_cost(node, right))
            })
            .min()
        else {
            return Vec::new();
        };
        let max_total = best_unconstrained.saturating_add(margin);

        // Backward DP from `span.end`:
        // - `bwd0`: unconstrained shortest suffix starting at `idx` (including `idx.cost`)
        // - `bwd1`: shortest suffix starting at `idx` containing a node straddling `pos2`
        let mut bwd0 = vec![UNREACHABLE; n];
        let mut next0 = vec![NONE; n];
        let mut bwd1 = vec![UNREACHABLE; n];
        let mut next1: Vec<(u32, bool)> = vec![(NONE, false); n];

        for pos in (span.start..span.end).rev() {
            let Some(starting) = self.starts.get(pos) else {
                continue;
            };
            for &idx in starting {
                let Some(node) = self.nodes.get(idx as usize) else {
                    continue;
                };
                if node.end > span.end {
                    continue;
                }
                let straddles2 = pos2_opt.is_some_and(|p2| node.start < p2 && node.end > p2);
                if node.end == span.end {
                    let c = i64::from(node.cost) + self.exit_cost(node, right);
                    bwd0[idx as usize] = c;
                    if straddles2 {
                        bwd1[idx as usize] = c;
                    }
                } else {
                    let outgoing = self.starts.get(node.end).map_or(&[][..], Vec::as_slice);
                    let mut best0 = UNREACHABLE;
                    let mut arg0 = NONE;
                    let mut best1 = UNREACHABLE;
                    let mut arg1 = (NONE, false);
                    for &nx in outgoing {
                        let Some(after) = self.nodes.get(nx as usize) else {
                            continue;
                        };
                        if after.end > span.end {
                            continue;
                        }
                        let conn = self.connection(node.right, after.left);
                        let u0 = bwd0[nx as usize];
                        if u0 < UNREACHABLE {
                            if conn + u0 < best0 {
                                best0 = conn + u0;
                                arg0 = nx;
                            }
                            if straddles2 && conn + u0 < best1 {
                                best1 = conn + u0;
                                arg1 = (nx, false);
                            }
                        }
                        let u1 = bwd1[nx as usize];
                        if u1 < UNREACHABLE && conn + u1 < best1 {
                            best1 = conn + u1;
                            arg1 = (nx, true);
                        }
                    }
                    if best0 < UNREACHABLE {
                        bwd0[idx as usize] = i64::from(node.cost) + best0;
                        next0[idx as usize] = arg0;
                    }
                    if best1 < UNREACHABLE {
                        bwd1[idx as usize] = i64::from(node.cost) + best1;
                        next1[idx as usize] = arg1;
                    }
                }
            }
        }

        // Collect `(total_cost, pivot_node, use_fwd1, use_bwd1)` across every
        // straddling node so distinct lexical straddlers sharing outer context
        // words are all ranked cleanly.
        let mut pivots: Vec<(i64, u32, bool, bool)> = Vec::new();
        for pos in span.start..pos1 {
            let Some(starting) = self.starts.get(pos) else {
                continue;
            };
            for &idx in starting {
                let Some(node) = self.nodes.get(idx as usize) else {
                    continue;
                };
                if node.end <= pos1 || node.end > span.end {
                    continue;
                }
                let f = fwd0[idx as usize];
                if f >= UNREACHABLE {
                    continue;
                }
                let (b, use_b1) = match pos2_opt {
                    None => (bwd0[idx as usize], false),
                    Some(p2) if node.end > p2 => (bwd0[idx as usize], false),
                    Some(_) => (bwd1[idx as usize], true),
                };
                if b < UNREACHABLE {
                    let total = f.saturating_add(b).saturating_sub(i64::from(node.cost));
                    if total <= max_total {
                        pivots.push((total, idx, false, use_b1));
                    }
                }
            }
        }
        if let Some(p2) = pos2_opt {
            for pos in pos1..p2 {
                let Some(starting) = self.starts.get(pos) else {
                    continue;
                };
                for &idx in starting {
                    let Some(node) = self.nodes.get(idx as usize) else {
                        continue;
                    };
                    if node.end <= p2 || node.end > span.end {
                        continue;
                    }
                    let f = fwd1[idx as usize];
                    let b = bwd0[idx as usize];
                    if f < UNREACHABLE && b < UNREACHABLE {
                        let total = f.saturating_add(b).saturating_sub(i64::from(node.cost));
                        if total <= max_total {
                            pivots.push((total, idx, true, false));
                        }
                    }
                }
            }
        }
        pivots.sort_unstable_by_key(|&(tot, idx, f1, b1)| (tot, idx, f1, b1));

        let mut seen = HashSet::with_capacity(max_results + 2);
        let mut out = Vec::with_capacity(max_results);
        let mut surf = String::new();
        for (_, pivot, use_f1, use_b1) in pivots {
            let mut prefix_rev = Vec::with_capacity(4);
            let mut cur = pivot;
            let mut in_f1 = use_f1;
            let mut ok = true;
            loop {
                prefix_rev.push(cur);
                let Some(cn) = self.nodes.get(cur as usize) else {
                    ok = false;
                    break;
                };
                if cn.start == span.start {
                    break;
                }
                if in_f1 {
                    let (p, pf1) = prev1[cur as usize];
                    if p == NONE {
                        ok = false;
                        break;
                    }
                    cur = p;
                    in_f1 = pf1;
                } else {
                    let p = prev0[cur as usize];
                    if p == NONE {
                        ok = false;
                        break;
                    }
                    cur = p;
                }
                if prefix_rev.len() > 12 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            prefix_rev.reverse();
            let mut path = prefix_rev;
            let mut cur_r = pivot;
            let mut in_b1 = use_b1;
            loop {
                let Some(cn) = self.nodes.get(cur_r as usize) else {
                    ok = false;
                    break;
                };
                if cn.end == span.end {
                    break;
                }
                if in_b1 {
                    let (nx, nb1) = next1[cur_r as usize];
                    if nx == NONE {
                        ok = false;
                        break;
                    }
                    cur_r = nx;
                    in_b1 = nb1;
                } else {
                    let nx = next0[cur_r as usize];
                    if nx == NONE {
                        ok = false;
                        break;
                    }
                    cur_r = nx;
                }
                path.push(cur_r);
                if path.len() > 16 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            surf.clear();
            for &nid in &path {
                if let Some(node) = self.nodes.get(nid as usize) {
                    self.write_output(node, &mut surf);
                }
            }
            if !surf.is_empty() && seen.insert(surf.clone()) {
                out.push(path);
                if out.len() >= max_results {
                    break;
                }
            }
        }
        out
    }
}
