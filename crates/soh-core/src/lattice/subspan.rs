use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::ops::Range;

use super::{Lattice, NONE, UNREACHABLE};

impl<'a> Lattice<'a> {
    /// Lists lowest-cost local sub-paths covering scalar range `span`
    /// (`0 <= span.start < span.end <= self.len()`) conditioned on `left`
    /// (preceding word's `right` ID) and `right` (following word's `left` ID)
    /// without rebuilding any dictionary lookups.
    pub(crate) fn next_best_subspan(
        &self,
        span: Range<usize>,
        left: Option<u16>,
        right: Option<u16>,
        margin: Option<i64>,
        visit: &mut dyn FnMut(i64, &[u32]) -> bool,
    ) {
        if span.start >= span.end || span.end > self.len() {
            return;
        }
        let mut sub_cost = vec![UNREACHABLE; self.nodes.len()];
        let mut by_left: Vec<(u16, i64)> = Vec::new();
        for pos in span.start..span.end {
            by_left.clear();
            let Some(starting) = self.starts.get(pos) else {
                continue;
            };
            for &index in starting {
                let Some(node) = self.nodes.get(index as usize) else {
                    continue;
                };
                if node.end > span.end {
                    continue;
                }
                let into = if pos == span.start {
                    left.map_or(0, |r| self.connection(r, node.left))
                } else if let Some(&(_, cached)) = by_left.iter().find(|k| k.0 == node.left) {
                    cached
                } else {
                    let mut best_into = UNREACHABLE;
                    for &prev in self.ends.get(pos).map_or(&[][..], Vec::as_slice) {
                        let (Some(&through), Some(before)) =
                            (sub_cost.get(prev as usize), self.nodes.get(prev as usize))
                        else {
                            continue;
                        };
                        if through >= UNREACHABLE || before.start < span.start {
                            continue;
                        }
                        let c = through + self.connection(before.right, node.left);
                        if c < best_into {
                            best_into = c;
                        }
                    }
                    by_left.push((node.left, best_into));
                    best_into
                };
                if into < UNREACHABLE {
                    if let Some(slot) = sub_cost.get_mut(index as usize) {
                        *slot = into + i64::from(node.cost);
                    }
                }
            }
        }

        let end_nodes = self.ends.get(span.end).map_or(&[][..], Vec::as_slice);
        let best_total = end_nodes
            .iter()
            .filter_map(|&idx| {
                let through = *sub_cost.get(idx as usize)?;
                let node = self.nodes.get(idx as usize)?;
                (through < UNREACHABLE && node.start >= span.start)
                    .then(|| through + self.exit_cost(node, right))
            })
            .min();
        let Some(best_total) = best_total else {
            return;
        };
        let limit = margin.map_or(i64::MAX, |m| best_total.saturating_add(m));

        struct Partial {
            node: u32,
            next: u32,
            cost: i64,
        }
        let mut queued: Vec<Partial> = Vec::new();
        let mut queue: BinaryHeap<Reverse<(i64, u32)>> = BinaryHeap::new();
        for &index in end_nodes {
            let (Some(&through), Some(node)) =
                (sub_cost.get(index as usize), self.nodes.get(index as usize))
            else {
                continue;
            };
            if through >= UNREACHABLE || node.start < span.start {
                continue;
            }
            let exit = self.exit_cost(node, right);
            if through + exit > limit {
                continue;
            }
            queue.push(Reverse((through + exit, queued.len() as u32)));
            queued.push(Partial {
                node: index,
                next: NONE,
                cost: i64::from(node.cost) + exit,
            });
        }

        const MAX_SUBSPAN_STEPS: usize = 1_024;
        const MAX_SUBSPAN_QUEUED: usize = 1_024;
        let mut path: Vec<u32> = Vec::new();
        let mut steps = 0usize;
        while let Some(Reverse((total, at))) = queue.pop() {
            steps += 1;
            if steps > MAX_SUBSPAN_STEPS {
                return;
            }
            let Some(&Partial {
                node: index, cost, ..
            }) = queued.get(at as usize)
            else {
                continue;
            };
            let Some(node) = self.nodes.get(index as usize) else {
                continue;
            };
            if node.start == span.start {
                path.clear();
                let mut link = at;
                while let Some(partial) = queued.get(link as usize) {
                    path.push(partial.node);
                    link = partial.next;
                }
                if !visit(total, &path) {
                    return;
                }
                continue;
            }
            for &previous in self.ends.get(node.start).map_or(&[][..], Vec::as_slice) {
                let (Some(&through), Some(before)) = (
                    sub_cost.get(previous as usize),
                    self.nodes.get(previous as usize),
                ) else {
                    continue;
                };
                if through >= UNREACHABLE || before.start < span.start {
                    continue;
                }
                let joined = cost + self.connection(before.right, node.left);
                if through + joined > limit {
                    continue;
                }
                if queued.len() >= MAX_SUBSPAN_QUEUED {
                    return;
                }
                queue.push(Reverse((through + joined, queued.len() as u32)));
                queued.push(Partial {
                    node: previous,
                    next: at,
                    cost: joined + i64::from(before.cost),
                });
            }
        }
    }

    /// Returns up to `limit` lowest-cost single-word nodes covering `span`
    /// (`node.start == span.start && node.end == span.end`) with distinct output
    /// surfaces within `margin` of the cheapest single-word node on `span`.
    ///
    /// Runs in `O(nodes starting at span.start)` with zero A* heap overhead so
    /// 2-word sub-path permutations in [`Lattice::next_best_subspan`] can never
    /// crowd out 1-word exact-reading homophones.
    pub(crate) fn top_exact_span_nodes(
        &self,
        span: Range<usize>,
        left: Option<u16>,
        right: Option<u16>,
        margin: i64,
        limit: usize,
    ) -> Vec<u32> {
        if span.is_empty() || limit == 0 {
            return Vec::new();
        }
        let Some(starting) = self.starts.get(span.start) else {
            return Vec::new();
        };
        let mut scored: Vec<(i64, u32)> = Vec::new();
        for &idx in starting {
            let Some(node) = self.nodes.get(idx as usize) else {
                continue;
            };
            if node.end != span.end {
                continue;
            }
            let enter = left.map_or(0, |r| self.connection(r, node.left));
            let exit = self.exit_cost(node, right);
            let total = enter
                .saturating_add(i64::from(node.cost))
                .saturating_add(exit);
            scored.push((total, idx));
        }
        if scored.is_empty() {
            return Vec::new();
        }
        scored.sort_unstable_by_key(|&(c, idx)| (c, idx));
        let max_cost = scored[0].0.saturating_add(margin);
        let mut seen = HashSet::with_capacity(limit + 1);
        let mut out = Vec::with_capacity(limit);
        let mut surf = String::new();
        for (cost, idx) in scored {
            if cost > max_cost {
                break;
            }
            if let Some(node) = self.nodes.get(idx as usize) {
                surf.clear();
                self.write_output(node, &mut surf);
                if !surf.is_empty() && seen.insert(surf.clone()) {
                    out.push(idx);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Returns the lowest-cost single-word node covering `span` whose output
    /// surface equals `target_surface`.
    pub(crate) fn best_exact_surface_node(
        &self,
        span: Range<usize>,
        target_surface: &str,
        left: Option<u16>,
        right: Option<u16>,
    ) -> Option<u32> {
        let starting = self.starts.get(span.start)?;
        let mut best: Option<(i64, u32)> = None;
        let mut surf = String::new();
        for &idx in starting {
            let Some(node) = self.nodes.get(idx as usize) else {
                continue;
            };
            if node.end != span.end {
                continue;
            }
            surf.clear();
            self.write_output(node, &mut surf);
            if surf != target_surface {
                continue;
            }
            let enter = left.map_or(0, |r| self.connection(r, node.left));
            let exit = self.exit_cost(node, right);
            let total = enter
                .saturating_add(i64::from(node.cost))
                .saturating_add(exit);
            if best.is_none_or(|(prev, _)| total < prev) {
                best = Some((total, idx));
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Returns the single lowest-cost sub-path covering `span` under `(left, right)`.
    #[allow(dead_code)]
    pub(crate) fn best_subspan_1best(
        &self,
        span: Range<usize>,
        left: Option<u16>,
        right: Option<u16>,
    ) -> Option<Vec<u32>> {
        let mut found: Option<Vec<u32>> = None;
        self.next_best_subspan(span, left, right, None, &mut |_cost, sub| {
            found = Some(sub.to_vec());
            false
        });
        found
    }
}
