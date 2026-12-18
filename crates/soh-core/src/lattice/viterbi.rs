use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::{Forward, Lattice, MAX_NEXT_BEST_QUEUED, MAX_NEXT_BEST_STEPS, NONE, UNREACHABLE};

impl<'a> Lattice<'a> {
    /// The cheapest way to reach every node. `left` is the right id of
    /// whatever stands before the text; `None` adds no cost at the start.
    pub(crate) fn forward(&self, left: Option<u16>) -> Forward {
        let mut cost = vec![UNREACHABLE; self.nodes.len()];
        let mut back = vec![NONE; self.nodes.len()];
        // Best way into a node only depends on its left id, so it is worked
        // out once per left id at a position.
        let mut by_left: Vec<(u16, i64, u32)> = Vec::new();
        for (position, starting) in self.starts.iter().enumerate() {
            by_left.clear();
            for &index in starting {
                let Some(node) = self.nodes.get(index as usize) else {
                    continue;
                };
                let (into, from) = if position == 0 {
                    (
                        left.map_or(0, |right| self.connection(right, node.left)),
                        NONE,
                    )
                } else if let Some(&(_, into, from)) =
                    by_left.iter().find(|known| known.0 == node.left)
                {
                    (into, from)
                } else {
                    let mut best = (UNREACHABLE, NONE);
                    for &previous in self.ends.get(position).map_or(&[][..], Vec::as_slice) {
                        let (Some(&through), Some(before)) = (
                            cost.get(previous as usize),
                            self.nodes.get(previous as usize),
                        ) else {
                            continue;
                        };
                        if through >= UNREACHABLE {
                            continue;
                        }
                        let total = through + self.connection(before.right, node.left);
                        if total < best.0 {
                            best = (total, previous);
                        }
                    }
                    by_left.push((node.left, best.0, best.1));
                    best
                };
                if into < UNREACHABLE {
                    if let (Some(cost), Some(back)) =
                        (cost.get_mut(index as usize), back.get_mut(index as usize))
                    {
                        *cost = into + i64::from(node.cost);
                        *back = from;
                    }
                }
            }
        }
        Forward { cost, back }
    }

    /// The lowest-cost path over the whole text, as node numbers in order.
    /// `right` is the left id of whatever follows the text. `None` when no
    /// path covers the text, which only happens when deriving a reading.
    pub(crate) fn best_path(&self, forward: &Forward, right: Option<u16>) -> Option<Vec<u32>> {
        let mut best = (UNREACHABLE, NONE);
        for &index in self.last_nodes() {
            let (Some(&through), Some(node)) = (
                forward.cost.get(index as usize),
                self.nodes.get(index as usize),
            ) else {
                continue;
            };
            if through >= UNREACHABLE {
                continue;
            }
            let total = through + self.exit_cost(node, right);
            if total < best.0 {
                best = (total, index);
            }
        }
        if best.1 == NONE {
            return None;
        }
        let mut path = Vec::new();
        let mut at = best.1;
        while at != NONE && path.len() <= self.nodes.len() {
            path.push(at);
            at = forward.back.get(at as usize).copied().unwrap_or(NONE);
        }
        path.reverse();
        Some(path)
    }

    /// The cost of the lowest-cost path over the whole text.
    pub(crate) fn best_cost(&self, forward: &Forward, right: Option<u16>) -> Option<i64> {
        self.last_nodes()
            .iter()
            .filter_map(|&index| {
                let through = *forward.cost.get(index as usize)?;
                let node = self.nodes.get(index as usize)?;
                (through < UNREACHABLE).then(|| through + self.exit_cost(node, right))
            })
            .min()
    }

    /// Lists complete paths from the cheapest upwards. `visit` gets the cost
    /// and the nodes of each path and returns false to stop. With a
    /// `margin`, paths that cost more than the cheapest one plus the margin
    /// are not listed, and partial paths that can only lead to such paths
    /// are not followed.
    ///
    /// The search walks backwards from the end of the text. A partial path
    /// is ranked by its own cost plus the cheapest way to reach its first
    /// node, which [`Forward`] knows exactly, so complete paths come out in
    /// order of cost. Equal costs come out in the order they were queued,
    /// which is fixed, so the listing is the same every time.
    pub(crate) fn next_best(
        &self,
        forward: &Forward,
        right: Option<u16>,
        margin: Option<i64>,
        visit: &mut dyn FnMut(i64, &[u32]) -> bool,
    ) {
        let limit = match (margin, self.best_cost(forward, right)) {
            (Some(margin), Some(best)) => best.saturating_add(margin),
            _ => i64::MAX,
        };
        /// A path from `node` to the end of the text.
        struct Partial {
            node: u32,
            /// The partial path this one extends to the left, or `NONE`.
            next: u32,
            /// Cost from `node` to the end, including `node`.
            cost: i64,
        }
        let mut queued: Vec<Partial> = Vec::new();
        let mut queue: BinaryHeap<Reverse<(i64, u32)>> = BinaryHeap::new();
        for &index in self.last_nodes() {
            let (Some(&through), Some(node)) = (
                forward.cost.get(index as usize),
                self.nodes.get(index as usize),
            ) else {
                continue;
            };
            if through >= UNREACHABLE {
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

        let mut path: Vec<u32> = Vec::new();
        let mut steps = 0usize;
        while let Some(Reverse((total, at))) = queue.pop() {
            steps += 1;
            if steps > MAX_NEXT_BEST_STEPS {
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
            if node.start == 0 {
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
                    forward.cost.get(previous as usize),
                    self.nodes.get(previous as usize),
                ) else {
                    continue;
                };
                if through >= UNREACHABLE {
                    continue;
                }
                let joined = cost + self.connection(before.right, node.left);
                if through + joined > limit {
                    continue;
                }
                if queued.len() >= MAX_NEXT_BEST_QUEUED {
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

    /// Computes the exact full-lattice cost of a contiguous `path` covering
    /// `0..self.len()` with boundary context IDs `left` (BOS) and `right` (EOS).
    pub(crate) fn path_cost(
        &self,
        path: &[u32],
        left: Option<u16>,
        right: Option<u16>,
    ) -> Option<i64> {
        let (&first_idx, rest) = path.split_first()?;
        let first = self.nodes.get(first_idx as usize)?;
        if first.start != 0 {
            return None;
        }
        let mut total = left
            .map_or(0, |r| self.connection(r, first.left))
            .saturating_add(i64::from(first.cost));
        let mut prev = first;
        for &idx in rest {
            let node = self.nodes.get(idx as usize)?;
            if node.start != prev.end {
                return None;
            }
            total = total
                .saturating_add(self.connection(prev.right, node.left))
                .saturating_add(i64::from(node.cost));
            prev = node;
        }
        if prev.end != self.len() {
            return None;
        }
        Some(total.saturating_add(self.exit_cost(prev, right)))
    }
}
