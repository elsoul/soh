//! The word lattice over one stretch of text, the lowest-cost path through
//! it, and the next-best paths (contract section 4.8).
//!
//! A node is a word that covers some scalar values of the text: a dictionary
//! entry found by common-prefix search, or a word the core makes up so that
//! every position can be passed even when no entry covers it (a run of kana,
//! a run of digits, a run of characters kept as typed, one symbol). The cost
//! of a path is the sum of its word costs and of the connection cost between
//! each pair of neighbours. Nothing here knows what an id means.
//!
//! The same code runs in both directions: over a reading, with entries
//! looked up by reading and written out as surfaces (conversion), and over
//! committed text, with entries looked up by surface and written out as
//! readings (reconversion).

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

use crate::dict::{IndexKind, View};
use crate::text::{
    classify_reading, classify_surface, to_hiragana, to_katakana, CharClass, LONG_VOWEL_MARK,
};

/// Limit 16 characters: the longest run of kana offered as one unknown word. A longer run is still covered, by several unknown words in a row; the limit keeps the number of nodes per position, and so the work per position, fixed. A dictionary may set a shorter limit for its own costs (`Specials::unknown_kana_max_chars`), never a longer one. Provisional, not measured.
pub const MAX_UNKNOWN_KANA_CHARS: usize = 16;

/// Limit 2048: partial paths taken off the queue while listing next-best paths for one segment. It bounds the search when many paths share a surface. Provisional, not measured.
pub const MAX_NEXT_BEST_STEPS: usize = 2048;

/// Limit 32768: partial paths ever queued while listing next-best paths for one segment; it bounds the time and memory of one search. Provisional, not measured.
pub const MAX_NEXT_BEST_QUEUED: usize = 1 << 15;

/// Limit 4096: dictionary entries taken as nodes at one position of the text, over all the readings that start there; the cheapest of each reading come first. It bounds the size of the lattice whatever the dictionary holds. Provisional, not measured.
pub const MAX_ENTRY_NODES_PER_POSITION: usize = 4096;

/// Limit 32: maximum distinct dynamic OOV words injected into one lattice from
/// session adaptation or personal learning. Bounds lattice size strictly.
pub const MAX_EXTRA_LATTICE_WORDS: usize = 32;

/// One dynamic out-of-base-dictionary word injected into a reading lattice
/// (e.g. from M3 session adaptation or M4 personal learning).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LatticeExtraWord<'a> {
    pub reading: &'a str,
    pub surface: &'a str,
    pub cost: i32,
}

const NONE: u32 = u32::MAX;
const UNREACHABLE: i64 = i64::MAX / 4;

/// Where a node's text comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeKind {
    /// A dictionary entry, by its number.
    Entry(u32),
    /// A dynamic out-of-base-dictionary learned word, indexed into
    /// `Lattice::extra_surfaces`.
    Personal(u32),
    UnknownKana,
    /// Katakana rendering of an unknown loanword-like kana run (containing
    /// `ー` or foreign-loanword kana digraphs such as `ふぁ`/`てぃ`/`でぃ`).
    UnknownKatakana,
    Number,
    Literal,
    Symbol,
}

/// True when a hiragana run looks like an out-of-vocabulary loanword or
/// foreign name (contains the long-vowel mark `ー` or a foreign-loanword small
/// kana combination such as `ふぁ`/`てぃ`/`でぃ`/`とぅ`/`うぃ`/`しぇ`/`ゔ`).
fn is_loanword_like_kana(text: &str) -> bool {
    let mut prev: Option<char> = None;
    for c in text.chars() {
        if c == LONG_VOWEL_MARK || c == 'ゔ' {
            return true;
        }
        if matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゅ') {
            if let Some(p) = prev {
                if matches!(
                    (p, c),
                    ('ふ', 'ぁ' | 'ぃ' | 'ぇ' | 'ぉ')
                        | ('う', 'ぃ' | 'ぇ' | 'ぉ')
                        | ('て' | 'で', 'ぃ' | 'ゅ')
                        | ('と' | 'ど', 'ぅ')
                        | ('し' | 'じ' | 'ち', 'ぇ')
                        | ('つ', 'ぁ' | 'ぃ' | 'ぇ' | 'ぉ')
                ) {
                    return true;
                }
            }
        }
        prev = Some(c);
    }
    false
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    /// First scalar value covered, and one past the last.
    pub start: usize,
    pub end: usize,
    pub left: u16,
    pub right: u16,
    pub cost: i32,
    pub kind: NodeKind,
}

/// The cheapest way to reach each node from the start of the text.
pub(crate) struct Forward {
    /// Cost of the best path that ends with the node, including the node.
    cost: Vec<i64>,
    /// The node before it on that path.
    back: Vec<u32>,
}

pub(crate) struct Lattice<'a> {
    dictionary: View<'a>,
    text: &'a str,
    direction: IndexKind,
    /// Byte offset of every scalar value, and of the end. Used only to
    /// slice `text`.
    offsets: Vec<usize>,
    /// Surfaces for [`NodeKind::Personal`] nodes, empty unless extra words were
    /// injected.
    extra_surfaces: Vec<String>,
    nodes: Vec<Node>,
    /// Nodes that start, and nodes that end, at each position `0..=len`.
    starts: Vec<Vec<u32>>,
    ends: Vec<Vec<u32>>,
}

impl<'a> Lattice<'a> {
    /// Builds the lattice of `text`. With [`IndexKind::Reading`] the text is
    /// a reading; with [`IndexKind::Surface`] it is committed text.
    pub(crate) fn build(dictionary: View<'a>, text: &'a str, direction: IndexKind) -> Lattice<'a> {
        Lattice::build_with_extras(dictionary, text, direction, &[])
    }

    /// Like [`Lattice::build`], also injecting bounded dynamic out-of-dictionary
    /// words (for example, learned M4 OOV entries) as sahen-noun nodes when
    /// `direction == IndexKind::Reading`.
    pub(crate) fn build_with_extras(
        dictionary: View<'a>,
        text: &'a str,
        direction: IndexKind,
        extras: &[LatticeExtraWord<'_>],
    ) -> Lattice<'a> {
        let chars: Vec<char> = text.chars().collect();
        let count = chars.len();
        let mut offsets: Vec<usize> = text.char_indices().map(|(offset, _)| offset).collect();
        offsets.push(text.len());
        let classes = match direction {
            IndexKind::Reading => classify_reading(&chars),
            IndexKind::Surface => classify_surface(&chars),
        };
        // One past the end of the run of equal classes each position is in.
        let mut run_end = vec![count; count];
        for position in (0..count).rev() {
            let continues = classes.get(position + 1) == classes.get(position);
            let end = match (continues, run_end.get(position + 1)) {
                (true, Some(&end)) => end,
                _ => position + 1,
            };
            if let Some(slot) = run_end.get_mut(position) {
                *slot = end;
            }
        }

        let mut lattice = Lattice {
            dictionary,
            text,
            direction,
            offsets,
            extra_surfaces: Vec::new(),
            nodes: Vec::new(),
            starts: vec![Vec::new(); count + 1],
            ends: vec![Vec::new(); count + 1],
        };
        let specials = *dictionary.specials();
        let prepared_extras: Vec<(&str, usize, i32, u32)> =
            if direction == IndexKind::Reading && !extras.is_empty() {
                let mut list = Vec::new();
                for extra in extras.iter().take(MAX_EXTRA_LATTICE_WORDS) {
                    let r_chars = extra.reading.chars().count();
                    if r_chars == 0 || extra.surface.is_empty() {
                        continue;
                    }
                    let Ok(surface_idx) = u32::try_from(lattice.extra_surfaces.len()) else {
                        break;
                    };
                    lattice.extra_surfaces.push(extra.surface.to_owned());
                    list.push((extra.reading, r_chars, extra.cost, surface_idx));
                }
                list
            } else {
                Vec::new()
            };
        let unknown_kana_limit = match usize::try_from(specials.unknown_kana_max_chars) {
            Ok(0) | Err(_) => MAX_UNKNOWN_KANA_CHARS,
            Ok(limit) => limit.min(MAX_UNKNOWN_KANA_CHARS),
        };
        let mut matches: Vec<(usize, u32)> = Vec::new();
        for start in 0..count {
            let tail = lattice
                .offsets
                .get(start)
                .and_then(|&offset| text.get(offset..))
                .unwrap_or("");
            matches.clear();
            dictionary.walk_prefixes(direction, tail, &mut |len, key| matches.push((len, key)));
            let mut taken = 0usize;
            for &(len, key) in &matches {
                dictionary.for_each_entry(direction, key, &mut |entry| {
                    if taken >= MAX_ENTRY_NODES_PER_POSITION {
                        return;
                    }
                    if let Some(class) = dictionary.entry_class(entry) {
                        taken += 1;
                        lattice.push(Node {
                            start,
                            end: start + len,
                            left: class.left,
                            right: class.right,
                            cost: class.cost,
                            kind: NodeKind::Entry(entry),
                        });
                    }
                });
            }
            for &(reading, r_chars, cost, surface_idx) in &prepared_extras {
                if start + r_chars <= count && tail.starts_with(reading) {
                    lattice.push(Node {
                        start,
                        end: start + r_chars,
                        left: specials.unknown_kana.left,
                        right: specials.unknown_kana.right,
                        cost,
                        kind: NodeKind::Personal(surface_idx),
                    });
                }
            }

            let run = run_end.get(start).map_or(1, |&end| end - start);
            let made_up = |len: usize, class: crate::dict::WordClass, kind: NodeKind| Node {
                start,
                end: start + len,
                left: class.left,
                right: class.right,
                cost: class.cost,
                kind,
            };
            match classes.get(start) {
                Some(CharClass::Kana) => {
                    for len in 1..=run.min(unknown_kana_limit) {
                        let mut node = made_up(len, specials.unknown_kana, NodeKind::UnknownKana);
                        let per_char = specials
                            .unknown_kana_per_char
                            .saturating_mul(i32::try_from(len).unwrap_or(i32::MAX));
                        node.cost = node.cost.saturating_add(per_char);
                        lattice.push(node);

                        if direction == IndexKind::Reading && len >= 2 {
                            let slice = lattice
                                .offsets
                                .get(start)
                                .zip(lattice.offsets.get(start + len))
                                .and_then(|(&from, &to)| text.get(from..to))
                                .unwrap_or("");
                            if is_loanword_like_kana(slice) {
                                let mut kata =
                                    made_up(len, specials.unknown_kana, NodeKind::UnknownKatakana);
                                // Mild preference over raw hiragana for OOV loanwords
                                // (`はーぞぐ` -> `ハーゾグ`) while keeping hiragana
                                // immediately adjacent for LM disambiguation.
                                kata.cost = kata.cost.saturating_add(per_char).saturating_sub(100);
                                lattice.push(kata);
                            }
                        }
                    }
                    if direction == IndexKind::Reading && run > unknown_kana_limit {
                        for len in (unknown_kana_limit + 1)..=run.min(MAX_UNKNOWN_KANA_CHARS) {
                            let slice = lattice
                                .offsets
                                .get(start)
                                .zip(lattice.offsets.get(start + len))
                                .and_then(|(&from, &to)| text.get(from..to))
                                .unwrap_or("");
                            if is_loanword_like_kana(slice) {
                                let mut kata =
                                    made_up(len, specials.unknown_kana, NodeKind::UnknownKatakana);
                                let per_char = specials
                                    .unknown_kana_per_char
                                    .saturating_mul(i32::try_from(len).unwrap_or(i32::MAX));
                                kata.cost = kata.cost.saturating_add(per_char).saturating_sub(100);
                                lattice.push(kata);
                            }
                        }
                    }
                }
                Some(CharClass::Digit) => {
                    lattice.push(made_up(run, specials.number, NodeKind::Number));
                }
                Some(CharClass::Literal) => {
                    lattice.push(made_up(run, specials.literal, NodeKind::Literal));
                }
                Some(CharClass::Symbol) => {
                    lattice.push(made_up(1, specials.symbol, NodeKind::Symbol));
                }
                // Must be covered by a dictionary surface.
                Some(CharClass::Opaque) | None => {}
            }
        }
        lattice
    }

    fn push(&mut self, node: Node) {
        let Ok(index) = u32::try_from(self.nodes.len()) else {
            return;
        };
        if index == NONE {
            return;
        }
        if let (Some(starts), Some(ends)) =
            (self.starts.get_mut(node.start), self.ends.get_mut(node.end))
        {
            starts.push(index);
            ends.push(index);
            self.nodes.push(node);
        }
    }

    /// Number of scalar values of the text.
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub(crate) fn node(&self, index: u32) -> Option<&Node> {
        self.nodes.get(index as usize)
    }

    fn connection(&self, right: u16, left: u16) -> i64 {
        i64::from(self.dictionary.connection(right, left))
    }

    /// The text a node covers.
    pub(crate) fn covered(&self, node: &Node) -> &'a str {
        match (self.offsets.get(node.start), self.offsets.get(node.end)) {
            (Some(&from), Some(&to)) => self.text.get(from..to).unwrap_or(""),
            _ => "",
        }
    }

    /// Appends what a node stands for in the other script: the surface of
    /// an entry when converting, its reading when deriving a reading. A
    /// made-up word stands for the text it covers (kana as hiragana when
    /// deriving a reading).
    pub(crate) fn write_output(&self, node: &Node, out: &mut String) {
        match (node.kind, self.direction) {
            (NodeKind::Entry(entry), IndexKind::Reading) => {
                out.push_str(self.dictionary.entry_surface(entry));
            }
            (NodeKind::Entry(entry), IndexKind::Surface) => {
                out.push_str(self.dictionary.entry_reading(entry));
            }
            (NodeKind::Personal(idx), IndexKind::Reading) => {
                if let Some(surface) = self.extra_surfaces.get(idx as usize) {
                    out.push_str(surface);
                }
            }
            (NodeKind::UnknownKana, IndexKind::Surface)
            | (NodeKind::UnknownKatakana, IndexKind::Surface) => {
                out.push_str(&to_hiragana(self.covered(node)));
            }
            (NodeKind::UnknownKatakana, IndexKind::Reading) => {
                out.push_str(&to_katakana(self.covered(node)));
            }
            _ => out.push_str(self.covered(node)),
        }
    }

    /// True when a segment starts between two neighbouring nodes.
    pub(crate) fn is_boundary(&self, before: &Node, after: &Node) -> bool {
        self.dictionary.is_boundary(before.right, after.left)
    }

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

    fn last_nodes(&self) -> &[u32] {
        self.ends.last().map_or(&[][..], Vec::as_slice)
    }

    fn exit_cost(&self, node: &Node, right: Option<u16>) -> i64 {
        right.map_or(0, |left| self.connection(node.right, left))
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::compile::{compile, Source};
    use crate::dict::{Dictionary, Image};

    // Ids: 0 sentence edge, 1 noun, 2 particle, 3 made-up words.
    const META: &str = "label lattice-test\nbos_right_id 0\neos_left_id 0\n\
        unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n";
    const CONNECTION: &str = "4 4\n* * 500\n1 2 0\n2 1 100\n0 2 4000\n1 1 900\n";
    const BOUNDARY: &str = "* * 1\n* 2 0\n3 3 0\n";
    const ENTRIES: &str = "きょう\t今日\t1\t1\t1000\nきょう\t京\t1\t1\t2500\nは\tは\t2\t2\t100\n\
        は\t歯\t1\t1\t2000\nいしゃ\t医者\t1\t1\t1500\nはいしゃ\t歯医者\t1\t1\t1900\n";

    fn dictionary() -> Dictionary {
        let compiled = compile(&Source {
            meta: META,
            entries: &[ENTRIES],
            connection: CONNECTION,
            boundary: BOUNDARY,
        })
        .unwrap();
        Dictionary::from_image(Image::new(compiled.image)).unwrap()
    }

    fn output(lattice: &Lattice<'_>, path: &[u32]) -> String {
        let mut out = String::new();
        for (position, &index) in path.iter().enumerate() {
            let node = lattice.node(index).unwrap();
            if position > 0 {
                let before = lattice.node(path[position - 1]).unwrap();
                if lattice.is_boundary(before, node) {
                    out.push('|');
                }
            }
            lattice.write_output(node, &mut out);
        }
        out
    }

    fn convert(dictionary: &Dictionary, reading: &str) -> String {
        let lattice = Lattice::build(dictionary.view(), reading, IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        let path = lattice
            .best_path(&forward, Some(0))
            .expect("a reading is always covered");
        output(&lattice, &path)
    }

    #[test]
    fn the_cheapest_path_and_its_segments() {
        let dictionary = dictionary();
        // 今日 + は + 医者 beats 今日 + 歯医者: two nouns in a row cost 900.
        assert_eq!(convert(&dictionary, "きょうはいしゃ"), "今日は|医者");
        // At the start of the text the particle は costs 4000 to enter.
        assert_eq!(convert(&dictionary, "はいしゃ"), "歯医者");
        assert_eq!(convert(&dictionary, "きょう"), "今日");
    }

    #[test]
    fn text_without_entries_is_still_covered() {
        let dictionary = dictionary();
        assert_eq!(convert(&dictionary, "へにょ"), "へにょ");
        assert_eq!(convert(&dictionary, "123"), "123");
        assert_eq!(convert(&dictionary, "Mac"), "Mac");
        assert_eq!(convert(&dictionary, "。"), "。");
        // Made-up words of this test data do not start a segment after each
        // other, and a particle joins what is before it.
        assert_eq!(convert(&dictionary, "へにょ123は"), "へにょ123は");
        // Nothing covers an empty text; callers do not build a lattice for it.
        let empty = Lattice::build(dictionary.view(), "", IndexKind::Reading);
        assert_eq!(empty.len(), 0);
        assert!(empty.best_path(&empty.forward(Some(0)), Some(0)).is_none());
        // A run longer than one unknown word is covered by several.
        let long = "ぬ".repeat(MAX_UNKNOWN_KANA_CHARS * 2 + 3);
        assert_eq!(convert(&dictionary, &long), long);
    }

    #[test]
    fn next_best_paths_come_in_order_of_cost_starting_with_the_best() {
        let dictionary = dictionary();
        let lattice = Lattice::build(dictionary.view(), "きょうは", IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        let best = lattice.best_path(&forward, Some(0)).unwrap();
        let mut listed: Vec<(i64, String)> = Vec::new();
        lattice.next_best(&forward, Some(0), None, &mut |cost, path| {
            listed.push((cost, output(&lattice, path)));
            listed.len() < 6
        });
        assert_eq!(listed.len(), 6);
        assert_eq!(listed[0].1, output(&lattice, &best));
        assert_eq!(listed[0].1, "今日は");
        // 500 + 1000 + 0 + 100 + 500.
        assert_eq!(listed[0].0, 2100);
        for pair in listed.windows(2) {
            assert!(pair[0].0 <= pair[1].0, "{listed:?}");
        }
        let outputs: Vec<&str> = listed.iter().map(|(_, text)| text.as_str()).collect();
        assert!(outputs.contains(&"京は"));
        assert!(outputs.contains(&"今日|歯"));
    }

    #[test]
    fn a_margin_cuts_the_listing_at_the_best_cost_plus_the_margin() {
        let dictionary = dictionary();
        let lattice = Lattice::build(dictionary.view(), "きょうは", IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        assert_eq!(lattice.best_cost(&forward, Some(0)), Some(2100));
        let list = |margin: Option<i64>| {
            let mut listed: Vec<(i64, String)> = Vec::new();
            lattice.next_best(&forward, Some(0), margin, &mut |cost, path| {
                listed.push((cost, output(&lattice, path)));
                listed.len() < 100
            });
            listed
        };
        let all = list(None);
        // 今日は 2100, 京は 3600, 今日|歯 4900, ...
        for margin in [0, 1499, 1500, 2800, 5000] {
            let cut = list(Some(margin));
            let expected: Vec<&(i64, String)> = all
                .iter()
                .filter(|(cost, _)| *cost <= 2100 + margin)
                .collect();
            assert_eq!(cut.iter().collect::<Vec<_>>(), expected, "margin {margin}");
            assert!(!cut.is_empty());
        }
        assert_eq!(list(Some(0)).len(), 1);
        assert_eq!(list(Some(1500)).len(), 2);
    }

    #[test]
    fn the_same_text_gives_the_same_listing() {
        let dictionary = dictionary();
        let list = || {
            let lattice = Lattice::build(dictionary.view(), "きょうはいしゃ", IndexKind::Reading);
            let forward = lattice.forward(Some(0));
            let mut listed = Vec::new();
            lattice.next_best(&forward, Some(0), None, &mut |cost, path| {
                listed.push((cost, output(&lattice, path)));
                listed.len() < 40
            });
            listed
        };
        assert_eq!(list(), list());
    }

    #[test]
    fn open_edges_add_no_cost() {
        let dictionary = dictionary();
        let lattice = Lattice::build(dictionary.view(), "は", IndexKind::Reading);
        let path_from = |left: Option<u16>| {
            let forward = lattice.forward(left);
            let path = lattice.best_path(&forward, None).unwrap();
            output(&lattice, &path)
        };
        // After a noun (right id 1) the particle; with nothing known about
        // the left side the particle too; at the start of a sentence 歯.
        assert_eq!(path_from(Some(1)), "は");
        assert_eq!(path_from(None), "は");
        assert_eq!(path_from(Some(0)), "歯");
    }

    #[test]
    fn deriving_a_reading_from_text() {
        let dictionary = dictionary();
        let reading_of = |text: &str| {
            let lattice = Lattice::build(dictionary.view(), text, IndexKind::Surface);
            let forward = lattice.forward(Some(0));
            lattice.best_path(&forward, Some(0)).map(|path| {
                let mut out = String::new();
                for &index in &path {
                    lattice.write_output(lattice.node(index).unwrap(), &mut out);
                }
                out
            })
        };
        assert_eq!(
            reading_of("今日は歯医者").as_deref(),
            Some("きょうははいしゃ")
        );
        assert_eq!(reading_of("キョウは3時").as_deref(), None);
        assert_eq!(reading_of("キョウは3A。").as_deref(), Some("きょうは3A。"));
        // A kanji no entry has: no reading.
        assert_eq!(reading_of("今日は雨"), None);
    }

    #[test]
    fn unknown_kana_max_chars_caps_one_unknown_word() {
        let with_limit = |limit: u32| {
            let meta = if limit == 0 {
                META.to_owned()
            } else {
                format!("{META}unknown_kana_max_chars {limit}\n")
            };
            let compiled = compile(&Source {
                meta: &meta,
                entries: &[ENTRIES],
                connection: CONNECTION,
                boundary: BOUNDARY,
            })
            .unwrap();
            Dictionary::from_image(Image::new(compiled.image)).unwrap()
        };

        // Limit 3: a 5-character unknown run cannot be covered by one node
        // and pays two base costs (3000 * 2) plus an internal connection (500).
        let capped = with_limit(3);
        let reading = "ぬぬぬぬぬ";
        let lattice = Lattice::build(capped.view(), reading, IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        let path = lattice.best_path(&forward, Some(0)).unwrap();
        assert_eq!(path.len(), 2);
        for &index in &path {
            let node = lattice.node(index).unwrap();
            assert_eq!(node.kind, NodeKind::UnknownKana);
            assert!(node.end - node.start <= 3);
        }
        // 500 (BOS->3) + (3000+3000) + 500 (3->3) + (3000+2000) + 500 (3->EOS) = 12500.
        assert_eq!(lattice.best_cost(&forward, Some(0)), Some(12_500));

        // Default (0): the core's limit applies, so 5 characters are one node.
        let default = with_limit(0);
        let lattice = Lattice::build(default.view(), reading, IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        let path = lattice.best_path(&forward, Some(0)).unwrap();
        assert_eq!(path.len(), 1);
        // 500 (BOS->3) + (3000+5000) + 500 (3->EOS) = 9000.
        assert_eq!(lattice.best_cost(&forward, Some(0)), Some(9_000));

        // Values larger than the core's limit (from a Parts build) are still
        // cut to MAX_UNKNOWN_KANA_CHARS.
        let over_limit = {
            let mut parts = crate::dict::compile::Parts {
                label: "over-limit".to_owned(),
                specials: *default.specials(),
                right_count: 4,
                left_count: 4,
                connection: vec![500; 16],
                boundary: vec![false; 16],
                entries: Vec::new(),
                ranking: None,
            };
            parts.specials.unknown_kana_max_chars = (MAX_UNKNOWN_KANA_CHARS as u32) + 10;
            let compiled = crate::dict::compile::build(parts).unwrap();
            Dictionary::from_image(Image::new(compiled.image)).unwrap()
        };
        let long = "ぬ".repeat(MAX_UNKNOWN_KANA_CHARS + 2);
        let lattice = Lattice::build(over_limit.view(), &long, IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        let path = lattice.best_path(&forward, Some(0)).unwrap();
        assert_eq!(path.len(), 2);
        assert!(path.iter().all(|&i| lattice.node(i).unwrap().end
            - lattice.node(i).unwrap().start
            <= MAX_UNKNOWN_KANA_CHARS));
    }

    #[test]
    fn unknown_loanword_kana_emits_katakana_node_for_long_vowel_and_foreign_digraphs() {
        let compiled = compile(&Source {
            meta: META,
            entries: &[ENTRIES],
            connection: CONNECTION,
            boundary: BOUNDARY,
        })
        .unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();

        // Loanword with ー (`はーぞぐ`) produces Katakana as best unknown path
        // while keeping raw hiragana adjacent for LM disambiguation.
        let lat_long = Lattice::build(dict.view(), "はーぞぐ", IndexKind::Reading);
        let fwd_long = lat_long.forward(Some(0));
        let best_long = lat_long.best_path(&fwd_long, Some(0)).unwrap();
        let mut out_long = String::new();
        for &idx in &best_long {
            lat_long.write_output(lat_long.node(idx).unwrap(), &mut out_long);
        }
        assert_eq!(out_long, "ハーゾグ");

        // Foreign kana digraph (`ふぁぼ` and `でゅえ` / `てゅる`) also emit Katakana unknown nodes.
        for (input, expected) in [
            ("ふぁぼ", "ファボ"),
            ("でゅえ", "デュエ"),
            ("てゅる", "テュル"),
        ] {
            let lat_dig = Lattice::build(dict.view(), input, IndexKind::Reading);
            let fwd_dig = lat_dig.forward(Some(0));
            let best_dig = lat_dig.best_path(&fwd_dig, Some(0)).unwrap();
            let mut out_dig = String::new();
            for &idx in &best_dig {
                lat_dig.write_output(lat_dig.node(idx).unwrap(), &mut out_dig);
            }
            assert_eq!(out_dig, expected, "input={input}");
        }

        // Plain unknown hiragana without loanword markers stays hiragana.
        let lat_plain = Lattice::build(dict.view(), "ぬぬぬ", IndexKind::Reading);
        let fwd_plain = lat_plain.forward(Some(0));
        let best_plain = lat_plain.best_path(&fwd_plain, Some(0)).unwrap();
        let mut out_plain = String::new();
        for &idx in &best_plain {
            lat_plain.write_output(lat_plain.node(idx).unwrap(), &mut out_plain);
        }
        assert_eq!(out_plain, "ぬぬぬ");
    }

    #[test]
    fn path_cost_and_subspan_listing_match_full_lattice_and_boundary_contexts() {
        let dictionary = dictionary();
        let lattice = Lattice::build(dictionary.view(), "きょうはいしゃ", IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        let mut checked = 0usize;
        lattice.next_best(&forward, Some(0), None, &mut |cost, path| {
            assert_eq!(lattice.path_cost(path, Some(0), Some(0)), Some(cost));
            checked += 1;
            checked < 10
        });
        assert!(checked >= 4);

        // Sub-span `0..3` (`きょう`) between BOS (0) and particle `は` (left id 2)
        // lists `今日` (1500) then `京` (3000) in ascending cost order.
        let mut sub_surfaces = Vec::new();
        lattice.next_best_subspan(0..3, Some(0), Some(2), Some(2000), &mut |sub_cost, sub| {
            let mut s = String::new();
            for &idx in sub {
                lattice.write_output(lattice.node(idx).unwrap(), &mut s);
            }
            sub_surfaces.push((sub_cost, s));
            true
        });
        assert_eq!(
            sub_surfaces,
            vec![(1500, "今日".to_owned()), (3000, "京".to_owned())]
        );
    }
}
