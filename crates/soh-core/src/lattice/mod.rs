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

mod build;
mod crossing;
mod decomp;
mod subspan;
#[cfg(test)]
mod tests;
mod viterbi;

use crate::candidate::CandidateSource;
use crate::dict::{IndexKind, View};
use crate::text::{to_hiragana, to_katakana};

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
        Lattice::build_with_options(dictionary, text, direction, extras, false)
    }

    /// Builds a whole-sentence reading lattice for LM-assisted planning, also
    /// offering `+700`-penalized [`NodeKind::UnknownKatakana`] nodes on `3..=10`
    /// character OOV kana spans lacking `ー` so `Soh-LM` can convert `ー`-less
    /// foreign proper names without changing `LatticeGenerator` segment lists.
    pub(crate) fn build_for_lm(
        dictionary: View<'a>,
        text: &'a str,
        extras: &[LatticeExtraWord<'_>],
    ) -> Lattice<'a> {
        Lattice::build_with_options(dictionary, text, IndexKind::Reading, extras, true)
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

    fn last_nodes(&self) -> &[u32] {
        self.ends.last().map_or(&[][..], Vec::as_slice)
    }

    fn exit_cost(&self, node: &Node, right: Option<u16>) -> i64 {
        right.map_or(0, |left| self.connection(node.right, left))
    }

    /// Total `bos_right -> ... -> eos_left` transition + node cost of `path`.
    pub(crate) fn sentence_path_cost(&self, path: &[u32]) -> i64 {
        let s = *self.dictionary.specials();
        self.path_cost(path, Some(s.bos_right), Some(s.eos_left))
            .unwrap_or(0)
    }

    /// True when `path` contains a single dictionary entry spanning strictly
    /// before `start` through at least `end` whose surface differs from its reading.
    pub(crate) fn path_has_converted_entry_covering(
        &self,
        path: &[u32],
        start: usize,
        end: usize,
    ) -> bool {
        path.iter().filter_map(|&idx| self.node(idx)).any(|n| {
            n.start < start
                && n.end >= end
                && matches!(
                    n.kind,
                    NodeKind::Entry(eid) if self.dictionary.entry_surface(eid) != self.covered(n)
                )
        })
    }

    /// Classifies the [`CandidateSource`] of a lattice path from its entry count,
    /// node count, unknown-katakana flag, and rendered `surface` vs `reading`.
    pub(crate) fn classify_path_source(
        entries: usize,
        path_len: usize,
        has_unknown_katakana: bool,
        surface: &str,
        reading: &str,
    ) -> CandidateSource {
        match (entries, path_len) {
            (0, _) if surface == reading => CandidateSource::KanaFallback,
            (0, _) if has_unknown_katakana => CandidateSource::KatakanaFallback,
            (0, _) => CandidateSource::Composed,
            (_, 1) => CandidateSource::BaseVocabulary,
            _ => CandidateSource::Composed,
        }
    }

    /// Lowest-cost `(surface, source)` for a single segment reading `text`.
    pub(crate) fn best_span_surface_and_source(
        view: View<'_>,
        text: &str,
        left_context: Option<u16>,
        right_context: Option<u16>,
    ) -> (String, CandidateSource) {
        let lattice = Lattice::build(view, text, IndexKind::Reading);
        let forward = lattice.forward(left_context);
        let Some(path) = lattice.best_path(&forward, right_context) else {
            return (text.to_owned(), CandidateSource::KanaFallback);
        };
        let (mut out, mut entries, mut has_unk_kata) = (String::new(), 0usize, false);
        for node in path.iter().filter_map(|&idx| lattice.node(idx)) {
            match node.kind {
                NodeKind::Entry(_) => entries += 1,
                NodeKind::UnknownKatakana => has_unk_kata = true,
                _ => {}
            }
            lattice.write_output(node, &mut out);
        }
        if out.is_empty() {
            return (text.to_owned(), CandidateSource::KanaFallback);
        }
        let source = Lattice::classify_path_source(entries, path.len(), has_unk_kata, &out, text);
        (out, source)
    }
}
