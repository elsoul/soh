//! Base-dictionary lexicon lookups, surface-lattice decompositions, and
//! baseline sentence-path span/transition helpers used across `ConversionBias`.

use crate::candidate::SentencePath;
use crate::dict::{IndexKind, View};
use crate::lattice::{Lattice, NodeKind};
use crate::text::is_emoji_surface;

use super::super::oov_guard::is_single_char_particle;

/// Raw dictionary word-cost ceiling separating normal lexical entries (`<= 23_500`)
/// from `symbol.tsv` / emoji entries (`>= 30_000`).
const LEXICAL_BASE_ENTRY_COST_CEILING: i32 = 30_000;

/// Right-neighbor dictionary transition at a non-final word end on the
/// baseline path (`paths[base_chosen]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BaseRightTransition {
    pub(super) end_byte: usize,
    pub(super) next_left: u16,
    pub(super) base_conn: i64,
    pub(super) base_is_single_particle: bool,
}

/// Collects every inter-word right-neighbor transition along `base_path`
/// keyed by the reading byte offset at the end of the left word.
pub(crate) fn base_right_transitions(
    view: View<'_>,
    reading: &str,
    base_path: &SentencePath,
) -> Vec<BaseRightTransition> {
    let mut transitions = Vec::with_capacity(base_path.words.len().saturating_sub(1));
    let mut byte_pos = 0usize;
    for pair in base_path.words.windows(2) {
        let [before, after] = pair else {
            continue;
        };
        byte_pos = byte_pos
            .saturating_add(before.reading.len())
            .min(reading.len());
        transitions.push(BaseRightTransition {
            end_byte: byte_pos,
            next_left: after.left,
            base_conn: i64::from(view.connection(before.right, after.left)),
            base_is_single_particle: before.surface == before.reading
                && is_single_char_particle(&before.reading),
        });
    }
    transitions
}

/// Computes the byte-offset reading spans of every segment in `path`.
pub(crate) fn segment_reading_spans(reading: &str, path: &SentencePath) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(path.segments.len());
    let mut byte_pos = 0usize;
    for seg in &path.segments {
        let start = byte_pos;
        if let Some(words) = path.words.get(seg.clone()) {
            for word in words {
                byte_pos = byte_pos.saturating_add(word.reading.len());
            }
        }
        spans.push((start, byte_pos.min(reading.len())));
    }
    spans
}

/// Computes `(start_byte, end_byte, surface)` for every segment in `path`.
pub(super) fn segment_spans_and_surfaces(
    reading: &str,
    path: &SentencePath,
) -> Vec<(usize, usize, String)> {
    let mut pos = 0usize;
    path.segments
        .iter()
        .map(|seg| {
            let start = pos;
            let mut surf = String::new();
            for w in path.words.get(seg.clone()).unwrap_or(&[]) {
                pos = pos.saturating_add(w.reading.len());
                surf.push_str(&w.surface);
            }
            (start, pos.min(reading.len()), surf)
        })
        .collect()
}

/// True when byte span `start..end` cuts across the interior of any single
/// `from_dictionary` word on `base_path` (either `w_start < start < w_end` or
/// `w_start < end < w_end`), meaning this span breaks apart a contiguous base
/// dictionary word (for example splitting `非効率` [6..21] into `この日` [0..9]
/// + `効率` [9..21]).
pub(super) fn breaks_single_base_word(
    reading: &str,
    base_path: &SentencePath,
    start: usize,
    end: usize,
) -> bool {
    let mut byte_pos = 0usize;
    for w in &base_path.words {
        let w_start = byte_pos;
        byte_pos = byte_pos.saturating_add(w.reading.len()).min(reading.len());
        let w_end = byte_pos;
        if w.from_dictionary
            && ((w_start < start && start < w_end) || (w_start < end && end < w_end))
        {
            return true;
        }
    }
    false
}

/// True when byte span `start..end` lies strictly inside one single
/// `from_dictionary` word of `base_path` (for example, `みたつ` inside
/// `みなみたつみ -> 南巽` or `もくひょうみたつ -> 目標未達`), so a learned OOV
/// entry must not receive a full same-boundary bonus to split a real longer
/// base dictionary word.
pub(super) fn splits_single_base_word(
    reading: &str,
    base_path: &SentencePath,
    start: usize,
    end: usize,
) -> bool {
    let mut byte_pos = 0usize;
    for w in &base_path.words {
        let w_start = byte_pos;
        byte_pos = byte_pos.saturating_add(w.reading.len()).min(reading.len());
        let w_end = byte_pos;
        if w.from_dictionary && w_start <= start && end <= w_end && (w_start < start || end < w_end)
        {
            return true;
        }
    }
    false
}

pub(crate) fn has_base_entry(view: View<'_>, reading: &str, surface: &str) -> bool {
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return false;
    };
    let mut found = false;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if !found && view.entry_surface(entry) == surface {
            found = true;
        }
    });
    found
}

/// True when `reading` already has at least one lexical (non-emoji, non-symbol)
/// single-word `BaseVocabulary` entry in `view`.
pub(crate) fn has_lexical_base_entry_for_reading(view: View<'_>, reading: &str) -> bool {
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return false;
    };
    let mut found = false;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if found {
            return;
        }
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        if class.cost < LEXICAL_BASE_ENTRY_COST_CEILING
            && !is_emoji_surface(view.entry_surface(entry))
        {
            found = true;
        }
    });
    found
}

/// True when `(reading, surface)` is an in-vocabulary multi-morpheme `Composed`
/// segmentation of a reading that already has a lexical `BaseVocabulary` entry.
pub(crate) fn is_in_vocab_composed_for_base_reading(
    view: View<'_>,
    reading: &str,
    surface: &str,
) -> bool {
    has_lexical_base_entry_for_reading(view, reading)
        && crate::ranking::is_decomposable_in_dictionary(view, surface, reading)
}

/// Resolves `surface` to exact single-entry `(reading, surface)` pairs in
/// `view`, falling back when `allow_multi_decomp` is true to a 2..=4-word
/// all-dictionary `IndexKind::Surface` Viterbi decomposition.
pub(super) fn surface_reading_decompositions(
    view: View<'_>,
    surface: &str,
    allow_multi_decomp: bool,
) -> Vec<Vec<(String, String)>> {
    let mut out: Vec<Vec<(String, String)>> = Vec::new();
    if let Some(s_key) = view.find(IndexKind::Surface, surface) {
        view.for_each_entry(IndexKind::Surface, s_key, &mut |entry| {
            let r = view.entry_reading(entry);
            out.push(vec![(r.to_owned(), surface.to_owned())]);
        });
    }
    if out.is_empty() && allow_multi_decomp && surface.chars().count() >= 2 {
        let specials = *view.specials();
        let surf_lat = Lattice::build(view, surface, IndexKind::Surface);
        let fwd = surf_lat.forward(Some(specials.bos_right));
        if let Some(best) = surf_lat.best_path(&fwd, Some(specials.eos_left)) {
            if (2..=4).contains(&best.len()) {
                let mut subs = Vec::with_capacity(best.len());
                let mut all_dict = true;
                for nid in best {
                    match surf_lat.node(nid).map(|n| n.kind) {
                        Some(NodeKind::Entry(eid)) => subs.push((
                            view.entry_reading(eid).to_owned(),
                            view.entry_surface(eid).to_owned(),
                        )),
                        _ => {
                            all_dict = false;
                            break;
                        }
                    }
                }
                if all_dict {
                    out.push(subs);
                }
            }
        }
    }
    out
}
