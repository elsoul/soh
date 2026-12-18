//! Counterfactual Latin-slot stray-consonant recovery (`v0.3.3`+), staggered-QWERTY
//! motor-distance gating, and candidate-list fallback synthesis.

mod mapping;
mod multi;
mod single;

use crate::composer::StrayRomaji;
use crate::lattice::{Lattice, Node, NodeKind};
use crate::text::{is_kanji, is_katakana};

use crate::engine::SegmentPlan;

/// Maximum number of isolated orphaned Hiragana romaji consonants inspected
/// per conversion range by the noisy-channel stray-consonant recovery pass.
pub(in crate::engine) const MAX_STRAY_RECOVERIES: usize = 2;

/// Number of top base-ranked clean lattice paths scored alongside the raw
/// surface and counterfactual Latin-slot probes inside a single `K <= 8` LM
/// batch (`up to 3 raw + 2 clean + 3 probes <= 8`).
pub(in crate::engine) const STRAY_CLEAN_PATHS: usize = 2;

/// Number of top base-ranked raw lattice paths scored alongside clean paths and
/// counterfactual probes in the single-pass 1-stray fast path (`3 + 2 + 3 = 8`).
pub(in crate::engine) const STRAY_RAW_FAST_PATHS: usize = 3;

/// Maximum staggered-QWERTY Euclidean key distance (in key pitches) treated as
/// an accidental adjacent-key motor slip (e.g. `a<->s = 1.00`, `r<->t = 1.00`,
/// `j<->k = 1.00`, `e<->d = 1.03`, `i<->k = 1.03`, `o<->k = 1.25`).
pub(in crate::engine) const STRAY_ADJACENT_MAX_DIST: f64 = 1.35;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a stray-consonant deletion when `d_min <= 1.35`.
pub(in crate::engine) const STRAY_ADJACENT_MIN_NATS: f64 = 13.0;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a stray-consonant deletion when `d_min > 1.35`.
pub(in crate::engine) const STRAY_NON_ADJACENT_MIN_NATS: f64 = 18.0;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a 2-key vowel-consonant (V-C) transposition (`あk -> か`).
pub(in crate::engine) const STRAY_TRANSPOSITION_MIN_NATS: f64 = 13.0;

/// Staggered-QWERTY `(row, col)` coordinates in key pitches for ASCII letters.
fn qwerty_key_pos(c: char) -> Option<(f64, f64)> {
    let c = c.to_ascii_lowercase();
    if let Some(col) = "qwertyuiop".find(c) {
        return Some((0.0, col as f64));
    }
    if let Some(col) = "asdfghjkl".find(c) {
        return Some((1.0, col as f64 + 0.25));
    }
    if let Some(col) = "zxcvbnm".find(c) {
        return Some((2.0, col as f64 + 0.75));
    }
    None
}

/// Euclidean distance in key pitches between two ASCII letters on standard
/// staggered QWERTY, or `f64::INFINITY` when either key is outside `a..=z`.
fn qwerty_key_distance(a: char, b: char) -> f64 {
    match (qwerty_key_pos(a), qwerty_key_pos(b)) {
        (Some((r1, c1)), Some((r2, c2))) => ((r1 - r2).powi(2) + (c1 - c2).powi(2)).sqrt(),
        _ => f64::INFINITY,
    }
}

pub(super) fn stray_neighbor_distances(stray: &StrayRomaji) -> (f64, f64) {
    let d_prev = stray
        .prev_key
        .map_or(f64::INFINITY, |k| qwerty_key_distance(k, stray.ch));
    let d_next = stray
        .next_key
        .map_or(f64::INFINITY, |k| qwerty_key_distance(stray.ch, k));
    (d_prev, d_next)
}

/// True when the stray consonant sits directly in the canonical `<Noun><x><を/の/が>`
/// identifier frame (preceded by >= 2 kanji/katakana characters and followed by
/// case particle `を`, `の`, or `が`), requiring the stricter 18-nat tier for deletion.
pub(super) fn is_post_noun_case_slot(prefix_before_stray: &str, tail_after_stray: &str) -> bool {
    let noun_tail_len = prefix_before_stray
        .chars()
        .rev()
        .take_while(|&c| is_kanji(c) || is_katakana(c))
        .count();
    noun_tail_len >= 2 && matches!(tail_after_stray.chars().next(), Some('を' | 'の' | 'が'))
}

/// Locates the exact byte offset of an unconsumed 1-character stray consonant
/// node at `local_idx` inside the concatenated `segments` surface.
pub(super) fn find_literal_stray_byte_offset(
    segments: &[SegmentPlan],
    path: &[u32],
    lattice: &Lattice<'_>,
    range_start: usize,
    local_idx: usize,
    ch: char,
) -> Option<usize> {
    let is_stray_node = |node: &Node| -> bool {
        if node.start != local_idx || node.end != local_idx + 1 {
            return false;
        }
        if node.kind == NodeKind::Literal {
            return true;
        }
        let mut out = String::new();
        lattice.write_output(node, &mut out);
        out.len() == 1 && out.as_bytes()[0] == ch as u8
    };
    let has_stray_node = path
        .iter()
        .filter_map(|&idx| lattice.node(idx))
        .any(is_stray_node);
    if !has_stray_node {
        return None;
    }
    let abs_idx = range_start + local_idx;
    let mut byte_offset = 0usize;
    for seg in segments {
        if seg.range.start <= abs_idx && abs_idx < seg.range.end {
            if seg.range.start == abs_idx && seg.range.end == abs_idx + 1 {
                if seg.shown.len() == 1 && seg.shown.as_bytes()[0] == ch as u8 {
                    return Some(byte_offset);
                }
                return None;
            }
            let seg_local_start = seg.range.start.saturating_sub(range_start);
            let seg_local_end = seg.range.end.saturating_sub(range_start);
            let mut reconstructed = String::new();
            let mut literal_offset_in_seg: Option<usize> = None;
            for node in path.iter().filter_map(|&idx| lattice.node(idx)) {
                if node.start >= seg_local_start && node.end <= seg_local_end {
                    if is_stray_node(node) {
                        literal_offset_in_seg = Some(reconstructed.len());
                    }
                    lattice.write_output(node, &mut reconstructed);
                }
            }
            if reconstructed == seg.shown {
                return literal_offset_in_seg.map(|off| byte_offset + off);
            }
            let mut matches = seg.shown.match_indices(ch);
            if let (Some((first, _)), None) = (matches.next(), matches.next()) {
                return Some(byte_offset + first);
            }
            return None;
        }
        byte_offset += seg.shown.len();
    }
    None
}
