//! Counterfactual Latin-slot stray-consonant recovery (`v0.3.3`+), staggered-QWERTY
//! motor-distance gating, and candidate-list fallback synthesis.

mod mapping;
mod multi;
mod n_omission;
mod single;

use crate::composer::StrayRomaji;
use crate::lattice::{Lattice, Node, NodeKind};
use crate::text::{is_kanji, is_katakana};

use crate::engine::SegmentPlan;

/// Maximum orphaned Hiragana romaji consonants inspected per conversion range.
pub(in crate::engine) const MAX_STRAY_RECOVERIES: usize = 2;
/// Top base-ranked clean lattice paths scored in a `K <= 8` LM batch.
pub(in crate::engine) const STRAY_CLEAN_PATHS: usize = 2;
/// Top base-ranked raw lattice paths scored in the 1-stray fast path (`3 + 2 + 3 = 8`).
pub(in crate::engine) const STRAY_RAW_FAST_PATHS: usize = 3;
/// Max staggered-QWERTY Euclidean distance treated as an adjacent-key slip.
pub(in crate::engine) const STRAY_ADJACENT_MAX_DIST: f64 = 1.35;
/// Min counterfactual Latin-slot margin (`Δ_slot`, nats) when `d_min <= 1.35`.
pub(in crate::engine) const STRAY_ADJACENT_MIN_NATS: f64 = 13.0;
/// Min counterfactual Latin-slot margin (`Δ_slot`, nats) when `d_min > 1.35`.
pub(in crate::engine) const STRAY_NON_ADJACENT_MIN_NATS: f64 = 18.0;
/// Min counterfactual Latin-slot margin (`Δ_slot`, nats) for V-C transposition.
pub(in crate::engine) const STRAY_TRANSPOSITION_MIN_NATS: f64 = 13.0;

/// Staggered-QWERTY `(row, col)` coordinates in key pitches for ASCII letters.
fn qwerty_key_pos(c: char) -> Option<(f64, f64)> {
    let c = c.to_ascii_lowercase();
    "qwertyuiop"
        .find(c)
        .map(|col| (0.0, col as f64))
        .or_else(|| "asdfghjkl".find(c).map(|col| (1.0, col as f64 + 0.25)))
        .or_else(|| "zxcvbnm".find(c).map(|col| (2.0, col as f64 + 0.75)))
}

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

pub(super) fn stray_deletion_threshold(d_min: f64, surface: &str, byte_offset: usize) -> f64 {
    if d_min <= STRAY_ADJACENT_MAX_DIST
        && !is_post_noun_case_slot(&surface[..byte_offset], &surface[byte_offset + 1..])
    {
        STRAY_ADJACENT_MIN_NATS
    } else {
        STRAY_NON_ADJACENT_MIN_NATS
    }
}

pub(super) fn push_unique_surface(batch: &mut Vec<String>, s: String) -> usize {
    if let Some(pos) = batch.iter().position(|existing| existing == &s) {
        pos
    } else {
        batch.push(s);
        batch.len() - 1
    }
}

pub(super) fn push_counterfactual_probes(
    batch: &mut Vec<String>,
    surface: &str,
    byte_offset: usize,
    stray_ch: char,
    probe_indices: &mut Vec<usize>,
) {
    for probe_char in [stray_ch.to_ascii_uppercase(), 'A', 'X'] {
        let mut probe = String::with_capacity(surface.len());
        probe.push_str(&surface[..byte_offset]);
        probe.push(probe_char);
        probe.push_str(&surface[byte_offset + 1..]);
        let idx = push_unique_surface(batch, probe);
        if !probe_indices.contains(&idx) {
            probe_indices.push(idx);
        }
    }
}

pub(super) fn build_stray_variants(
    chars: impl Iterator<Item = char> + Clone,
    drop_pos: usize,
    allow_deletion: bool,
    del_threshold: f64,
    transposed_kana: Option<char>,
) -> Vec<(String, f64, Option<char>)> {
    let mut out = Vec::new();
    if allow_deletion {
        let del_text: String = chars
            .clone()
            .enumerate()
            .filter(|&(i, _)| i != drop_pos)
            .map(|(_, c)| c)
            .collect();
        if !del_text.is_empty() {
            out.push((del_text, del_threshold, None));
        }
    }
    if drop_pos >= 1 {
        if let Some(kana_ch) = transposed_kana {
            let mut trans_text = String::new();
            for (i, c) in chars.enumerate() {
                if i == drop_pos - 1 {
                    trans_text.push(kana_ch);
                } else if i != drop_pos {
                    trans_text.push(c);
                }
            }
            if !trans_text.is_empty() {
                out.push((trans_text, STRAY_TRANSPOSITION_MIN_NATS, Some(kana_ch)));
            }
        }
    }
    out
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
