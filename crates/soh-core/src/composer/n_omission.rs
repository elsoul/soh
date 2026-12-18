//! Keystroke-provenance detection and monotonic character-alignment mapping for
//! omitted romaji `'n'` slips (`n^k + V -> n^(k+1) + V`, `k in {1, 2}`).
//!
//! In Japanese romaji, moraic `'ん'` requires `'nn'` (or `"n'"`) before vowels
//! (`a/i/u/e/o`) and `y`-row (`ya/yu/yo`), and `'nnn'` before `n`-row (`na..no`,
//! `nya..nyo`), whereas a single `'n'` suffices before every other consonant.
//! Fast typing frequently omits one `'n'`:
//! - **Pattern A (`k = 1 -> 2`)**: single `'n'` coalesces into `na..no` or
//!   `nya..nyo` after a kana mora (e.g. `unyou` -> `うにょう` for `うんよう` `運用`,
//!   `unei` -> `うねい` for `うんえい` `運営`).
//! - **Pattern B (`k = 2 -> 3`)**: double `'nn'` followed by `a..o` or `ya..yo`
//!   where `'nnn'` was needed (e.g. `annai` -> `あんあい` for `あんない` `案内`,
//!   `gamenni` -> `がめんい` for `がめんに` `画面に`).
//!
//! Sites are identified strictly from live [`Atom::keys`] records, so
//! reconversion ([`super::Reading::untyped`]), literal uppercase mode, and
//! explicit `n'` or `x`/`l` small-kana spellings never trigger.

use std::ops::Range;

use crate::dict::{IndexKind, View};
use crate::text::{is_hiragana, LONG_VOWEL_MARK};

use super::atom::Atom;

/// Which of the two `n^k + V -> n^(k+1) + V` romaji omission patterns produced
/// a recoverable site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NOmissionKind {
    /// Single `'n'` coalesced with a vowel or `y`-glide (`na..no` / `nya..nyo`
    /// -> `んあ..んお` / `んや..んよ`).
    CoalescedSingleN,
    /// Double `'nn'` followed by a standalone vowel or `y`-glide atom where
    /// `'nnn'` was needed (`ん` + `あ..お`/`や..よ` -> `ん` + `な..の`/`にゃ..にょ`).
    DoubleNBeforeVowelOrY,
}

/// One keystroke-verified romaji `'n'` omission site inside a conversion range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NOmissionSite {
    /// Scalar character offset relative to `range.start` of the rewritten atom.
    pub local_start: usize,
    /// Scalar character length (`1` or `2`) of the rewritten atom in raw text.
    pub local_len: usize,
    /// Replacement kana text when one omitted `'n'` keystroke is restored.
    pub replacement: &'static str,
    pub kind: NOmissionKind,
}

#[inline]
fn is_moraic_nasal_host(c: char) -> bool {
    (is_hiragana(c) || c == LONG_VOWEL_MARK) && !matches!(c, 'ん' | 'っ')
}

#[inline]
fn pattern_a_replacement(atom: &Atom) -> Option<(&'static str, usize)> {
    match (atom.keys.as_deref(), atom.text.as_str()) {
        (Some("na"), "な") => Some(("んあ", 1)),
        (Some("ni"), "に") => Some(("んい", 1)),
        (Some("nu"), "ぬ") => Some(("んう", 1)),
        (Some("ne"), "ね") => Some(("んえ", 1)),
        (Some("no"), "の") => Some(("んお", 1)),
        (Some("nya"), "にゃ") => Some(("んや", 2)),
        (Some("nyu"), "にゅ") => Some(("んゆ", 2)),
        (Some("nyo"), "にょ") => Some(("んよ", 2)),
        _ => None,
    }
}

#[inline]
fn pattern_b_replacement(atom: &Atom) -> Option<&'static str> {
    match (atom.keys.as_deref(), atom.text.as_str()) {
        (Some("a"), "あ") => Some("な"),
        (Some("i"), "い") => Some("に"),
        (Some("u"), "う") => Some("ぬ"),
        (Some("e"), "え") => Some("ね"),
        (Some("o"), "お") => Some("の"),
        (Some("ya"), "や") => Some("にゃ"),
        (Some("yu"), "ゆ") => Some("にゅ"),
        (Some("yo"), "よ") => Some("にょ"),
        _ => None,
    }
}

#[inline]
fn is_explicit_double_n(atom: &Atom) -> bool {
    atom.keys.as_deref() == Some("nn") && atom.text == "ん"
}

/// Fast zero-allocation scan called once in [`super::Reading::from_atoms`].
pub(super) fn has_n_omission_site(atoms: &[Atom]) -> bool {
    for (idx, atom) in atoms.iter().enumerate() {
        if idx >= 1
            && pattern_a_replacement(atom).is_some()
            && atoms[idx - 1]
                .text
                .chars()
                .next_back()
                .is_some_and(is_moraic_nasal_host)
        {
            return true;
        }
        if idx >= 2
            && pattern_b_replacement(atom).is_some()
            && is_explicit_double_n(&atoms[idx - 1])
            && atoms[idx - 2]
                .text
                .chars()
                .next_back()
                .is_some_and(is_moraic_nasal_host)
        {
            return true;
        }
    }
    false
}

/// Extracts all keystroke-proven `'n'` omission sites lying inside `range`.
pub(super) fn n_omission_sites_in(atoms: &[Atom], range: Range<usize>) -> Vec<NOmissionSite> {
    if range.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    for (idx, atom) in atoms.iter().enumerate() {
        let len = atom.text.chars().count();
        let end = pos + len;
        if pos > range.start && end <= range.end && idx >= 1 {
            if let Some((replacement, expected_len)) = pattern_a_replacement(atom) {
                if len == expected_len
                    && atoms[idx - 1]
                        .text
                        .chars()
                        .next_back()
                        .is_some_and(is_moraic_nasal_host)
                {
                    out.push(NOmissionSite {
                        local_start: pos - range.start,
                        local_len: len,
                        replacement,
                        kind: NOmissionKind::CoalescedSingleN,
                    });
                }
            } else if pos >= range.start + 2 && idx >= 2 {
                if let Some(replacement) = pattern_b_replacement(atom) {
                    if len == 1
                        && is_explicit_double_n(&atoms[idx - 1])
                        && atoms[idx - 2]
                            .text
                            .chars()
                            .next_back()
                            .is_some_and(is_moraic_nasal_host)
                    {
                        out.push(NOmissionSite {
                            local_start: pos - range.start,
                            local_len: 1,
                            replacement,
                            kind: NOmissionKind::DoubleNBeforeVowelOrY,
                        });
                    }
                }
            }
        }
        pos = end;
        if pos >= range.end {
            break;
        }
    }
    out
}

/// Applies a sorted, non-overlapping slice of [`NOmissionSite`]s to `raw_text`,
/// returning `(clean_text, clean_to_raw, clean_site_anchors)` where:
/// - `clean_to_raw[c_idx]` is the monotonic raw scalar index `0..raw_len` that
///   produced clean scalar character `c_idx`, and
/// - `clean_site_anchors[s_idx] = (n_clean_idx, v_clean_idx, v_clean_end)` marks
///   the exact clean scalar positions of `('ん', V_start..V_end)` for each site.
pub(crate) fn apply_n_omission_sites(
    raw_text: &str,
    sites: &[NOmissionSite],
) -> (String, Vec<usize>, Vec<(usize, usize, usize)>) {
    let raw_chars: Vec<char> = raw_text.chars().collect();
    let mut clean_text = String::with_capacity(raw_text.len() + sites.len() * 3);
    let mut clean_to_raw = Vec::with_capacity(raw_chars.len() + sites.len());
    let mut anchors = Vec::with_capacity(sites.len());
    let mut clean_char_len = 0usize;
    let mut raw_i = 0usize;
    let mut s_idx = 0usize;

    while raw_i < raw_chars.len() {
        if let Some(site) = sites.get(s_idx).copied() {
            if site.local_start == raw_i && raw_i + site.local_len <= raw_chars.len() {
                let rep_chars: Vec<char> = site.replacement.chars().collect();
                let anchor = match site.kind {
                    NOmissionKind::CoalescedSingleN => {
                        let n_c = clean_char_len;
                        for (k, &rc) in rep_chars.iter().enumerate() {
                            clean_text.push(rc);
                            let mapped_raw = if site.local_len == 2 && k >= 1 {
                                raw_i + 1
                            } else {
                                raw_i
                            };
                            clean_to_raw.push(mapped_raw);
                            clean_char_len += 1;
                        }
                        (n_c, n_c + 1, clean_char_len)
                    }
                    NOmissionKind::DoubleNBeforeVowelOrY => {
                        let n_c = clean_char_len.saturating_sub(1);
                        let v_c = clean_char_len;
                        for &rc in &rep_chars {
                            clean_text.push(rc);
                            clean_to_raw.push(raw_i);
                            clean_char_len += 1;
                        }
                        (n_c, v_c, clean_char_len)
                    }
                };
                anchors.push(anchor);
                raw_i += site.local_len;
                s_idx += 1;
                continue;
            }
        }
        clean_text.push(raw_chars[raw_i]);
        clean_to_raw.push(raw_i);
        clean_char_len += 1;
        raw_i += 1;
    }
    (clean_text, clean_to_raw, anchors)
}

/// Fast `< 2 us` trie check verifying that a restored `('ん', V)` boundary at
/// `(n_c, v_c, v_end)` in `text` is backed either by a single dictionary entry
/// spanning across the site or by a clean `word1 (len >= 2) | word2` boundary.
pub(crate) fn has_lexical_anchor_at_site(
    view: View<'_>,
    text: &str,
    kind: NOmissionKind,
    n_c: usize,
    v_c: usize,
    v_end: usize,
) -> bool {
    let mut offsets: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
    offsets.push(text.len());
    if v_end >= offsets.len() || n_c >= v_c || v_c > v_end {
        return false;
    }
    for start in n_c.saturating_sub(8)..=n_c {
        let mut found_intra = false;
        view.walk_prefixes(
            IndexKind::Reading,
            &text[offsets[start]..],
            &mut |len, _| {
                if start + len >= v_end && start < v_c {
                    found_intra = true;
                }
            },
        );
        if found_intra {
            return true;
        }
    }
    if v_c < 2 {
        return false;
    }
    let mut left_word_ok = false;
    for start in v_c.saturating_sub(10)..=v_c - 2 {
        let need_len = v_c - start;
        view.walk_prefixes(
            IndexKind::Reading,
            &text[offsets[start]..],
            &mut |len, _| {
                if len == need_len {
                    left_word_ok = true;
                }
            },
        );
        if left_word_ok {
            break;
        }
    }
    if !left_word_ok {
        return false;
    }
    let min_v_span = (v_end - v_c).max(1);
    let v_slice = &text[offsets[v_c]..offsets[v_end]];
    let allow_len1_particle = kind == NOmissionKind::DoubleNBeforeVowelOrY
        && matches!(v_slice, "に" | "の" | "な" | "ね");
    let mut right_word_ok = false;
    view.walk_prefixes(IndexKind::Reading, &text[offsets[v_c]..], &mut |len, _| {
        if len >= min_v_span && (len >= 2 || allow_len1_particle) {
            right_word_ok = true;
        }
    });
    right_word_ok
}
