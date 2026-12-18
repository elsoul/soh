use std::ops::Range;

use crate::romaji::RomajiTable;
use crate::text::{is_kana, LONG_VOWEL_MARK};

use super::atom::Atom;
use super::n_omission::{has_n_omission_site, n_omission_sites_in, NOmissionSite};

/// Metadata for one isolated orphaned lowercase ASCII consonant ejected during
/// non-literal Hiragana romaji composition inside a conversion range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StrayRomaji {
    /// Character offset relative to `range.start`.
    pub local_idx: usize,
    /// The ejected lowercase ASCII consonant.
    pub ch: char,
    /// Last typed ASCII letter of the immediately preceding kana atom, if known.
    pub prev_key: Option<char>,
    /// First typed ASCII letter of the immediately following kana atom, if known.
    pub next_key: Option<char>,
    /// Standalone single-vowel keystroke (`'a' | 'i' | 'u' | 'e' | 'o'`) of the
    /// immediately preceding atom inside `range`, enabling V-C transposition
    /// recovery (`prev_vowel + ch -> ch + prev_vowel`, e.g. `あk -> か`).
    pub prev_pure_vowel: Option<char>,
    /// True when pure deletion of `ch` is permitted (mid-clause or pre-punctuation
    /// `stray_romaji`); false for clause-final `trailing_vc_romaji` where only
    /// V-C transposition is evaluated.
    pub allow_deletion: bool,
}

/// A reading with the record of the keystrokes that produced it. Positions
/// are counted in Unicode scalar values; byte offsets are used only to slice
/// inside this type.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    pub(super) atoms: Vec<Atom>,
    text: String,
    /// Byte offset of every scalar value, and of the end.
    offsets: Vec<usize>,
    /// Fast O(1) guard: true when any atom was marked as an orphaned romaji
    /// consonant during composition. False for normal kana readings, literal
    /// uppercase compositions, and untyped/reconverted readings.
    has_stray_romaji: bool,
    /// Fast O(1) guard: true when the final atom is a clause-final V-C
    /// transposition candidate (`trailing_vc_romaji`).
    has_trailing_vc_romaji: bool,
    /// Fast O(1) guard: true when any typed Hiragana romaji atom in this
    /// reading is an `n^k + V -> n^(k+1) + V` (`k in {1, 2}`) omission site.
    has_n_omission_site: bool,
}

impl Reading {
    pub(super) fn from_atoms(atoms: Vec<Atom>) -> Reading {
        let mut text = String::new();
        let mut has_stray_romaji = false;
        let mut has_trailing_vc_romaji = false;
        for atom in &atoms {
            text.push_str(&atom.text);
            if atom.stray_romaji {
                has_stray_romaji = true;
            }
            if atom.trailing_vc_romaji {
                has_trailing_vc_romaji = true;
            }
        }
        let has_n_omission = has_n_omission_site(&atoms);
        let mut offsets: Vec<usize> = text.char_indices().map(|(offset, _)| offset).collect();
        offsets.push(text.len());
        Reading {
            atoms,
            text,
            offsets,
            has_stray_romaji,
            has_trailing_vc_romaji,
            has_n_omission_site: has_n_omission,
        }
    }

    /// A reading that did not come from keystrokes (reconversion). Its
    /// alphanumeric forms are spelled from the kana.
    pub fn untyped(text: &str) -> Reading {
        Reading::from_atoms(text.chars().map(Atom::untyped).collect())
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Length in Unicode scalar values.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// The text of a range of scalar values. Empty when the range is not
    /// inside the reading.
    pub fn slice(&self, range: Range<usize>) -> &str {
        match (self.offsets.get(range.start), self.offsets.get(range.end)) {
            (Some(&from), Some(&to)) => self.text.get(from..to).unwrap_or(""),
            _ => "",
        }
    }

    /// The alphanumeric spelling of a range (contract section 4.2): the
    /// keystrokes of every unit that lies completely inside the range and
    /// still has its record, and a spelling made from the kana for the rest
    /// (a unit cut by the range, edited text, reconverted text).
    pub fn spelling(&self, range: Range<usize>, table: &RomajiTable) -> String {
        let mut out = String::new();
        // Kana whose keystrokes are not known, collected so that a run is
        // spelled as a whole (っ and ん depend on what follows).
        let mut unspelled = String::new();
        let mut start = 0usize;
        for atom in &self.atoms {
            let len = atom.text.chars().count();
            let end = start + len;
            let inside = range.start <= start && end <= range.end;
            match (&atom.keys, inside) {
                (Some(keys), true) => {
                    if !unspelled.is_empty() {
                        out.push_str(&table.romanize(&unspelled));
                        unspelled.clear();
                    }
                    out.push_str(keys);
                }
                _ => {
                    let from = start.max(range.start);
                    let to = end.min(range.end);
                    if from < to {
                        unspelled.extend(atom.text.chars().skip(from - start).take(to - from));
                    }
                }
            }
            start = end;
        }
        if !unspelled.is_empty() {
            out.push_str(&table.romanize(&unspelled));
        }
        out
    }

    /// True when any atom in the reading is an orphaned Hiragana romaji
    /// consonant ejected mid-composition (`settle_first`). O(1) fast path.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn has_stray_romaji(&self) -> bool {
        self.has_stray_romaji
    }

    /// True when any atom in the reading is a recoverable orphaned Hiragana
    /// romaji consonant (mid-clause/pre-punctuation `stray_romaji` or
    /// clause-final V-C transposition candidate). O(1) fast path for clean kana.
    pub(crate) fn has_recoverable_stray_romaji(&self) -> bool {
        self.has_stray_romaji || self.has_trailing_vc_romaji
    }

    /// True when any typed Hiragana romaji atom in this reading is an
    /// `n^k + V -> n^(k+1) + V` (`k in {1, 2}`) omission site. O(1) fast path.
    pub(crate) fn has_n_omission_site(&self) -> bool {
        self.has_n_omission_site
    }

    /// Returns all keystroke-proven `n`/`nn` omission sites inside `range`.
    pub(crate) fn n_omission_sites_in(&self, range: Range<usize>) -> Vec<NOmissionSite> {
        if !self.has_n_omission_site {
            return Vec::new();
        }
        n_omission_sites_in(&self.atoms, range)
    }

    /// True when any atom overlapping `range` is an orphaned Hiragana romaji
    /// consonant. Used to prevent noisy typo readings from entering short-term
    /// adaptation (`M3`) or personal learning (`M4`).
    pub(crate) fn has_stray_romaji_in(&self, range: Range<usize>) -> bool {
        if (!self.has_stray_romaji && !self.has_trailing_vc_romaji) || range.is_empty() {
            return false;
        }
        let mut pos = 0usize;
        for atom in &self.atoms {
            let len = atom.text.chars().count();
            let end = pos + len;
            if (atom.stray_romaji || atom.trailing_vc_romaji)
                && pos < range.end
                && end > range.start
            {
                return true;
            }
            pos = end;
            if pos >= range.end {
                break;
            }
        }
        false
    }

    /// Returns all recoverable isolated lowercase ASCII consonants inside `range`:
    /// - Mid-clause or pre-punctuation `stray_romaji` atoms preceded by kana/`ー`
    ///   and followed by kana, `ー`, or Japanese romaji-table punctuation (`？`, `。`,
    ///   `！`, `、`, etc.), supporting both deletion and (when preceded by a
    ///   standalone 1-key vowel) V-C transposition (`あk？ -> か？`).
    /// - Clause-final `trailing_vc_romaji` atoms at the end of `range` (`len >= 4`)
    ///   immediately preceded by a standalone 1-key vowel (`あk -> か`), supporting
    ///   V-C transposition only.
    ///
    /// Automatically excludes:
    /// - Position 0 and non-vowel-transposable trailing consonants (`p値`, `c言語`,
    ///   `t検定`, `x軸`, `jキー`, `たとえばs` at end of preedit),
    /// - Multi-letter ASCII sequences (`pdf`, `js`, `html`, `rust`),
    /// - Uppercase / Shift literal mode (`Sサイズ`, `Lサイズ`),
    /// - Reconverted / programmatic readings (`Reading::untyped`).
    pub(crate) fn stray_romaji_in(&self, range: Range<usize>) -> Vec<StrayRomaji> {
        if (!self.has_stray_romaji && !self.has_trailing_vc_romaji) || range.len() < 3 {
            return Vec::new();
        }
        let is_kana_neighbor = |c: char| is_kana(c) || c == LONG_VOWEL_MARK;
        let is_right_neighbor = |c: char| {
            is_kana_neighbor(c)
                || matches!(
                    c,
                    '。' | '、'
                        | '！'
                        | '？'
                        | '（'
                        | '）'
                        | '「'
                        | '」'
                        | '・'
                        | '\u{301C}'
                        | '：'
                        | '；'
                )
        };
        let pure_vowel_of = |atom: &Atom| -> Option<char> {
            match atom.keys.as_deref() {
                Some("a") if atom.text == "あ" => Some('a'),
                Some("i") if atom.text == "い" => Some('i'),
                Some("u") if atom.text == "う" => Some('u'),
                Some("e") if atom.text == "え" => Some('e'),
                Some("o") if atom.text == "お" => Some('o'),
                _ => None,
            }
        };

        let mut out = Vec::new();
        let mut pos = 0usize;
        for (idx, atom) in self.atoms.iter().enumerate() {
            let len = atom.text.chars().count();
            let end = pos + len;
            if atom.stray_romaji
                && len == 1
                && pos > range.start
                && end < range.end
                && idx > 0
                && idx + 1 < self.atoms.len()
            {
                let prev = &self.atoms[idx - 1];
                let next = &self.atoms[idx + 1];
                let prev_c = prev.text.chars().next_back();
                let next_c = next.text.chars().next();
                if prev_c.is_some_and(is_kana_neighbor) && next_c.is_some_and(is_right_neighbor) {
                    if let Some(ch) = atom.text.chars().next() {
                        let prev_key = prev
                            .keys
                            .as_deref()
                            .and_then(|k| k.chars().next_back())
                            .filter(|c| c.is_ascii_alphabetic());
                        let next_key = next
                            .keys
                            .as_deref()
                            .and_then(|k| k.chars().next())
                            .filter(|c| c.is_ascii_alphabetic());
                        let prev_pure_vowel = if pos > range.start {
                            pure_vowel_of(prev)
                        } else {
                            None
                        };
                        let allow_deletion = next_c.is_some_and(is_kana_neighbor);
                        if allow_deletion || prev_pure_vowel.is_some() {
                            out.push(StrayRomaji {
                                local_idx: pos - range.start,
                                ch,
                                prev_key,
                                next_key,
                                prev_pure_vowel,
                                allow_deletion,
                            });
                        }
                    }
                }
            } else if atom.trailing_vc_romaji
                && len == 1
                && range.len() >= 4
                && pos >= range.start + 2
                && end == range.end
                && idx >= 2
                && idx + 1 == self.atoms.len()
            {
                let prev = &self.atoms[idx - 1];
                let prev2 = &self.atoms[idx - 2];
                if let (Some(ch), Some(vowel)) = (atom.text.chars().next(), pure_vowel_of(prev)) {
                    if prev2.text.chars().next_back().is_some_and(is_kana_neighbor) {
                        out.push(StrayRomaji {
                            local_idx: pos - range.start,
                            ch,
                            prev_key: Some(vowel),
                            next_key: None,
                            prev_pure_vowel: Some(vowel),
                            allow_deletion: false,
                        });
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
}
