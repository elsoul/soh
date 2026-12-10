//! The text being composed: incremental romaji-to-kana with a caret
//! (contract sections 4.1 and 4.3), and the record of which keystrokes
//! produced which part of the reading (section 4.2).

use std::ops::Range;

use crate::romaji::{is_consonant, RomajiTable};
use crate::text::{is_kana, utf16_len, LONG_VOWEL_MARK};

/// What one spelling produced: a kana unit (か, きょ, っ), a symbol, or a
/// character that was kept as typed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Atom {
    text: String,
    /// The keystrokes that produced `text`. `None` when that is no longer
    /// known: the unit was split by the caret or by a deletion, or the text
    /// did not come from keystrokes.
    keys: Option<String>,
    /// True only when this atom is a single lowercase ASCII consonant that
    /// was ejected mid-composition by [`Composer::settle_first`] in
    /// non-literal Hiragana mode because it could not combine with the
    /// following romaji keystroke.
    stray_romaji: bool,
    /// True only when this atom is a single trailing lowercase ASCII consonant
    /// settled at end-of-composition by [`Composer::finish`] immediately after
    /// a standalone single-vowel Hiragana keystroke (`a`/`i`/`u`/`e`/`o`) in a
    /// clause of `>= 3` settled atoms (candidate V-C transposition such as
    /// `...natteimasuak` -> `...なっていますあk` -> `...なっていますか`).
    trailing_vc_romaji: bool,
}

impl Atom {
    fn typed(text: &str, keys: &str) -> Atom {
        Atom {
            text: text.to_owned(),
            keys: Some(keys.to_owned()),
            stray_romaji: false,
            trailing_vc_romaji: false,
        }
    }

    fn literal(c: char) -> Atom {
        let text = String::from(c);
        Atom {
            keys: Some(text.clone()),
            text,
            stray_romaji: false,
            trailing_vc_romaji: false,
        }
    }

    fn stray_romaji(c: char) -> Atom {
        let text = String::from(c);
        Atom {
            keys: Some(text.clone()),
            text,
            stray_romaji: true,
            trailing_vc_romaji: false,
        }
    }

    fn trailing_vc_romaji(c: char) -> Atom {
        let text = String::from(c);
        Atom {
            keys: Some(text.clone()),
            text,
            stray_romaji: false,
            trailing_vc_romaji: true,
        }
    }

    fn untyped(c: char) -> Atom {
        Atom {
            text: String::from(c),
            keys: None,
            stray_romaji: false,
            trailing_vc_romaji: false,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// Takes the last scalar value off `atoms` as an atom of its own. A unit of
/// one scalar value keeps its keystroke record; a longer unit (きょ) is cut,
/// and neither part corresponds to the keystrokes any more.
fn take_last_unit(atoms: &mut Vec<Atom>) -> Option<Atom> {
    let last = atoms.last_mut()?;
    let c = last.text.pop()?;
    if last.text.is_empty() {
        let popped = atoms.pop();
        let keys = popped.as_ref().and_then(|atom| atom.keys.clone());
        let stray_romaji = popped.as_ref().is_some_and(|atom| atom.stray_romaji);
        let trailing_vc_romaji = popped.is_some_and(|atom| atom.trailing_vc_romaji);
        Some(Atom {
            text: String::from(c),
            keys,
            stray_romaji,
            trailing_vc_romaji,
        })
    } else {
        last.keys = None;
        last.stray_romaji = false;
        last.trailing_vc_romaji = false;
        Some(Atom::untyped(c))
    }
}

/// Takes the first scalar value off `atoms`, like [`take_last_unit`].
fn take_first_unit(atoms: &mut Vec<Atom>) -> Option<Atom> {
    let first = atoms.first_mut()?;
    let c = first.text.chars().next()?;
    first.text.drain(..c.len_utf8());
    if first.text.is_empty() {
        let removed = atoms.remove(0);
        Some(Atom {
            text: String::from(c),
            keys: removed.keys,
            stray_romaji: removed.stray_romaji,
            trailing_vc_romaji: removed.trailing_vc_romaji,
        })
    } else {
        first.keys = None;
        first.stray_romaji = false;
        first.trailing_vc_romaji = false;
        Some(Atom::untyped(c))
    }
}

/// The composition: settled text before the caret, the romaji keystrokes
/// that have not formed a kana yet, and settled text after the caret.
///
/// What the user sees is `before + pending + after`, with the caret after
/// `pending` (`kan` shows as かn). No keystroke is ever dropped: a spelling
/// that cannot become kana stays as the typed characters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Composer {
    before: Vec<Atom>,
    /// ASCII only: every character satisfies [`RomajiTable::handles`].
    pending: String,
    after: Vec<Atom>,
    /// Set by an uppercase letter: from then on every character is kept as
    /// typed, until the composition ends.
    literal: bool,
}

impl Composer {
    pub fn new() -> Composer {
        Composer::default()
    }

    pub fn is_empty(&self) -> bool {
        self.before.is_empty() && self.pending.is_empty() && self.after.is_empty()
    }

    /// The keystrokes right before the caret that have not formed a kana.
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Appends the displayed text to `out`.
    pub fn write_display(&self, out: &mut String) {
        for atom in &self.before {
            out.push_str(&atom.text);
        }
        out.push_str(&self.pending);
        for atom in &self.after {
            out.push_str(&atom.text);
        }
    }

    /// The caret position in UTF-16 code units of the displayed text.
    pub fn caret_utf16(&self) -> u32 {
        let mut units = utf16_len(&self.pending);
        for atom in &self.before {
            units = units.saturating_add(utf16_len(&atom.text));
        }
        units
    }

    /// Empties the composition and ends the as-typed mode.
    pub fn clear(&mut self) {
        self.before.clear();
        self.pending.clear();
        self.after.clear();
        self.literal = false;
    }

    /// Inserts one typed character at the caret.
    pub fn insert(&mut self, c: char, table: &RomajiTable) {
        if c.is_ascii_uppercase() {
            self.literal = true;
        }
        if !self.literal && table.handles(c) {
            if self.pending.is_empty() {
                self.reclaim_pending(table);
            }
            self.pending.push(c);
            self.resolve(table);
        } else {
            // Uppercase letters and everything after one, digits, other
            // symbols and non-ASCII text never become kana. They end the
            // pending spelling and are kept as typed.
            self.finish();
            if c.is_ascii_digit() {
                self.restore_separator_between_digits();
            }
            self.before.push(Atom::literal(c));
        }
    }

    /// Pulls the longest trailing ASCII lowercase romaji prefix (or `tc`)
    /// immediately before the caret back into `pending` so the incoming
    /// character can recombine with it (contract section 4.3).
    fn reclaim_pending(&mut self, table: &RomajiTable) {
        let max_len = table.max_prefix_len().max(2).min(self.before.len());
        let mut avail = 0usize;
        while avail < max_len {
            let atom = &self.before[self.before.len() - 1 - avail];
            if atom.text.len() == 1 && atom.text.as_bytes()[0].is_ascii_lowercase() {
                avail += 1;
            } else {
                break;
            }
        }
        if avail == 0 {
            return;
        }
        let start = self.before.len() - avail;
        let mut suffix = String::with_capacity(avail);
        for atom in &self.before[start..] {
            suffix.push_str(&atom.text);
        }
        for drop in 0..avail {
            let candidate = &suffix[drop..];
            if table.is_prefix(candidate) || candidate == "tc" {
                let len = avail - drop;
                self.before.truncate(self.before.len() - len);
                self.pending.push_str(candidate);
                return;
            }
        }
    }

    /// Called when a digit is about to be inserted. A `.`, `,`, `:`, `/` or
    /// `-` that was typed right after a digit was shown as the Japanese
    /// symbol; now that a digit follows it, it goes back to the typed
    /// character (`3.` shows 3。 and `3.5` shows 3.5; contract section 4.3).
    fn restore_separator_between_digits(&mut self) {
        let [.., digit, separator] = self.before.as_mut_slice() else {
            return;
        };
        if !(digit.text.len() == 1 && digit.text.chars().all(|c| c.is_ascii_digit())) {
            return;
        }
        let Some(keys) = separator.keys.as_deref() else {
            return;
        };
        if matches!(keys, "." | "," | ":" | "/" | "-") && separator.text != keys {
            separator.text = keys.to_owned();
        }
    }

    /// Removes the scalar value before the caret. Returns false when there
    /// was nothing to remove. Does not settle the pending spelling: what is
    /// left of it joins the next keystroke.
    pub fn delete_backward(&mut self) -> bool {
        self.pending.pop().is_some() || take_last_unit(&mut self.before).is_some()
    }

    /// Removes the scalar value after the caret. Returns false when there
    /// was nothing to remove. Does not settle the pending spelling.
    pub fn delete_forward(&mut self) -> bool {
        take_first_unit(&mut self.after).is_some()
    }

    /// Settles the pending keystrokes without waiting for more input
    /// (contract section 4.3): a leading `n` becomes ん, everything else
    /// stays as typed. A settled ん never rejoins later keystrokes; a
    /// dangling ASCII lowercase prefix before the caret recombines when
    /// another romaji key arrives in non-literal mode.
    pub fn finish(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        if pending.len() == 1 && !self.literal && self.after.is_empty() && self.before.len() >= 3 {
            let ch = pending.as_bytes()[0] as char;
            if is_consonant(ch) && ch != 'n' {
                let prev_is_pure_vowel = self
                    .before
                    .last()
                    .and_then(|a| a.keys.as_deref())
                    .is_some_and(|k| matches!(k, "a" | "i" | "u" | "e" | "o"));
                let prev2_is_kana = self.before[self.before.len() - 2]
                    .text
                    .chars()
                    .next_back()
                    .is_some_and(|c| is_kana(c) || c == LONG_VOWEL_MARK);
                if prev_is_pure_vowel && prev2_is_kana {
                    self.before.push(Atom::trailing_vc_romaji(ch));
                    return;
                }
            }
        }
        let mut keys = pending.chars();
        if pending.starts_with('n') {
            keys.next();
            self.before.push(Atom::typed("ん", "n"));
        }
        for c in keys {
            self.before.push(Atom::literal(c));
        }
    }

    /// Settles the pending spelling and moves the caret one scalar value to
    /// the left. At the start it does not move.
    pub fn move_left(&mut self) {
        self.finish();
        if let Some(unit) = take_last_unit(&mut self.before) {
            self.after.insert(0, unit);
        }
    }

    /// Settles the pending spelling and moves the caret one scalar value to
    /// the right. At the end it does not move.
    pub fn move_right(&mut self) {
        self.finish();
        if let Some(unit) = take_first_unit(&mut self.after) {
            self.before.push(unit);
        }
    }

    /// Settles the pending spelling and moves the caret to the start.
    pub fn move_home(&mut self) {
        self.finish();
        let mut all = std::mem::take(&mut self.before);
        all.append(&mut self.after);
        self.after = all;
    }

    /// Settles the pending spelling and moves the caret to the end.
    pub fn move_end(&mut self) {
        self.finish();
        self.before.append(&mut self.after);
    }

    /// Settles the pending spelling and returns the whole text with its
    /// keystroke record. The composition is left as it is.
    pub fn reading(&mut self) -> Reading {
        self.finish();
        let mut atoms = self.before.clone();
        atoms.extend(self.after.iter().cloned());
        Reading::from_atoms(atoms)
    }

    /// Replaces the text with `reading` and puts the caret at its end. The
    /// as-typed mode is kept: the composition is still the same one.
    pub fn restore(&mut self, reading: &Reading) {
        self.before = reading.atoms.clone();
        self.pending.clear();
        self.after.clear();
    }

    fn resolve(&mut self, table: &RomajiTable) {
        while !self.pending.is_empty() {
            if let Some(kana) = table.lookup(&self.pending) {
                self.before.push(Atom::typed(kana, &self.pending));
                self.pending.clear();
                return;
            }
            if table.is_prefix(&self.pending) || self.pending == "tc" {
                // `tc` waits for the `h` of the Hepburn sokuon `tch`.
                return;
            }
            if self.pending.starts_with("tch") {
                // `matcha` is まっちゃ: the `t` is the sokuon of `ch`.
                self.before.push(Atom::typed("っ", "t"));
                self.pending.drain(..1);
                continue;
            }
            // The pending keystrokes can no longer form one spelling. Settle
            // the first one and try again with the rest.
            self.settle_first();
        }
    }

    /// Moves the first pending keystroke to the settled text:
    /// - `n` that did not start `na`..`nyo`, `nn` or `n'` is ん;
    /// - a consonant followed by the same consonant is the sokuon っ;
    /// - anything else is kept as the typed character.
    fn settle_first(&mut self) {
        let mut rest = self.pending.chars();
        let Some(first) = rest.next() else {
            return;
        };
        let next = rest.next();
        let mut key = [0u8; 4];
        let key: &str = first.encode_utf8(&mut key);
        let atom = if first == 'n' {
            Atom::typed("ん", key)
        } else if is_consonant(first) && next == Some(first) {
            Atom::typed("っ", key)
        } else if is_consonant(first) {
            Atom::stray_romaji(first)
        } else {
            Atom::literal(first)
        };
        self.before.push(atom);
        self.pending.drain(..first.len_utf8());
    }
}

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
    atoms: Vec<Atom>,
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
}

impl Reading {
    fn from_atoms(atoms: Vec<Atom>) -> Reading {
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
        let mut offsets: Vec<usize> = text.char_indices().map(|(offset, _)| offset).collect();
        offsets.push(text.len());
        Reading {
            atoms,
            text,
            offsets,
            has_stray_romaji,
            has_trailing_vc_romaji,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(keys: &str) -> (Composer, RomajiTable) {
        let table = RomajiTable::new();
        let mut composer = Composer::new();
        for c in keys.chars() {
            composer.insert(c, &table);
        }
        (composer, table)
    }

    fn display(composer: &Composer) -> String {
        let mut out = String::new();
        composer.write_display(&mut out);
        out
    }

    #[test]
    fn the_keystroke_record_follows_the_units() {
        let (mut composer, table) = typed("kyouhasinbunnwokitteyomu");
        let reading = composer.reading();
        assert_eq!(reading.text(), "きょうはしんぶんをきってよむ");
        assert_eq!(reading.len(), 14);
        // The whole reading: exactly what was typed, not a respelling.
        assert_eq!(reading.spelling(0..14, &table), "kyouhasinbunnwokitteyomu");
        // きょう | は
        assert_eq!(reading.spelling(0..3, &table), "kyou");
        assert_eq!(reading.spelling(3..4, &table), "ha");
        // A range that cuts きょ in the middle spells the cut part from the
        // kana and keeps the keystrokes of the complete units.
        assert_eq!(reading.spelling(0..1, &table), "ki");
        assert_eq!(reading.spelling(1..4, &table), "xyouha");
        assert_eq!(reading.slice(1..4), "ょうは");
        assert_eq!(reading.slice(3..99), "");
    }

    #[test]
    fn deleting_part_of_a_unit_drops_its_record_only() {
        let (mut composer, table) = typed("sikyo");
        assert_eq!(display(&composer), "しきょ");
        assert!(composer.delete_backward());
        assert_eq!(display(&composer), "しき");
        let reading = composer.reading();
        // し keeps `si`; き lost `kyo` and is spelled from the kana.
        assert_eq!(reading.spelling(0..2, &table), "siki");
    }

    #[test]
    fn a_pending_spelling_survives_backspace_and_joins_the_next_key() {
        let (mut composer, table) = typed("ky");
        assert!(composer.delete_backward());
        composer.insert('a', &table);
        assert_eq!(display(&composer), "か");
        assert_eq!(composer.reading().spelling(0..1, &table), "ka");
    }

    #[test]
    fn the_caret_moves_by_scalar_values_and_settles_the_spelling() {
        let (mut composer, table) = typed("kyoun");
        assert_eq!(display(&composer), "きょうn");
        assert_eq!(composer.caret_utf16(), 4);
        composer.move_left();
        assert_eq!(display(&composer), "きょうん");
        assert_eq!(composer.caret_utf16(), 3);
        composer.move_home();
        assert_eq!(composer.caret_utf16(), 0);
        composer.move_left();
        assert_eq!(composer.caret_utf16(), 0);
        composer.move_right();
        assert_eq!(composer.caret_utf16(), 1);
        // Typing between き and ょ.
        composer.insert('a', &table);
        assert_eq!(display(&composer), "きあょうん");
        assert_eq!(composer.caret_utf16(), 2);
        assert!(composer.delete_forward());
        assert_eq!(display(&composer), "きあうん");
        composer.move_end();
        assert_eq!(composer.caret_utf16(), 4);
        composer.move_right();
        assert_eq!(composer.caret_utf16(), 4);
        assert!(!composer.delete_forward());
        // き was cut out of きょ, so it is spelled from the kana.
        let reading = composer.reading();
        assert_eq!(reading.spelling(0..4, &table), "kiaun");
    }

    #[test]
    fn an_uppercase_letter_keeps_everything_after_it_as_typed() {
        let (mut composer, table) = typed("kanMac1.a");
        assert_eq!(display(&composer), "かんMac1.a");
        let reading = composer.reading();
        assert_eq!(reading.spelling(0..reading.len(), &table), "kanMac1.a");
        composer.clear();
        composer.insert('a', &table);
        assert_eq!(display(&composer), "あ");
    }

    #[test]
    fn finish_turns_a_leading_n_into_the_kana_and_keeps_the_rest() {
        for (keys, shown, finished) in [
            ("hon", "ほn", "ほん"),
            ("ny", "ny", "んy"),
            ("k", "k", "k"),
            ("kitt", "きっt", "きっt"),
            ("xt", "xt", "xt"),
        ] {
            let (mut composer, _) = typed(keys);
            assert_eq!(display(&composer), shown);
            composer.finish();
            assert_eq!(display(&composer), finished, "{keys}");
            assert_eq!(composer.pending(), "");
        }
    }

    #[test]
    fn the_hepburn_sokuon_tch() {
        for (keys, shown) in [
            ("matcha", "まっちゃ"),
            ("tchi", "っち"),
            ("matc", "まtc"),
            ("match", "まっch"),
            ("tcya", "tちゃ"),
            ("kitte", "きって"),
            ("kitt", "きっt"),
        ] {
            let (composer, _) = typed(keys);
            assert_eq!(display(&composer), shown, "{keys}");
        }
        let (mut composer, table) = typed("matcha");
        assert_eq!(composer.reading().spelling(0..4, &table), "matcha");
    }

    #[test]
    fn a_separator_between_digits_goes_back_to_the_typed_character() {
        for (keys, shown) in [
            ("3.", "3。"),
            ("3.5", "3.5"),
            ("1,000", "1,000"),
            ("1,000,000", "1,000,000"),
            ("10:30", "10:30"),
            ("3-5", "3-5"),
            ("1/2", "1/2"),
            // Not after a digit, or no digit after it: the table symbol.
            (".5", "。5"),
            ("a.5", "あ。5"),
            ("3.a", "3。あ"),
            ("3..5", "3。。5"),
            ("3!5", "3！5"),
            ("3~5", "3\u{301C}5"),
        ] {
            let (composer, _) = typed(keys);
            assert_eq!(display(&composer), shown, "{keys}");
        }
        let (mut composer, table) = typed("3.5");
        assert_eq!(composer.reading().spelling(0..3, &table), "3.5");
    }

    #[test]
    fn reading_without_keystrokes_is_spelled_from_the_kana() {
        let table = RomajiTable::new();
        let reading = Reading::untyped("きょうはいしゃ");
        assert_eq!(reading.spelling(0..7, &table), "kyouhaisha");
        assert_eq!(reading.spelling(4..7, &table), "isha");
        assert!(Reading::untyped("").is_empty());
    }

    #[test]
    fn dangling_lowercase_romaji_prefix_recombines_with_next_key() {
        // `ks` + Backspace + `a` -> か (and spelling is `ka`).
        let (mut composer, table) = typed("ks");
        assert!(composer.delete_backward());
        assert_eq!(display(&composer), "k");
        assert_eq!(composer.pending(), "");
        composer.insert('a', &table);
        assert_eq!(display(&composer), "か");
        assert_eq!(composer.reading().spelling(0..1, &table), "ka");

        // `ks` + `a` WITHOUT Backspace still produces `kさ` because pending is "s".
        let (mut composer, table) = typed("ks");
        composer.insert('a', &table);
        assert_eq!(display(&composer), "kさ");

        // `k` + Right + `a` -> か.
        let (mut composer, table) = typed("k");
        composer.move_right();
        composer.insert('a', &table);
        assert_eq!(display(&composer), "か");
        assert_eq!(composer.reading().spelling(0..1, &table), "ka");

        // `kitt` + Left + Right + `e` -> きって (and spelling is `kitte`).
        let (mut composer, table) = typed("kitt");
        composer.move_left();
        composer.move_right();
        composer.insert('e', &table);
        assert_eq!(display(&composer), "きって");
        assert_eq!(composer.reading().spelling(0..3, &table), "kitte");

        // `sh` + Left + Right + `a` -> しゃ (longest prefix len 2, spelling `sha`).
        let (mut composer, table) = typed("sh");
        composer.move_left();
        composer.move_right();
        composer.insert('a', &table);
        assert_eq!(display(&composer), "しゃ");
        assert_eq!(composer.reading().spelling(0..2, &table), "sha");

        // `xts` + Right + `u` -> っ (longest prefix len 3, spelling `xtsu`).
        let (mut composer, table) = typed("xts");
        composer.move_right();
        composer.insert('u', &table);
        assert_eq!(display(&composer), "っ");
        assert_eq!(composer.reading().spelling(0..1, &table), "xtsu");

        // `matc` + Right + `h` + `a` -> まっちゃ (`tc` Hepburn sokuon prefix).
        let (mut composer, table) = typed("matc");
        composer.move_right();
        composer.insert('h', &table);
        assert_eq!(display(&composer), "まっch");
        composer.insert('a', &table);
        assert_eq!(display(&composer), "まっちゃ");
        assert_eq!(composer.reading().spelling(0..4, &table), "matcha");

        // `ny` + Left + End + `a` -> んや (`ん` stays settled, `y` recombines).
        let (mut composer, table) = typed("ny");
        composer.move_left();
        composer.move_end();
        composer.insert('a', &table);
        assert_eq!(display(&composer), "んや");

        // `k` + Space (reading) + Escape (restore) + `a` -> か.
        let (mut composer, table) = typed("k");
        let reading = composer.reading();
        composer.restore(&reading);
        composer.insert('a', &table);
        assert_eq!(display(&composer), "か");
        assert_eq!(composer.reading().spelling(0..1, &table), "ka");

        // `xk` + Right + `a` -> xか (only `k` is pulled; `xk` is not a prefix).
        let (mut composer, table) = typed("xk");
        composer.move_right();
        composer.insert('a', &table);
        assert_eq!(display(&composer), "xか");
        assert_eq!(composer.reading().spelling(0..2, &table), "xka");

        // `kan` + Right + `a` -> かんあ (settled `ん` never rejoins).
        let (mut composer, table) = typed("kan");
        composer.move_right();
        composer.insert('a', &table);
        assert_eq!(display(&composer), "かんあ");

        // `aM` + Backspace + `ka` -> あka (literal mode preserved).
        let (mut composer, table) = typed("aM");
        assert!(composer.delete_backward());
        composer.insert('k', &table);
        composer.insert('a', &table);
        assert_eq!(display(&composer), "あka");

        // `k@` + `a` -> k@あ (symbol breaks suffix).
        let (mut composer, table) = typed("k@");
        composer.insert('a', &table);
        assert_eq!(display(&composer), "k@あ");

        // `k` + Right + `-` -> kー (non-combining table symbol settles `k` back).
        let (mut composer, table) = typed("k");
        composer.move_right();
        composer.insert('-', &table);
        assert_eq!(display(&composer), "kー");
    }

    #[test]
    fn stray_romaji_provenance_tracks_isolated_hiragana_consonants_only() {
        // Flanked isolated stray consonant `s` in `tatoebaskonoyouni`.
        let (mut c, _t) = typed("tatoebaskonoyouni");
        let r = c.reading();
        assert_eq!(r.text(), "たとえばsこのように");
        assert!(r.has_stray_romaji());
        assert!(r.has_stray_romaji_in(0..5));
        assert!(!r.has_stray_romaji_in(5..r.len()));
        let strays = r.stray_romaji_in(0..r.len());
        assert_eq!(strays.len(), 1);
        assert_eq!(strays[0].local_idx, 4);
        assert_eq!(strays[0].ch, 's');
        assert_eq!(strays[0].prev_key, Some('a'));
        assert_eq!(strays[0].next_key, Some('k'));

        // Sub-range starting right at `s` excludes it (no left kana inside range).
        assert!(r.stray_romaji_in(4..r.len()).is_empty());

        // Normal clean kana: O(1) guard is false.
        let (mut c, _t) = typed("tatoebakonoyouni");
        let r = c.reading();
        assert!(!r.has_stray_romaji());
        assert!(r.stray_romaji_in(0..r.len()).is_empty());

        // Leading consonant (`p値`, `c言語`, `jキー`) is excluded (pos 0).
        let (mut c, _t) = typed("jki-woosu");
        let r = c.reading();
        assert!(r.stray_romaji_in(0..r.len()).is_empty());

        // Trailing consonant settled by finish() is excluded.
        let (mut c, _t) = typed("tatoebas");
        let r = c.reading();
        assert!(!r.has_stray_romaji());
        assert!(r.stray_romaji_in(0..r.len()).is_empty());

        // Multi-letter ASCII sequences (`pdf`, `js`) are excluded.
        let (mut c, _t) = typed("korehapdffairu");
        let r = c.reading();
        assert!(r.stray_romaji_in(0..r.len()).is_empty());

        // Uppercase Shift literal mode is excluded.
        let (mut c, _t) = typed("konoSsaizu");
        let r = c.reading();
        assert!(!r.has_stray_romaji());
        assert!(r.stray_romaji_in(0..r.len()).is_empty());

        // Reconversion / untyped readings are excluded.
        let r = Reading::untyped("たとえばsこのように");
        assert!(!r.has_stray_romaji());
        assert!(r.stray_romaji_in(0..r.len()).is_empty());

        // Reclaiming pending consonant after Backspace clears stray flag.
        let (mut c, t) = typed("tatoebask");
        assert!(c.delete_backward());
        c.insert('a', &t);
        let r = c.reading();
        assert_eq!(r.text(), "たとえばさ");
        assert!(!r.has_stray_romaji());

        // Pre-punctuation V-C transposition (`...natteimasuak?` -> `...なっていますあk？`).
        let (mut c, _t) = typed("kochirasaikaikanouninatteimasuak?");
        let r = c.reading();
        assert_eq!(r.text(), "こちらさいかいかのうになっていますあk？");
        let strays = r.stray_romaji_in(0..r.len());
        assert_eq!(strays.len(), 1);
        assert_eq!(strays[0].ch, 'k');
        assert_eq!(strays[0].prev_pure_vowel, Some('a'));
        assert!(!strays[0].allow_deletion);

        // Clause-final V-C transposition (`...natteimasuak` -> `...なっていますあk`).
        let (mut c, t) = typed("kochirasaikaikanouninatteimasuak");
        let r = c.reading();
        assert_eq!(r.text(), "こちらさいかいかのうになっていますあk");
        assert!(!r.has_stray_romaji());
        assert!(r.has_recoverable_stray_romaji());
        let strays = r.stray_romaji_in(0..r.len());
        assert_eq!(strays.len(), 1);
        assert_eq!(strays[0].ch, 'k');
        assert_eq!(strays[0].prev_pure_vowel, Some('a'));
        assert!(!strays[0].allow_deletion);
        // Escape restore + typing `a` still reclaims `k` into `か` without loss.
        c.restore(&r);
        c.insert('a', &t);
        assert_eq!(c.reading().text(), "こちらさいかいかのうになっていますあか");
    }
}
