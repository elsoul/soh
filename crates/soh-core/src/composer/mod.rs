//! The text being composed: incremental romaji-to-kana with a caret
//! (contract sections 4.1 and 4.3), and the record of which keystrokes
//! produced which part of the reading (section 4.2).

mod atom;
mod n_omission;
mod reading;
#[cfg(test)]
mod tests;

use crate::romaji::{is_consonant, RomajiTable};
use crate::text::{is_kana, utf16_len, LONG_VOWEL_MARK};

pub use atom::Atom;
use atom::{take_first_unit, take_last_unit};
pub(crate) use n_omission::{apply_n_omission_sites, has_lexical_anchor_at_site, NOmissionSite};
pub use reading::Reading;
pub(crate) use reading::StrayRomaji;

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
