//! The romaji table (contract section 4.3) and the reverse direction, from
//! kana back to a romaji spelling.
//!
//! The table in [`table`] was written for this project from the general Hepburn
//! and Kunrei spelling conventions; it is not derived from another input
//! method's data file. The incremental composition that uses it is in
//! [`crate::composer`].

mod table;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};

use table::TABLE;

/// Lookup structures built once per engine from [`TABLE`].
#[derive(Debug)]
pub struct RomajiTable {
    exact: HashMap<&'static str, &'static str>,
    /// Every proper prefix of every key.
    prefixes: HashSet<&'static str>,
    /// Length in ASCII bytes of the longest proper prefix in `prefixes`.
    max_prefix_len: usize,
    /// Every character that appears in a key.
    alphabet: HashSet<char>,
    /// What a key produces, back to the first key that produces it.
    spelling: HashMap<&'static str, &'static str>,
}

impl RomajiTable {
    pub fn new() -> RomajiTable {
        let mut exact = HashMap::with_capacity(TABLE.len());
        let mut prefixes = HashSet::new();
        let mut max_prefix_len = 0usize;
        let mut alphabet = HashSet::new();
        let mut spelling = HashMap::with_capacity(TABLE.len());
        for &(romaji, kana) in TABLE {
            exact.insert(romaji, kana);
            spelling.entry(kana).or_insert(romaji);
            for (offset, c) in romaji.char_indices() {
                alphabet.insert(c);
                if offset > 0 {
                    if let Some(prefix) = romaji.get(..offset) {
                        prefixes.insert(prefix);
                        max_prefix_len = max_prefix_len.max(prefix.len());
                    }
                }
            }
        }
        RomajiTable {
            exact,
            prefixes,
            max_prefix_len,
            alphabet,
            spelling,
        }
    }

    /// The kana for a complete spelling.
    pub fn lookup(&self, romaji: &str) -> Option<&'static str> {
        self.exact.get(romaji).copied()
    }

    /// True when more keystrokes could still complete `romaji` into a
    /// spelling of the table.
    pub fn is_prefix(&self, romaji: &str) -> bool {
        self.prefixes.contains(romaji)
    }

    /// Length in bytes of the longest proper prefix in the table (ASCII only).
    pub(crate) fn max_prefix_len(&self) -> usize {
        self.max_prefix_len
    }

    /// True when `c` takes part in romaji spellings (lowercase letters used
    /// by the table, the symbols of section 4.3, `'`). Everything else is
    /// kept literally.
    pub fn handles(&self, c: char) -> bool {
        self.alphabet.contains(&c)
    }

    /// True when `c` may start a composition from the idle state: an ASCII
    /// letter, an ASCII digit, or a symbol that the table converts on its
    /// own. The apostrophe only has a meaning after `n`, so it does not
    /// qualify.
    pub fn can_start(&self, c: char) -> bool {
        if c.is_ascii_alphanumeric() {
            return true;
        }
        let mut buffer = [0u8; 4];
        let text: &str = c.encode_utf8(&mut buffer);
        self.exact.contains_key(text)
    }

    /// The spelling of the kana unit that starts `chars`: two characters
    /// when they form a unit of the table (きょ), otherwise one. Returns the
    /// spelling and the number of characters it covers.
    fn unit_spelling(&self, chars: &[char]) -> Option<(&'static str, usize)> {
        let mut buffer = String::with_capacity(8);
        for len in [2usize, 1] {
            let Some(unit) = chars.get(..len) else {
                continue;
            };
            buffer.clear();
            buffer.extend(unit.iter());
            if let Some(spelling) = self.spelling.get(buffer.as_str()) {
                return Some((spelling, len));
            }
        }
        None
    }

    /// Writes a romaji spelling of `text` (contract section 4.2: the
    /// alphanumeric form of a reading whose keystrokes are not known).
    ///
    /// Kana and the punctuation of the table become the first spelling the
    /// table has for them. っ before a consonant doubles that consonant. ん
    /// is `n`, or `nn` where a single `n` would join the next spelling.
    /// Characters the table does not produce are kept.
    pub fn romanize(&self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut index = 0;
        while let Some(&c) = chars.get(index) {
            let rest = chars.get(index + 1..).unwrap_or(&[]);
            if c == 'っ' {
                let doubled = self
                    .unit_spelling(rest)
                    .and_then(|(spelling, _)| spelling.chars().next())
                    .filter(|&first| is_consonant(first) && first != 'n');
                match doubled {
                    Some(first) => out.push(first),
                    None => out.push_str("xtu"),
                }
                index += 1;
            } else if c == 'ん' {
                let next = match self.unit_spelling(rest) {
                    Some((spelling, _)) => spelling.chars().next(),
                    None => rest.first().copied(),
                };
                let joins = matches!(next, Some('a' | 'i' | 'u' | 'e' | 'o' | 'y' | 'n' | '\''));
                out.push_str(if joins { "nn" } else { "n" });
                index += 1;
            } else if let Some((spelling, len)) =
                self.unit_spelling(chars.get(index..).unwrap_or(&[]))
            {
                out.push_str(spelling);
                index += len;
            } else {
                out.push(c);
                index += 1;
            }
        }
        out
    }
}

impl Default for RomajiTable {
    fn default() -> RomajiTable {
        RomajiTable::new()
    }
}

/// True for a lowercase ASCII letter that is not a vowel.
pub(crate) fn is_consonant(c: char) -> bool {
    c.is_ascii_lowercase() && !matches!(c, 'a' | 'i' | 'u' | 'e' | 'o')
}
