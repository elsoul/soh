//! The romaji table (contract section 4.3) and the reverse direction, from
//! kana back to a romaji spelling.
//!
//! The table below was written for this project from the general Hepburn and
//! Kunrei spelling conventions; it is not derived from another input method's
//! data file. The incremental composition that uses it is in
//! [`crate::composer`].

use std::collections::{HashMap, HashSet};

/// Romaji spellings and what they produce. No key is a proper prefix of
/// another key, so a spelling converts as soon as it is complete (checked by
/// a unit test). A lone `n` is not in the table: see
/// [`crate::composer::Composer`].
///
/// When several spellings produce the same kana, the first row is the one
/// [`RomajiTable::romanize`] writes.
const TABLE: &[(&str, &str)] = &[
    // Vowels.
    ("a", "あ"),
    ("i", "い"),
    ("u", "う"),
    ("e", "え"),
    ("o", "お"),
    // K / G.
    ("ka", "か"),
    ("ki", "き"),
    ("ku", "く"),
    ("ke", "け"),
    ("ko", "こ"),
    ("kya", "きゃ"),
    ("kyi", "きぃ"),
    ("kyu", "きゅ"),
    ("kye", "きぇ"),
    ("kyo", "きょ"),
    ("ga", "が"),
    ("gi", "ぎ"),
    ("gu", "ぐ"),
    ("ge", "げ"),
    ("go", "ご"),
    ("gya", "ぎゃ"),
    ("gyi", "ぎぃ"),
    ("gyu", "ぎゅ"),
    ("gye", "ぎぇ"),
    ("gyo", "ぎょ"),
    // S / Z / J.
    ("sa", "さ"),
    ("shi", "し"),
    ("si", "し"),
    ("su", "す"),
    ("se", "せ"),
    ("so", "そ"),
    ("sha", "しゃ"),
    ("sya", "しゃ"),
    ("syi", "しぃ"),
    ("shu", "しゅ"),
    ("syu", "しゅ"),
    ("she", "しぇ"),
    ("sye", "しぇ"),
    ("sho", "しょ"),
    ("syo", "しょ"),
    ("za", "ざ"),
    ("ji", "じ"),
    ("zi", "じ"),
    ("zu", "ず"),
    ("ze", "ぜ"),
    ("zo", "ぞ"),
    ("ja", "じゃ"),
    ("zya", "じゃ"),
    ("zyi", "じぃ"),
    ("ju", "じゅ"),
    ("zyu", "じゅ"),
    ("je", "じぇ"),
    ("zye", "じぇ"),
    ("jo", "じょ"),
    ("zyo", "じょ"),
    ("jya", "じゃ"),
    ("jyi", "じぃ"),
    ("jyu", "じゅ"),
    ("jye", "じぇ"),
    ("jyo", "じょ"),
    // T / D.
    ("ta", "た"),
    ("chi", "ち"),
    ("ti", "ち"),
    ("tsu", "つ"),
    ("tu", "つ"),
    ("te", "て"),
    ("to", "と"),
    ("cha", "ちゃ"),
    ("tya", "ちゃ"),
    ("tyi", "ちぃ"),
    ("chu", "ちゅ"),
    ("tyu", "ちゅ"),
    ("che", "ちぇ"),
    ("tye", "ちぇ"),
    ("cho", "ちょ"),
    ("tyo", "ちょ"),
    ("cya", "ちゃ"),
    ("cyi", "ちぃ"),
    ("cyu", "ちゅ"),
    ("cye", "ちぇ"),
    ("cyo", "ちょ"),
    ("tsa", "つぁ"),
    ("tsi", "つぃ"),
    ("tse", "つぇ"),
    ("tso", "つぉ"),
    ("tha", "てゃ"),
    ("thi", "てぃ"),
    ("thu", "てゅ"),
    ("the", "てぇ"),
    ("tho", "てょ"),
    ("da", "だ"),
    ("di", "ぢ"),
    ("du", "づ"),
    ("de", "で"),
    ("do", "ど"),
    ("dya", "ぢゃ"),
    ("dyi", "ぢぃ"),
    ("dyu", "ぢゅ"),
    ("dye", "ぢぇ"),
    ("dyo", "ぢょ"),
    ("dha", "でゃ"),
    ("dhi", "でぃ"),
    ("dhu", "でゅ"),
    ("dhe", "でぇ"),
    ("dho", "でょ"),
    // N. `nn` and `n'` are the explicit spellings of ん.
    ("na", "な"),
    ("ni", "に"),
    ("nu", "ぬ"),
    ("ne", "ね"),
    ("no", "の"),
    ("nya", "にゃ"),
    ("nyi", "にぃ"),
    ("nyu", "にゅ"),
    ("nye", "にぇ"),
    ("nyo", "にょ"),
    ("nn", "ん"),
    ("n'", "ん"),
    // H / F / B / P.
    ("ha", "は"),
    ("hi", "ひ"),
    ("fu", "ふ"),
    ("hu", "ふ"),
    ("he", "へ"),
    ("ho", "ほ"),
    ("hya", "ひゃ"),
    ("hyi", "ひぃ"),
    ("hyu", "ひゅ"),
    ("hye", "ひぇ"),
    ("hyo", "ひょ"),
    ("fa", "ふぁ"),
    ("fi", "ふぃ"),
    ("fe", "ふぇ"),
    ("fo", "ふぉ"),
    ("fya", "ふゃ"),
    ("fyu", "ふゅ"),
    ("fyo", "ふょ"),
    ("ba", "ば"),
    ("bi", "び"),
    ("bu", "ぶ"),
    ("be", "べ"),
    ("bo", "ぼ"),
    ("bya", "びゃ"),
    ("byi", "びぃ"),
    ("byu", "びゅ"),
    ("bye", "びぇ"),
    ("byo", "びょ"),
    ("pa", "ぱ"),
    ("pi", "ぴ"),
    ("pu", "ぷ"),
    ("pe", "ぺ"),
    ("po", "ぽ"),
    ("pya", "ぴゃ"),
    ("pyi", "ぴぃ"),
    ("pyu", "ぴゅ"),
    ("pye", "ぴぇ"),
    ("pyo", "ぴょ"),
    // M / Y / R / W / V.
    ("ma", "ま"),
    ("mi", "み"),
    ("mu", "む"),
    ("me", "め"),
    ("mo", "も"),
    ("mya", "みゃ"),
    ("myi", "みぃ"),
    ("myu", "みゅ"),
    ("mye", "みぇ"),
    ("myo", "みょ"),
    ("ya", "や"),
    ("yu", "ゆ"),
    ("yo", "よ"),
    ("ye", "いぇ"),
    ("ra", "ら"),
    ("ri", "り"),
    ("ru", "る"),
    ("re", "れ"),
    ("ro", "ろ"),
    ("rya", "りゃ"),
    ("ryi", "りぃ"),
    ("ryu", "りゅ"),
    ("rye", "りぇ"),
    ("ryo", "りょ"),
    ("wa", "わ"),
    ("wi", "うぃ"),
    ("we", "うぇ"),
    ("wo", "を"),
    ("va", "ゔぁ"),
    ("vi", "ゔぃ"),
    ("vu", "ゔ"),
    ("ve", "ゔぇ"),
    ("vo", "ゔぉ"),
    // Small kana, prefixed with `x` or `l`.
    ("xa", "ぁ"),
    ("xi", "ぃ"),
    ("xu", "ぅ"),
    ("xe", "ぇ"),
    ("xo", "ぉ"),
    ("xya", "ゃ"),
    ("xyu", "ゅ"),
    ("xyo", "ょ"),
    ("xtu", "っ"),
    ("xtsu", "っ"),
    ("xwa", "ゎ"),
    ("la", "ぁ"),
    ("li", "ぃ"),
    ("lu", "ぅ"),
    ("le", "ぇ"),
    ("lo", "ぉ"),
    ("lya", "ゃ"),
    ("lyu", "ゅ"),
    ("lyo", "ょ"),
    ("ltu", "っ"),
    ("ltsu", "っ"),
    ("lwa", "ゎ"),
    // Long vowel mark, punctuation and symbols (contract section 4.3).
    ("-", "ー"),
    (",", "、"),
    (".", "。"),
    ("!", "！"),
    ("?", "？"),
    ("(", "（"),
    (")", "）"),
    ("[", "「"),
    ("]", "」"),
    ("/", "・"),
    ("~", "\u{301C}"),
    (":", "："),
    (";", "；"),
];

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_key_is_a_proper_prefix_of_another_key() {
        let table = RomajiTable::new();
        for &(romaji, _) in TABLE {
            assert!(
                !table.is_prefix(romaji),
                "a complete spelling must not also be a prefix (table row {romaji:?})"
            );
        }
    }

    #[test]
    fn keys_are_unique_ascii_and_values_are_not_empty() {
        let mut seen = HashSet::new();
        for &(romaji, kana) in TABLE {
            assert!(seen.insert(romaji), "duplicate table row {romaji:?}");
            assert!(romaji.is_ascii() && !romaji.is_empty());
            assert!(!romaji.chars().any(|c| c.is_ascii_uppercase()));
            assert!(!kana.is_empty());
            assert!(
                kana.chars().count() <= 2,
                "unit_spelling looks at two characters"
            );
        }
    }

    #[test]
    fn a_lone_n_waits_for_more_input() {
        let table = RomajiTable::new();
        assert_eq!(table.lookup("n"), None);
        assert!(table.is_prefix("n"));
    }

    #[test]
    fn start_characters() {
        let table = RomajiTable::new();
        for c in [
            'a', 'k', 'q', 'A', 'Z', '0', '9', '-', ',', '.', '!', '?', '(', ')', '[', ']', '/',
            '~', ':', ';',
        ] {
            assert!(table.can_start(c), "{c:?} starts a composition");
        }
        for c in [' ', '\'', '@', '#', '"', '+', '=', '\\', 'あ', '🍣', '１'] {
            assert!(!table.can_start(c), "{c:?} does not start a composition");
        }
    }

    #[test]
    fn the_symbols_of_the_contract_table() {
        let table = RomajiTable::new();
        let rows = [
            (",", "、"),
            (".", "。"),
            ("-", "ー"),
            ("!", "！"),
            ("?", "？"),
            ("(", "（"),
            (")", "）"),
            ("[", "「"),
            ("]", "」"),
            ("/", "・"),
            ("~", "\u{301C}"),
            (":", "："),
            (";", "；"),
        ];
        for (key, symbol) in rows {
            assert_eq!(table.lookup(key), Some(symbol));
        }
    }

    #[test]
    fn romanize_uses_the_first_spelling_of_the_table() {
        let table = RomajiTable::new();
        let cases = [
            ("かんじ", "kanji"),
            ("へにょ", "henyo"),
            ("にほんご", "nihongo"),
            ("しんぶん", "shinbun"),
            ("きって", "kitte"),
            ("ちゃっと", "chatto"),
            ("つづく", "tsuduku"),
            ("ふじ", "fuji"),
            ("ぽすたー", "posuta-"),
            ("おんな", "onnna"),
            ("ほんや", "honnya"),
            ("ほんを", "honwo"),
            ("っ", "xtu"),
            ("あっ", "axtu"),
            ("あっな", "axtuna"),
            ("ぁゃ", "xaxya"),
            ("ゔぁ", "va"),
            ("3にん。", "3nin."),
            ("Mac", "Mac"),
            ("ゐ漢", "ゐ漢"),
            ("", ""),
        ];
        for (kana, romaji) in cases {
            assert_eq!(table.romanize(kana), romaji, "{kana}");
        }
    }
}
