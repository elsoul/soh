//! Unicode helpers: UTF-16 boundary lengths, script & CJK character predicates,
//! reading mora counting, character classes for lattice construction, and
//! script/width/numeral conversions ([`forms`]).
//!
//! Rust strings are UTF-8, the host's text APIs count UTF-16 code units, and
//! neither equals the number of characters a user sees. Every position that
//! leaves the core goes through [`utf16_len`]; UTF-8 byte offsets stay inside.

mod forms;
#[cfg(test)]
mod tests;

pub use forms::{
    kanji_digits, kanji_number, kata_reading_to_hiragana, to_full_width, to_half_width,
    to_half_width_katakana, to_hiragana, to_katakana,
};

/// Length of `text` in UTF-16 code units (2 for each scalar value above
/// U+FFFF). Saturates at `u32::MAX`, which no real composition reaches.
pub fn utf16_len(text: &str) -> u32 {
    let mut units: u32 = 0;
    for c in text.chars() {
        let width = if c.len_utf16() == 2 { 2 } else { 1 };
        units = units.saturating_add(width);
    }
    units
}

/// The prolonged sound mark ー (U+30FC).
pub const LONG_VOWEL_MARK: char = '\u{30FC}';

/// True for the hiragana letters ぁ (U+3041) to ゖ (U+3096).
#[inline]
pub fn is_hiragana(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
}

/// True for hiragana letters (`ぁ..=ゖ`) or the prolonged sound mark `ー` (`U+30FC`).
#[inline]
pub fn is_hiragana_or_prolonged(c: char) -> bool {
    is_hiragana(c) || c == LONG_VOWEL_MARK
}

/// True for the katakana letters ァ (U+30A1) to ヶ (U+30F6), the ones that
/// have a hiragana counterpart.
#[inline]
pub fn is_katakana(c: char) -> bool {
    ('\u{30A1}'..='\u{30F6}').contains(&c)
}

/// True when `text` has at least one hiragana letter.
pub fn has_hiragana(text: &str) -> bool {
    text.chars().any(is_hiragana)
}

/// True for the hiragana and katakana letters and iteration marks.
///
/// The prolonged sound mark ー (U+30FC) is not included: on its own it is a
/// symbol (see [`classify_reading`]), and after kana the kana before it
/// already counts.
#[inline]
pub fn is_kana(c: char) -> bool {
    is_hiragana(c)
        || is_katakana(c)
        || matches!(c, '\u{309D}' | '\u{309E}' | '\u{30FD}' | '\u{30FE}')
}

/// True when `text` has at least one hiragana or katakana character.
pub fn has_kana(text: &str) -> bool {
    text.chars().any(is_kana)
}

/// True when `text` is non-empty and consists solely of hiragana (`ぁ..=ゖ`),
/// katakana (`ァ..=ヶ`), prolonged sound mark (`ー`), or katakana middle dot (`・`).
pub fn is_pure_kana(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| is_hiragana(c) || is_katakana(c) || matches!(c, LONG_VOWEL_MARK | '・'))
}

/// True for BMP CJK Unified Ideographs (`U+4E00..=U+9FFF`, Extension A
/// `U+3400..=U+4DBF`) and the kanji iteration mark `々` (`U+3005`).
#[inline]
pub fn is_kanji(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

/// Returns `Some(ch)` when `surface` consists of exactly one [`is_kanji`] character.
#[inline]
pub fn single_kanji_of(surface: &str) -> Option<char> {
    let mut it = surface.chars();
    match (it.next(), it.next()) {
        (Some(ch), None) if is_kanji(ch) => Some(ch),
        _ => None,
    }
}

/// True for CJK ideographs across BMP, Extension A, Compatibility Ideographs,
/// SIP/TIP Extensions B–F (`U+20000..=U+2FFFF`), and `々` (`U+3005`).
#[inline]
pub fn is_cjk_ideograph(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FFFF
    ) || c == '\u{3005}'
}

/// True when `text` contains at least one [`is_cjk_ideograph`] character.
#[inline]
pub fn has_cjk_ideograph(text: &str) -> bool {
    text.chars().any(is_cjk_ideograph)
}

/// True for everyday kanji numerals (`〇一二三四五六七八九十百千万億兆`).
///
/// Intentionally excludes `京` (`10^16`) because `京` in compounds (`京都`,
/// `東京`, `京大`) is overwhelmingly the proper/common morpheme "capital".
#[inline]
pub fn is_kanji_numeral(c: char) -> bool {
    matches!(
        c,
        '〇' | '一'
            | '二'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
            | '万'
            | '億'
            | '兆'
    )
}

/// Counts phonological moras in a hiragana reading, treating palatalized glides
/// and small vowel combiners (`ゃゅょゎぁぃぅぇぉ`) as part of the preceding mora.
#[inline]
pub fn reading_mora_count(hiragana: &str) -> usize {
    hiragana
        .chars()
        .filter(|c| {
            !matches!(
                c,
                'ゃ' | 'ゅ' | 'ょ' | 'ゎ' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'
            )
        })
        .count()
}

/// True for BMP characters whose default Unicode presentation is emoji
/// (`Emoji_Presentation=Yes` in the BMP).
fn is_bmp_emoji_presentation(cp: u32) -> bool {
    matches!(
        cp,
        0x231A
            | 0x231B
            | 0x23E9..=0x23F3
            | 0x23F8..=0x23FA
            | 0x2614
            | 0x2615
            | 0x2648..=0x2653
            | 0x267F
            | 0x2693
            | 0x26A1
            | 0x26AA
            | 0x26AB
            | 0x26BD
            | 0x26BE
            | 0x26C4
            | 0x26C5
            | 0x26CE
            | 0x26D4
            | 0x26EA
            | 0x26F2
            | 0x26F3
            | 0x26F5
            | 0x26FA
            | 0x26FD
            | 0x2705
            | 0x270A
            | 0x270B
            | 0x2728
            | 0x274C
            | 0x274E
            | 0x2753..=0x2755
            | 0x2757
            | 0x2795..=0x2797
            | 0x27B0
            | 0x27BF
            | 0x2B1B
            | 0x2B1C
            | 0x2B50
            | 0x2B55
    )
}

/// True when `text` is an emoji surface (a single emoji, flag, keycap, or ZWJ
/// emoji sequence) rather than normal Japanese/Latin text or punctuation.
pub fn is_emoji_surface(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let mut has_marker = false;
    for c in text.chars() {
        let cp = c as u32;
        if matches!(
            cp,
            0x3041..=0x309F
                | 0x30A0..=0x30FF
                | 0xFF65..=0xFF9F
                | 0xFF01..=0xFF5E
        ) || is_cjk_ideograph(c)
            || c.is_ascii_alphabetic()
            || is_japanese_symbol(c)
        {
            return false;
        }
        if matches!(cp, 0x200D | 0xFE0F | 0x20E3 | 0x1F000..=0x1FAFF)
            || is_bmp_emoji_presentation(cp)
        {
            has_marker = true;
        }
    }
    has_marker
}

/// True for the Japanese punctuation and symbols the romaji table produces
/// (contract section 4.3). ー is included; whether it is a symbol or part of
/// a kana word depends on what precedes it (see [`classify_reading`]).
pub fn is_japanese_symbol(c: char) -> bool {
    matches!(
        c,
        '、' | '。'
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
            | LONG_VOWEL_MARK
    )
}

/// How the lattice treats one character when no dictionary entry covers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CharClass {
    /// Hiragana, ゝゞ, and ー after kana. Runs become unknown kana words.
    Kana,
    /// ASCII digits. A run is one number.
    Digit,
    /// Japanese punctuation and a ー that does not follow kana. Each
    /// character is one word.
    Symbol,
    /// Everything else that is passed through as typed: ASCII letters and
    /// symbols, other scripts. A run is one word.
    Literal,
    /// Only in text whose reading is being derived: a character (such as a
    /// kanji) that must be covered by a dictionary surface.
    Opaque,
}

/// Classes of the characters of a reading.
pub fn classify_reading(chars: &[char]) -> Vec<CharClass> {
    let mut classes = Vec::with_capacity(chars.len());
    let mut after_kana = false;
    for &c in chars {
        let class = if is_hiragana(c) || matches!(c, '\u{309D}' | '\u{309E}') {
            CharClass::Kana
        } else if c == LONG_VOWEL_MARK {
            if after_kana {
                CharClass::Kana
            } else {
                CharClass::Symbol
            }
        } else if c.is_ascii_digit() {
            CharClass::Digit
        } else if is_japanese_symbol(c) {
            CharClass::Symbol
        } else {
            CharClass::Literal
        };
        after_kana = class == CharClass::Kana;
        classes.push(class);
    }
    classes
}

/// Classes of the characters of committed text whose reading is being
/// derived (contract section 4.7): kana of both scripts passes through,
/// ASCII and Japanese punctuation pass through, everything else needs a
/// dictionary surface.
pub fn classify_surface(chars: &[char]) -> Vec<CharClass> {
    let mut classes = Vec::with_capacity(chars.len());
    let mut after_kana = false;
    for &c in chars {
        let class = if is_kana(c) {
            CharClass::Kana
        } else if c == LONG_VOWEL_MARK {
            if after_kana {
                CharClass::Kana
            } else {
                CharClass::Symbol
            }
        } else if c.is_ascii_digit() {
            CharClass::Digit
        } else if is_japanese_symbol(c) {
            CharClass::Symbol
        } else if c == ' ' || c.is_ascii_graphic() {
            CharClass::Literal
        } else {
            CharClass::Opaque
        };
        after_kana = class == CharClass::Kana;
        classes.push(class);
    }
    classes
}
