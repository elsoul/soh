//! Unicode helpers: UTF-16 lengths for the boundary, kana conversion, width
//! conversion and the character classes the lattice works with.
//!
//! Rust strings are UTF-8, the host's text APIs count UTF-16 code units, and
//! neither equals the number of characters a user sees. Every position that
//! leaves the core goes through [`utf16_len`]; UTF-8 byte offsets stay inside.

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
pub fn is_hiragana(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
}

/// True for the katakana letters ァ (U+30A1) to ヶ (U+30F6), the ones that
/// have a hiragana counterpart.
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
pub fn is_kana(c: char) -> bool {
    is_hiragana(c)
        || is_katakana(c)
        || matches!(c, '\u{309D}' | '\u{309E}' | '\u{30FD}' | '\u{30FE}')
}

/// True when `text` has at least one hiragana or katakana character.
pub fn has_kana(text: &str) -> bool {
    text.chars().any(is_kana)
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
///
/// Requires at least one emoji indicator (SMP pictograph/symbol/regional
/// indicator `U+1F000..=U+1FAFF`, VS16 `U+FE0F`, combining enclosing keycap
/// `U+20E3`, ZWJ `U+200D`, or a BMP default-emoji-presentation scalar) and
/// rejects any string containing hiragana, katakana, half-width katakana, CJK
/// ideographs, ASCII/full-width letters, or standard Japanese punctuation.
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
                | 0x3400..=0x4DBF
                | 0x4E00..=0x9FFF
                | 0xF900..=0xFAFF
                | 0x20000..=0x2FFFF
                | 0xFF01..=0xFF5E
        ) || c.is_ascii_alphabetic()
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

/// Converts hiragana letters and the iteration marks ゝゞ to katakana. Every
/// other character (ー, punctuation, Latin text, emoji) is kept.
pub fn to_katakana(text: &str) -> String {
    text.chars()
        .map(|c| {
            if is_hiragana(c) || matches!(c, '\u{309D}' | '\u{309E}') {
                char::from_u32(c as u32 + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// Converts katakana letters and the iteration marks ヽヾ to hiragana. Every
/// other character is kept.
pub fn to_hiragana(text: &str) -> String {
    text.chars()
        .map(|c| {
            if is_katakana(c) || matches!(c, '\u{30FD}' | '\u{30FE}') {
                char::from_u32(c as u32 - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// Full-width katakana and the punctuation that has a half-width katakana
/// form, with that form. A voiced or semi-voiced letter becomes the base
/// letter followed by ﾞ (U+FF9E) or ﾟ (U+FF9F).
const HALF_WIDTH_KATAKANA: &[(char, &str)] = &[
    ('ァ', "ｧ"),
    ('ア', "ｱ"),
    ('ィ', "ｨ"),
    ('イ', "ｲ"),
    ('ゥ', "ｩ"),
    ('ウ', "ｳ"),
    ('ェ', "ｪ"),
    ('エ', "ｴ"),
    ('ォ', "ｫ"),
    ('オ', "ｵ"),
    ('カ', "ｶ"),
    ('ガ', "ｶﾞ"),
    ('キ', "ｷ"),
    ('ギ', "ｷﾞ"),
    ('ク', "ｸ"),
    ('グ', "ｸﾞ"),
    ('ケ', "ｹ"),
    ('ゲ', "ｹﾞ"),
    ('コ', "ｺ"),
    ('ゴ', "ｺﾞ"),
    ('サ', "ｻ"),
    ('ザ', "ｻﾞ"),
    ('シ', "ｼ"),
    ('ジ', "ｼﾞ"),
    ('ス', "ｽ"),
    ('ズ', "ｽﾞ"),
    ('セ', "ｾ"),
    ('ゼ', "ｾﾞ"),
    ('ソ', "ｿ"),
    ('ゾ', "ｿﾞ"),
    ('タ', "ﾀ"),
    ('ダ', "ﾀﾞ"),
    ('チ', "ﾁ"),
    ('ヂ', "ﾁﾞ"),
    ('ッ', "ｯ"),
    ('ツ', "ﾂ"),
    ('ヅ', "ﾂﾞ"),
    ('テ', "ﾃ"),
    ('デ', "ﾃﾞ"),
    ('ト', "ﾄ"),
    ('ド', "ﾄﾞ"),
    ('ナ', "ﾅ"),
    ('ニ', "ﾆ"),
    ('ヌ', "ﾇ"),
    ('ネ', "ﾈ"),
    ('ノ', "ﾉ"),
    ('ハ', "ﾊ"),
    ('バ', "ﾊﾞ"),
    ('パ', "ﾊﾟ"),
    ('ヒ', "ﾋ"),
    ('ビ', "ﾋﾞ"),
    ('ピ', "ﾋﾟ"),
    ('フ', "ﾌ"),
    ('ブ', "ﾌﾞ"),
    ('プ', "ﾌﾟ"),
    ('ヘ', "ﾍ"),
    ('ベ', "ﾍﾞ"),
    ('ペ', "ﾍﾟ"),
    ('ホ', "ﾎ"),
    ('ボ', "ﾎﾞ"),
    ('ポ', "ﾎﾟ"),
    ('マ', "ﾏ"),
    ('ミ', "ﾐ"),
    ('ム', "ﾑ"),
    ('メ', "ﾒ"),
    ('モ', "ﾓ"),
    ('ャ', "ｬ"),
    ('ヤ', "ﾔ"),
    ('ュ', "ｭ"),
    ('ユ', "ﾕ"),
    ('ョ', "ｮ"),
    ('ヨ', "ﾖ"),
    ('ラ', "ﾗ"),
    ('リ', "ﾘ"),
    ('ル', "ﾙ"),
    ('レ', "ﾚ"),
    ('ロ', "ﾛ"),
    ('ワ', "ﾜ"),
    ('ヲ', "ｦ"),
    ('ン', "ﾝ"),
    ('ヴ', "ｳﾞ"),
    ('ー', "ｰ"),
    ('、', "､"),
    ('。', "｡"),
    ('「', "｢"),
    ('」', "｣"),
    ('・', "･"),
];

/// Converts kana to half-width katakana. Hiragana is converted through its
/// katakana form. Japanese punctuation without a half-width katakana form and
/// full-width ASCII become ASCII. Letters that have no half-width form (ヮ,
/// ヰ, ヱ, ヵ, ヶ) stay full-width katakana; every other character is kept.
pub fn to_half_width_katakana(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in to_katakana(text).chars() {
        match HALF_WIDTH_KATAKANA.iter().find(|(full, _)| *full == c) {
            Some((_, half)) => out.push_str(half),
            None => out.push(half_width_char(c)),
        }
    }
    out
}

/// The Japanese punctuation that the romaji table produces from an ASCII key
/// and that is not a full-width ASCII variant, with that key.
const PUNCTUATION_KEYS: &[(char, char)] = &[
    ('、', ','),
    ('。', '.'),
    ('ー', '-'),
    ('「', '['),
    ('」', ']'),
    ('・', '/'),
    ('\u{301C}', '~'),
];

fn half_width_char(c: char) -> char {
    match c {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
        '\u{3000}' => ' ',
        _ => PUNCTUATION_KEYS
            .iter()
            .find(|(full, _)| *full == c)
            .map_or(c, |(_, half)| *half),
    }
}

/// Converts full-width ASCII variants (U+FF01-FF5E), the ideographic space
/// and the Japanese punctuation of contract section 4.3 to ASCII. Every other
/// character is kept.
pub fn to_half_width(text: &str) -> String {
    text.chars().map(half_width_char).collect()
}

/// Converts printable ASCII to its full-width variant (U+FF01-FF5E) and the
/// space to the ideographic space. Every other character is kept.
pub fn to_full_width(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '!'..='~' => char::from_u32(c as u32 + 0xFEE0).unwrap_or(c),
            ' ' => '\u{3000}',
            other => other,
        })
        .collect()
}

const KANJI_DIGITS: [char; 10] = ['〇', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

/// Writes a run of ASCII digits in kanji numerals, digit by digit:
/// `2026` is 二〇二六. `None` when `digits` is empty or has another character.
pub fn kanji_digits(digits: &str) -> Option<String> {
    if digits.is_empty() {
        return None;
    }
    digits
        .chars()
        .map(|c| {
            c.to_digit(10)
                .and_then(|digit| KANJI_DIGITS.get(digit as usize).copied())
        })
        .collect()
}

/// Writes a run of ASCII digits as a number in kanji numerals: `123` is
/// 百二十三, `10500` is 一万五百, `0` is 〇. `None` when `digits` is not a
/// number written without leading zeros, or has more than 16 digits (the
/// units go up to 兆).
pub fn kanji_number(digits: &str) -> Option<String> {
    let all_digits = !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit());
    if !all_digits || digits.len() > 16 || (digits.len() > 1 && digits.starts_with('0')) {
        return None;
    }
    let value: u64 = digits.parse().ok()?;
    if value == 0 {
        return Some(String::from('〇'));
    }
    let mut out = String::new();
    for (power, unit) in [(3u32, "兆"), (2, "億"), (1, "万"), (0, "")] {
        let group = (value / 10_000u64.pow(power)) % 10_000;
        if group == 0 {
            continue;
        }
        for (divisor, place) in [(1000, "千"), (100, "百"), (10, "十"), (1, "")] {
            let digit = (group / divisor) % 10;
            if digit == 0 {
                continue;
            }
            // 一 is not written before 千, 百 and 十.
            if digit > 1 || divisor == 1 {
                if let Some(&kanji) = KANJI_DIGITS.get(digit as usize) {
                    out.push(kanji);
                }
            }
            out.push_str(place);
        }
        out.push_str(unit);
    }
    Some(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf16_len_counts_code_units_not_bytes_or_scalars() {
        assert_eq!(utf16_len(""), 0);
        assert_eq!(utf16_len("abc"), 3);
        assert_eq!(utf16_len("かんじ"), 3);
        // U+20BB7 and U+1F363 need a surrogate pair each.
        assert_eq!(utf16_len("𠮷"), 2);
        assert_eq!(utf16_len("🍣"), 2);
        let name = "𠮷野家";
        assert_eq!(name.chars().count(), 3);
        assert_eq!(name.len(), 10);
        assert_eq!(utf16_len(name), 4);
        // A combining mark is its own code unit.
        assert_eq!(utf16_len("か\u{3099}"), 2);
    }

    #[test]
    fn utf16_len_matches_the_standard_encoder() {
        for text in ["", "a", "ぽすたー", "𠮷野家", "🍣🍣", "e\u{301}", "A𠮷b🍣c"] {
            assert_eq!(utf16_len(text) as usize, text.encode_utf16().count());
        }
    }

    #[test]
    fn katakana_and_hiragana_conversion() {
        assert_eq!(to_katakana("にほんご"), "ニホンゴ");
        assert_eq!(to_katakana("ぽすたーをする"), "ポスターヲスル");
        assert_eq!(to_katakana("へにょ"), "ヘニョ");
        assert_eq!(to_katakana("ゔぁ"), "ヴァ");
        assert_eq!(to_katakana("ぁゖ"), "ァヶ");
        assert_eq!(to_katakana("kあ1、。"), "kア1、。");
        assert_eq!(to_hiragana("ポスターヲスル"), "ぽすたーをする");
        assert_eq!(to_hiragana("ヴァヶ"), "ゔぁゖ");
        assert_eq!(to_hiragana("Macのキー1"), "Macのきー1");
        assert!(has_hiragana("3にん"));
        assert!(!has_hiragana("Mac。ー"));
        for with_kana in ["あ", "ア", "3にん", "ぽすたー", "ヽ", "ゝ", "Macの"] {
            assert!(has_kana(with_kana), "{with_kana}");
        }
        for without_kana in ["", "123", "Mac", "。", "ー", "3ー", "Mac。ー", "漢字", "〜"] {
            assert!(!has_kana(without_kana), "{without_kana}");
        }
    }

    #[test]
    fn half_width_katakana_conversion() {
        assert_eq!(to_half_width_katakana("かんじ"), "ｶﾝｼﾞ");
        assert_eq!(to_half_width_katakana("へにょ"), "ﾍﾆｮ");
        assert_eq!(to_half_width_katakana("ぽすたー"), "ﾎﾟｽﾀｰ");
        assert_eq!(to_half_width_katakana("ゔぁっ"), "ｳﾞｧｯ");
        assert_eq!(to_half_width_katakana("3にん、「を」。"), "3ﾆﾝ､｢ｦ｣｡");
        assert_eq!(to_half_width_katakana("あ！？"), "ｱ!?");
        // No half-width form: kept as full-width katakana.
        assert_eq!(to_half_width_katakana("ゎゐ"), "ヮヰ");
    }

    #[test]
    fn width_conversion() {
        assert_eq!(to_full_width("Mac 123!"), "Ｍａｃ\u{3000}１２３！");
        assert_eq!(to_full_width("かな"), "かな");
        assert_eq!(to_half_width("Ｍａｃ１２３"), "Mac123");
        assert_eq!(to_half_width("、。ー「」・〜！？（）：；"), ",.-[]/~!?():;");
        assert_eq!(to_half_width("かな漢字"), "かな漢字");
    }

    #[test]
    fn kanji_numerals() {
        for (digits, number, each) in [
            ("0", Some("〇"), "〇"),
            ("3", Some("三"), "三"),
            ("10", Some("十"), "一〇"),
            ("11", Some("十一"), "一一"),
            ("123", Some("百二十三"), "一二三"),
            ("2026", Some("二千二十六"), "二〇二六"),
            ("1000", Some("千"), "一〇〇〇"),
            ("10000", Some("一万"), "一〇〇〇〇"),
            ("10500", Some("一万五百"), "一〇五〇〇"),
            ("100000000", Some("一億"), "一〇〇〇〇〇〇〇〇"),
            (
                "9999999999999999",
                Some("九千九百九十九兆九千九百九十九億九千九百九十九万九千九百九十九"),
                "九九九九九九九九九九九九九九九九",
            ),
            // Not a number written the usual way: digit by digit only.
            ("007", None, "〇〇七"),
            ("00", None, "〇〇"),
            (
                "10000000000000000",
                None,
                "一〇〇〇〇〇〇〇〇〇〇〇〇〇〇〇〇",
            ),
        ] {
            assert_eq!(kanji_number(digits).as_deref(), number, "{digits}");
            assert_eq!(kanji_digits(digits).as_deref(), Some(each), "{digits}");
        }
        for text in ["", "12a", "１２", "一"] {
            assert_eq!(kanji_number(text), None, "{text}");
            assert_eq!(kanji_digits(text), None, "{text}");
        }
    }

    #[test]
    fn reading_classes() {
        let chars: Vec<char> = "ぽすたー3ーMac。@あ".chars().collect();
        use CharClass::*;
        assert_eq!(
            classify_reading(&chars),
            [
                Kana, Kana, Kana, Kana, Digit, Symbol, Literal, Literal, Literal, Symbol, Literal,
                Kana
            ]
        );
        let chars: Vec<char> = "漢字カナ かなー1a。".chars().collect();
        assert_eq!(
            classify_surface(&chars),
            [Opaque, Opaque, Kana, Kana, Literal, Kana, Kana, Kana, Digit, Literal, Symbol]
        );
    }

    #[test]
    fn emoji_surface_predicate_matches_emoji_and_rejects_normal_text() {
        for emoji in [
            "🍣",
            "🔥",
            "❤\u{FE0F}",
            "❤\u{FE0F}\u{200D}🔥",
            "🇯🇵",
            "#\u{FE0F}\u{20E3}",
            "0\u{FE0F}\u{20E3}",
            "©\u{FE0F}",
            "㊙\u{FE0F}",
            "➖\u{FE0F}",
            "〰\u{FE0F}",
            "⛅\u{FE0F}",
            "⛅",
            "✨",
            "⭐",
            "👨\u{200D}👩\u{200D}👧\u{200D}👦",
        ] {
            assert!(is_emoji_surface(emoji), "{emoji:?} should match");
        }
        for non_emoji in [
            "",
            "寿司",
            "すし",
            "スシ",
            "ｽｼ",
            "炎",
            "𠮷野家",
            "Mac",
            "123",
            "１２３",
            "。",
            "、",
            "ー",
            "！",
            "？",
            "〜",
            "\u{FF5E}",
            "★",
            "☆",
            "→",
            "※",
            "寿司🍣",
            "🔥炎",
            "A🔥",
            "🍣。",
        ] {
            assert!(!is_emoji_surface(non_emoji), "{non_emoji:?} must not match");
        }
    }
}
