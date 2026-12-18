//! Script conversions (hiragana, full/half-width katakana), ASCII width
//! conversions, and kanji numeral formatting.

use super::{is_hiragana, is_katakana};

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

/// Normalizes a dictionary katakana reading (`ァ..=ヶ`) into hiragana (`ぁ..=ゖ`)
/// while rewriting fullwidth tilde (`U+FF5E`) to wave dash (`U+301C`) and
/// leaving `ー` and iteration marks untouched.
pub fn kata_reading_to_hiragana(text: &str) -> String {
    text.chars()
        .map(|c| {
            if is_katakana(c) {
                char::from_u32(c as u32 - 0x60).unwrap_or(c)
            } else if c == '\u{FF5E}' {
                '\u{301C}'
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
