//! CSV line splitting, Sudachi POS mapping, and reading/surface hygiene rules.

use soh_core::text::{
    is_hiragana, is_hiragana_or_prolonged, is_kanji, is_katakana, is_pure_kana,
    kata_reading_to_hiragana, LONG_VOWEL_MARK,
};

use super::{SudachiPos, SudachiTier};

/// Minimal RFC-4180 single-line CSV field splitter supporting quoted fields and
/// escaped `""` quotes without external crates.
pub(super) fn split_csv_line(line: &str, out: &mut Vec<String>) -> bool {
    out.clear();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();
    loop {
        if i < n && bytes[i] == b'"' {
            i += 1;
            let start = i;
            let mut field = String::new();
            let mut chunk_start = start;
            let mut closed = false;
            while i < n {
                if bytes[i] == b'"' {
                    field.push_str(&line[chunk_start..i]);
                    if i + 1 < n && bytes[i + 1] == b'"' {
                        field.push('"');
                        i += 2;
                        chunk_start = i;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            if !closed {
                return false;
            }
            out.push(field);
            if i == n {
                break;
            }
            if bytes[i] != b',' {
                return false;
            }
            i += 1;
        } else {
            let start = i;
            while i < n && bytes[i] != b',' {
                i += 1;
            }
            out.push(line[start..i].to_owned());
            if i == n {
                break;
            }
            i += 1;
        }
    }
    true
}

pub(super) fn has_institutional_or_place_suffix(surf: &str) -> bool {
    [
        "中学校",
        "高等学校",
        "高校",
        "小学校",
        "大学",
        "大学院",
        "学園",
        "病院",
        "美術館",
        "博物館",
        "競技場",
        "神社",
        "寺院",
        "空港",
        "市役所",
        "区役所",
        "町役場",
    ]
    .iter()
    .any(|suf| surf.ends_with(suf) && surf.len() > suf.len())
}

pub(super) fn surf_raw_peek<'a>(idx_form: &'a str, headword: &'a str) -> &'a str {
    if !headword.is_empty() {
        headword
    } else {
        idx_form
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn map_sudachi_pos(
    tier: SudachiTier,
    pos1: &str,
    pos2: &str,
    pos3: &str,
    pos4: &str,
    scost: i32,
    surf: &str,
    rd_chars: usize,
) -> Option<SudachiPos> {
    if pos1 != "名詞" {
        return None;
    }
    let inst_allowance = if rd_chars >= 6 && has_institutional_or_place_suffix(surf) {
        ((rd_chars.saturating_sub(4) as i32) * 900).min(5_000)
    } else {
        0
    };
    match pos2 {
        "普通名詞" => {
            let max_scost = (13_500 + inst_allowance).min(17_800);
            if !(1..=max_scost).contains(&scost) {
                return None;
            }
            match pos3 {
                "一般" => Some(SudachiPos::Noun),
                "サ変可能" | "サ変形状詞可能" => Some(SudachiPos::SahenNoun),
                "形状詞可能" => Some(SudachiPos::NaAdjStem),
                _ => None,
            }
        }
        "固有名詞" => match pos3 {
            "一般" => {
                let base_max = match tier {
                    SudachiTier::Small | SudachiTier::Core => 13_500,
                    SudachiTier::NotCore => 12_800,
                };
                let max_scost = (base_max + inst_allowance).min(17_800);
                (1..=max_scost)
                    .contains(&scost)
                    .then_some(SudachiPos::ProperNoun)
            }
            "地名" => {
                let place_max = (12_500 + inst_allowance).min(17_500);
                let ok = (pos4 == "国" && (1..=14_000).contains(&scost))
                    || (pos4 == "一般" && (1..=place_max).contains(&scost));
                ok.then_some(SudachiPos::PlaceName)
            }
            _ => None,
        },
        _ => None,
    }
}

#[inline]
pub(super) fn is_kata_or_mark(c: char) -> bool {
    is_katakana(c) || matches!(c, LONG_VOWEL_MARK | '・')
}

pub(super) fn is_valid_hira_reading(s: &str, max_chars: usize) -> bool {
    if s.is_empty() || s.starts_with(LONG_VOWEL_MARK) {
        return false;
    }
    let count = s.chars().count();
    count <= max_chars && s.chars().all(is_hiragana_or_prolonged)
}

pub(super) fn has_untyped_admin_suffix(surf: &str, rd: &str) -> bool {
    let Some(last) = surf.chars().next_back() else {
        return false;
    };
    if surf.chars().count() < 3 {
        return false;
    }
    match last {
        '村' => !rd.ends_with("むら") && !rd.ends_with("そん"),
        '町' => !rd.ends_with("まち") && !rd.ends_with("ちょう"),
        '市' => !rd.ends_with('し') && !rd.ends_with("いち"),
        '県' => !rd.ends_with("けん"),
        '区' => !rd.ends_with('く'),
        '駅' => !rd.ends_with("えき"),
        _ => false,
    }
}

fn is_english_ordinal(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    for suf in ["st", "nd", "rd", "th"] {
        if let Some(num) = lower.strip_suffix(suf) {
            if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

pub(super) fn is_brand_ascii(s: &str) -> bool {
    let len = s.len();
    if !(3..=18).contains(&len) || !s.is_ascii() || is_english_ordinal(s) {
        return false;
    }
    let bytes = s.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() || !bytes[len - 1].is_ascii_alphanumeric() {
        return false;
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'+'))
    {
        return false;
    }
    let uppers = bytes.iter().filter(|&&b| b.is_ascii_uppercase()).count();
    let lowers = bytes.iter().filter(|&&b| b.is_ascii_lowercase()).count();
    let has_digit = bytes.iter().any(|&b| b.is_ascii_digit());
    let has_alpha = bytes.iter().any(|&b| b.is_ascii_alphabetic());
    if !has_alpha {
        return false;
    }
    if lowers == 0 && !has_digit {
        return (3..=4).contains(&len) && uppers == len;
    }
    let internal_upper = bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    let mixed_acronym = uppers >= 2 && lowers >= 1;
    (has_digit && has_alpha) || internal_upper || mixed_acronym
}

fn check_kana_affix(surf: &str, rd: &str) -> bool {
    let mut lead = String::new();
    for c in surf.chars() {
        if c == '・' {
            return true;
        }
        if is_hiragana_or_prolonged(c) || is_katakana(c) {
            lead.push_str(&kata_reading_to_hiragana(&c.to_string()));
        } else {
            break;
        }
    }
    if !lead.is_empty() && !rd.starts_with(&lead) {
        return false;
    }

    let mut trail_rev: Vec<char> = Vec::new();
    for c in surf.chars().rev() {
        if c == '・' {
            return true;
        }
        if is_hiragana_or_prolonged(c) || is_katakana(c) {
            for hc in kata_reading_to_hiragana(&c.to_string()).chars() {
                trail_rev.push(hc);
            }
        } else {
            break;
        }
    }
    if !trail_rev.is_empty() {
        trail_rev.reverse();
        let trail: String = trail_rev.into_iter().collect();
        if !rd.ends_with(&trail) {
            return false;
        }
    }
    true
}

fn is_trail_particle(c: char) -> bool {
    matches!(
        c,
        'は' | 'が' | 'を' | 'に' | 'へ' | 'で' | 'と' | 'も' | 'の' | 'や' | 'か' | 'ね' | 'よ'
    )
}

pub(super) fn is_valid_jp_surface(
    s: &str,
    rd: &str,
    kata_rd: &str,
    is_proper: bool,
    max_surf_chars: usize,
) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if !(2..=max_surf_chars).contains(&chars.len()) || s == rd || s == kata_rd {
        return false;
    }
    if is_pure_kana(s) || !check_kana_affix(s, rd) {
        return false;
    }
    let first = chars[0];
    let last = *chars.last().unwrap_or(&first);
    if matches!(first, '〆' | '々' | LONG_VOWEL_MARK | '・') || is_trail_particle(last) {
        return false;
    }
    if !chars
        .iter()
        .all(|&c| is_kanji(c) || is_hiragana(c) || is_kata_or_mark(c) || c.is_ascii_alphanumeric())
    {
        return false;
    }
    let hira_cnt = chars.iter().filter(|&&c| is_hiragana(c)).count();
    if (is_proper && hira_cnt > 0) || hira_cnt > 2 || is_hiragana(first) {
        return false;
    }
    if !is_proper && hira_cnt > 0 {
        for i in 1..chars.len().saturating_sub(1) {
            if matches!(chars[i], 'の' | 'を' | 'は' | 'が' | 'と' | 'や')
                && is_kanji(chars[i - 1])
                && is_kanji(chars[i + 1])
            {
                return false;
            }
        }
    }
    let has_k = chars.iter().any(|&c| is_kanji(c));
    if !has_k {
        let has_ascii_alpha = chars.iter().any(|&c| c.is_ascii_alphabetic());
        let has_kt = chars.iter().any(|&c| is_kata_or_mark(c));
        if !(has_ascii_alpha && has_kt) {
            return false;
        }
    }
    if first.is_ascii_alphabetic() && (chars.len() < 2 || !chars[1].is_ascii_alphanumeric()) {
        return false;
    }
    let ascii_part: String = chars
        .iter()
        .copied()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if !ascii_part.is_empty() {
        let a_up = ascii_part
            .chars()
            .filter(|c| c.is_ascii_uppercase())
            .count();
        let a_dig = ascii_part.chars().filter(|c| c.is_ascii_digit()).count();
        let allowed_prefix = matches!(
            ascii_part.as_str(),
            "Web" | "Mac" | "Win" | "Net" | "App" | "Git" | "Pro" | "Air" | "Pay" | "Line"
        );
        if !(a_up >= 2 || a_dig >= 1 || allowed_prefix) {
            return false;
        }
    }
    true
}
