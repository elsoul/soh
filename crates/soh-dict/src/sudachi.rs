//! Collision-safe, non-redundant modern & domain vocabulary importer for
//! Apache-2.0 `SudachiDict` (`small_lex.csv`, `core_lex.csv`, `notcore_lex.csv`).
//!
//! Design invariants:
//! 1. Zero external dependencies (`std` only, `#![forbid(unsafe_code)]`),
//!    streaming multi-hundred-megabyte CSVs line-by-line while computing their
//!    exact SHA-256 digest for deterministic dictionary provenance labels.
//! 2. Zero collision with existing Mozc kanji homophones:
//!    - **Tier 1 (Truly OOV readings)**: `reading` absent from Mozc OSS, manual
//!      words, and `supplement.tsv`, AND `surface` absent from existing Mozc
//!      surfaces (preventing artificial secondary heteronym collisions in
//!      `word_heteronym_log_reading_prior` and `WorkContext::extract`), AND not
//!      a trivial 2-part concatenation `(r1 + r2, s1 + s2)` of existing common
//!      Mozc entries (`cost <= 9,500`, preserving fine-grained `WorkContext`
//!      term segmentation).
//!    - **Tier 2 (Kana-only Mozc readings -> modern brand/ASCII-mixed form)**:
//!      `reading` exists in Mozc ONLY as pure kana (`エスディージーズ`, `ワンオンワン`)
//!      and `surface` supplies the canonical mixed-case/alphanumeric orthography
//!      (`SDGs`, `1on1`, `Webカメラ`) at a conservative cost (`>= existing + 250`,
//!      clamped to `6,200..11,500`) so context-free defaults stay conservative
//!      while `Soh-LM` promotes the canonical brand form in context.
//! 3. Strict hygiene filters: excludes `人名` (surname/given-name clause-fusion
//!    hazards), pure-kana surfaces, lowercase/Titlecase/long-ALL-CAPS English
//!    glosses (`subscription`, `Graduate`, `COMMENT`), English ordinals (`1st`,
//!    `2nd`, `100th`), sokuon-assimilated stems (`れいがっ`), UniDic lemma
//!    reading mismatches (`check_kana_affix`), productive `-づくり -> -作り`
//!    fusions, and multi-bunsetsu phrase titles containing internal particles.

use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead};

use crate::sha256::Hasher;

/// Resolved Mozc `user_pos.def` category name for an admitted Sudachi row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SudachiPos {
    /// `名詞` (`名詞,一般,*,*,*,*,*`)
    Noun,
    /// `名詞サ変` (`名詞,サ変接続,*,*,*,*,*`)
    SahenNoun,
    /// `名詞形動` (`名詞,形容動詞語幹,*,*,*,*,*`)
    NaAdjStem,
    /// `固有名詞` (`名詞,固有名詞,一般,*,*,*,*`)
    ProperNoun,
    /// `地名` (`名詞,固有名詞,地域,一般,*,*,*`)
    PlaceName,
}

impl SudachiPos {
    pub fn user_pos_name(self) -> &'static str {
        match self {
            SudachiPos::Noun => "名詞",
            SudachiPos::SahenNoun => "名詞サ変",
            SudachiPos::NaAdjStem => "名詞形動",
            SudachiPos::ProperNoun => "固有名詞",
            SudachiPos::PlaceName => "地名",
        }
    }

    pub fn is_proper(self) -> bool {
        matches!(self, SudachiPos::ProperNoun | SudachiPos::PlaceName)
    }
}

/// Which Sudachi CSV tier a source file represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SudachiTier {
    Small,
    Core,
    NotCore,
}

impl SudachiTier {
    pub fn from_filename(name: &str) -> Self {
        if name.contains("small") {
            SudachiTier::Small
        } else if name.contains("notcore") {
            SudachiTier::NotCore
        } else {
            SudachiTier::Core
        }
    }
}

/// Pre-filtered candidate row kept in memory across streaming CSV passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SudachiCandidate {
    pub reading: String,
    pub surface: String,
    pub pos: SudachiPos,
    /// Raw Sudachi cost (`1..=14_000`).
    pub raw_cost: i32,
    pub has_ascii_alnum: bool,
}

/// Summary returned after streaming one Sudachi CSV file.
#[derive(Clone, Debug)]
pub struct StreamedSudachiCsv {
    pub role: String,
    pub sha256: String,
    pub bytes: u64,
    pub rows_read: usize,
    pub candidates: Vec<SudachiCandidate>,
}

/// Summary of base Mozc entries for a single reading, used to classify Tier 1
/// vs. Tier 2 without retaining duplicate entry vectors.
#[derive(Clone, Debug)]
pub struct ExistingReadingSummary {
    pub all_pure_kana: bool,
    pub min_cost: i16,
}

/// Streams a Sudachi CSV from `reader`, computing its exact raw-byte SHA-256
/// digest while retaining only hygiene-validated candidate rows.
pub fn stream_sudachi_csv<R: BufRead>(
    mut reader: R,
    role: &str,
    tier: SudachiTier,
) -> io::Result<StreamedSudachiCsv> {
    let mut hasher = Hasher::new();
    let mut raw_line: Vec<u8> = Vec::with_capacity(512);
    let mut fields: Vec<String> = Vec::with_capacity(20);
    let mut candidates: Vec<SudachiCandidate> = Vec::new();
    let mut rows_read = 0usize;

    loop {
        raw_line.clear();
        let n = reader.read_until(b'\n', &mut raw_line)?;
        if n == 0 {
            break;
        }
        hasher.update(&raw_line);
        let Ok(line_str) = std::str::from_utf8(&raw_line) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid UTF-8 in Sudachi CSV",
            ));
        };
        let trimmed = line_str.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        if !split_csv_line(trimmed, &mut fields) || fields.len() < 13 {
            continue;
        }
        if rows_read == 0 && fields[0] == "IndexForm" {
            rows_read += 1;
            continue;
        }
        rows_read += 1;

        let Ok(scost) = fields[3].parse::<i32>() else {
            continue;
        };
        let Some(pos) =
            map_sudachi_pos(tier, &fields[5], &fields[6], &fields[7], &fields[8], scost)
        else {
            continue;
        };

        let surf_raw = if !fields[4].is_empty() {
            fields[4].as_str()
        } else {
            fields[0].as_str()
        };
        let kata_reading = fields[11].as_str();
        let reading = kata_to_hira(kata_reading);
        if !is_valid_hira_reading(&reading) {
            continue;
        }
        let rd_chars = reading.chars().count();
        let min_len = if pos.is_proper() { 5 } else { 4 };
        if rd_chars < min_len {
            continue;
        }
        if reading.ends_with('っ') && !surf_raw.ends_with('っ') && !surf_raw.ends_with('ッ') {
            continue;
        }
        if reading.ends_with("づくり") && surf_raw.ends_with("作り") {
            continue;
        }

        let brand = is_brand_ascii(surf_raw);
        let jp_ok = is_valid_jp_surface(surf_raw, &reading, kata_reading, pos.is_proper());
        if !brand && !jp_ok {
            continue;
        }
        let has_ascii_alnum = brand || surf_raw.chars().any(|c| c.is_ascii_alphanumeric());
        candidates.push(SudachiCandidate {
            reading,
            surface: surf_raw.to_owned(),
            pos,
            raw_cost: scost,
            has_ascii_alnum,
        });
    }

    let (sha256, bytes) = hasher.finish_hex();
    Ok(StreamedSudachiCsv {
        role: role.to_owned(),
        sha256,
        bytes,
        rows_read,
        candidates,
    })
}

/// Resolves streamed Sudachi candidates against the base Mozc lexicon and
/// returns deterministic `(reading, surface, pos, calibrated_cost)` tuples
/// ready to be converted into `PartEntry` records.
pub fn select_collision_safe_entries(
    batches: &[Vec<SudachiCandidate>],
    existing_readings: &HashMap<String, ExistingReadingSummary>,
    existing_surfaces: &HashSet<String>,
    common_mozc_pairs: &HashSet<(String, String)>,
) -> Vec<(String, String, SudachiPos, i16)> {
    let mut chosen: HashMap<(String, String), (SudachiPos, i16)> = HashMap::new();

    for batch in batches {
        for cand in batch {
            let rd_chars = cand.reading.chars().count() as i32;
            if let Some(existing) = existing_readings.get(&cand.reading) {
                // Tier 2: reading exists in Mozc ONLY as pure kana, and Sudachi
                // supplies a brand / ASCII-mixed surface (`SDGs`, `1on1`).
                if !cand.has_ascii_alnum || !existing.all_pure_kana {
                    continue;
                }
                let t2_cost = (i32::from(existing.min_cost) + 250).clamp(6_200, 11_500);
                let final_cost = t2_cost as i16;
                let key = (cand.reading.clone(), cand.surface.clone());
                match chosen.get_mut(&key) {
                    Some(prev) if final_cost < prev.1 => *prev = (cand.pos, final_cost),
                    None => {
                        chosen.insert(key, (cand.pos, final_cost));
                    }
                    _ => {}
                }
            } else {
                // Tier 1: truly OOV reading.
                if existing_surfaces.contains(&cand.surface) {
                    continue;
                }
                if !cand.has_ascii_alnum
                    && is_redundant_two_part_mozc_concat(
                        &cand.reading,
                        &cand.surface,
                        existing_readings,
                        common_mozc_pairs,
                    )
                {
                    continue;
                }
                let scaled =
                    (7_800 + (cand.raw_cost - 5_000).max(0) / 6 + 600 * (rd_chars - 4).max(0))
                        .clamp(7_800, 12_000) as i16;
                let key = (cand.reading.clone(), cand.surface.clone());
                match chosen.get_mut(&key) {
                    Some(prev) if scaled < prev.1 => *prev = (cand.pos, scaled),
                    None => {
                        chosen.insert(key, (cand.pos, scaled));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut out: Vec<(String, String, SudachiPos, i16)> = chosen
        .into_iter()
        .map(|((r, s), (pos, c))| (r, s, pos, c))
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

fn is_redundant_two_part_mozc_concat(
    reading: &str,
    surface: &str,
    existing_readings: &HashMap<String, ExistingReadingSummary>,
    common_mozc_pairs: &HashSet<(String, String)>,
) -> bool {
    for (r_idx, _) in reading.char_indices().skip(1) {
        let r1 = &reading[..r_idx];
        let r2 = &reading[r_idx..];
        if !existing_readings.contains_key(r1) || !existing_readings.contains_key(r2) {
            continue;
        }
        for (s_idx, _) in surface.char_indices().skip(1) {
            let s1 = &surface[..s_idx];
            let s2 = &surface[s_idx..];
            if common_mozc_pairs.contains(&(r1.to_owned(), s1.to_owned()))
                && common_mozc_pairs.contains(&(r2.to_owned(), s2.to_owned()))
            {
                return true;
            }
        }
    }
    false
}

/// Minimal RFC-4180 single-line CSV field splitter supporting quoted fields and
/// escaped `""` quotes without external crates.
fn split_csv_line(line: &str, out: &mut Vec<String>) -> bool {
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

fn map_sudachi_pos(
    tier: SudachiTier,
    pos1: &str,
    pos2: &str,
    pos3: &str,
    pos4: &str,
    scost: i32,
) -> Option<SudachiPos> {
    if pos1 != "名詞" {
        return None;
    }
    match pos2 {
        "普通名詞" => {
            if !(1..=13_500).contains(&scost) {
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
                let max_scost = match tier {
                    SudachiTier::Small | SudachiTier::Core => 13_500,
                    SudachiTier::NotCore => 9_000,
                };
                (1..=max_scost)
                    .contains(&scost)
                    .then_some(SudachiPos::ProperNoun)
            }
            "地名" => {
                let ok = (pos4 == "国" && (1..=14_000).contains(&scost))
                    || (pos4 == "一般"
                        && matches!(tier, SudachiTier::Small | SudachiTier::Core)
                        && (1..=12_500).contains(&scost));
                ok.then_some(SudachiPos::PlaceName)
            }
            _ => None,
        },
        _ => None,
    }
}

pub fn kata_to_hira(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0x30A1..=0x30F6).contains(&cp) {
                char::from_u32(cp - 0x60).unwrap_or(c)
            } else if c == '\u{FF5E}' {
                '\u{301C}'
            } else {
                c
            }
        })
        .collect()
}

pub fn is_hira(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
}

pub fn is_kata(c: char) -> bool {
    ('\u{30A1}'..='\u{30F6}').contains(&c) || matches!(c, 'ー' | '・')
}

pub fn is_pure_kana(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| is_hira(c) || is_kata(c))
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

fn is_valid_hira_reading(s: &str) -> bool {
    if s.is_empty() || s.starts_with('ー') {
        return false;
    }
    let count = s.chars().count();
    count <= 14 && s.chars().all(|c| is_hira(c) || c == 'ー')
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

fn is_brand_ascii(s: &str) -> bool {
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
        if is_hira(c) || ('\u{30A1}'..='\u{30F6}').contains(&c) || c == 'ー' {
            lead.push_str(&kata_to_hira(&c.to_string()));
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
        if is_hira(c) || ('\u{30A1}'..='\u{30F6}').contains(&c) || c == 'ー' {
            for hc in kata_to_hira(&c.to_string()).chars() {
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

fn is_valid_jp_surface(s: &str, rd: &str, kata_rd: &str, is_proper: bool) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if !(2..=12).contains(&chars.len()) || s == rd || s == kata_rd {
        return false;
    }
    if is_pure_kana(s) || !check_kana_affix(s, rd) {
        return false;
    }
    let first = chars[0];
    let last = *chars.last().unwrap_or(&first);
    if matches!(first, '〆' | '々' | 'ー' | '・') || is_trail_particle(last) {
        return false;
    }
    if !chars
        .iter()
        .all(|&c| is_kanji(c) || is_hira(c) || is_kata(c) || c.is_ascii_alphanumeric())
    {
        return false;
    }
    let hira_cnt = chars.iter().filter(|&&c| is_hira(c)).count();
    if (is_proper && hira_cnt > 0) || hira_cnt > 2 || is_hira(first) {
        return false;
    }
    let has_k = chars.iter().any(|&c| is_kanji(c));
    if !has_k {
        let has_ascii_alpha = chars.iter().any(|&c| c.is_ascii_alphabetic());
        let has_kt = chars.iter().any(|&c| is_kata(c));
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn csv_splitter_handles_quoted_commas_and_escaped_quotes() {
        let mut fields = Vec::new();
        assert!(split_csv_line(
            r#"web会議,5144,5144,9777,Web会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ,"ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ",*,A,"web/会議",*,*,*"#,
            &mut fields
        ));
        assert_eq!(fields[0], "web会議");
        assert_eq!(fields[4], "Web会議");
        assert_eq!(fields[11], "ウェブカイギ");
        assert_eq!(
            fields[12],
            "ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ"
        );
    }

    #[test]
    fn filters_hygiene_hazards_and_preserves_collision_safe_tier1_tier2() {
        let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
ai推論,5145,5145,9920,AI推論,名詞,普通名詞,サ変可能,*,*,*,エーアイスイロン,
sdgs,5144,5144,5000,SDGs,名詞,普通名詞,一般,*,*,*,エスディージーズ,
1on1,5144,5144,9000,,名詞,普通名詞,一般,*,*,*,ワンオンワン,
subscription,5144,5144,5000,subscription,名詞,普通名詞,一般,*,*,*,サブスクリプション,
comment,5145,5145,5000,COMMENT,名詞,普通名詞,サ変可能,*,*,*,コメント,
2nd,5144,5144,3854,2nd,名詞,普通名詞,一般,*,*,*,セカンド,
命の奇跡,5146,5146,8000,命の奇跡,名詞,固有名詞,一般,*,*,*,イノチノキセキ,
霊学,5144,5144,7000,霊学,名詞,普通名詞,一般,*,*,*,レイガッ,
冶金学,5144,5144,8000,冶金学,名詞,普通名詞,一般,*,*,*,キンゾクコウガク,
クラブ関係者,5144,5144,8500,クラブ関係者,名詞,普通名詞,一般,*,*,*,クラブカンケイシャ,
水ナスビ,5144,5144,7840,,名詞,普通名詞,一般,*,*,*,ミズナス,
";
        let streamed = stream_sudachi_csv(
            Cursor::new(csv.as_bytes()),
            "sudachi-test.csv",
            SudachiTier::NotCore,
        )
        .unwrap();
        assert_eq!(streamed.sha256, crate::sha256::hex_digest(csv.as_bytes()));

        let mut existing_readings = HashMap::new();
        existing_readings.insert(
            "えすでぃーじーず".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 6_000,
            },
        );
        existing_readings.insert(
            "わんおんわん".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 6_200,
            },
        );
        existing_readings.insert(
            "くらぶ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 4_500,
            },
        );
        existing_readings.insert(
            "かんけいしゃ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_800,
            },
        );

        let mut existing_surfaces = HashSet::new();
        existing_surfaces.insert("冶金学".to_owned());

        let mut common_pairs = HashSet::new();
        common_pairs.insert(("くらぶ".to_owned(), "クラブ".to_owned()));
        common_pairs.insert(("かんけいしゃ".to_owned(), "関係者".to_owned()));

        let selected = select_collision_safe_entries(
            &[streamed.candidates],
            &existing_readings,
            &existing_surfaces,
            &common_pairs,
        );
        let pairs: Vec<(&str, &str)> = selected
            .iter()
            .map(|(r, s, _, _)| (r.as_str(), s.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("えすでぃーじーず", "SDGs"),
                ("えーあいすいろん", "AI推論"),
                ("わんおんわん", "1on1"),
            ]
        );
    }
}
