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
//!    - **Tier 3 (Energy-guarded secondary homophones, secondary readings &
//!      disambiguating proper/place compounds)**:
//!      Admits canonical non-redundant `(reading, surface)` pairs absent from Mozc
//!      whose `reading` and/or `surface` already exists in Mozc (plus `固有名詞`/`地名`
//!      2-part compounds where at least one constituent is non-rank-1 in Mozc by
//!      `>= 600` cost, such as `京丹波`, `中東欧`, `常磐大`), enforcing boundary-folded
//!      CRF energy floors (`>= existing_reading_min_energy + 1_100` and
//!      `>= existing_surface_min_energy + 1_000`) so context-free `B0+P+SysA` rank-1
//!      and existing words' `word_heteronym_log_reading_prior` remain mathematically
//!      invariant while lifting lattice recall for `WorkContext` and `Soh-LM`.
//! 3. Strict hygiene filters: excludes `人名` (surname/given-name clause-fusion
//!    hazards), pure-kana surfaces, lowercase/Titlecase/long-ALL-CAPS English
//!    glosses (`subscription`, `Graduate`, `COMMENT`), English ordinals (`1st`,
//!    `2nd`, `100th`), sokuon-assimilated stems (`れいがっ`), postal non-palatalized
//!    large-kana ghosts (`かみべっしよ`), untyped administrative-suffix aliases
//!    (`よしおか -> 吉岡村`), UniDic lemma reading mismatches (`check_kana_affix`),
//!    productive `-づくり -> -作り` fusions, and multi-bunsetsu phrase titles
//!    containing internal particles.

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
    pub tier: SudachiTier,
    /// Raw Sudachi cost (`1..=14_000`).
    pub raw_cost: i32,
    pub has_ascii_alnum: bool,
    /// True when `NormalizedForm` headword equals `surface` (or is empty),
    /// filtering out Kyujitai/archaic kanji and digit-mazegaki variants in Tier 3.
    pub is_canonical: bool,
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

/// Summary of base Mozc entries for a single reading, used to classify Tier 1/2/3
/// and enforce boundary-folded standalone energy floors without retaining vectors.
#[derive(Clone, Copy, Debug)]
pub struct ExistingReadingSummary {
    pub all_pure_kana: bool,
    pub min_cost: i16,
    pub min_energy: i32,
}

/// Summary of base Mozc entries for a single surface, used to preserve
/// `word_heteronym_log_reading_prior` invariance on all existing Mozc entries.
#[derive(Clone, Copy, Debug)]
pub struct ExistingSurfaceSummary {
    pub min_cost: i16,
    pub min_energy: i32,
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
        let kata_reading = fields[11].as_str();
        let reading = kata_to_hira(kata_reading);
        let is_core_place =
            tier == SudachiTier::Core && fields[6] == "固有名詞" && fields[7] == "地名";
        let max_rd_chars = if is_core_place { 16 } else { 18 };
        if !is_valid_hira_reading(&reading, max_rd_chars) {
            continue;
        }
        let rd_chars = reading.chars().count();
        if rd_chars < 3 {
            continue;
        }
        let Some(pos) = map_sudachi_pos(
            tier,
            &fields[5],
            &fields[6],
            &fields[7],
            &fields[8],
            scost,
            surf_raw_peek(&fields[0], &fields[4]),
            rd_chars,
        ) else {
            continue;
        };

        let surf_raw = if !fields[4].is_empty() {
            if !fields[0].is_empty() && !fields[0].eq_ignore_ascii_case(&fields[4]) {
                continue;
            }
            fields[4].as_str()
        } else {
            fields[0].as_str()
        };
        if reading.ends_with('っ') && !surf_raw.ends_with('っ') && !surf_raw.ends_with('ッ') {
            continue;
        }
        if reading.ends_with("づくり") && surf_raw.ends_with("作り") {
            continue;
        }
        if has_untyped_admin_suffix(surf_raw, &reading) {
            continue;
        }

        let brand = is_brand_ascii(surf_raw);
        let jp_ok = is_valid_jp_surface(
            surf_raw,
            &reading,
            kata_reading,
            pos.is_proper(),
            if rd_chars > 14 { 14 } else { 12 },
        );
        if !brand && !jp_ok {
            continue;
        }
        let has_ascii_alnum = brand || surf_raw.chars().any(|c| c.is_ascii_alphanumeric());
        let norm_head = fields[12].split(',').next().unwrap_or("");
        let is_canonical = norm_head.is_empty() || norm_head == surf_raw;
        candidates.push(SudachiCandidate {
            reading,
            surface: surf_raw.to_owned(),
            pos,
            tier,
            raw_cost: scost,
            has_ascii_alnum,
            is_canonical,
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
    existing_surfaces: &HashMap<String, ExistingSurfaceSummary>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
    pos_boundary_overhead: &HashMap<SudachiPos, i32>,
) -> Vec<(String, String, SudachiPos, i16)> {
    let mut sudachi_readings_by_surface: HashMap<&str, HashSet<&str>> = HashMap::new();
    for batch in batches {
        for cand in batch {
            sudachi_readings_by_surface
                .entry(cand.surface.as_str())
                .or_default()
                .insert(cand.reading.as_str());
        }
    }

    let mut chosen: HashMap<(String, String), (SudachiPos, i16)> = HashMap::new();
    let mut upsert = |reading: &str, surface: &str, pos: SudachiPos, cost: i16| {
        let key = (reading.to_owned(), surface.to_owned());
        match chosen.get_mut(&key) {
            Some(prev) if cost < prev.1 => *prev = (pos, cost),
            None => {
                chosen.insert(key, (pos, cost));
            }
            _ => {}
        }
    };

    for batch in batches {
        for cand in batch {
            if mozc_pair_costs.contains_key(&(cand.reading.clone(), cand.surface.clone())) {
                continue;
            }
            if has_palatalized_sibling(
                &cand.surface,
                &cand.reading,
                &sudachi_readings_by_surface,
                mozc_pair_costs,
            ) {
                continue;
            }

            let rd_chars = cand.reading.chars().count();
            let rd_chars_i32 = rd_chars as i32;
            let legacy_len_and_tier_ok = {
                let min_len = if cand.pos.is_proper() { 5 } else { 4 };
                let tier_ok = match cand.pos {
                    SudachiPos::ProperNoun => {
                        cand.tier != SudachiTier::NotCore || cand.raw_cost <= 9_000
                    }
                    SudachiPos::PlaceName => cand.tier != SudachiTier::NotCore,
                    _ => true,
                };
                (min_len..=14).contains(&rd_chars) && tier_ok
            };

            let existing_r = existing_readings.get(&cand.reading);
            let existing_s = existing_surfaces.get(&cand.surface);

            // Tier 2: reading exists in Mozc ONLY as pure kana, and Sudachi
            // supplies a brand / ASCII-mixed surface (`SDGs`, `1on1`).
            if let Some(er) = existing_r {
                if cand.has_ascii_alnum && er.all_pure_kana && legacy_len_and_tier_ok {
                    let t2_cost = (i32::from(er.min_cost) + 250).clamp(6_200, 11_500) as i16;
                    upsert(&cand.reading, &cand.surface, cand.pos, t2_cost);
                    continue;
                }
            }

            let two_part_gap = if !cand.has_ascii_alnum {
                min_two_part_mozc_homophone_gap(
                    &cand.reading,
                    &cand.surface,
                    existing_readings,
                    mozc_pair_costs,
                )
            } else {
                None
            };

            // Tier 1: truly OOV reading & truly OOV surface under legacy length/tier
            // bounds (preserves 100% of v0.6.0 Tier-1 admissions and cost curve).
            if existing_r.is_none()
                && existing_s.is_none()
                && two_part_gap.is_none()
                && legacy_len_and_tier_ok
            {
                let scaled =
                    (7_800 + (cand.raw_cost - 5_000).max(0) / 6 + 600 * (rd_chars_i32 - 4).max(0))
                        .clamp(7_800, 12_000) as i16;
                upsert(&cand.reading, &cand.surface, cand.pos, scaled);
                continue;
            }

            // Tier 3: energy-guarded secondary homophones, secondary readings,
            // short (`3..=4`-char) / `NotCore` expansions, and disambiguating
            // 2-part proper/place compounds (`京丹波`, `中東欧`, `常磐大`).
            if !is_eligible_tier3_surface(cand, rd_chars) {
                continue;
            }

            let mut cost_i32 =
                (7_400 + (cand.raw_cost - 5_000).max(0) / 5 + 450 * (rd_chars_i32 - 4).max(0))
                    .clamp(7_200, 12_000);

            if let Some((min_gap, min_two_part_base_cost)) = two_part_gap {
                // Only admit a 2-part Mozc concatenation when it is a pure-kanji
                // proper/place noun (or attested institutional/facility compound
                // such as `神川中学校`) whose constituent(s) trail Mozc's rank-1
                // homophones (`min_gap >= 250` for institutional suffixes, `>= 600`
                // for general proper/place compounds).
                let pure_kanji = cand.surface.chars().all(is_kanji);
                let is_inst = has_institutional_or_place_suffix(&cand.surface);
                let ok_2part = if is_inst {
                    cand.pos.is_proper() && pure_kanji && min_gap >= 250 && cand.raw_cost <= 17_500
                } else {
                    cand.pos.is_proper() && pure_kanji && min_gap >= 600 && cand.raw_cost <= 11_500
                };
                if !ok_2part {
                    continue;
                }
                let margin_2part = if is_inst { 1_050 } else { 1_500 };
                cost_i32 = if is_inst {
                    (min_two_part_base_cost + margin_2part).clamp(7_400, 12_800)
                } else {
                    cost_i32.max(min_two_part_base_cost + margin_2part)
                };
            }

            let b_sud = pos_boundary_overhead.get(&cand.pos).copied().unwrap_or(0);
            if let Some(er) = existing_r {
                let floor_r = (er.min_energy + 1_100 - b_sud).max(i32::from(er.min_cost) + 1_100);
                cost_i32 = cost_i32.max(floor_r);
            }
            if let Some(es) = existing_s {
                let floor_s = (es.min_energy + 1_000 - b_sud).max(i32::from(es.min_cost) + 1_000);
                cost_i32 = cost_i32.max(floor_s);
            }
            if cost_i32 > 13_200 {
                continue;
            }
            upsert(&cand.reading, &cand.surface, cand.pos, cost_i32 as i16);
        }
    }

    let mut out: Vec<(String, String, SudachiPos, i16)> = chosen
        .into_iter()
        .map(|((r, s), (pos, c))| (r, s, pos, c))
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

/// Returns `Some((min_homophone_gap, min_two_part_rank1_sum))` when `(reading, surface)`
/// can be decomposed into two existing common Mozc pairs `(r1, s1) + (r2, s2)`
/// (`cost <= 9,500`), where `min_homophone_gap = (c1 - min_cost[r1]) + (c2 - min_cost[r2])`.
fn min_two_part_mozc_homophone_gap(
    reading: &str,
    surface: &str,
    existing_readings: &HashMap<String, ExistingReadingSummary>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
) -> Option<(i32, i32)> {
    let mut best: Option<(i32, i32)> = None;
    for (r_idx, _) in reading.char_indices().skip(1) {
        let r1 = &reading[..r_idx];
        let r2 = &reading[r_idx..];
        let (Some(er1), Some(er2)) = (existing_readings.get(r1), existing_readings.get(r2)) else {
            continue;
        };
        for (s_idx, _) in surface.char_indices().skip(1) {
            let s1 = &surface[..s_idx];
            let s2 = &surface[s_idx..];
            let (Some(&c1), Some(&c2)) = (
                mozc_pair_costs.get(&(r1.to_owned(), s1.to_owned())),
                mozc_pair_costs.get(&(r2.to_owned(), s2.to_owned())),
            ) else {
                continue;
            };
            if c1 <= 9_500 && c2 <= 9_500 {
                let gap = (i32::from(c1) - i32::from(er1.min_cost)).max(0)
                    + (i32::from(c2) - i32::from(er2.min_cost)).max(0);
                let base_sum = i32::from(er1.min_cost) + i32::from(er2.min_cost);
                if best.is_none_or(|(prev_gap, _)| gap < prev_gap) {
                    best = Some((gap, base_sum));
                }
            }
        }
    }
    best
}

fn has_palatalized_sibling(
    surface: &str,
    reading: &str,
    sudachi_readings_by_surface: &HashMap<&str, HashSet<&str>>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
) -> bool {
    let sibs = sudachi_readings_by_surface.get(surface);
    for (big, small) in [('や', 'ゃ'), ('ゆ', 'ゅ'), ('よ', 'ょ'), ('つ', 'っ')] {
        if !reading.contains(big) {
            continue;
        }
        for (b_idx, ch) in reading.char_indices() {
            if ch != big {
                continue;
            }
            let mut alt = String::with_capacity(reading.len());
            alt.push_str(&reading[..b_idx]);
            alt.push(small);
            alt.push_str(&reading[b_idx + ch.len_utf8()..]);
            if sibs.is_some_and(|set| set.contains(alt.as_str()))
                || mozc_pair_costs.contains_key(&(alt, surface.to_owned()))
            {
                return true;
            }
        }
    }
    false
}

fn is_eligible_tier3_surface(cand: &SudachiCandidate, rd_chars: usize) -> bool {
    if cand.reading.starts_with('ぢ') || cand.reading.starts_with('づ') {
        return false;
    }
    if is_brand_ascii(&cand.surface) {
        return rd_chars >= 4;
    }
    if !cand.is_canonical && !cand.has_ascii_alnum {
        return false;
    }
    // Skip digit+kanji variants (`1次選考`, `1級`) already composed by Mozc numeral rules.
    if cand.surface.chars().any(|c| c.is_ascii_digit()) {
        return false;
    }
    let kanji_cnt = cand.surface.chars().filter(|&c| is_kanji(c)).count();
    if kanji_cnt == 0 {
        return false;
    }
    let pure_kanji = cand.surface.chars().all(is_kanji);
    if rd_chars <= 4 && !pure_kanji {
        let allowed_4char_brand = rd_chars == 4
            && cand.has_ascii_alnum
            && [
                "Web", "Mac", "Win", "Net", "App", "Git", "Pro", "Air", "Pay",
            ]
            .iter()
            .any(|p| cand.surface.starts_with(p));
        if !allowed_4char_brand {
            return false;
        }
    }
    let kata_cnt = cand.surface.chars().filter(|&c| is_kata(c)).count();
    !(kata_cnt > 0 && kanji_cnt < 2 && kata_cnt < 3)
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

fn has_institutional_or_place_suffix(surf: &str) -> bool {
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

fn surf_raw_peek<'a>(idx_form: &'a str, headword: &'a str) -> &'a str {
    if !headword.is_empty() {
        headword
    } else {
        idx_form
    }
}

#[allow(clippy::too_many_arguments)]
fn map_sudachi_pos(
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
    // Only extend `max_scost` beyond the base hygiene ceiling for attested C-mode
    // institutional/facility compounds (`神川中学校` = 15,035, `国立競技場` = 16,069),
    // preventing bulk `notcore_lex.csv` entertainment titles from bloating the lattice.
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

fn is_valid_hira_reading(s: &str, max_chars: usize) -> bool {
    if s.is_empty() || s.starts_with('ー') {
        return false;
    }
    let count = s.chars().count();
    count <= max_chars && s.chars().all(|c| is_hira(c) || c == 'ー')
}

fn has_untyped_admin_suffix(surf: &str, rd: &str) -> bool {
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

fn is_valid_jp_surface(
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
    fn filters_hygiene_hazards_and_preserves_collision_safe_tier1_tier2_tier3() {
        let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
ai推論,5145,5145,9920,AI推論,名詞,普通名詞,サ変可能,*,*,*,エーアイスイロン,
sdgs,5144,5144,5000,SDGs,名詞,普通名詞,一般,*,*,*,エスディージーズ,
1on1,5144,5144,9000,,名詞,普通名詞,一般,*,*,*,ワンオンワン,
web会議,5144,5144,9777,Web会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ,\"ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ\"
霊山寺,5146,5146,10500,霊山寺,名詞,固有名詞,一般,*,*,*,レイザンジ,霊山寺
京丹波,5147,5147,9219,京丹波,名詞,固有名詞,地名,一般,*,*,キョウタンバ,京丹波
神川中学校,4792,5146,15035,,名詞,固有名詞,一般,*,*,*,カミカワチュウガッコウ,
吉岡,5147,5147,10000,吉岡村,名詞,固有名詞,地名,一般,*,*,ヨシオカ,吉岡村
一擧,5144,5144,6754,一擧,名詞,普通名詞,一般,*,*,*,イッキョ,\"一挙,名詞,普通名詞,一般,*,*,*,イッキョ\"
subscription,5144,5144,5000,subscription,名詞,普通名詞,一般,*,*,*,サブスクリプション,
comment,5145,5145,5000,COMMENT,名詞,普通名詞,サ変可能,*,*,*,コメント,
2nd,5144,5144,3854,2nd,名詞,普通名詞,一般,*,*,*,セカンド,
命の奇跡,5146,5146,8000,命の奇跡,名詞,固有名詞,一般,*,*,*,イノチノキセキ,
一般の寡夫,5144,5144,12000,一般の寡夫,名詞,普通名詞,一般,*,*,*,イッパンノカフ,一般の寡夫
霊学,5144,5144,7000,霊学,名詞,普通名詞,一般,*,*,*,レイガッ,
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
                min_energy: 7_500,
            },
        );
        existing_readings.insert(
            "わんおんわん".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 6_200,
                min_energy: 7_700,
            },
        );
        existing_readings.insert(
            "うぇぶかいぎ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 6_100,
                min_energy: 7_600,
            },
        );
        existing_readings.insert(
            "いっきょ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_800,
                min_energy: 6_300,
            },
        );
        existing_readings.insert(
            "くらぶ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: true,
                min_cost: 4_500,
                min_energy: 6_000,
            },
        );
        existing_readings.insert(
            "かんけいしゃ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_800,
                min_energy: 6_300,
            },
        );
        existing_readings.insert(
            "きょう".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 3_100,
                min_energy: 4_600,
            },
        );
        existing_readings.insert(
            "たんば".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 5_200,
                min_energy: 6_700,
            },
        );
        existing_readings.insert(
            "かみかわ".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_836,
                min_energy: 6_336,
            },
        );
        existing_readings.insert(
            "ちゅうがっこう".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_195,
                min_energy: 5_695,
            },
        );

        let mut existing_surfaces = HashMap::new();
        existing_surfaces.insert(
            "霊山寺".to_owned(),
            ExistingSurfaceSummary {
                min_cost: 7_200,
                min_energy: 9_100,
            },
        );

        let mut mozc_pair_costs = HashMap::new();
        mozc_pair_costs.insert(("くらぶ".to_owned(), "クラブ".to_owned()), 4_500);
        mozc_pair_costs.insert(("かんけいしゃ".to_owned(), "関係者".to_owned()), 4_800);
        mozc_pair_costs.insert(("きょう".to_owned(), "今日".to_owned()), 3_100);
        mozc_pair_costs.insert(("きょう".to_owned(), "京".to_owned()), 7_500);
        mozc_pair_costs.insert(("たんば".to_owned(), "丹波".to_owned()), 5_200);
        mozc_pair_costs.insert(("かみかわ".to_owned(), "上川".to_owned()), 4_836);
        mozc_pair_costs.insert(("かみかわ".to_owned(), "神川".to_owned()), 5_293);
        mozc_pair_costs.insert(("ちゅうがっこう".to_owned(), "中学校".to_owned()), 4_195);
        mozc_pair_costs.insert(("りょうぜんじ".to_owned(), "霊山寺".to_owned()), 7_200);
        mozc_pair_costs.insert(("うぇぶかいぎ".to_owned(), "ウェブ会議".to_owned()), 6_100);

        let mut pos_overhead = HashMap::new();
        pos_overhead.insert(SudachiPos::Noun, 1_500);
        pos_overhead.insert(SudachiPos::SahenNoun, 1_500);
        pos_overhead.insert(SudachiPos::ProperNoun, 1_900);
        pos_overhead.insert(SudachiPos::PlaceName, 1_900);

        let selected = select_collision_safe_entries(
            &[streamed.candidates],
            &existing_readings,
            &existing_surfaces,
            &mozc_pair_costs,
            &pos_overhead,
        );
        let pairs: Vec<(&str, &str)> = selected
            .iter()
            .map(|(r, s, _, _)| (r.as_str(), s.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("うぇぶかいぎ", "Web会議"),
                ("えすでぃーじーず", "SDGs"),
                ("えーあいすいろん", "AI推論"),
                ("かみかわちゅうがっこう", "神川中学校"),
                ("きょうたんば", "京丹波"),
                ("れいざんじ", "霊山寺"),
                ("わんおんわん", "1on1"),
            ]
        );
        // Verify Tier-3 energy floors on `Web会議` and `霊山寺`.
        let web_cost = selected
            .iter()
            .find(|(_, s, _, _)| s == "Web会議")
            .unwrap()
            .3;
        assert!(i32::from(web_cost) + 1_500 >= 7_600 + 1_050);
        let reizan_cost = selected
            .iter()
            .find(|(_, s, _, _)| s == "霊山寺")
            .unwrap()
            .3;
        assert!(i32::from(reizan_cost) >= 7_200 + 1_000);
    }
}
