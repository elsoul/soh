//! Collision-safe, non-redundant modern & domain vocabulary importer for
//! Apache-2.0 `SudachiDict` (`small_lex.csv`, `core_lex.csv`, `notcore_lex.csv`).
//!
//! Submodules:
//! - [`hygiene`]: POS mapping, reading/surface script validation, and ASCII brand guards.
//! - [`select`]: Tier-1/2/3 collision-safe & boundary-energy-guarded candidate selection.
//! - [`kanji_priors`]: 1-kanji standalone heteronym reading-prior deltas and
//!   compound-contaminated 1-kanji general-noun cost offset derivation.

mod hygiene;
mod kanji_priors;
mod select;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead};

use soh_core::text::kata_reading_to_hiragana;

use crate::sha256::Hasher;

pub use kanji_priors::{compute_1kanji_general_noun_cost_offsets, compute_1kanji_heteronym_priors};
pub use select::select_collision_safe_entries;
pub use soh_core::text::is_pure_kana;

use hygiene::{
    has_untyped_admin_suffix, is_brand_ascii, is_valid_hira_reading, is_valid_jp_surface,
    map_sudachi_pos, split_csv_line, surf_raw_peek,
};
use kanji_priors::record_single_and_lead_kanji_stats;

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

/// Leading-kanji compound/stem cost minima and `small_lex.csv` `LeftId` (`語種`)
/// mora statistics streamed from `SudachiDict`.
#[derive(Clone, Debug, Default)]
pub struct SudachiLeadKanjiStats {
    pub lead_any_min: HashMap<char, i32>,
    pub lead_prefix_min: HashMap<(char, String), i32>,
    pub standalone_lids: HashMap<(char, String), Vec<u16>>,
    pub free_numeral_pairs: HashSet<(char, String)>,
    pub lid_1kanji_mora_stats: HashMap<u16, (u32, u32)>,
    pub affix_min: HashMap<(char, String), i32>,
    pub other_pos_pairs: HashSet<(char, String)>,
    pub disabled_nominal_pairs: HashSet<(char, String)>,
}

impl SudachiLeadKanjiStats {
    pub fn merge_from(&mut self, other: Self) {
        for (ch, cost) in other.lead_any_min {
            self.lead_any_min
                .entry(ch)
                .and_modify(|p| *p = (*p).min(cost))
                .or_insert(cost);
        }
        for (k, cost) in other.lead_prefix_min {
            self.lead_prefix_min
                .entry(k)
                .and_modify(|p| *p = (*p).min(cost))
                .or_insert(cost);
        }
        for (k, lids) in other.standalone_lids {
            let dst = self.standalone_lids.entry(k).or_default();
            for lid in lids {
                if !dst.contains(&lid) {
                    dst.push(lid);
                }
            }
        }
        self.free_numeral_pairs.extend(other.free_numeral_pairs);
        for (lid, (tot, ge3)) in other.lid_1kanji_mora_stats {
            let entry = self.lid_1kanji_mora_stats.entry(lid).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(tot);
            entry.1 = entry.1.saturating_add(ge3);
        }
        for (k, cost) in other.affix_min {
            self.affix_min
                .entry(k)
                .and_modify(|p| *p = (*p).min(cost))
                .or_insert(cost);
        }
        self.other_pos_pairs.extend(other.other_pos_pairs);
        self.disabled_nominal_pairs
            .extend(other.disabled_nominal_pairs);
    }
}

/// Summary returned after streaming one Sudachi CSV file.
#[derive(Clone, Debug)]
pub struct StreamedSudachiCsv {
    pub role: String,
    pub sha256: String,
    pub bytes: u64,
    pub rows_read: usize,
    pub candidates: Vec<SudachiCandidate>,
    pub single_kanji_standalone: HashMap<(char, String), i32>,
    pub single_kanji_any: HashMap<(char, String), i32>,
    pub lead_kanji_stats: SudachiLeadKanjiStats,
}

/// Summary of base Mozc entries for a single reading.
#[derive(Clone, Copy, Debug)]
pub struct ExistingReadingSummary {
    pub all_pure_kana: bool,
    pub min_cost: i16,
    pub min_energy: i32,
}

/// Summary of base Mozc entries for a single surface.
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
    let mut single_kanji_standalone: HashMap<(char, String), i32> = HashMap::new();
    let mut single_kanji_any: HashMap<(char, String), i32> = HashMap::new();
    let mut lead_kanji_stats = SudachiLeadKanjiStats::default();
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
        if trimmed.is_empty() || !split_csv_line(trimmed, &mut fields) || fields.len() < 13 {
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
        let reading = kata_reading_to_hiragana(kata_reading);
        let is_core_place =
            tier == SudachiTier::Core && fields[6] == "固有名詞" && fields[7] == "地名";
        let max_rd_chars = if is_core_place { 16 } else { 18 };
        if !is_valid_hira_reading(&reading, max_rd_chars) {
            continue;
        }
        let rd_chars = reading.chars().count();
        let sp = surf_raw_peek(&fields[0], &fields[4]);
        record_single_and_lead_kanji_stats(
            tier,
            &fields,
            sp,
            &reading,
            rd_chars,
            scost,
            &mut single_kanji_standalone,
            &mut single_kanji_any,
            &mut lead_kanji_stats,
        );
        if rd_chars < 3 {
            continue;
        }
        let Some(pos) = map_sudachi_pos(
            tier, &fields[5], &fields[6], &fields[7], &fields[8], scost, sp, rd_chars,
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
        if (reading.ends_with('っ') && !surf_raw.ends_with('っ') && !surf_raw.ends_with('ッ'))
            || (reading.ends_with("づくり") && surf_raw.ends_with("作り"))
            || has_untyped_admin_suffix(surf_raw, &reading)
        {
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
        single_kanji_standalone,
        single_kanji_any,
        lead_kanji_stats,
    })
}
