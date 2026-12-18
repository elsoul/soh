//! Post-base lexicon ingestion for `SudachiDict`, `symbol.tsv`, and `emoji_data.tsv`.

use std::collections::{HashMap, HashSet};

use soh_core::dict::compile::PartEntry;

use crate::pattern::Pattern;
use crate::sudachi::{
    is_pure_kana, select_collision_safe_entries, ExistingReadingSummary, ExistingSurfaceSummary,
    SudachiPos,
};

use super::rules::{parse_user_pos, typed_reading};
use super::{
    fail, InputFile, MozcError, MozcErrorKind, Report, SudachiInputs, EMOJI_COST, EMOJI_ZWJ_COST,
    FULLWIDTH_TILDE, MAX_SUPPORTED_EMOJI_MAJOR_VERSION, SYMBOL_DICT_COST, SYMBOL_DICT_PRIMARY_COST,
    WAVE_DASH, ZWJ,
};

/// Own rule: accept only symbol/emoji readings composed solely of hiragana
/// (`ぁ..=ゖ`, `ゝ`, `ゞ`) and prolonged sound mark `ー` (U+30FC).
fn is_emoji_reading(reading: &str) -> bool {
    !reading.is_empty()
        && reading
            .chars()
            .all(|c| matches!(c, 'ぁ'..='ゖ' | 'ゝ' | 'ゞ' | 'ー'))
}

/// Own rule: accept unversioned `emoji_data.tsv` rows and finalized Unicode
/// Emoji versions up to `E{MAX_SUPPORTED_EMOJI_MAJOR_VERSION}.x`, rejecting
/// unreleased future draft tags (`E18.0`+) that render as `[?]` tofu.
fn is_supported_emoji_version(version_field: Option<&str>) -> bool {
    let Some(raw) = version_field.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let Some(rest) = raw.strip_prefix('E') else {
        return true;
    };
    let major_str = rest.split('.').next().unwrap_or(rest);
    major_str
        .parse::<u32>()
        .is_ok_and(|major| major <= MAX_SUPPORTED_EMOJI_MAJOR_VERSION)
}

pub(super) fn append_sudachi_entries(
    sudachi: &SudachiInputs,
    id_of: &HashMap<&str, u16>,
    ids: usize,
    connection: &[i16],
    filters: &[(Pattern, Pattern)],
    entries: &mut Vec<PartEntry>,
    report: &mut Report,
) -> Result<(), MozcError> {
    let names = parse_user_pos(&sudachi.user_pos, id_of);
    let mut pos_boundary_overhead: HashMap<SudachiPos, i32> = HashMap::new();
    for spos in [
        SudachiPos::Noun,
        SudachiPos::SahenNoun,
        SudachiPos::NaAdjStem,
        SudachiPos::ProperNoun,
        SudachiPos::PlaceName,
    ] {
        let pos_name = spos.user_pos_name();
        if let Some(&id) = names.get(pos_name).or_else(|| id_of.get(pos_name)) {
            let uid = usize::from(id);
            let overhead = i32::from(connection[uid]) + i32::from(connection[uid * ids]);
            pos_boundary_overhead.insert(spos, overhead);
        }
    }
    let mut existing_readings: HashMap<String, ExistingReadingSummary> =
        HashMap::with_capacity(entries.len() / 2);
    let mut existing_surfaces: HashMap<String, ExistingSurfaceSummary> =
        HashMap::with_capacity(entries.len() / 2);
    let mut mozc_pair_costs: HashMap<(String, String), i16> =
        HashMap::with_capacity(entries.len() / 2);
    for e in entries.iter() {
        let pure = is_pure_kana(&e.surface);
        let energy = i32::from(connection[usize::from(e.left)])
            + i32::from(e.cost)
            + i32::from(connection[usize::from(e.right) * ids]);
        existing_readings
            .entry(e.reading.clone())
            .and_modify(|sum| {
                sum.all_pure_kana &= pure;
                if e.cost < sum.min_cost {
                    sum.min_cost = e.cost;
                }
                if energy < sum.min_energy {
                    sum.min_energy = energy;
                }
            })
            .or_insert(ExistingReadingSummary {
                all_pure_kana: pure,
                min_cost: e.cost,
                min_energy: energy,
            });
        existing_surfaces
            .entry(e.surface.clone())
            .and_modify(|sum| {
                if e.cost < sum.min_cost {
                    sum.min_cost = e.cost;
                }
                if energy < sum.min_energy {
                    sum.min_energy = energy;
                }
            })
            .or_insert(ExistingSurfaceSummary {
                min_cost: e.cost,
                min_energy: energy,
            });
        mozc_pair_costs
            .entry((e.reading.clone(), e.surface.clone()))
            .and_modify(|prev| {
                if e.cost < *prev {
                    *prev = e.cost;
                }
            })
            .or_insert(e.cost);
    }
    let selected = select_collision_safe_entries(
        &sudachi.batches,
        &existing_readings,
        &existing_surfaces,
        &mozc_pair_costs,
        &pos_boundary_overhead,
    );
    for (reading, surface, spos, cost) in selected {
        if filters
            .iter()
            .any(|(r, s)| r.matches_all(&reading) && s.matches_all(&surface))
        {
            report.filtered_out += 1;
            continue;
        }
        let pos_name = spos.user_pos_name();
        let Some(&id) = names.get(pos_name).or_else(|| id_of.get(pos_name)) else {
            return fail(InputFile::Sudachi, 0, MozcErrorKind::UnknownPartOfSpeech);
        };
        entries.push(PartEntry {
            reading: typed_reading(&reading, report),
            surface,
            left: id,
            right: id,
            cost,
        });
        report.sudachi_added += 1;
    }
    Ok(())
}

pub(super) fn append_symbol_entries(
    symbols: &str,
    symbol_id: u16,
    entries: &mut Vec<PartEntry>,
    report: &mut Report,
) -> Result<(), MozcError> {
    let mut seen_symbol_pairs: HashSet<(String, String)> = entries
        .iter()
        .map(|e| (e.reading.clone(), e.surface.clone()))
        .collect();
    for (index, raw) in symbols.lines().enumerate() {
        let content = raw.trim_end_matches('\r');
        if content.trim().is_empty() || content.starts_with('#') || content.starts_with("POS\t") {
            continue;
        }
        let mut fields = content.split('\t');
        let (Some(_pos), Some(surface), Some(readings)) =
            (fields.next(), fields.next(), fields.next())
        else {
            return fail(InputFile::Symbols, index + 1, MozcErrorKind::FieldCount);
        };
        let _desc = fields.next();
        let _add_desc = fields.next();
        let category = fields.next().unwrap_or("").trim();
        let surface = surface.trim();
        if surface.is_empty() {
            continue;
        }
        let is_primary = category
            .split_whitespace()
            .any(|c| matches!(c, "GENERAL" | "OTHER"));
        let cost = if is_primary {
            SYMBOL_DICT_PRIMARY_COST
        } else {
            SYMBOL_DICT_COST
        };
        for token in readings.split_whitespace() {
            let rewritten = token.contains(FULLWIDTH_TILDE);
            let reading = if rewritten {
                token.replace(FULLWIDTH_TILDE, WAVE_DASH)
            } else {
                token.to_owned()
            };
            if !is_emoji_reading(&reading) {
                report.symbol_readings_skipped += 1;
                continue;
            }
            if !seen_symbol_pairs.insert((reading.clone(), surface.to_owned())) {
                continue;
            }
            if rewritten {
                report.readings_rewritten += 1;
            }
            entries.push(PartEntry {
                reading,
                surface: surface.to_owned(),
                left: symbol_id,
                right: symbol_id,
                cost,
            });
            report.symbols_added += 1;
        }
    }
    Ok(())
}

pub(super) fn append_emoji_entries(
    emoji: &str,
    symbol_id: u16,
    entries: &mut Vec<PartEntry>,
    report: &mut Report,
) -> Result<(), MozcError> {
    for (index, raw) in emoji.lines().enumerate() {
        let content = raw.trim_end_matches('\r');
        if content.trim().is_empty() || content.starts_with('#') {
            continue;
        }
        let mut fields = content.split('\t');
        let (Some(_codepoint), Some(surface), Some(readings)) =
            (fields.next(), fields.next(), fields.next())
        else {
            return fail(InputFile::Emoji, index + 1, MozcErrorKind::FieldCount);
        };
        let unicode_version = fields.nth(3);
        let surface = surface.trim();
        if surface.is_empty() {
            continue;
        }
        if !is_supported_emoji_version(unicode_version) {
            report.emoji_readings_skipped += readings.split_whitespace().count();
            continue;
        }
        let cost = if surface.contains(ZWJ) {
            EMOJI_ZWJ_COST
        } else {
            EMOJI_COST
        };
        for token in readings.split_whitespace() {
            let rewritten = token.contains(FULLWIDTH_TILDE);
            let reading = if rewritten {
                token.replace(FULLWIDTH_TILDE, WAVE_DASH)
            } else {
                token.to_owned()
            };
            if !is_emoji_reading(&reading) {
                report.emoji_readings_skipped += 1;
                continue;
            }
            if rewritten {
                report.readings_rewritten += 1;
            }
            entries.push(PartEntry {
                reading,
                surface: surface.to_owned(),
                left: symbol_id,
                right: symbol_id,
                cost,
            });
            report.emoji_added += 1;
        }
    }
    Ok(())
}
