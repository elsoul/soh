//! Base Mozc dictionary (`dictionary00..09.txt`), filter (`dictionary_filter.tsv`),
//! auxiliary (`aux_dictionary.tsv`), and manual/extra word (`places.tsv`,
//! `words.tsv`, `--extra-words`) ingestion.

use std::collections::{HashMap, HashSet};

use soh_core::dict::compile::PartEntry;

use crate::pattern::Pattern;

use super::entry_calibrate::EntryCostCalibrationIds;
use super::rules::{parse_user_pos, typed_reading};
use super::{
    fail, InputFile, Inputs, ManualWords, MozcError, MozcErrorKind, Report, FULLWIDTH_PUNCT_MIRRORS,
};

struct BaseWord<'a> {
    surface: &'a str,
    left: u16,
    right: u16,
    cost: i16,
}

struct ManualWord<'a> {
    file: InputFile,
    line: usize,
    reading: &'a str,
    surface: &'a str,
    id: u16,
    cost: Option<i16>,
}

struct AuxRow<'a> {
    line: usize,
    reading: &'a str,
    surface: &'a str,
    base_reading: &'a str,
    base_surface: &'a str,
    offset: i32,
}

pub(super) fn parse_filters(filter_text: &str) -> Result<Vec<(Pattern, Pattern)>, MozcError> {
    let mut filters = Vec::new();
    for (index, raw) in filter_text.lines().enumerate() {
        let content = raw.trim_end_matches('\r');
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let Some((reading, surface)) = content.split_once('\t') else {
            return fail(InputFile::Filter, index + 1, MozcErrorKind::FieldCount);
        };
        match (Pattern::parse(reading), Pattern::parse(surface)) {
            (Ok(reading), Ok(surface)) => filters.push((reading, surface)),
            _ => return fail(InputFile::Filter, index + 1, MozcErrorKind::BadPattern),
        }
    }
    Ok(filters)
}

fn parse_aux_rows(aux_text: &str) -> Result<Vec<AuxRow<'_>>, MozcError> {
    let mut aux_rows = Vec::new();
    for (index, raw) in aux_text.lines().enumerate() {
        let content = raw.trim_end();
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = content.split('\t').collect();
        let [reading, surface, base_reading, base_surface, offset] = fields.as_slice() else {
            return fail(InputFile::Aux, index + 1, MozcErrorKind::FieldCount);
        };
        let Ok(offset) = offset.parse::<i32>() else {
            return fail(InputFile::Aux, index + 1, MozcErrorKind::BadNumber);
        };
        aux_rows.push(AuxRow {
            line: index + 1,
            reading,
            surface,
            base_reading,
            base_surface,
            offset,
        });
    }
    Ok(aux_rows)
}

fn parse_manual_words<'a>(
    inputs: &'a Inputs,
    id_of: &HashMap<&str, u16>,
) -> Result<Vec<ManualWord<'a>>, MozcError> {
    use MozcErrorKind::*;
    type WordGroup<'a> = (&'a Option<ManualWords>, fn(usize) -> InputFile);
    let mut manual_words = Vec::new();
    let word_groups: [WordGroup<'a>; 2] = [
        (&inputs.manual, InputFile::Manual),
        (&inputs.extra_words, InputFile::ExtraWords),
    ];
    for (group_opt, make_file) in word_groups {
        let Some(group) = group_opt else {
            continue;
        };
        let names = parse_user_pos(&group.user_pos, id_of);
        for (file, text) in group.files.iter().enumerate() {
            let input_file = make_file(file);
            for (index, raw) in text.lines().enumerate() {
                let content = raw.trim_end();
                if content.is_empty() || content.starts_with('#') {
                    continue;
                }
                let fields: Vec<&str> = content.split('\t').collect();
                let (reading, surface, name, explicit_cost) = match fields.as_slice() {
                    [reading, surface, name] => (*reading, *surface, *name, None),
                    [reading, surface, name, cost_str]
                        if matches!(input_file, InputFile::ExtraWords(_)) =>
                    {
                        let Ok(cost) = cost_str.parse::<i16>() else {
                            return fail(input_file, index + 1, BadNumber);
                        };
                        if cost < 0 {
                            return fail(input_file, index + 1, BadNumber);
                        }
                        (*reading, *surface, *name, Some(cost))
                    }
                    _ => return fail(input_file, index + 1, FieldCount),
                };
                let Some(&id) = names.get(name).or_else(|| id_of.get(name)) else {
                    return fail(input_file, index + 1, UnknownPartOfSpeech);
                };
                manual_words.push(ManualWord {
                    file: input_file,
                    line: index + 1,
                    reading,
                    surface,
                    id,
                    cost: explicit_cost,
                });
            }
        }
    }
    Ok(manual_words)
}

pub(super) fn load_base_aux_and_manual_entries(
    inputs: &Inputs,
    id_of: &HashMap<&str, u16>,
    ids: usize,
    connection: &[i16],
    filters: &[(Pattern, Pattern)],
    report: &mut Report,
) -> Result<Vec<PartEntry>, MozcError> {
    use MozcErrorKind::*;
    let aux_rows = parse_aux_rows(&inputs.aux)?;
    let manual_words = parse_manual_words(inputs, id_of)?;

    let mut watched: HashMap<&str, Vec<BaseWord<'_>>> = HashMap::new();
    for row in &aux_rows {
        watched.entry(row.reading).or_default();
        watched.entry(row.base_reading).or_default();
    }
    for word in &manual_words {
        watched.entry(word.reading).or_default();
    }
    let mut costs_of: HashMap<u16, Vec<i16>> =
        manual_words.iter().map(|w| (w.id, Vec::new())).collect();

    let cost_cal_ids = EntryCostCalibrationIds::resolve(id_of, connection);
    let mut halfwidth_punct: Vec<(&'static str, u16, u16, i16)> = Vec::new();
    let mut existing_fullwidth_punct: HashSet<(String, String, u16, u16)> = HashSet::new();
    let mut entries: Vec<PartEntry> = Vec::new();
    for (file, text) in inputs.dictionaries.iter().enumerate() {
        let file = InputFile::Dictionary(file);
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.trim_end_matches('\r');
            if content.is_empty() {
                continue;
            }
            report.dictionary_lines += 1;
            let mut fields = content.split('\t');
            let (Some(reading), Some(left), Some(right), Some(cost), Some(surface)) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
            ) else {
                return fail(file, line, FieldCount);
            };
            if fields.next().is_some() {
                report.spelling_corrections += 1;
            }
            let (Ok(left), Ok(right), Ok(cost)) = (
                left.parse::<usize>(),
                right.parse::<usize>(),
                cost.parse::<i16>(),
            ) else {
                return fail(file, line, BadNumber);
            };
            if cost < 0 {
                return fail(file, line, BadNumber);
            }
            if left >= ids || right >= ids {
                report.outside_matrix += 1;
                continue;
            }
            if left == 0 || right == 0 {
                return fail(file, line, WordUsesEdgeId);
            }
            let (left, right) = (left as u16, right as u16);
            if let Some(words) = watched.get_mut(reading) {
                words.push(BaseWord {
                    surface,
                    left,
                    right,
                    cost,
                });
            }
            if left == right {
                if let Some(costs) = costs_of.get_mut(&left) {
                    costs.push(cost);
                }
            }
            if filters
                .iter()
                .any(|(r, s)| r.matches_all(reading) && s.matches_all(surface))
            {
                report.filtered_out += 1;
                continue;
            }
            let (left, right, cost) =
                cost_cal_ids.calibrate_entry(reading, surface, left, right, cost);
            if reading == surface {
                for &(ascii, fullwidth) in &FULLWIDTH_PUNCT_MIRRORS {
                    if reading == ascii {
                        halfwidth_punct.push((fullwidth, left, right, cost));
                    } else if reading == fullwidth {
                        existing_fullwidth_punct.insert((
                            fullwidth.to_owned(),
                            fullwidth.to_owned(),
                            left,
                            right,
                        ));
                    }
                }
            }
            entries.push(PartEntry {
                reading: typed_reading(reading, report),
                surface: surface.to_owned(),
                left,
                right,
                cost,
            });
        }
    }
    for (fullwidth, left, right, cost) in halfwidth_punct {
        if existing_fullwidth_punct.insert((
            fullwidth.to_owned(),
            fullwidth.to_owned(),
            left,
            right,
        )) {
            entries.push(PartEntry {
                reading: fullwidth.to_owned(),
                surface: fullwidth.to_owned(),
                left,
                right,
                cost,
            });
            report.fullwidth_punct_mirrored += 1;
        }
    }

    let in_base = |reading: &str, surface: &str, left: u16, right: u16| {
        watched.get(reading).is_some_and(|words| {
            words
                .iter()
                .any(|word| word.surface == surface && word.left == left && word.right == right)
        })
    };
    let mut added: HashSet<(&str, &str, u16, u16)> = HashSet::new();
    for row in &aux_rows {
        let bases: Vec<&BaseWord<'_>> = watched
            .get(row.base_reading)
            .map(|words| {
                words
                    .iter()
                    .filter(|word| word.surface == row.base_surface)
                    .collect()
            })
            .unwrap_or_default();
        if bases.is_empty() {
            return fail(InputFile::Aux, row.line, MissingBaseWord);
        }
        for base in bases {
            if in_base(row.reading, row.surface, base.left, base.right) {
                continue;
            }
            let cost = (i32::from(base.cost) + row.offset).clamp(0, i32::from(i16::MAX));
            entries.push(PartEntry {
                reading: typed_reading(row.reading, report),
                surface: row.surface.to_owned(),
                left: base.left,
                right: base.right,
                cost: cost as i16,
            });
            added.insert((row.reading, row.surface, base.left, base.right));
            report.aux_added += 1;
        }
    }

    for costs in costs_of.values_mut() {
        costs.sort_unstable();
    }
    for word in &manual_words {
        let is_extra = matches!(word.file, InputFile::ExtraWords(_));
        if in_base(word.reading, word.surface, word.id, word.id)
            || added.contains(&(word.reading, word.surface, word.id, word.id))
        {
            if is_extra {
                report.extra_words_already_present += 1;
            } else {
                report.manual_already_present += 1;
            }
            continue;
        }
        let cost = match word.cost {
            Some(c) => c,
            None => {
                let costs = costs_of.get(&word.id).map_or(&[][..], Vec::as_slice);
                let Some(&median) = costs.get(costs.len().saturating_sub(1) / 2) else {
                    return fail(word.file, word.line, UnknownPartOfSpeech);
                };
                median
            }
        };
        entries.push(PartEntry {
            reading: typed_reading(word.reading, report),
            surface: word.surface.to_owned(),
            left: word.id,
            right: word.id,
            cost,
        });
        added.insert((word.reading, word.surface, word.id, word.id));
        if is_extra {
            report.extra_words_added += 1;
        } else {
            report.manual_added += 1;
        }
    }

    Ok(entries)
}
