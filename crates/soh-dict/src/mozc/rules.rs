//! Parsers for upstream Mozc grammar files (`id.def`, `connection_single_column.txt`,
//! `boundary.def`, `segmenter.def`, `user_pos.def`) and reading wave-dash normalization.

use std::collections::HashMap;

use crate::pattern::Pattern;

use super::{fail, InputFile, MozcError, MozcErrorKind, Report, FULLWIDTH_TILDE, WAVE_DASH};

/// Lines of a rule file that are not empty and not comments, with their
/// line numbers.
pub(super) fn rule_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line.trim_end_matches('\r')))
        .filter(|(_, line)| !line.trim().is_empty() && !line.starts_with('#'))
}

pub(super) fn parse_id_def(text: &str) -> Result<Vec<&str>, MozcError> {
    let file = InputFile::IdDef;
    let mut features: Vec<&str> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let content = raw.trim_end();
        if content.is_empty() {
            continue;
        }
        let Some((id, feature)) = content.split_once(' ') else {
            return fail(file, line, MozcErrorKind::FieldCount);
        };
        if id.parse::<usize>().ok() != Some(features.len()) {
            return fail(file, line, MozcErrorKind::BadIdOrder);
        }
        if features.last().is_some_and(|before| *before >= feature) {
            return fail(file, line, MozcErrorKind::BadIdOrder);
        }
        features.push(feature);
    }
    if features.is_empty() || features.len() > 0x1_0000 {
        return fail(file, 0, MozcErrorKind::BadIdOrder);
    }
    Ok(features)
}

pub(super) fn parse_connection(text: &str, ids: usize) -> Result<Vec<i16>, MozcError> {
    let file = InputFile::Connection;
    let mut numbers = text.split_ascii_whitespace();
    if numbers.next().and_then(|n| n.parse::<usize>().ok()) != Some(ids) {
        return fail(file, 1, MozcErrorKind::BadMatrixSize);
    }
    let mut costs: Vec<i16> = Vec::with_capacity(ids * ids);
    for (index, number) in numbers.enumerate() {
        match number.parse::<i16>() {
            Ok(cost) => costs.push(cost),
            Err(_) => return fail(file, index + 2, MozcErrorKind::BadNumber),
        }
    }
    if costs.len() != ids * ids {
        return fail(file, 0, MozcErrorKind::BadMatrixSize);
    }
    if let Some(first) = costs.first_mut() {
        *first = 0;
    }
    Ok(costs)
}

fn field_pattern(text: &str) -> Option<Pattern> {
    Pattern::parse(&text.replace('*', "[^,]+")).ok()
}

/// The PREFIX cost of every left id and the SUFFIX cost of every right id.
pub(super) fn parse_boundary_costs(
    text: &str,
    features: &[&str],
    report: &mut Report,
) -> Result<(Vec<u16>, Vec<u16>), MozcError> {
    let file = InputFile::Boundary;
    let mut prefix: Vec<(Pattern, u16)> = Vec::new();
    let mut suffix: Vec<(Pattern, u16)> = Vec::new();
    for (line, content) in rule_lines(text) {
        let fields: Vec<&str> = content.split_whitespace().collect();
        let (Some(label), Some(feature), Some(cost)) =
            (fields.first(), fields.get(1), fields.get(2))
        else {
            return fail(file, line, MozcErrorKind::FieldCount);
        };
        let Ok(cost) = cost.parse::<u16>() else {
            return fail(file, line, MozcErrorKind::BadNumber);
        };
        let mut anchored = format!("^{}", feature.replace('*', "[^,]+"));
        if !anchored.ends_with(',') {
            anchored.push_str("(?:,|$)");
        }
        let Ok(pattern) = Pattern::parse(&anchored) else {
            return fail(file, line, MozcErrorKind::BadPattern);
        };
        match *label {
            "PREFIX" => prefix.push((pattern, cost)),
            "SUFFIX" => suffix.push((pattern, cost)),
            _ => return fail(file, line, MozcErrorKind::BadKeyword),
        }
    }
    report.prefix_rules = prefix.len();
    report.suffix_rules = suffix.len();
    let first_match = |rules: &[(Pattern, u16)], feature: &str| {
        rules
            .iter()
            .find(|(pattern, _)| pattern.matches_start(feature))
            .map_or(0, |(_, cost)| *cost)
    };
    let prefix_costs = features.iter().map(|f| first_match(&prefix, f)).collect();
    let suffix_costs = features.iter().map(|f| first_match(&suffix, f)).collect();
    Ok((prefix_costs, suffix_costs))
}

/// Folds `boundary.def` PREFIX/SUFFIX costs into the row and column of the
/// sentence edges (`id 0` on both sides).
pub(super) fn fold_boundary_costs(
    connection: &mut [i16],
    ids: usize,
    prefix_costs: &[u16],
    suffix_costs: &[u16],
) -> Result<(), MozcError> {
    let add = |cell: &mut i16, cost: u16| -> Result<(), MozcError> {
        let sum = i32::from(*cell) + i32::from(cost);
        *cell = i16::try_from(sum).map_err(|_| MozcError {
            file: InputFile::Boundary,
            line: 0,
            kind: MozcErrorKind::CostOutOfRange,
        })?;
        Ok(())
    };
    for (left, &cost) in prefix_costs.iter().enumerate().skip(1) {
        if let Some(cell) = connection.get_mut(left) {
            add(cell, cost)?;
        }
    }
    for (right, &cost) in suffix_costs.iter().enumerate().skip(1) {
        if let Some(cell) = connection.get_mut(right * ids) {
            add(cell, cost)?;
        }
    }
    Ok(())
}

/// The boundary table of `segmenter.def`: for every `(right, left)` id pair,
/// whether a segment starts between them.
pub(super) fn parse_segmenter(
    text: &str,
    features: &[&str],
    report: &mut Report,
) -> Result<Vec<bool>, MozcError> {
    let file = InputFile::Segmenter;
    let ids = features.len();
    let mut results: Vec<bool> = Vec::new();
    let mut left_sides: Vec<Vec<u64>> = vec![Vec::new(); ids];
    let mut right_sides: Vec<Vec<u64>> = vec![Vec::new(); ids];
    for (line, content) in rule_lines(text) {
        let fields: Vec<&str> = content.split_whitespace().collect();
        let [before, after, result] = fields.as_slice() else {
            return fail(file, line, MozcErrorKind::FieldCount);
        };
        let result = match result.to_lowercase().as_str() {
            "true" => true,
            "false" => false,
            _ => return fail(file, line, MozcErrorKind::BadKeyword),
        };
        let rule = results.len();
        results.push(result);
        for (side, sides) in [(before, &mut left_sides), (after, &mut right_sides)] {
            let pattern = if *side == "*" {
                None
            } else {
                match field_pattern(side) {
                    Some(pattern) => Some(pattern),
                    None => return fail(file, line, MozcErrorKind::BadPattern),
                }
            };
            let mut matched_any = false;
            for (feature, bits) in features.iter().zip(sides.iter_mut()) {
                if rule.is_multiple_of(64) {
                    bits.push(0);
                }
                let matches = pattern
                    .as_ref()
                    .is_none_or(|pattern| pattern.matches_start(feature));
                if matches {
                    matched_any = true;
                    if let Some(word) = bits.last_mut() {
                        *word |= 1 << (rule % 64);
                    }
                }
            }
            if !matched_any {
                return fail(file, line, MozcErrorKind::PatternMatchesNothing);
            }
        }
    }
    report.segmenter_rules = results.len();

    let mut table = vec![true; ids * ids];
    let mut boundaries = 0usize;
    for (right, (before, row)) in left_sides.iter().zip(table.chunks_mut(ids)).enumerate() {
        for (left, (after, cell)) in right_sides.iter().zip(row.iter_mut()).enumerate() {
            let decided = if right == 0 || left == 0 {
                true
            } else {
                before
                    .iter()
                    .zip(after)
                    .enumerate()
                    .find_map(|(word, (b, a))| {
                        let both = b & a;
                        (both != 0).then(|| word * 64 + both.trailing_zeros() as usize)
                    })
                    .and_then(|rule| results.get(rule).copied())
                    .unwrap_or(true)
            };
            *cell = decided;
            boundaries += usize::from(decided);
        }
    }
    report.boundary_cells = boundaries;
    Ok(table)
}

/// The part-of-speech names of `user_pos.def` that stand for one part of
/// speech of `id.def` (the names without a conjugation), with that id.
pub(super) fn parse_user_pos<'a>(
    text: &'a str,
    id_of: &HashMap<&str, u16>,
) -> HashMap<&'a str, u16> {
    let mut names = HashMap::new();
    for (_, content) in rule_lines(text) {
        let fields: Vec<&str> = content.split_whitespace().collect();
        let [name, _, conjugation, feature, ..] = fields.as_slice() else {
            continue;
        };
        if *conjugation != "*" {
            continue;
        }
        let mut padded = (*feature).to_owned();
        while padded.split(',').count() < 7 {
            padded.push_str(",*");
        }
        if let Some(&id) = id_of.get(padded.as_str()) {
            names.entry(*name).or_insert(id);
        }
    }
    names
}

/// Own rule: the reading as the core can produce it (`U+FF5E` -> `U+301C`).
pub(super) fn typed_reading(reading: &str, report: &mut Report) -> String {
    if reading.contains(FULLWIDTH_TILDE) {
        report.readings_rewritten += 1;
        reading.replace(FULLWIDTH_TILDE, WAVE_DASH)
    } else {
        reading.to_owned()
    }
}
