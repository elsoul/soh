//! Neutral text-form parser for dictionary `meta`, `connection`, `boundary`, and `entries` TSVs.

use crate::dict::format::MAX_LABEL_BYTES;
use crate::dict::{Specials, WordClass};
use crate::lattice::MAX_UNKNOWN_KANA_CHARS;

use super::{
    CompileError, CompileErrorKind, Meta, PartEntry, SourceFile, Tables, MAX_CELLS,
    MAX_READING_BYTES, MAX_SURFACE_BYTES,
};

pub(super) fn fail<T>(
    file: SourceFile,
    line: usize,
    kind: CompileErrorKind,
) -> Result<T, CompileError> {
    Err(CompileError { file, line, kind })
}

fn data_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line.trim_end_matches('\r')))
}

pub(super) fn parse_meta(text: &str) -> Result<Meta, CompileError> {
    use CompileErrorKind::*;
    let file = SourceFile::Meta;
    let mut label: Option<String> = None;
    let mut ids: [Option<u16>; 2] = [None, None];
    let mut classes: [Option<(WordClass, i32)>; 4] = [None; 4];
    let mut margin: Option<u32> = None;
    let mut unknown_kana_max_chars: Option<u32> = None;
    for (line, raw) in data_lines(text) {
        let content = raw.trim();
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let (key, rest) = match content.split_once([' ', '\t']) {
            Some((key, rest)) => (key, rest.trim()),
            None => (content, ""),
        };
        let values: Vec<&str> = rest.split_whitespace().collect();
        let id = |index: usize| -> Result<u16, CompileError> {
            values
                .get(index)
                .and_then(|value| value.parse::<u16>().ok())
                .ok_or(CompileError {
                    file,
                    line,
                    kind: BadValue,
                })
        };
        let cost = |index: usize| -> Result<i32, CompileError> {
            values
                .get(index)
                .and_then(|value| value.parse::<i32>().ok())
                .filter(|cost| (-1_000_000..=1_000_000).contains(cost))
                .ok_or(CompileError {
                    file,
                    line,
                    kind: BadValue,
                })
        };
        match key {
            "label" => {
                if label.is_some() {
                    return fail(file, line, DuplicateKey);
                }
                if rest.is_empty()
                    || rest.len() > MAX_LABEL_BYTES
                    || rest.chars().any(char::is_control)
                {
                    return fail(file, line, BadLabel);
                }
                label = Some(rest.to_owned());
            }
            "path_cost_margin" => {
                if margin.is_some() {
                    return fail(file, line, DuplicateKey);
                }
                if values.len() != 1 {
                    return fail(file, line, FieldCount);
                }
                margin = Some(cost(0)?.try_into().map_err(|_| CompileError {
                    file,
                    line,
                    kind: BadValue,
                })?);
            }
            "unknown_kana_max_chars" => {
                if unknown_kana_max_chars.is_some() {
                    return fail(file, line, DuplicateKey);
                }
                if values.len() != 1 {
                    return fail(file, line, FieldCount);
                }
                let limit = values
                    .first()
                    .and_then(|value| value.parse::<u32>().ok())
                    .filter(|limit| {
                        usize::try_from(*limit)
                            .is_ok_and(|limit| (1..=MAX_UNKNOWN_KANA_CHARS).contains(&limit))
                    });
                let Some(limit) = limit else {
                    return fail(file, line, BadValue);
                };
                unknown_kana_max_chars = Some(limit);
            }
            "bos_right_id" | "eos_left_id" => {
                let slot = usize::from(key == "eos_left_id");
                if values.len() != 1 {
                    return fail(file, line, FieldCount);
                }
                let value = id(0)?;
                match ids.get_mut(slot) {
                    Some(entry) if entry.is_none() => *entry = Some(value),
                    _ => return fail(file, line, DuplicateKey),
                }
            }
            "unknown_kana" | "number" | "literal" | "symbol" => {
                let slot = match key {
                    "unknown_kana" => 0,
                    "number" => 1,
                    "literal" => 2,
                    _ => 3,
                };
                let expected = if slot == 0 { 4 } else { 3 };
                if values.len() != expected {
                    return fail(file, line, FieldCount);
                }
                let class = WordClass {
                    left: id(0)?,
                    right: id(1)?,
                    cost: cost(2)?,
                };
                let per_char = if slot == 0 { cost(3)? } else { 0 };
                match classes.get_mut(slot) {
                    Some(entry) if entry.is_none() => *entry = Some((class, per_char)),
                    _ => return fail(file, line, DuplicateKey),
                }
            }
            _ => return fail(file, line, UnknownKey),
        }
    }
    let missing = CompileError {
        file,
        line: 0,
        kind: MissingKey,
    };
    let [Some(bos_right), Some(eos_left)] = ids else {
        return Err(missing);
    };
    let [Some((unknown_kana, unknown_kana_per_char)), Some((number, _)), Some((literal, _)), Some((symbol, _))] =
        classes
    else {
        return Err(missing);
    };
    Ok(Meta {
        label: label.ok_or(missing)?,
        specials: Specials {
            bos_right,
            eos_left,
            unknown_kana,
            unknown_kana_per_char,
            number,
            literal,
            symbol,
            path_cost_margin: margin.unwrap_or(0),
            unknown_kana_max_chars: unknown_kana_max_chars.unwrap_or(0),
        },
    })
}

/// Parses `*`, `7` or `3-9` into an inclusive range below `count`.
fn parse_ids(token: &str, count: usize) -> Option<(usize, usize)> {
    let (first, last) = if token == "*" {
        (0, count.checked_sub(1)?)
    } else if let Some((first, last)) = token.split_once('-') {
        (first.parse().ok()?, last.parse().ok()?)
    } else {
        let id: usize = token.parse().ok()?;
        (id, id)
    };
    (first <= last && last < count).then_some((first, last))
}

/// Parses the cell lines shared by the connection and boundary texts into
/// `cells`, and checks that every cell was set.
fn parse_cells<'a, T: Copy>(
    file: SourceFile,
    lines: impl Iterator<Item = (usize, &'a str)>,
    right_count: usize,
    left_count: usize,
    cells: &mut [T],
    allow_rows: bool,
    parse_value: impl Fn(&str) -> Option<T>,
) -> Result<(), CompileError> {
    use CompileErrorKind::*;
    let mut set = vec![false; cells.len()];
    for (line, raw) in lines {
        let content = raw.trim();
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = content.split_whitespace().collect();
        if allow_rows && tokens.first() == Some(&"row") {
            if tokens.len() != left_count + 2 {
                return fail(file, line, FieldCount);
            }
            let Some(right) = tokens
                .get(1)
                .and_then(|token| token.parse::<usize>().ok())
                .filter(|&right| right < right_count)
            else {
                return fail(file, line, BadId);
            };
            for (left, token) in tokens.iter().skip(2).enumerate() {
                let Some(value) = parse_value(token) else {
                    return fail(file, line, BadCost);
                };
                let cell = right * left_count + left;
                if let (Some(slot), Some(flag)) = (cells.get_mut(cell), set.get_mut(cell)) {
                    *slot = value;
                    *flag = true;
                }
            }
            continue;
        }
        let [rights, lefts, value] = tokens.as_slice() else {
            return fail(file, line, FieldCount);
        };
        let (Some((right_first, right_last)), Some((left_first, left_last))) =
            (parse_ids(rights, right_count), parse_ids(lefts, left_count))
        else {
            return fail(file, line, BadId);
        };
        let Some(value) = parse_value(value) else {
            return fail(file, line, BadCost);
        };
        for right in right_first..=right_last {
            let from = right * left_count + left_first;
            let to = right * left_count + left_last;
            if let (Some(slots), Some(flags)) = (cells.get_mut(from..=to), set.get_mut(from..=to)) {
                slots.fill(value);
                flags.fill(true);
            }
        }
    }
    if set.iter().all(|&flag| flag) {
        Ok(())
    } else {
        fail(file, 0, IncompleteTable)
    }
}

pub(super) fn parse_tables(connection: &str, boundary: &str) -> Result<Tables, CompileError> {
    use CompileErrorKind::*;
    let file = SourceFile::Connection;
    let mut lines = data_lines(connection).filter(|(_, line)| {
        let content = line.trim();
        !content.is_empty() && !content.starts_with('#')
    });
    let Some((line, size)) = lines.next() else {
        return fail(file, 0, BadSize);
    };
    let counts: Vec<Option<usize>> = size
        .split_whitespace()
        .map(|token| {
            token
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=0x1_0000).contains(n))
        })
        .collect();
    let [Some(right_count), Some(left_count)] = counts.as_slice() else {
        return fail(file, line, BadSize);
    };
    let (right_count, left_count) = (*right_count, *left_count);
    let cells = right_count * left_count;
    if cells > MAX_CELLS {
        return fail(file, line, BadSize);
    }
    let mut tables = Tables {
        right_count,
        left_count,
        connection: vec![0; cells],
        boundary: vec![true; cells],
    };
    parse_cells(
        file,
        lines,
        right_count,
        left_count,
        &mut tables.connection,
        true,
        |token| token.parse::<i16>().ok(),
    )?;
    parse_cells(
        SourceFile::Boundary,
        data_lines(boundary),
        right_count,
        left_count,
        &mut tables.boundary,
        false,
        |token| match token {
            "0" => Some(false),
            "1" => Some(true),
            _ => None,
        },
    )?;
    Ok(tables)
}

pub(super) fn parse_entries(
    texts: &[&str],
    tables: &Tables,
) -> Result<Vec<PartEntry>, CompileError> {
    use CompileErrorKind::*;
    let mut entries = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        let file = SourceFile::Entries(index);
        for (line, raw) in data_lines(text) {
            if raw.is_empty() || (raw.starts_with('#') && !raw.contains('\t')) {
                continue;
            }
            let fields: Vec<&str> = raw.split('\t').collect();
            let [reading, surface, left, right, cost] = fields.as_slice() else {
                return fail(file, line, FieldCount);
            };
            for text in [reading, surface] {
                if text.is_empty() || text.chars().any(char::is_control) {
                    return fail(file, line, BadText);
                }
            }
            if reading.len() > MAX_READING_BYTES || surface.len() > MAX_SURFACE_BYTES {
                return fail(file, line, TextTooLong);
            }
            let (Some(left), Some(right)) = (
                left.parse::<u16>()
                    .ok()
                    .filter(|&id| usize::from(id) < tables.left_count),
                right
                    .parse::<u16>()
                    .ok()
                    .filter(|&id| usize::from(id) < tables.right_count),
            ) else {
                return fail(file, line, BadId);
            };
            let Ok(cost) = cost.parse::<i16>() else {
                return fail(file, line, BadCost);
            };
            entries.push(PartEntry {
                reading: (*reading).to_owned(),
                surface: (*surface).to_owned(),
                left,
                right,
                cost,
            });
        }
    }
    Ok(entries)
}
