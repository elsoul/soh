//! Compiles the neutral text form of a dictionary into the byte image that
//! [`super::Dictionary`] reads.
//!
//! The text form is four kinds of UTF-8 text. It says nothing about parts of
//! speech: ids are numbers whose meaning belongs to whoever wrote the data.
//!
//! **meta** — one `key value...` line per item, separated by spaces or TABs.
//! Lines that start with `#` and empty lines are skipped. Every key is
//! required once.
//!
//! ```text
//! label         <text>                 short name of the data, up to 128 bytes
//! bos_right_id  <id>                   right id of the sentence start
//! eos_left_id   <id>                   left id of the sentence end
//! unknown_kana  <left> <right> <cost> <cost per character>
//! number        <left> <right> <cost>  a run of ASCII digits
//! literal       <left> <right> <cost>  a run of characters kept as typed
//! symbol        <left> <right> <cost>  one Japanese punctuation mark
//! path_cost_margin <cost>              optional; see below
//! unknown_kana_max_chars <characters>  optional; see below
//! ```
//!
//! `path_cost_margin` limits the candidates of a segment that are taken from
//! paths through the lattice to those that cost at most this much more than
//! the cheapest one. Without the key, or with 0, there is no limit.
//!
//! `unknown_kana_max_chars` is the longest run of kana the core offers as
//! one unknown word, from 1 to the core's own limit (16). A longer run is
//! covered by several unknown words in a row, each with the cost of
//! `unknown_kana`. Without the key the core's limit applies.
//!
//! **connection** — tokens separated by spaces or TABs; `#` lines and empty
//! lines are skipped. The first line is `<right ids> <left ids>`. Every
//! other line sets costs for (right id of the word before, left id of the
//! word after):
//!
//! ```text
//! <right> <left> <cost>          one cell; an id may be `*` or a range `a-b`
//! row <right> <cost> <cost> ...  one whole row, one cost per left id
//! ```
//!
//! Later lines override earlier ones. Every cell must be set. Costs are
//! integers from -32768 to 32767; lower is preferred.
//!
//! **boundary** — the same cell lines with the value `1` (a segment starts
//! between the two words) or `0` (the second word belongs to the segment of
//! the first). Every cell must be set.
//!
//! **entries** — one entry per line, exactly five fields separated by one
//! TAB each: reading, surface, left id, right id, cost. A line that starts
//! with `#` and has no TAB is a comment; empty lines are skipped. The
//! reading is what the core's romaji table produces: hiragana and ー for
//! kana, ASCII as typed. A reading in katakana is never matched. Several
//! entries files are read as one. Entries that agree in reading, surface
//! and both ids are merged, keeping the lowest cost.
//!
//! Errors name the file, the line and the kind of problem, never the text.

use std::collections::HashSet;

use super::format::{
    at, checksum, section, CONNECTION_RECORD, ENTRY_RECORD, FORMAT_VERSION, HEADER_SIZE_V2, MAGIC,
    MAX_LABEL_BYTES, SECTION_ALIGNMENT, SECTION_COUNT_V1, SECTION_COUNT_V2,
};
use super::ranking::{self, RankingParts};
use super::{Specials, WordClass};
use crate::lattice::MAX_UNKNOWN_KANA_CHARS;

/// The text of one dictionary.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    pub meta: &'a str,
    /// One or more entries texts, read in order.
    pub entries: &'a [&'a str],
    pub connection: &'a str,
    pub boundary: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceFile {
    Meta,
    /// The entries text at this position of [`Source::entries`].
    Entries(usize),
    Connection,
    Boundary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileErrorKind {
    /// A meta line whose key is not one of the defined keys.
    UnknownKey,
    /// A meta key that appeared before.
    DuplicateKey,
    /// A required meta key is absent (reported with line 0).
    MissingKey,
    /// A value is absent, not a number, or out of range for its field.
    BadValue,
    /// The label is empty, too long, or has a control character.
    BadLabel,
    /// The wrong number of fields on a line.
    FieldCount,
    /// The first connection line is not two counts from 1 to 65536.
    BadSize,
    /// An id, or a range of ids, that is not below the count of its side.
    BadId,
    /// A cost that is not an integer from -32768 to 32767.
    BadCost,
    /// A cell of the connection or boundary table was never set (line 0).
    IncompleteTable,
    /// A reading or surface that is empty or has a control character.
    BadText,
    /// A reading or surface that is longer than the format can store.
    TextTooLong,
    /// More data than the format's 32-bit offsets can address (line 0).
    TooLarge,
    /// An invalid ranking weight or table entry.
    BadRanking,
}

/// A problem in the source. `line` is 1-based; 0 means the file as a whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub file: SourceFile,
    pub line: usize,
    pub kind: CompileErrorKind,
}

/// What a compilation produced, besides the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileStats {
    pub entries: usize,
    pub readings: usize,
    pub surfaces: usize,
    /// Entry lines dropped because an entry with the same reading, surface
    /// and ids had a lower or equal cost.
    pub merged: usize,
    pub left_ids: usize,
    pub right_ids: usize,
}

#[derive(Clone, Debug)]
pub struct Compiled {
    pub image: Vec<u8>,
    pub stats: CompileStats,
}

/// Longest surface the entry record can describe, in bytes.
const MAX_SURFACE_BYTES: usize = u16::MAX as usize;
/// Longest reading accepted, in bytes. Far above anything the lattice can
/// match (256 scalar values).
const MAX_READING_BYTES: usize = 4096;
/// Largest table accepted: 2^27 cells is 256 MiB of connection costs.
const MAX_CELLS: usize = 1 << 27;

/// One entry of a dictionary that is being put together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartEntry {
    pub reading: String,
    pub surface: String,
    pub left: u16,
    pub right: u16,
    pub cost: i16,
}

/// A whole dictionary in memory, before it is laid out as an image. The
/// text form is parsed into this; a converter of other data can fill it in
/// directly and call [`build`].
#[derive(Clone, Debug)]
pub struct Parts {
    pub label: String,
    pub specials: Specials,
    pub right_count: usize,
    pub left_count: usize,
    /// One cost per cell, `right id of the word before * left_count + left
    /// id of the word after`.
    pub connection: Vec<i16>,
    /// One flag per cell, indexed the same way: true where a segment starts
    /// between the two words.
    pub boundary: Vec<bool>,
    /// In any order. Entries that agree in reading, surface and both ids are
    /// merged, keeping the lowest cost.
    pub entries: Vec<PartEntry>,
    /// Optional word-pair and word-preference ranking table (`section::RANKING`).
    pub ranking: Option<RankingParts>,
}

/// Why [`build`] refused its input. Carries no text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildError {
    /// The label is empty, too long, or has a control character.
    BadLabel,
    /// An id count is not from 1 to 65536, the tables are too large, or a
    /// table does not have one value per cell.
    BadSize,
    /// An id that is not below the count of its side.
    BadId,
    /// A reading or surface that is empty or has a control character.
    BadText,
    /// A reading or surface that is longer than the format can store.
    TextTooLong,
    /// More data than the format's 32-bit offsets can address.
    TooLarge,
    /// An invalid ranking weight or table entry.
    BadRanking,
}

impl From<BuildError> for CompileErrorKind {
    fn from(error: BuildError) -> CompileErrorKind {
        match error {
            BuildError::BadLabel => CompileErrorKind::BadLabel,
            BuildError::BadSize => CompileErrorKind::BadSize,
            BuildError::BadId => CompileErrorKind::BadId,
            BuildError::BadText => CompileErrorKind::BadText,
            BuildError::TextTooLong => CompileErrorKind::TextTooLong,
            BuildError::TooLarge => CompileErrorKind::TooLarge,
            BuildError::BadRanking => CompileErrorKind::BadRanking,
        }
    }
}

struct Meta {
    label: String,
    specials: Specials,
}

struct Tables {
    right_count: usize,
    left_count: usize,
    connection: Vec<i16>,
    boundary: Vec<bool>,
}

fn fail<T>(file: SourceFile, line: usize, kind: CompileErrorKind) -> Result<T, CompileError> {
    Err(CompileError { file, line, kind })
}

fn data_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line.trim_end_matches('\r')))
}

fn parse_meta(text: &str) -> Result<Meta, CompileError> {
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

fn parse_tables(connection: &str, boundary: &str) -> Result<Tables, CompileError> {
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

fn parse_entries(texts: &[&str], tables: &Tables) -> Result<Vec<PartEntry>, CompileError> {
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

/// Sorts by reading, then cost, keeping source order among equals, and
/// drops entries that repeat the reading, surface and ids of a cheaper one.
/// Returns the number of dropped entries.
fn sort_and_merge(entries: &mut Vec<PartEntry>) -> usize {
    entries.sort_by(|a, b| {
        a.reading
            .as_bytes()
            .cmp(b.reading.as_bytes())
            .then(a.cost.cmp(&b.cost))
    });
    let before = entries.len();
    let mut keep = vec![true; entries.len()];
    let mut start = 0;
    while start < entries.len() {
        let reading = entries.get(start).map(|entry| entry.reading.as_str());
        let mut end = start;
        while end < entries.len() && entries.get(end).map(|entry| entry.reading.as_str()) == reading
        {
            end += 1;
        }
        let mut seen: HashSet<(&str, u16, u16)> = HashSet::new();
        for index in start..end {
            if let (Some(entry), Some(flag)) = (entries.get(index), keep.get_mut(index)) {
                *flag = seen.insert((entry.surface.as_str(), entry.left, entry.right));
            }
        }
        start = end;
    }
    let mut flags = keep.into_iter();
    entries.retain(|_| flags.next().unwrap_or(true));
    before - entries.len()
}

/// The image under construction: a header-sized hole, then the sections.
struct Writer {
    bytes: Vec<u8>,
    sections: [(u64, u64); SECTION_COUNT_V2],
}

impl Writer {
    fn new() -> Writer {
        Writer {
            bytes: vec![0; HEADER_SIZE_V2],
            sections: [(0, 0); SECTION_COUNT_V2],
        }
    }

    fn section(&mut self, index: usize, content: &[u8]) {
        while !self.bytes.len().is_multiple_of(SECTION_ALIGNMENT) {
            self.bytes.push(0);
        }
        if let Some(slot) = self.sections.get_mut(index) {
            *slot = (self.bytes.len() as u64, content.len() as u64);
        }
        self.bytes.extend_from_slice(content);
    }

    fn put(&mut self, offset: usize, value: &[u8]) {
        if let Some(slot) = self.bytes.get_mut(offset..offset + value.len()) {
            slot.copy_from_slice(value);
        }
    }

    fn put_class(&mut self, offset: usize, class: WordClass) {
        self.put(offset, &class.left.to_le_bytes());
        self.put(offset + 2, &class.right.to_le_bytes());
        self.put(offset + 4, &class.cost.to_le_bytes());
    }
}

fn index_record(out: &mut Vec<u8>, offset: u32, len: u32, first: u32, count: u32) {
    for value in [offset, len, first, count] {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// True when every id the made-up words use exists in the tables.
fn specials_in_range(specials: &Specials, right_count: usize, left_count: usize) -> bool {
    let classes = [
        specials.unknown_kana,
        specials.number,
        specials.literal,
        specials.symbol,
    ];
    usize::from(specials.bos_right) < right_count
        && usize::from(specials.eos_left) < left_count
        && classes.iter().all(|class| {
            usize::from(class.left) < left_count && usize::from(class.right) < right_count
        })
}

/// Compiles a source in the text form into an image.
pub fn compile(source: &Source<'_>) -> Result<Compiled, CompileError> {
    let meta = parse_meta(source.meta)?;
    let tables = parse_tables(source.connection, source.boundary)?;
    if !specials_in_range(&meta.specials, tables.right_count, tables.left_count) {
        return fail(SourceFile::Meta, 0, CompileErrorKind::BadId);
    }
    let entries = parse_entries(source.entries, &tables)?;
    build(Parts {
        label: meta.label,
        specials: meta.specials,
        right_count: tables.right_count,
        left_count: tables.left_count,
        connection: tables.connection,
        boundary: tables.boundary,
        entries,
        ranking: None,
    })
    .map_err(|error| CompileError {
        file: SourceFile::Entries(0),
        line: 0,
        kind: error.into(),
    })
}

/// Lays a dictionary out as an image. Everything the text parser checks line
/// by line is checked here again for the whole, so the image is valid
/// whoever filled in the parts.
pub fn build(parts: Parts) -> Result<Compiled, BuildError> {
    build_with_heteronym_priors(parts, &[])
}

/// Like [`build`], additionally embedding 1-kanji standalone reading-prior
/// deltas into `section::RANKING` (`FLAG_HETERONYM_PRIORS`).
pub fn build_with_heteronym_priors(
    parts: Parts,
    heteronym_priors: &[super::ranking::HeteronymReadingPrior],
) -> Result<Compiled, BuildError> {
    let Parts {
        label,
        specials,
        right_count,
        left_count,
        connection,
        boundary,
        mut entries,
        ranking,
    } = parts;
    if label.is_empty() || label.len() > MAX_LABEL_BYTES || label.chars().any(char::is_control) {
        return Err(BuildError::BadLabel);
    }
    let counts_ok = (1..=0x1_0000).contains(&right_count) && (1..=0x1_0000).contains(&left_count);
    let cells = right_count.saturating_mul(left_count);
    if !counts_ok || cells > MAX_CELLS || connection.len() != cells || boundary.len() != cells {
        return Err(BuildError::BadSize);
    }
    if !specials_in_range(&specials, right_count, left_count) {
        return Err(BuildError::BadId);
    }
    for entry in &entries {
        for text in [&entry.reading, &entry.surface] {
            if text.is_empty() || text.chars().any(char::is_control) {
                return Err(BuildError::BadText);
            }
        }
        if entry.reading.len() > MAX_READING_BYTES || entry.surface.len() > MAX_SURFACE_BYTES {
            return Err(BuildError::TextTooLong);
        }
        if usize::from(entry.left) >= left_count || usize::from(entry.right) >= right_count {
            return Err(BuildError::BadId);
        }
    }
    let meta = Meta { label, specials };
    let tables = Tables {
        right_count,
        left_count,
        connection,
        boundary,
    };

    let merged = sort_and_merge(&mut entries);
    let narrow = |value: usize| u32::try_from(value).map_err(|_| BuildError::TooLarge);
    let entry_count = narrow(entries.len())?;

    // Surfaces: each distinct one once, in byte order, with the entries that
    // have it.
    let mut by_surface: Vec<u32> = (0..entry_count).collect();
    let surface_of = |entry: u32| {
        entries
            .get(entry as usize)
            .map_or("", |entry| entry.surface.as_str())
    };
    by_surface.sort_by(|&a, &b| {
        surface_of(a)
            .as_bytes()
            .cmp(surface_of(b).as_bytes())
            .then(a.cmp(&b))
    });
    let mut surface_pool: Vec<u8> = Vec::new();
    let mut surface_index: Vec<u8> = Vec::new();
    let mut surface_refs: Vec<u8> = Vec::with_capacity(entries.len() * 4);
    let mut surface_offsets: Vec<u32> = vec![0; entries.len()];
    let mut surface_count = 0u32;
    let mut max_surface_chars = 0usize;
    let mut position = 0usize;
    while position < by_surface.len() {
        let surface = by_surface
            .get(position)
            .map_or("", |&entry| surface_of(entry));
        let mut end = position;
        while by_surface
            .get(end)
            .is_some_and(|&entry| surface_of(entry) == surface)
        {
            end += 1;
        }
        let offset = narrow(surface_pool.len())?;
        surface_pool.extend_from_slice(surface.as_bytes());
        narrow(surface_pool.len())?;
        index_record(
            &mut surface_index,
            offset,
            narrow(surface.len())?,
            narrow(position)?,
            narrow(end - position)?,
        );
        for &entry in by_surface.get(position..end).unwrap_or(&[]) {
            surface_refs.extend_from_slice(&entry.to_le_bytes());
            if let Some(slot) = surface_offsets.get_mut(entry as usize) {
                *slot = offset;
            }
        }
        max_surface_chars = max_surface_chars.max(surface.chars().count());
        surface_count += 1;
        position = end;
    }

    // Readings and entry records, in the sorted order of `entries`.
    let mut reading_pool: Vec<u8> = Vec::new();
    let mut reading_index: Vec<u8> = Vec::new();
    let mut records: Vec<u8> = Vec::with_capacity(entries.len() * ENTRY_RECORD);
    let mut reading_count = 0u32;
    let mut max_reading_chars = 0usize;
    let mut position = 0usize;
    while position < entries.len() {
        let reading = entries
            .get(position)
            .map_or("", |entry| entry.reading.as_str());
        let mut end = position;
        while entries
            .get(end)
            .is_some_and(|entry| entry.reading == reading)
        {
            end += 1;
        }
        let offset = narrow(reading_pool.len())?;
        reading_pool.extend_from_slice(reading.as_bytes());
        narrow(reading_pool.len())?;
        index_record(
            &mut reading_index,
            offset,
            narrow(reading.len())?,
            narrow(position)?,
            narrow(end - position)?,
        );
        for index in position..end {
            let (Some(entry), Some(&surface_offset)) =
                (entries.get(index), surface_offsets.get(index))
            else {
                continue;
            };
            records.extend_from_slice(&reading_count.to_le_bytes());
            records.extend_from_slice(&surface_offset.to_le_bytes());
            records.extend_from_slice(&(entry.surface.len() as u16).to_le_bytes());
            records.extend_from_slice(&entry.left.to_le_bytes());
            records.extend_from_slice(&entry.right.to_le_bytes());
            records.extend_from_slice(&entry.cost.to_le_bytes());
        }
        max_reading_chars = max_reading_chars.max(reading.chars().count());
        reading_count += 1;
        position = end;
    }

    let mut connection: Vec<u8> = Vec::with_capacity(tables.connection.len() * CONNECTION_RECORD);
    for cost in &tables.connection {
        connection.extend_from_slice(&cost.to_le_bytes());
    }
    let mut boundary = vec![0u8; tables.boundary.len().div_ceil(8)];
    for (cell, &value) in tables.boundary.iter().enumerate() {
        if value {
            if let Some(byte) = boundary.get_mut(cell / 8) {
                *byte |= 1 << (cell % 8);
            }
        }
    }

    let ranking_bytes = match ranking.as_ref() {
        Some(parts) => {
            if parts.pos_classes.len() > tables.left_count.max(tables.right_count) {
                return Err(BuildError::BadRanking);
            }
            ranking::encode_with_heteronym_priors(parts, heteronym_priors)?
        }
        None if !heteronym_priors.is_empty() => {
            ranking::encode_with_heteronym_priors(&RankingParts::default(), heteronym_priors)?
        }
        None => Vec::new(),
    };

    let mut writer = Writer::new();
    writer.section(section::LABEL, meta.label.as_bytes());
    writer.section(section::CONNECTION, &connection);
    writer.section(section::BOUNDARY, &boundary);
    writer.section(section::READING_INDEX, &reading_index);
    writer.section(section::READING_POOL, &reading_pool);
    writer.section(section::ENTRIES, &records);
    writer.section(section::SURFACE_POOL, &surface_pool);
    writer.section(section::SURFACE_INDEX, &surface_index);
    writer.section(section::SURFACE_REFS, &surface_refs);
    writer.section(section::RANKING, &ranking_bytes);

    let file_size = writer.bytes.len() as u64;
    writer.put(at::MAGIC, &MAGIC);
    writer.put(at::VERSION, &FORMAT_VERSION.to_le_bytes());
    writer.put(at::HEADER_SIZE, &(HEADER_SIZE_V2 as u32).to_le_bytes());
    writer.put(at::FILE_SIZE, &file_size.to_le_bytes());
    writer.put(at::LEFT_COUNT, &narrow(tables.left_count)?.to_le_bytes());
    writer.put(at::RIGHT_COUNT, &narrow(tables.right_count)?.to_le_bytes());
    writer.put(at::READING_COUNT, &reading_count.to_le_bytes());
    writer.put(at::SURFACE_COUNT, &surface_count.to_le_bytes());
    writer.put(at::ENTRY_COUNT, &entry_count.to_le_bytes());
    writer.put(
        at::MAX_READING_CHARS,
        &narrow(max_reading_chars)?.to_le_bytes(),
    );
    writer.put(
        at::MAX_SURFACE_CHARS,
        &narrow(max_surface_chars)?.to_le_bytes(),
    );
    writer.put(at::BOS_RIGHT, &specials.bos_right.to_le_bytes());
    writer.put(at::EOS_LEFT, &specials.eos_left.to_le_bytes());
    writer.put_class(at::UNKNOWN_KANA, specials.unknown_kana);
    writer.put(
        at::UNKNOWN_KANA + 8,
        &specials.unknown_kana_per_char.to_le_bytes(),
    );
    writer.put_class(at::NUMBER, specials.number);
    writer.put_class(at::LITERAL, specials.literal);
    writer.put_class(at::SYMBOL, specials.symbol);
    writer.put(
        at::PATH_COST_MARGIN,
        &specials.path_cost_margin.to_le_bytes(),
    );
    writer.put(
        at::UNKNOWN_KANA_MAX_CHARS,
        &specials.unknown_kana_max_chars.to_le_bytes(),
    );
    for (index, (offset, len)) in writer.sections.into_iter().enumerate() {
        let record = if index < SECTION_COUNT_V1 {
            at::SECTIONS + index * 16
        } else {
            at::RANKING_SECTION
        };
        writer.put(record, &offset.to_le_bytes());
        writer.put(record + 8, &len.to_le_bytes());
    }
    let sum = checksum(writer.bytes.get(at::CHECKSUM_START..).unwrap_or(&[]));
    writer.put(at::CHECKSUM, &sum.to_le_bytes());

    Ok(Compiled {
        image: writer.bytes,
        stats: CompileStats {
            entries: entries.len(),
            readings: reading_count as usize,
            surfaces: surface_count as usize,
            merged,
            left_ids: tables.left_count,
            right_ids: tables.right_count,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Dictionary, Image, IndexKind};
    use super::*;

    const META: &str = "# comment\nlabel  a test label\nbos_right_id 0\neos_left_id 0\n\
        unknown_kana 1 1 5000 1000\nnumber 1 1 900\nliteral 1 1 900\nsymbol 1 1 900\n";
    const CONNECTION: &str = "# sizes\n2 3\n* * 100\n";
    const BOUNDARY: &str = "* * 1\n";

    fn source<'a>(
        meta: &'a str,
        entries: &'a [&'a str],
        connection: &'a str,
        boundary: &'a str,
    ) -> Source<'a> {
        Source {
            meta,
            entries,
            connection,
            boundary,
        }
    }

    fn error_of(meta: &str, entries: &[&str], connection: &str, boundary: &str) -> CompileError {
        compile(&source(meta, entries, connection, boundary)).expect_err("the source is malformed")
    }

    #[test]
    fn compiles_sorts_and_merges() {
        let entries = [
            "# no tab: a comment\n\nか\t蚊\t1\t1\t30\r\nあ\t亜\t2\t1\t20\nか\t課\t1\t1\t10\n",
            "か\t蚊\t1\t1\t5\nか\t蚊\t2\t1\t40\n#\t＃\t0\t0\t1\n",
        ];
        let compiled = compile(&source(META, &entries, CONNECTION, BOUNDARY)).unwrap();
        assert_eq!(
            compiled.stats,
            CompileStats {
                entries: 5,
                readings: 3,
                surfaces: 4,
                merged: 1,
                left_ids: 3,
                right_ids: 2,
            }
        );
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.label(), "a test label");
        assert_eq!(dictionary.verify(), Ok(()));
        let view = dictionary.view();
        let key = view.find(IndexKind::Reading, "か").unwrap();
        let mut found = Vec::new();
        view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
            let class = view.entry_class(entry).unwrap();
            found.push((view.entry_surface(entry), class.left, class.cost));
        });
        // The cheaper duplicate of 蚊 (ids 1, 1) won; the one with another
        // left id is a different entry.
        assert_eq!(found, [("蚊", 1, 5), ("課", 1, 10), ("蚊", 2, 40)]);
        // A reading that starts with `#` is an entry when the line has TABs.
        assert!(view.find(IndexKind::Reading, "#").is_some());
    }

    #[test]
    fn the_same_source_gives_the_same_bytes() {
        let entries = ["い\t胃\t1\t1\t1\nあ\t亜\t1\t1\t1\nあ\t阿\t1\t1\t1\n"];
        let first = compile(&source(META, &entries, CONNECTION, BOUNDARY)).unwrap();
        let second = compile(&source(META, &entries, CONNECTION, BOUNDARY)).unwrap();
        assert_eq!(first.image, second.image);
        // Equal costs keep the order of the source.
        let dictionary = Dictionary::from_image(Image::new(first.image)).unwrap();
        let view = dictionary.view();
        let key = view.find(IndexKind::Reading, "あ").unwrap();
        let mut found = Vec::new();
        view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
            found.push(view.entry_surface(entry));
        });
        assert_eq!(found, ["亜", "阿"]);
    }

    #[test]
    fn connection_rows_ranges_and_overrides() {
        let connection = "2 3\n* * 100\nrow 1 7 8 9\n0 1-2 -5\n1 2 32767\n";
        let boundary = "* * 0\n0 * 1\n0 1 0\n";
        let compiled = compile(&source(META, &[], connection, boundary)).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let view = dictionary.view();
        let costs: Vec<i32> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
            .into_iter()
            .map(|(right, left)| view.connection(right, left))
            .collect();
        assert_eq!(costs, [100, -5, -5, 7, 8, 32767]);
        let starts: Vec<bool> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
            .into_iter()
            .map(|(right, left)| view.is_boundary(right, left))
            .collect();
        assert_eq!(starts, [true, false, true, false, false, false]);
        assert_eq!(dictionary.entry_count(), 0);
        assert_eq!(dictionary.verify(), Ok(()));
    }

    fn parts() -> Parts {
        Parts {
            label: "parts".to_owned(),
            specials: Specials {
                unknown_kana: WordClass {
                    left: 1,
                    right: 1,
                    cost: 100,
                },
                ..Specials::default()
            },
            right_count: 2,
            left_count: 2,
            connection: vec![0, 1, 2, 3],
            boundary: vec![true, false, true, true],
            entries: vec![
                PartEntry {
                    reading: "い".to_owned(),
                    surface: "胃".to_owned(),
                    left: 1,
                    right: 1,
                    cost: 7,
                },
                PartEntry {
                    reading: "あ".to_owned(),
                    surface: "亜".to_owned(),
                    left: 1,
                    right: 0,
                    cost: 5,
                },
            ],
            ranking: None,
        }
    }

    #[test]
    fn parts_filled_in_directly_build_the_same_kind_of_image() {
        let compiled = build(parts()).unwrap();
        assert_eq!(compiled.stats.entries, 2);
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.label(), "parts");
        assert_eq!(dictionary.verify(), Ok(()));
        assert_eq!(dictionary.specials().path_cost_margin, 0);
        let view = dictionary.view();
        assert_eq!(view.connection(1, 0), 2);
        assert!(!view.is_boundary(0, 1));
        assert!(view.find(IndexKind::Reading, "あ").is_some());
    }

    #[test]
    fn parts_are_checked_as_a_whole() {
        let broken = |change: &dyn Fn(&mut Parts)| {
            let mut parts = parts();
            change(&mut parts);
            build(parts).err()
        };
        assert_eq!(broken(&|_| {}), None);
        assert_eq!(broken(&|p| p.label.clear()), Some(BuildError::BadLabel));
        assert_eq!(
            broken(&|p| p.label = "a\nb".to_owned()),
            Some(BuildError::BadLabel)
        );
        assert_eq!(broken(&|p| p.left_count = 0), Some(BuildError::BadSize));
        assert_eq!(broken(&|p| p.connection.push(0)), Some(BuildError::BadSize));
        assert_eq!(
            broken(&|p| {
                p.boundary.pop();
            }),
            Some(BuildError::BadSize)
        );
        assert_eq!(
            broken(&|p| p.specials.number.right = 2),
            Some(BuildError::BadId)
        );
        assert_eq!(broken(&|p| p.entries[0].left = 2), Some(BuildError::BadId));
        assert_eq!(
            broken(&|p| p.entries[1].surface.clear()),
            Some(BuildError::BadText)
        );
        assert_eq!(
            broken(&|p| p.entries[0].reading = "a\tb".to_owned()),
            Some(BuildError::BadText)
        );
        assert_eq!(
            broken(&|p| p.entries[0].surface = "亜".repeat(30_000)),
            Some(BuildError::TextTooLong)
        );
    }

    #[test]
    fn the_path_cost_margin_is_optional_in_the_meta_text() {
        let with = format!("{META}path_cost_margin 7000\n");
        let compiled = compile(&source(&with, &[], CONNECTION, BOUNDARY)).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.specials().path_cost_margin, 7000);
        let compiled = compile(&source(META, &[], CONNECTION, BOUNDARY)).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.specials().path_cost_margin, 0);
        for (line, kind) in [
            ("path_cost_margin -1\n", CompileErrorKind::BadValue),
            ("path_cost_margin\n", CompileErrorKind::FieldCount),
            (
                "path_cost_margin 1\npath_cost_margin 2\n",
                CompileErrorKind::DuplicateKey,
            ),
        ] {
            let meta = format!("{META}{line}");
            assert_eq!(error_of(&meta, &[], CONNECTION, BOUNDARY).kind, kind);
        }
    }

    #[test]
    fn the_longest_unknown_word_is_optional_in_the_meta_text() {
        let with = format!("{META}unknown_kana_max_chars 6\n");
        let compiled = compile(&source(&with, &[], CONNECTION, BOUNDARY)).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.specials().unknown_kana_max_chars, 6);
        let compiled = compile(&source(META, &[], CONNECTION, BOUNDARY)).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.specials().unknown_kana_max_chars, 0);
        for (line, kind) in [
            ("unknown_kana_max_chars 0\n", CompileErrorKind::BadValue),
            ("unknown_kana_max_chars 17\n", CompileErrorKind::BadValue),
            ("unknown_kana_max_chars -1\n", CompileErrorKind::BadValue),
            ("unknown_kana_max_chars\n", CompileErrorKind::FieldCount),
            (
                "unknown_kana_max_chars 4\nunknown_kana_max_chars 4\n",
                CompileErrorKind::DuplicateKey,
            ),
        ] {
            let meta = format!("{META}{line}");
            assert_eq!(error_of(&meta, &[], CONNECTION, BOUNDARY).kind, kind);
        }
    }

    #[test]
    fn meta_errors() {
        use CompileErrorKind::*;
        let cases: [(&str, usize, CompileErrorKind); 9] = [
            ("colour 1\n", 1, UnknownKey),
            ("label a\nlabel b\n", 2, DuplicateKey),
            ("label\n", 1, BadLabel),
            ("label a\nbos_right_id x\n", 2, BadValue),
            ("label a\nbos_right_id 0 0\n", 2, FieldCount),
            ("label a\nnumber 1 1\n", 2, FieldCount),
            ("label a\nnumber 1 1 9999999\n", 2, BadValue),
            ("label a\nbos_right_id 0\n", 0, MissingKey),
            ("", 0, MissingKey),
        ];
        for (meta, line, kind) in cases {
            assert_eq!(
                error_of(meta, &[], CONNECTION, BOUNDARY),
                CompileError {
                    file: SourceFile::Meta,
                    line,
                    kind
                },
                "{meta:?}"
            );
        }
        let long_label = format!("label {}\n", "x".repeat(MAX_LABEL_BYTES + 1));
        assert_eq!(
            error_of(&long_label, &[], CONNECTION, BOUNDARY).kind,
            BadLabel
        );
        // Ids of the made-up words must exist in the tables.
        let meta = META.replace("number 1 1 900", "number 1 2 900");
        assert_eq!(
            error_of(&meta, &[], CONNECTION, BOUNDARY),
            CompileError {
                file: SourceFile::Meta,
                line: 0,
                kind: BadId
            }
        );
    }

    #[test]
    fn table_errors() {
        use CompileErrorKind::*;
        let connection_cases: [(&str, usize, CompileErrorKind); 9] = [
            ("", 0, BadSize),
            ("2\n", 1, BadSize),
            ("0 3\n", 1, BadSize),
            ("2 70000\n", 1, BadSize),
            ("2 3\n", 0, IncompleteTable),
            ("2 3\n* * 1\n2 0 1\n", 3, BadId),
            ("2 3\n* 2-1 1\n", 2, BadId),
            ("2 3\n* * 40000\n", 2, BadCost),
            ("2 3\n* *\n", 2, FieldCount),
        ];
        for (connection, line, kind) in connection_cases {
            assert_eq!(
                error_of(META, &[], connection, BOUNDARY),
                CompileError {
                    file: SourceFile::Connection,
                    line,
                    kind
                },
                "{connection:?}"
            );
        }
        assert_eq!(
            error_of(META, &[], "2 3\n* * 1\nrow 0 1 2\n", BOUNDARY).kind,
            FieldCount
        );
        let boundary_cases: [(&str, usize, CompileErrorKind); 4] = [
            ("", 0, IncompleteTable),
            ("0 * 1\n", 0, IncompleteTable),
            ("* * 2\n", 1, BadCost),
            ("* * 1\nrow 0 1 1 1\n", 2, FieldCount),
        ];
        for (boundary, line, kind) in boundary_cases {
            assert_eq!(
                error_of(META, &[], CONNECTION, boundary),
                CompileError {
                    file: SourceFile::Boundary,
                    line,
                    kind
                },
                "{boundary:?}"
            );
        }
    }

    #[test]
    fn entry_errors_name_the_file_and_line() {
        use CompileErrorKind::*;
        let cases: [(&str, CompileErrorKind); 8] = [
            ("あ\t亜\t1\t1", FieldCount),
            ("あ\t亜\t1\t1\t1\t余分", FieldCount),
            ("\t亜\t1\t1\t1", BadText),
            ("あ\t\t1\t1\t1", BadText),
            ("あ\t亜\t3\t1\t1", BadId),
            ("あ\t亜\t1\t2\t1", BadId),
            ("あ\t亜\t1\t1\t高", BadCost),
            ("あ\t亜\t1\t1\t40000", BadCost),
        ];
        for (line, kind) in cases {
            let good = "い\t胃\t1\t1\t1\n";
            let bad = format!("# header\n{line}\n");
            assert_eq!(
                error_of(META, &[good, &bad], CONNECTION, BOUNDARY),
                CompileError {
                    file: SourceFile::Entries(1),
                    line: 2,
                    kind
                },
                "{line:?}"
            );
        }
        let long = format!("あ\t{}\t1\t1\t1\n", "亜".repeat(MAX_SURFACE_BYTES / 3 + 1));
        assert_eq!(
            error_of(META, &[&long], CONNECTION, BOUNDARY).kind,
            TextTooLong
        );
    }
}
