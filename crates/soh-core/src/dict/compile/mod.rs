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

mod encode;
mod parse_tsv;

#[cfg(test)]
mod tests;

use super::ranking::RankingParts;
use super::Specials;
use parse_tsv::{fail, parse_entries, parse_meta, parse_tables};

pub use encode::{build, build_with_heteronym_priors};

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
pub(super) const MAX_SURFACE_BYTES: usize = u16::MAX as usize;
/// Longest reading accepted, in bytes. Far above anything the lattice can
/// match (256 scalar values).
pub(super) const MAX_READING_BYTES: usize = 4096;
/// Largest table accepted: 2^27 cells is 256 MiB of connection costs.
pub(super) const MAX_CELLS: usize = 1 << 27;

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

pub(super) struct Meta {
    pub(super) label: String,
    pub(super) specials: Specials,
}

pub(super) struct Tables {
    pub(super) right_count: usize,
    pub(super) left_count: usize,
    pub(super) connection: Vec<i16>,
    pub(super) boundary: Vec<bool>,
}

/// True when every id the made-up words use exists in the tables.
pub(super) fn specials_in_range(
    specials: &Specials,
    right_count: usize,
    left_count: usize,
) -> bool {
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
