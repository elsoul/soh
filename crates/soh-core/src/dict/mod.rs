//! The dictionary the lattice searches.
//!
//! A dictionary is data only: entries of (reading, surface, left context id,
//! right context id, word cost), a connection cost for every (right id of
//! the word before, left id of the word after), a table that says for the
//! same pairs whether a segment starts between the two words, and the ids
//! and costs of the words the core makes up for text no entry covers. What
//! an id means is the data's business; the core never looks at it.
//!
//! [`Dictionary`] reads one byte image in the layout of [`format`]. The image
//! is either compiled in memory from the built-in synthetic source
//! ([`builtin`]) or the content of a compiled dictionary file; both go
//! through the same code. Opening an image allocates nothing per entry, and
//! every read is bounds-checked, so damaged content can give odd candidates
//! but cannot make a lookup panic or read outside the image.
//!
//! This module performs no I/O. Reading a file into memory is done by the
//! caller (`soh-ffi` for the engine, `soh-dict` for the compiler).

pub mod builtin;
pub mod compile;
mod format;
pub mod ranking;

use std::ops::Range;
use std::sync::Arc;

use format::{
    at, checksum, i16_at, i32_at, section, u16_at, u32_at, u64_at, CONNECTION_RECORD, ENTRY_RECORD,
    FORMAT_VERSION_V1, HEADER_SIZE_V1, HEADER_SIZE_V2, INDEX_RECORD, MAGIC, REFERENCE_RECORD,
    SECTION_ALIGNMENT, SECTION_COUNT_V1, SECTION_COUNT_V2,
};
use ranking::RankingLayout;

pub use format::{FORMAT_VERSION, MAX_LABEL_BYTES};
pub use ranking::{RankingInfo, RankingView};

/// Number of header bytes [`Dictionary::check_header`] needs (v1 header size;
/// suffices to validate both format versions 1 and 2).
pub const HEADER_BYTES: usize = HEADER_SIZE_V1;

/// Why an image was rejected. Carries no text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DictionaryError {
    /// Shorter than a header.
    TooShort,
    /// Not a Soh dictionary.
    BadMagic,
    /// A format version this core does not read.
    UnsupportedVersion,
    /// The recorded size is not the size of the data.
    SizeMismatch,
    /// The content does not match its check value.
    ChecksumMismatch,
    /// A header field or the section table is inconsistent.
    BadHeader,
    /// The deep check found content that breaks the rules of the format.
    BadContent,
}

/// Context ids and cost of one word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WordClass {
    pub left: u16,
    pub right: u16,
    pub cost: i32,
}

/// The ids and costs the data assigns to what is not an entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Specials {
    /// Right id of the sentence start.
    pub bos_right: u16,
    /// Left id of the sentence end.
    pub eos_left: u16,
    /// A run of kana no entry covers. Its cost is `cost` plus
    /// `unknown_kana_per_char` for every character.
    pub unknown_kana: WordClass,
    pub unknown_kana_per_char: i32,
    /// The longest run of kana offered as one such word, in characters. A
    /// longer run is covered by several of them in a row, each with its own
    /// `cost`. 0 means the core's limit (`limits::MAX_UNKNOWN_KANA_CHARS`),
    /// and a larger value is cut to that limit.
    pub unknown_kana_max_chars: u32,
    /// A run of ASCII digits.
    pub number: WordClass,
    /// A run of characters kept as typed (letters, ASCII symbols, other
    /// scripts).
    pub literal: WordClass,
    /// One Japanese punctuation mark or symbol.
    pub symbol: WordClass,
    /// How much more than the cheapest path a path through a segment may
    /// cost and still be offered as a candidate, in the cost unit of this
    /// data. 0 means no limit. Entries that match the segment's reading
    /// exactly are offered whatever they cost.
    pub path_cost_margin: u32,
}

/// The bytes of a compiled dictionary, owned by whatever holds them (a
/// `Vec<u8>`, a static slice, or a shared read-only memory map).
#[derive(Clone)]
pub struct Image(Arc<dyn AsRef<[u8]> + Send + Sync>);

impl Image {
    pub fn new(storage: impl AsRef<[u8]> + Send + Sync + 'static) -> Image {
        Image(Arc::new(storage))
    }

    pub fn from_shared(storage: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Image {
        Image(storage)
    }

    fn bytes(&self) -> &[u8] {
        (*self.0).as_ref()
    }
}

/// Which of the two sorted indexes a lookup uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexKind {
    /// Reading to entries: conversion.
    Reading,
    /// Surface to entries: deriving the reading of committed text.
    Surface,
}

#[derive(Clone, Debug)]
struct Layout {
    version: u32,
    left_count: usize,
    right_count: usize,
    reading_count: u32,
    surface_count: u32,
    entry_count: u32,
    max_reading_chars: u32,
    max_surface_chars: u32,
    sections: [Range<usize>; SECTION_COUNT_V2],
    ranking: Option<RankingLayout>,
}

struct DictionaryInner {
    image: Image,
    layout: Layout,
    specials: Specials,
    label: String,
}

/// An opened dictionary. Immutable and cheaply cloneable (`Arc`-backed).
#[derive(Clone)]
pub struct Dictionary(Arc<DictionaryInner>);

/// Cost returned for a pair of ids the connection matrix does not have. It
/// can only be asked for when the content is damaged.
const MISSING_CONNECTION: i32 = i16::MAX as i32;

impl Dictionary {
    /// Checks the fixed part of a header and returns the file size it
    /// records. Accepts format versions 1 (256-byte header) and 2 (272-byte
    /// header). Lets a caller reject a file that is not a supported dictionary
    /// before reading all of it.
    pub fn check_header(header: &[u8]) -> Result<u64, DictionaryError> {
        if header.len() < HEADER_SIZE_V1 {
            return Err(DictionaryError::TooShort);
        }
        if header.get(at::MAGIC..at::MAGIC + MAGIC.len()) != Some(&MAGIC[..]) {
            return Err(DictionaryError::BadMagic);
        }
        let version = u32_at(header, at::VERSION).ok_or(DictionaryError::BadHeader)?;
        let expected_header_size = match version {
            FORMAT_VERSION_V1 => HEADER_SIZE_V1 as u32,
            FORMAT_VERSION => HEADER_SIZE_V2 as u32,
            _ => return Err(DictionaryError::UnsupportedVersion),
        };
        if u32_at(header, at::HEADER_SIZE) != Some(expected_header_size) {
            return Err(DictionaryError::BadHeader);
        }
        let file_size = u64_at(header, at::FILE_SIZE).ok_or(DictionaryError::BadHeader)?;
        if file_size < u64::from(expected_header_size) {
            return Err(DictionaryError::BadHeader);
        }
        Ok(file_size)
    }

    /// Opens an image: header, size, check value, and the section table.
    /// Work is proportional to the size of the image (one pass for the check
    /// value), with no allocation per entry.
    pub fn from_image(image: Image) -> Result<Dictionary, DictionaryError> {
        let (layout, specials, label) = parse(image.bytes())?;
        Ok(Dictionary(Arc::new(DictionaryInner {
            image,
            layout,
            specials,
            label,
        })))
    }

    /// The dictionary compiled from the built-in synthetic source.
    pub fn builtin() -> Dictionary {
        builtin::image()
            .ok()
            .and_then(|bytes| Dictionary::from_image(Image::new(bytes)).ok())
            .unwrap_or_else(Dictionary::empty)
    }

    /// A dictionary without entries. Every reading converts to itself. Only
    /// the fallback of [`Dictionary::builtin`]; a unit test checks that the
    /// built-in source compiles, so this is not reached.
    fn empty() -> Dictionary {
        const NOTHING: Range<usize> = 0..0;
        Dictionary(Arc::new(DictionaryInner {
            image: Image::new(Vec::new()),
            layout: Layout {
                version: FORMAT_VERSION,
                left_count: 1,
                right_count: 1,
                reading_count: 0,
                surface_count: 0,
                entry_count: 0,
                max_reading_chars: 0,
                max_surface_chars: 0,
                sections: [NOTHING; SECTION_COUNT_V2],
                ranking: None,
            },
            specials: Specials::default(),
            label: String::from("soh-empty"),
        }))
    }

    /// The format version of this dictionary image (1 or 2).
    pub fn format_version(&self) -> u32 {
        self.0.layout.version
    }

    /// True when this dictionary carries a non-empty ranking section (v2).
    pub fn has_ranking(&self) -> bool {
        self.0.layout.ranking.is_some()
    }

    /// Metadata and parameters of the ranking section, when present.
    pub fn ranking_info(&self) -> Option<RankingInfo> {
        self.0.layout.ranking.as_ref().map(|layout| layout.info)
    }

    /// A short name of the data (contract section 4.8). Never user text.
    pub fn label(&self) -> &str {
        &self.0.label
    }

    pub fn specials(&self) -> &Specials {
        &self.0.specials
    }

    pub fn entry_count(&self) -> u32 {
        self.0.layout.entry_count
    }

    pub fn reading_count(&self) -> u32 {
        self.0.layout.reading_count
    }

    pub fn surface_count(&self) -> u32 {
        self.0.layout.surface_count
    }

    pub fn left_id_count(&self) -> usize {
        self.0.layout.left_count
    }

    pub fn right_id_count(&self) -> usize {
        self.0.layout.right_count
    }

    /// The image as written, for writing it to a file.
    pub fn image_bytes(&self) -> &[u8] {
        self.0.image.bytes()
    }

    /// A cheap handle for a run of lookups.
    pub fn view(&self) -> View<'_> {
        View {
            bytes: self.0.image.bytes(),
            layout: &self.0.layout,
            specials: &self.0.specials,
        }
    }

    /// Zero-allocation view over the ranking section, when present.
    pub fn ranking_view(&self) -> Option<RankingView<'_>> {
        self.view().ranking()
    }

    /// Checks every record of the image against the rules of the format:
    /// sorted and distinct keys, valid UTF-8, offsets and ids in range,
    /// entries grouped by reading, references grouped by surface, and (when
    /// present) every record of `section::RANKING`. Work is proportional to
    /// the number of entries. Not run when an engine is created;
    /// `soh-dict verify` and the tests run it.
    pub fn verify(&self) -> Result<(), DictionaryError> {
        self.view().verify().ok_or(DictionaryError::BadContent)
    }
}

fn parse(bytes: &[u8]) -> Result<(Layout, Specials, String), DictionaryError> {
    let file_size = Dictionary::check_header(bytes)?;
    if u64::try_from(bytes.len()).ok() != Some(file_size) {
        return Err(DictionaryError::SizeMismatch);
    }
    let body = bytes
        .get(at::CHECKSUM_START..)
        .ok_or(DictionaryError::TooShort)?;
    if u64_at(bytes, at::CHECKSUM) != Some(checksum(body)) {
        return Err(DictionaryError::ChecksumMismatch);
    }

    let bad = DictionaryError::BadHeader;
    let version = u32_at(bytes, at::VERSION).ok_or(bad)?;
    let header_size = match version {
        FORMAT_VERSION_V1 => HEADER_SIZE_V1,
        FORMAT_VERSION => HEADER_SIZE_V2,
        _ => return Err(DictionaryError::UnsupportedVersion),
    };
    let count = |offset: usize| u32_at(bytes, offset).ok_or(bad);
    let left_count = count(at::LEFT_COUNT)? as usize;
    let right_count = count(at::RIGHT_COUNT)? as usize;
    let reading_count = count(at::READING_COUNT)?;
    let surface_count = count(at::SURFACE_COUNT)?;
    let entry_count = count(at::ENTRY_COUNT)?;
    if left_count == 0 || right_count == 0 || left_count > 0x1_0000 || right_count > 0x1_0000 {
        return Err(bad);
    }

    const NOTHING: Range<usize> = 0..0;
    let mut sections = [NOTHING; SECTION_COUNT_V2];
    for (index, slot) in sections.iter_mut().take(SECTION_COUNT_V1).enumerate() {
        let record = at::SECTIONS + index * 16;
        let offset = u64_at(bytes, record).ok_or(bad)?;
        let len = u64_at(bytes, record + 8).ok_or(bad)?;
        let offset = usize::try_from(offset).map_err(|_| bad)?;
        let len = usize::try_from(len).map_err(|_| bad)?;
        let end = offset.checked_add(len).ok_or(bad)?;
        if offset < header_size || offset % SECTION_ALIGNMENT != 0 || end > bytes.len() {
            return Err(bad);
        }
        *slot = offset..end;
    }

    let ranking = if version == FORMAT_VERSION {
        let offset = u64_at(bytes, at::RANKING_SECTION).ok_or(bad)?;
        let len = u64_at(bytes, at::RANKING_SECTION + 8).ok_or(bad)?;
        let offset = usize::try_from(offset).map_err(|_| bad)?;
        let len = usize::try_from(len).map_err(|_| bad)?;
        if len == 0 {
            if offset != 0
                && (offset < header_size || offset % SECTION_ALIGNMENT != 0 || offset > bytes.len())
            {
                return Err(bad);
            }
            sections[section::RANKING] = offset..offset;
            None
        } else {
            let end = offset.checked_add(len).ok_or(bad)?;
            if offset < header_size || offset % SECTION_ALIGNMENT != 0 || end > bytes.len() {
                return Err(bad);
            }
            sections[section::RANKING] = offset..end;
            let section_bytes = bytes.get(offset..end).ok_or(bad)?;
            let parsed = RankingLayout::parse(section_bytes)?;
            if parsed.info.pos_class_count as usize > left_count.max(right_count) {
                return Err(bad);
            }
            Some(parsed)
        }
    } else {
        None
    };
    let len_of = |index: usize| sections.get(index).map_or(0, |range| range.len());
    let cells = left_count.checked_mul(right_count).ok_or(bad)?;
    let expected = [
        (section::CONNECTION, cells.checked_mul(CONNECTION_RECORD)),
        (section::BOUNDARY, Some(cells.div_ceil(8))),
        (
            section::READING_INDEX,
            (reading_count as usize).checked_mul(INDEX_RECORD),
        ),
        (
            section::ENTRIES,
            (entry_count as usize).checked_mul(ENTRY_RECORD),
        ),
        (
            section::SURFACE_INDEX,
            (surface_count as usize).checked_mul(INDEX_RECORD),
        ),
        (
            section::SURFACE_REFS,
            (entry_count as usize).checked_mul(REFERENCE_RECORD),
        ),
    ];
    for (index, size) in expected {
        if size != Some(len_of(index)) {
            return Err(bad);
        }
    }

    let label_bytes = sections
        .get(section::LABEL)
        .and_then(|range| bytes.get(range.clone()))
        .ok_or(bad)?;
    let label = std::str::from_utf8(label_bytes).map_err(|_| bad)?;
    if label.is_empty() || label.len() > MAX_LABEL_BYTES || label.chars().any(char::is_control) {
        return Err(bad);
    }

    let id = |offset: usize| u16_at(bytes, offset).ok_or(bad);
    let cost = |offset: usize| i32_at(bytes, offset).ok_or(bad);
    let class = |offset: usize| -> Result<WordClass, DictionaryError> {
        Ok(WordClass {
            left: id(offset)?,
            right: id(offset + 2)?,
            cost: cost(offset + 4)?,
        })
    };
    let specials = Specials {
        bos_right: id(at::BOS_RIGHT)?,
        eos_left: id(at::EOS_LEFT)?,
        unknown_kana: class(at::UNKNOWN_KANA)?,
        unknown_kana_per_char: cost(at::UNKNOWN_KANA + 8)?,
        number: class(at::NUMBER)?,
        literal: class(at::LITERAL)?,
        symbol: class(at::SYMBOL)?,
        path_cost_margin: count(at::PATH_COST_MARGIN)?,
        unknown_kana_max_chars: count(at::UNKNOWN_KANA_MAX_CHARS)?,
    };
    let classes = [
        specials.unknown_kana,
        specials.number,
        specials.literal,
        specials.symbol,
    ];
    let ids_in_range = usize::from(specials.bos_right) < right_count
        && usize::from(specials.eos_left) < left_count
        && classes.iter().all(|class| {
            usize::from(class.left) < left_count && usize::from(class.right) < right_count
        });
    if !ids_in_range {
        return Err(bad);
    }

    let layout = Layout {
        version,
        left_count,
        right_count,
        reading_count,
        surface_count,
        entry_count,
        max_reading_chars: count(at::MAX_READING_CHARS)?,
        max_surface_chars: count(at::MAX_SURFACE_CHARS)?,
        sections,
        ranking,
    };
    Ok((layout, specials, label.to_owned()))
}

/// Borrowed access to a dictionary for a run of lookups. Every method is
/// total: content that breaks the format yields "nothing" (no match, an
/// empty string, a high cost) instead of a panic.
#[derive(Clone, Copy)]
pub struct View<'a> {
    bytes: &'a [u8],
    layout: &'a Layout,
    specials: &'a Specials,
}

impl<'a> View<'a> {
    fn section(&self, index: usize) -> &'a [u8] {
        self.layout
            .sections
            .get(index)
            .and_then(|range| self.bytes.get(range.clone()))
            .unwrap_or(&[])
    }

    pub fn specials(&self) -> &'a Specials {
        self.specials
    }

    /// Zero-allocation view over `section::RANKING`, when present.
    pub fn ranking(&self) -> Option<RankingView<'a>> {
        let layout = self.layout.ranking.as_ref()?;
        Some(RankingView::new(self.section(section::RANKING), layout))
    }

    /// Cost of putting a word with left id `left` right after a word with
    /// right id `right`.
    pub fn connection(&self, right: u16, left: u16) -> i32 {
        let (right, left) = (usize::from(right), usize::from(left));
        if right >= self.layout.right_count || left >= self.layout.left_count {
            return MISSING_CONNECTION;
        }
        let cell = right * self.layout.left_count + left;
        i16_at(self.section(section::CONNECTION), cell * CONNECTION_RECORD)
            .map_or(MISSING_CONNECTION, i32::from)
    }

    /// True when a segment starts between a word with right id `right` and
    /// a following word with left id `left`.
    pub fn is_boundary(&self, right: u16, left: u16) -> bool {
        let (right, left) = (usize::from(right), usize::from(left));
        if right >= self.layout.right_count || left >= self.layout.left_count {
            return true;
        }
        let cell = right * self.layout.left_count + left;
        self.section(section::BOUNDARY)
            .get(cell / 8)
            .is_none_or(|byte| byte & (1 << (cell % 8)) != 0)
    }

    fn index_parts(&self, kind: IndexKind) -> (&'a [u8], &'a [u8], u32, u32) {
        match kind {
            IndexKind::Reading => (
                self.section(section::READING_INDEX),
                self.section(section::READING_POOL),
                self.layout.reading_count,
                self.layout.max_reading_chars,
            ),
            IndexKind::Surface => (
                self.section(section::SURFACE_INDEX),
                self.section(section::SURFACE_POOL),
                self.layout.surface_count,
                self.layout.max_surface_chars,
            ),
        }
    }

    /// Number of distinct keys of an index.
    pub fn key_count(&self, kind: IndexKind) -> u32 {
        self.index_parts(kind).2
    }

    fn key_bytes(&self, kind: IndexKind, key: u32) -> &'a [u8] {
        let (index, pool, _, _) = self.index_parts(kind);
        let record = key as usize * INDEX_RECORD;
        let (Some(offset), Some(len)) = (u32_at(index, record), u32_at(index, record + 4)) else {
            return &[];
        };
        let (offset, len) = (offset as usize, len as usize);
        pool.get(offset..offset.saturating_add(len)).unwrap_or(&[])
    }

    /// The key at a position of an index. Empty when the content is damaged.
    pub fn key(&self, kind: IndexKind, key: u32) -> &'a str {
        std::str::from_utf8(self.key_bytes(kind, key)).unwrap_or("")
    }

    /// First position in `[low, high)` whose key does not satisfy `before`.
    fn partition(
        &self,
        kind: IndexKind,
        mut low: u32,
        mut high: u32,
        before: impl Fn(&[u8]) -> bool,
    ) -> u32 {
        while low < high {
            let middle = low + (high - low) / 2;
            if before(self.key_bytes(kind, middle)) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// Calls `visit` for every key that is a prefix of `text`, shortest
    /// first, with the number of scalar values it covers and its position
    /// in the index.
    ///
    /// The search walks `text` one scalar value at a time and narrows the
    /// range of keys that share the prefix read so far, so it stops as soon
    /// as no key continues that way.
    pub fn walk_prefixes(&self, kind: IndexKind, text: &str, visit: &mut dyn FnMut(usize, u32)) {
        let needle = text.as_bytes();
        let (_, _, count, max_chars) = self.index_parts(kind);
        let (mut low, mut high) = (0u32, count);
        let mut depth = 0usize;
        for (chars, (offset, c)) in text.char_indices().enumerate() {
            if chars >= max_chars as usize {
                break;
            }
            let end = offset + c.len_utf8();
            let Some(part) = needle.get(depth..end) else {
                break;
            };
            // Every key in [low, high) starts with needle[..depth]. Compare
            // only the bytes of the next scalar value.
            fn tail(key: &[u8], depth: usize, len: usize) -> &[u8] {
                let to = key.len().min(depth + len);
                key.get(depth..to).unwrap_or(&[])
            }
            low = self.partition(kind, low, high, |key| tail(key, depth, part.len()) < part);
            high = self.partition(kind, low, high, |key| tail(key, depth, part.len()) <= part);
            if low >= high {
                break;
            }
            depth = end;
            // Keys are sorted, so the key that equals the prefix is first.
            if self.key_bytes(kind, low).len() == depth {
                visit(chars + 1, low);
            }
        }
    }

    /// The position of `key` in an index.
    pub fn find(&self, kind: IndexKind, key: &str) -> Option<u32> {
        let needle = key.as_bytes();
        let count = self.key_count(kind);
        let position = self.partition(kind, 0, count, |candidate| candidate < needle);
        (position < count && self.key_bytes(kind, position) == needle).then_some(position)
    }

    /// Calls `visit` with the number of every entry of a key.
    pub fn for_each_entry(&self, kind: IndexKind, key: u32, visit: &mut dyn FnMut(u32)) {
        let (index, _, _, _) = self.index_parts(kind);
        let record = key as usize * INDEX_RECORD;
        let (Some(first), Some(count)) = (u32_at(index, record + 8), u32_at(index, record + 12))
        else {
            return;
        };
        let end = first.saturating_add(count);
        match kind {
            IndexKind::Reading => {
                for entry in first..end.min(self.layout.entry_count) {
                    visit(entry);
                }
            }
            IndexKind::Surface => {
                let references = self.section(section::SURFACE_REFS);
                for reference in first..end {
                    match u32_at(references, reference as usize * REFERENCE_RECORD) {
                        Some(entry) if entry < self.layout.entry_count => visit(entry),
                        _ => return,
                    }
                }
            }
        }
    }

    fn entry_record(&self, entry: u32) -> Option<&'a [u8]> {
        let from = entry as usize * ENTRY_RECORD;
        self.section(section::ENTRIES)
            .get(from..from + ENTRY_RECORD)
    }

    /// Context ids and cost of an entry.
    pub fn entry_class(&self, entry: u32) -> Option<WordClass> {
        let record = self.entry_record(entry)?;
        Some(WordClass {
            left: u16_at(record, 10)?,
            right: u16_at(record, 12)?,
            cost: i32::from(i16_at(record, 14)?),
        })
    }

    /// The surface of an entry. Empty when the content is damaged.
    pub fn entry_surface(&self, entry: u32) -> &'a str {
        let Some(record) = self.entry_record(entry) else {
            return "";
        };
        let (Some(offset), Some(len)) = (u32_at(record, 4), u16_at(record, 8)) else {
            return "";
        };
        let (offset, len) = (offset as usize, usize::from(len));
        self.section(section::SURFACE_POOL)
            .get(offset..offset.saturating_add(len))
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .unwrap_or("")
    }

    /// The reading of an entry. Empty when the content is damaged.
    pub fn entry_reading(&self, entry: u32) -> &'a str {
        self.entry_record(entry)
            .and_then(|record| u32_at(record, 0))
            .map_or("", |key| self.key(IndexKind::Reading, key))
    }

    fn verify(&self) -> Option<()> {
        let layout = self.layout;
        let entries = self.section(section::ENTRIES);
        let surface_pool = self.section(section::SURFACE_POOL);
        let references = self.section(section::SURFACE_REFS);

        // Readings: sorted, distinct, valid; their entries follow each other
        // and cover every entry exactly once.
        let reading_index = self.section(section::READING_INDEX);
        let reading_pool = self.section(section::READING_POOL);
        let mut next_entry = 0u32;
        let mut previous: Option<&[u8]> = None;
        for key in 0..layout.reading_count {
            let record = key as usize * INDEX_RECORD;
            let offset = u32_at(reading_index, record)? as usize;
            let len = u32_at(reading_index, record + 4)? as usize;
            let first = u32_at(reading_index, record + 8)?;
            let count = u32_at(reading_index, record + 12)?;
            let bytes = reading_pool.get(offset..offset.checked_add(len)?)?;
            let text = std::str::from_utf8(bytes).ok()?;
            let chars = text.chars().count();
            let ordered = previous.is_none_or(|before| before < bytes);
            if chars == 0
                || chars > layout.max_reading_chars as usize
                || !ordered
                || first != next_entry
                || count == 0
            {
                return None;
            }
            previous = Some(bytes);
            let mut previous_cost = i16::MIN;
            for entry in first..first.checked_add(count)? {
                let at = entry as usize * ENTRY_RECORD;
                let record = entries.get(at..at + ENTRY_RECORD)?;
                let surface_offset = u32_at(record, 4)? as usize;
                let surface_len = usize::from(u16_at(record, 8)?);
                let surface =
                    surface_pool.get(surface_offset..surface_offset.checked_add(surface_len)?)?;
                let surface = std::str::from_utf8(surface).ok()?;
                let cost = i16_at(record, 14)?;
                if u32_at(record, 0)? != key
                    || surface.is_empty()
                    || surface.chars().count() > layout.max_surface_chars as usize
                    || usize::from(u16_at(record, 10)?) >= layout.left_count
                    || usize::from(u16_at(record, 12)?) >= layout.right_count
                    || cost < previous_cost
                {
                    return None;
                }
                previous_cost = cost;
            }
            next_entry = first.checked_add(count)?;
        }
        if next_entry != layout.entry_count {
            return None;
        }

        // Surfaces: sorted, distinct, valid; their references follow each
        // other, cover every reference, and point at entries that have
        // exactly this surface.
        let surface_index = self.section(section::SURFACE_INDEX);
        let mut next_reference = 0u32;
        let mut previous: Option<&[u8]> = None;
        for key in 0..layout.surface_count {
            let record = key as usize * INDEX_RECORD;
            let offset = u32_at(surface_index, record)?;
            let len = u32_at(surface_index, record + 4)?;
            let first = u32_at(surface_index, record + 8)?;
            let count = u32_at(surface_index, record + 12)?;
            let bytes =
                surface_pool.get(offset as usize..(offset as usize).checked_add(len as usize)?)?;
            std::str::from_utf8(bytes).ok()?;
            let ordered = previous.is_none_or(|before| before < bytes);
            if bytes.is_empty() || !ordered || first != next_reference || count == 0 {
                return None;
            }
            previous = Some(bytes);
            for reference in first..first.checked_add(count)? {
                let entry = u32_at(references, reference as usize * REFERENCE_RECORD)?;
                let record = self.entry_record(entry)?;
                if u32_at(record, 4)? != offset || u32::from(u16_at(record, 8)?) != len {
                    return None;
                }
            }
            next_reference = first.checked_add(count)?;
        }
        if next_reference != layout.entry_count {
            return None;
        }
        if let Some(ranking) = self.ranking() {
            if ranking.pos_class_count() as usize > layout.left_count.max(layout.right_count) {
                return None;
            }
            ranking.verify()?;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::compile::{compile, Source};
    use super::*;

    const META: &str = "label\ttest-dictionary\nbos_right_id\t0\neos_left_id\t0\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    const CONNECTION: &str = "2 2\n* * 100\n1 1 7\n";
    const BOUNDARY: &str = "* * 1\n1 1 0\n";
    const ENTRIES: &str = "あい\t愛\t1\t1\t300\nあい\t藍\t1\t1\t200\nあ\t亜\t1\t1\t50\n\
        あいう\tアイウ\t1\t1\t10\nかき\t柿\t1\t1\t10\nかき\t愛\t1\t1\t20\n";

    fn image() -> Vec<u8> {
        compile(&Source {
            meta: META,
            entries: &[ENTRIES],
            connection: CONNECTION,
            boundary: BOUNDARY,
        })
        .expect("the test source is well formed")
        .image
    }

    fn open(bytes: Vec<u8>) -> Result<Dictionary, DictionaryError> {
        Dictionary::from_image(Image::new(bytes))
    }

    fn surfaces(view: View<'_>, kind: IndexKind, key: u32) -> Vec<&str> {
        let mut found = Vec::new();
        view.for_each_entry(kind, key, &mut |entry| {
            found.push(view.entry_surface(entry))
        });
        found
    }

    #[test]
    fn dictionary_is_shareable_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Dictionary>();
    }

    #[test]
    fn a_compiled_image_opens_and_passes_the_deep_check() {
        let dictionary = open(image()).unwrap();
        assert_eq!(dictionary.label(), "test-dictionary");
        assert_eq!(dictionary.entry_count(), 6);
        assert_eq!(dictionary.reading_count(), 4);
        assert_eq!(dictionary.surface_count(), 5);
        assert_eq!(dictionary.verify(), Ok(()));
        let specials = dictionary.specials();
        assert_eq!(specials.unknown_kana.cost, 5000);
        assert_eq!(specials.unknown_kana_per_char, 1000);
        let view = dictionary.view();
        assert_eq!(view.connection(0, 0), 100);
        assert_eq!(view.connection(1, 1), 7);
        assert!(view.is_boundary(0, 1));
        assert!(!view.is_boundary(1, 1));
        // Ids outside the tables: a high cost and a boundary, no panic.
        assert_eq!(view.connection(2, 0), MISSING_CONNECTION);
        assert!(view.is_boundary(0, 9));
    }

    #[test]
    fn prefixes_are_found_shortest_first_with_entries_in_cost_order() {
        let dictionary = open(image()).unwrap();
        let view = dictionary.view();
        let mut found = Vec::new();
        view.walk_prefixes(IndexKind::Reading, "あいうえ", &mut |chars, key| {
            found.push((
                chars,
                view.key(IndexKind::Reading, key),
                surfaces(view, IndexKind::Reading, key),
            ));
        });
        assert_eq!(
            found,
            [
                (1, "あ", vec!["亜"]),
                (2, "あい", vec!["藍", "愛"]),
                (3, "あいう", vec!["アイウ"]),
            ]
        );
        let mut count = 0;
        view.walk_prefixes(IndexKind::Reading, "いあ", &mut |_, _| count += 1);
        view.walk_prefixes(IndexKind::Reading, "", &mut |_, _| count += 1);
        view.walk_prefixes(IndexKind::Reading, "かa", &mut |_, _| count += 1);
        assert_eq!(count, 0);
    }

    #[test]
    fn exact_lookup_and_the_surface_index() {
        let dictionary = open(image()).unwrap();
        let view = dictionary.view();
        let key = view.find(IndexKind::Reading, "かき").unwrap();
        assert_eq!(surfaces(view, IndexKind::Reading, key), ["柿", "愛"]);
        assert_eq!(view.find(IndexKind::Reading, "か"), None);
        assert_eq!(view.find(IndexKind::Reading, "かきく"), None);
        assert_eq!(view.find(IndexKind::Reading, ""), None);

        // 愛 is the surface of two entries with different readings.
        let key = view.find(IndexKind::Surface, "愛").unwrap();
        let mut readings = Vec::new();
        view.for_each_entry(IndexKind::Surface, key, &mut |entry| {
            readings.push(view.entry_reading(entry));
        });
        readings.sort_unstable();
        assert_eq!(readings, ["あい", "かき"]);
        let mut found = Vec::new();
        view.walk_prefixes(IndexKind::Surface, "アイウエ", &mut |chars, key| {
            found.push((chars, view.key(IndexKind::Surface, key)));
        });
        assert_eq!(found, [(3, "アイウ")]);
    }

    #[test]
    fn damaged_images_are_rejected() {
        let good = image();
        assert_eq!(open(Vec::new()).err(), Some(DictionaryError::TooShort));
        assert_eq!(
            open(good[..HEADER_SIZE_V1 - 1].to_vec()).err(),
            Some(DictionaryError::TooShort)
        );

        let mut bad = good.clone();
        bad[0] ^= 0xff;
        assert_eq!(open(bad).err(), Some(DictionaryError::BadMagic));

        for unsupported in [0u8, 3, 99] {
            let mut bad = good.clone();
            bad[at::VERSION] = unsupported;
            assert_eq!(
                open(bad).err(),
                Some(DictionaryError::UnsupportedVersion),
                "version {unsupported}"
            );
        }

        // Version 1 with v2 header size (272) is rejected as BadHeader.
        let mut bad = good.clone();
        bad[at::VERSION] = 1;
        assert_eq!(open(bad).err(), Some(DictionaryError::BadHeader));

        // Version 2 with v1 header size (256) is rejected as BadHeader.
        let mut bad = good.clone();
        bad[at::HEADER_SIZE..at::HEADER_SIZE + 4]
            .copy_from_slice(&(HEADER_SIZE_V1 as u32).to_le_bytes());
        assert_eq!(open(bad).err(), Some(DictionaryError::BadHeader));

        let mut bad = good.clone();
        bad.pop();
        assert_eq!(open(bad).err(), Some(DictionaryError::SizeMismatch));
        let mut bad = good.clone();
        bad.push(0);
        assert_eq!(open(bad).err(), Some(DictionaryError::SizeMismatch));

        // Any changed byte after the check value is detected.
        for position in [
            at::LEFT_COUNT,
            at::SECTIONS + 3,
            at::RANKING_SECTION,
            HEADER_SIZE_V2,
            good.len() - 1,
        ] {
            let mut bad = good.clone();
            bad[position] ^= 0x01;
            assert_eq!(
                open(bad).err(),
                Some(DictionaryError::ChecksumMismatch),
                "byte {position}"
            );
        }
    }

    #[test]
    fn a_consistent_check_value_does_not_hide_a_bad_header() {
        // Rewrites a header field and the check value, as a different
        // writer could.
        let rewrite = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut bytes = image();
            change(&mut bytes);
            let sum = checksum(&bytes[at::CHECKSUM_START..]);
            bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
            open(bytes).err()
        };
        assert_eq!(rewrite(&|_| {}), None);
        assert_eq!(
            rewrite(&|bytes| bytes[at::LEFT_COUNT] = 3),
            Some(DictionaryError::BadHeader)
        );
        assert_eq!(
            rewrite(&|bytes| bytes[at::ENTRY_COUNT] += 1),
            Some(DictionaryError::BadHeader)
        );
        assert_eq!(
            rewrite(&|bytes| bytes[at::BOS_RIGHT] = 2),
            Some(DictionaryError::BadHeader)
        );
        assert_eq!(
            rewrite(&|bytes| bytes[at::SECTIONS] += 1),
            Some(DictionaryError::BadHeader)
        );
    }

    #[test]
    fn the_deep_check_finds_content_the_header_check_cannot_see() {
        let reopen = |change: &dyn Fn(&mut Vec<u8>, &Layout)| {
            let mut bytes = image();
            let layout = open(bytes.clone()).unwrap().0.layout.clone();
            change(&mut bytes, &layout);
            let sum = checksum(&bytes[at::CHECKSUM_START..]);
            bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
            open(bytes).unwrap()
        };
        assert_eq!(reopen(&|_, _| {}).verify(), Ok(()));
        // A left id outside the matrix.
        let damaged = reopen(&|bytes, layout| {
            bytes[layout.sections[section::ENTRIES].start + 10] = 9;
        });
        assert_eq!(damaged.verify(), Err(DictionaryError::BadContent));
        // Two readings swapped: the index is no longer sorted.
        let damaged = reopen(&|bytes, layout| {
            let start = layout.sections[section::READING_INDEX].start;
            let (first, second) = bytes[start..start + 2 * INDEX_RECORD].split_at_mut(INDEX_RECORD);
            first.swap_with_slice(second);
        });
        assert_eq!(damaged.verify(), Err(DictionaryError::BadContent));
        // Lookups on damaged content still return without panicking.
        let view = damaged.view();
        view.walk_prefixes(IndexKind::Reading, "あいう", &mut |_, key| {
            view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
                let _ = (view.entry_surface(entry), view.entry_class(entry));
            });
        });
    }

    #[test]
    fn damaged_content_with_a_valid_check_value_never_panics_a_search() {
        use crate::composer::Reading;
        use crate::engine::Engine;

        // A fixed pseudo-random sequence: no clock, no external crate.
        let mut state = 0x5EED_u64;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % bound as u64) as usize
        };
        let good = builtin::image().unwrap();
        let mut opened = 0;
        for round in 0..300 {
            let mut bytes = good.clone();
            // Rounds alternate between the body only and anywhere after the
            // check value, which includes the counts and the section table.
            let from = if round % 2 == 0 {
                HEADER_SIZE_V2
            } else {
                at::CHECKSUM_START
            };
            for _ in 0..1 + next(8) {
                let position = from + next(bytes.len() - from);
                bytes[position] = next(256) as u8;
            }
            let sum = checksum(&bytes[at::CHECKSUM_START..]);
            bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
            let Ok(dictionary) = Dictionary::from_image(Image::new(bytes)) else {
                continue;
            };
            opened += 1;
            // Whatever the deep check says, it says it without panicking.
            let _ = dictionary.verify();
            let engine = Engine::with_dictionary(dictionary);
            for text in [
                "きょうはいしゃにいく",
                "わたしのなまえはなかのです",
                "3にんでMac。",
                "へにょ",
            ] {
                let reading = Reading::untyped(text);
                let segments = engine.convert(&reading, 0..reading.len());
                // The reading is always covered, and every segment has a
                // candidate.
                assert_eq!(segments.first().map(|s| s.range.start), Some(0));
                assert_eq!(segments.last().map(|s| s.range.end), Some(reading.len()));
                assert!(segments.iter().all(|s| !s.candidates.is_empty()));
                let _ = engine.convert_as_one(&reading, 1..reading.len());
            }
            let _ = engine.reading_of("今日は医者に行く。");
        }
        assert!(opened > 100, "most damaged images still open: {opened}");
    }

    #[test]
    fn the_empty_fallback_answers_every_lookup() {
        let dictionary = Dictionary::empty();
        let view = dictionary.view();
        assert_eq!(view.find(IndexKind::Reading, "あ"), None);
        view.walk_prefixes(IndexKind::Reading, "あ", &mut |_, _| {
            panic!("no key in an empty dictionary")
        });
        assert_eq!(view.connection(0, 0), MISSING_CONNECTION);
        assert!(view.is_boundary(0, 0));
        assert_eq!(view.entry_surface(0), "");
        assert_eq!(view.entry_class(0), None);
    }

    /// Converts a v2 image without ranking into an exact v1 image (256-byte
    /// header, 9 sections) to verify backwards compatibility.
    fn downgrade_to_v1(v2: &[u8]) -> Vec<u8> {
        let delta = HEADER_SIZE_V2 - HEADER_SIZE_V1;
        let mut v1 = Vec::with_capacity(v2.len() - delta);
        v1.extend_from_slice(&v2[..HEADER_SIZE_V1]);
        v1.extend_from_slice(&v2[HEADER_SIZE_V2..]);
        let size = v1.len() as u64;
        v1[at::VERSION..at::VERSION + 4].copy_from_slice(&FORMAT_VERSION_V1.to_le_bytes());
        v1[at::HEADER_SIZE..at::HEADER_SIZE + 4]
            .copy_from_slice(&(HEADER_SIZE_V1 as u32).to_le_bytes());
        v1[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&size.to_le_bytes());
        for index in 0..SECTION_COUNT_V1 {
            let record = at::SECTIONS + index * 16;
            let old_off = u64_at(&v1, record).unwrap();
            let new_off = old_off - delta as u64;
            v1[record..record + 8].copy_from_slice(&new_off.to_le_bytes());
        }
        let sum = checksum(&v1[at::CHECKSUM_START..]);
        v1[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        v1
    }

    #[test]
    fn format_version_1_images_open_verify_and_convert_identically() {
        use crate::composer::Reading;
        use crate::engine::Engine;

        let v2_bytes = builtin::image().unwrap();
        let v1_bytes = downgrade_to_v1(&v2_bytes);
        assert_eq!(
            Dictionary::check_header(&v1_bytes[..HEADER_BYTES]),
            Ok(v1_bytes.len() as u64)
        );
        assert_eq!(
            Dictionary::check_header(&v2_bytes[..HEADER_BYTES]),
            Ok(v2_bytes.len() as u64)
        );

        let v1 = open(v1_bytes).unwrap();
        let v2 = open(v2_bytes).unwrap();
        assert_eq!(v1.format_version(), 1);
        assert_eq!(v2.format_version(), 2);
        assert!(!v1.has_ranking());
        assert!(!v2.has_ranking());
        assert_eq!(v1.verify(), Ok(()));
        assert_eq!(v1.label(), v2.label());
        assert_eq!(v1.entry_count(), v2.entry_count());

        let e1 = Engine::with_dictionary(v1);
        let e2 = Engine::with_dictionary(v2);
        for text in ["きょうはいしゃにいく", "ぽすたーをする", "3にん", "へにょ"]
        {
            let reading = Reading::untyped(text);
            assert_eq!(
                e1.convert(&reading, 0..reading.len()),
                e2.convert(&reading, 0..reading.len()),
                "{text}"
            );
        }
    }

    #[test]
    fn damaged_ranking_section_never_panics_verify_or_pair_ranker() {
        use super::compile::{build, PartEntry, Parts};
        use super::ranking::{
            PairPosition, RankingConfig, RankingPair, RankingParts, RankingPreference,
        };
        use crate::composer::Reading;
        use crate::engine::Engine;

        let parts = Parts {
            label: "ranking-fuzz".to_owned(),
            specials: Specials {
                bos_right: 0,
                eos_left: 0,
                unknown_kana: WordClass {
                    left: 1,
                    right: 1,
                    cost: 4000,
                },
                unknown_kana_per_char: 1500,
                unknown_kana_max_chars: 6,
                number: WordClass {
                    left: 1,
                    right: 1,
                    cost: 1000,
                },
                literal: WordClass {
                    left: 1,
                    right: 1,
                    cost: 1000,
                },
                symbol: WordClass {
                    left: 1,
                    right: 1,
                    cost: 1000,
                },
                path_cost_margin: 7000,
            },
            right_count: 2,
            left_count: 2,
            connection: vec![100; 4],
            boundary: vec![true, true, true, false],
            entries: vec![
                PartEntry {
                    reading: "あめ".to_owned(),
                    surface: "雨".to_owned(),
                    left: 1,
                    right: 1,
                    cost: 1200,
                },
                PartEntry {
                    reading: "あめ".to_owned(),
                    surface: "飴".to_owned(),
                    left: 1,
                    right: 1,
                    cost: 1000,
                },
                PartEntry {
                    reading: "ふる".to_owned(),
                    surface: "降る".to_owned(),
                    left: 1,
                    right: 1,
                    cost: 1000,
                },
            ],
            ranking: Some(RankingParts {
                config: RankingConfig::default(),
                pairs: vec![RankingPair {
                    target_surface: "雨".to_owned(),
                    target_reading: "あめ".to_owned(),
                    cue_surface: "降る".to_owned(),
                    cue_reading: "ふる".to_owned(),
                    position: PairPosition::After,
                    weight: 2,
                }],
                preferences: vec![RankingPreference {
                    surface: "雨".to_owned(),
                    reading: "あめ".to_owned(),
                    weight: 1,
                }],
                pos_classes: vec![ranking::POS_OTHER, ranking::POS_VERB],
            }),
        };
        let good = build(parts).unwrap().image;
        let base_dict = open(good.clone()).unwrap();
        assert_eq!(base_dict.verify(), Ok(()));
        let rank_range = base_dict.0.layout.sections[section::RANKING].clone();
        assert!(!rank_range.is_empty());

        let mut state = 0xCAFE_BABEu64;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % bound as u64) as usize
        };
        let mut opened = 0usize;
        for _ in 0..200 {
            let mut bytes = good.clone();
            for _ in 0..1 + next(6) {
                let pos = rank_range.start + next(rank_range.len());
                bytes[pos] = next(256) as u8;
            }
            let sum = checksum(&bytes[at::CHECKSUM_START..]);
            bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
            let Ok(dict) = open(bytes) else {
                continue;
            };
            opened += 1;
            let _ = dict.verify();
            let engine = Engine::with_dictionary(dict);
            let reading = Reading::untyped("あめふる");
            let segments = engine.convert(&reading, 0..reading.len());
            assert_eq!(segments.first().map(|s| s.range.start), Some(0));
            assert_eq!(segments.last().map(|s| s.range.end), Some(reading.len()));
            assert!(segments.iter().all(|s| !s.candidates.is_empty()));
        }
        assert!(
            opened > 50,
            "some damaged ranking sections still open: {opened}"
        );
    }
}
