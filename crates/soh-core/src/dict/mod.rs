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
pub(crate) mod format;
mod parse;
pub mod ranking;
mod view;

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::Arc;

use format::{
    at, u32_at, u64_at, FORMAT_VERSION_V1, HEADER_SIZE_V1, HEADER_SIZE_V2, MAGIC, SECTION_COUNT_V2,
};
use parse::parse;
use ranking::RankingLayout;

pub use format::{FORMAT_VERSION, MAX_LABEL_BYTES};
pub use ranking::{RankingInfo, RankingView};
pub use view::View;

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

    pub(super) fn bytes(&self) -> &[u8] {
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
pub(super) struct Layout {
    pub(super) version: u32,
    pub(super) left_count: usize,
    pub(super) right_count: usize,
    pub(super) reading_count: u32,
    pub(super) surface_count: u32,
    pub(super) entry_count: u32,
    pub(super) max_reading_chars: u32,
    pub(super) max_surface_chars: u32,
    pub(super) sections: [Range<usize>; SECTION_COUNT_V2],
    pub(super) ranking: Option<RankingLayout>,
}

pub(super) struct DictionaryInner {
    pub(super) image: Image,
    pub(super) layout: Layout,
    pub(super) specials: Specials,
    pub(super) label: String,
}

/// An opened dictionary. Immutable and cheaply cloneable (`Arc`-backed).
#[derive(Clone)]
pub struct Dictionary(pub(super) Arc<DictionaryInner>);

/// Cost returned for a pair of ids the connection matrix does not have. It
/// can only be asked for when the content is damaged.
pub(super) const MISSING_CONNECTION: i32 = i16::MAX as i32;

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
        View::new(self.0.image.bytes(), &self.0.layout, &self.0.specials)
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
