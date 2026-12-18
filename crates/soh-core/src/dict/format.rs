//! The layout of a compiled dictionary (format version 2, backwards compatible
//! with version 1).
//!
//! Everything is little-endian. Version 1 has a 256-byte header followed by
//! nine sections; version 2 extends the header to 272 bytes by appending a
//! tenth section descriptor (`section::RANKING`) at offset 256..272. Each
//! section starts at a multiple of 8 bytes. Offsets in the section table are
//! from the start of the file.
//!
//! ```text
//! header (bytes 0..256 are identical in versions 1 and 2)
//!   0   8  magic "SOHDICT\0"
//!   8   4  format version (1 or 2)
//!  12   4  header size (256 for v1, 272 for v2)
//!  16   8  file size
//!  24   8  checksum of bytes [32, file size)
//!  32   4  number of left context ids
//!  36   4  number of right context ids
//!  40   4  number of distinct readings
//!  44   4  number of distinct surfaces
//!  48   4  number of entries
//!  52   4  longest reading, in Unicode scalar values
//!  56   4  longest surface, in Unicode scalar values
//!  60   2  right id of the sentence start
//!  62   2  left id of the sentence end
//!  64  12  unknown kana word: left u16, right u16, cost i32, cost per character i32
//!  76   8  number:            left u16, right u16, cost i32
//!  84   8  literal run:       left u16, right u16, cost i32
//!  92   8  symbol:            left u16, right u16, cost i32
//! 100   4  cost margin for the candidates of a segment taken from paths
//!          (0: no limit). Written as 0 by older compilers.
//! 104 144  section table: 9 x (offset u64, length u64)
//! 248   4  longest run of kana offered as one unknown word, in characters
//!          (0: the core's limit). Written as 0 by older compilers.
//! 252   4  reserved (0)
//! 256  16  [v2 only] section 9 (ranking): (offset u64, length u64); length 0 if absent
//!
//! sections
//!   0 label          UTF-8 text
//!   1 connection     i16 x right ids x left ids, row = right id of the word before
//!   2 boundary       bit set, bit (right * left ids + left); 1 = a segment starts
//!   3 reading index  16 bytes per distinct reading, sorted by the reading's bytes:
//!                    reading offset u32, reading length u32, first entry u32, entry count u32
//!   4 reading pool   UTF-8 bytes
//!   5 entries        16 bytes per entry, grouped by reading in index order and
//!                    sorted by cost inside a reading:
//!                    reading index u32, surface offset u32, surface length u16,
//!                    left u16, right u16, cost i16
//!   6 surface pool   UTF-8 bytes, each distinct surface once
//!   7 surface index  16 bytes per distinct surface, sorted by the surface's bytes:
//!                    surface offset u32, surface length u32, first reference u32, reference count u32
//!   8 surface refs   u32 entry numbers, grouped by surface in index order
//!   9 ranking        [v2 only, optional] compact pair/preference ranking table (see dict/ranking/mod.rs)
//! ```
//!
//! Nothing in the file is a pointer and nothing is allocated per entry when
//! it is opened: lookups are binary searches over the sorted indexes.

pub(crate) const MAGIC: [u8; 8] = *b"SOHDICT\0";

/// Format version 1 (no ranking section; still accepted when opening files).
pub(crate) const FORMAT_VERSION_V1: u32 = 1;
/// The format version this core writes (versions 1 and 2 are both read).
pub const FORMAT_VERSION: u32 = 2;

pub(crate) const HEADER_SIZE_V1: usize = 256;
pub(crate) const HEADER_SIZE_V2: usize = 272;
pub(crate) const SECTION_COUNT_V1: usize = 9;
pub(crate) const SECTION_COUNT_V2: usize = 10;
pub(crate) const SECTION_ALIGNMENT: usize = 8;
pub(crate) const INDEX_RECORD: usize = 16;
pub(crate) const ENTRY_RECORD: usize = 16;
pub(crate) const REFERENCE_RECORD: usize = 4;
pub(crate) const CONNECTION_RECORD: usize = 2;

/// Longest label a file may carry, in bytes.
pub const MAX_LABEL_BYTES: usize = 128;

pub(crate) mod at {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 8;
    pub const HEADER_SIZE: usize = 12;
    pub const FILE_SIZE: usize = 16;
    pub const CHECKSUM: usize = 24;
    pub const CHECKSUM_START: usize = 32;
    pub const LEFT_COUNT: usize = 32;
    pub const RIGHT_COUNT: usize = 36;
    pub const READING_COUNT: usize = 40;
    pub const SURFACE_COUNT: usize = 44;
    pub const ENTRY_COUNT: usize = 48;
    pub const MAX_READING_CHARS: usize = 52;
    pub const MAX_SURFACE_CHARS: usize = 56;
    pub const BOS_RIGHT: usize = 60;
    pub const EOS_LEFT: usize = 62;
    pub const UNKNOWN_KANA: usize = 64;
    pub const NUMBER: usize = 76;
    pub const LITERAL: usize = 84;
    pub const SYMBOL: usize = 92;
    pub const PATH_COST_MARGIN: usize = 100;
    pub const SECTIONS: usize = 104;
    pub const UNKNOWN_KANA_MAX_CHARS: usize = 248;
    /// V2-only 10th section descriptor `(offset u64, length u64)`.
    pub const RANKING_SECTION: usize = 256;
}

pub(crate) mod section {
    pub const LABEL: usize = 0;
    pub const CONNECTION: usize = 1;
    pub const BOUNDARY: usize = 2;
    pub const READING_INDEX: usize = 3;
    pub const READING_POOL: usize = 4;
    pub const ENTRIES: usize = 5;
    pub const SURFACE_POOL: usize = 6;
    pub const SURFACE_INDEX: usize = 7;
    pub const SURFACE_REFS: usize = 8;
    pub const RANKING: usize = 9;
}

pub(crate) fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    let raw = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes(raw.try_into().ok()?))
}

pub(crate) fn i16_at(bytes: &[u8], offset: usize) -> Option<i16> {
    let raw = bytes.get(offset..offset.checked_add(2)?)?;
    Some(i16::from_le_bytes(raw.try_into().ok()?))
}

pub(crate) fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let raw = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(raw.try_into().ok()?))
}

pub(crate) fn i32_at(bytes: &[u8], offset: usize) -> Option<i32> {
    let raw = bytes.get(offset..offset.checked_add(4)?)?;
    Some(i32::from_le_bytes(raw.try_into().ok()?))
}

pub(crate) fn u64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    let raw = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_le_bytes(raw.try_into().ok()?))
}

/// A 64-bit check value over `bytes`, eight bytes at a time. It detects a
/// truncated or damaged file; it is not a cryptographic hash and says
/// nothing about who wrote the file.
pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut state = (bytes.len() as u64) ^ MULTIPLIER;
    let mut mix = |word: u64| {
        state = (state ^ word).wrapping_mul(MULTIPLIER);
        state ^= state >> 29;
    };
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        mix(u64::from_le_bytes(*word));
    }
    if !rest.is_empty() {
        let mut word = [0u8; 8];
        for (to, from) in word.iter_mut().zip(rest) {
            *to = *from;
        }
        mix(u64::from_le_bytes(word));
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_depends_on_content_order_and_length() {
        let a = checksum(b"0123456789abcdef");
        assert_eq!(a, checksum(b"0123456789abcdef"));
        assert_ne!(a, checksum(b"0123456789abcdeg"));
        assert_ne!(a, checksum(b"1023456789abcdef"));
        assert_ne!(a, checksum(b"0123456789abcde"));
        assert_ne!(checksum(b""), checksum(b"\0"));
        assert_ne!(checksum(b"\0"), checksum(b"\0\0"));
    }

    #[test]
    fn readers_reject_offsets_past_the_end() {
        let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(u16_at(&bytes, 0), Some(0x0201));
        assert_eq!(i16_at(&bytes, 6), Some(0x0807));
        assert_eq!(u32_at(&bytes, 4), Some(0x0807_0605));
        assert_eq!(i32_at(&bytes, 0), Some(0x0403_0201));
        assert_eq!(u64_at(&bytes, 0), Some(0x0807_0605_0403_0201));
        assert_eq!(u16_at(&bytes, 7), None);
        assert_eq!(u32_at(&bytes, 5), None);
        assert_eq!(u64_at(&bytes, 1), None);
        assert_eq!(u32_at(&bytes, usize::MAX), None);
    }
}
