//! Header, checksum, and section-table validation when opening a `.sohdict` image.

use std::ops::Range;

use super::format::{
    at, checksum, i32_at, section, u16_at, u32_at, u64_at, CONNECTION_RECORD, ENTRY_RECORD,
    FORMAT_VERSION, FORMAT_VERSION_V1, HEADER_SIZE_V1, HEADER_SIZE_V2, INDEX_RECORD,
    MAX_LABEL_BYTES, REFERENCE_RECORD, SECTION_ALIGNMENT, SECTION_COUNT_V1, SECTION_COUNT_V2,
};
use super::ranking::RankingLayout;
use super::{Dictionary, DictionaryError, Layout, Specials, WordClass};

pub(super) fn parse(bytes: &[u8]) -> Result<(Layout, Specials, String), DictionaryError> {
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
