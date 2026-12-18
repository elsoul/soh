//! Deterministic `.sohdict` binary layout encoder (`build`, `build_with_heteronym_priors`).

use std::collections::HashSet;

use crate::dict::format::{
    at, checksum, section, CONNECTION_RECORD, ENTRY_RECORD, FORMAT_VERSION, HEADER_SIZE_V2, MAGIC,
    MAX_LABEL_BYTES, SECTION_ALIGNMENT, SECTION_COUNT_V1, SECTION_COUNT_V2,
};
use crate::dict::ranking::{self, HeteronymReadingPrior, RankingParts};
use crate::dict::WordClass;

use super::{
    specials_in_range, BuildError, CompileStats, Compiled, Meta, PartEntry, Parts, Tables,
    MAX_CELLS, MAX_READING_BYTES, MAX_SURFACE_BYTES,
};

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
    heteronym_priors: &[HeteronymReadingPrior],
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
