//! Zero-allocation borrowed lookup view ([`View`]) and deep format verifier over a `.sohdict` image.

use super::format::{
    i16_at, section, u16_at, u32_at, CONNECTION_RECORD, ENTRY_RECORD, INDEX_RECORD,
    REFERENCE_RECORD,
};
use super::ranking::RankingView;
use super::{IndexKind, Layout, Specials, WordClass, MISSING_CONNECTION};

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
    pub(super) fn new(bytes: &'a [u8], layout: &'a Layout, specials: &'a Specials) -> View<'a> {
        View {
            bytes,
            layout,
            specials,
        }
    }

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

    pub(super) fn verify(&self) -> Option<()> {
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
