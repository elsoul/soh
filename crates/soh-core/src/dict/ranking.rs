//! Compact binary representation of the word-pair, word-preference, and
//! morphosyntactic ranking table (`section::RANKING` in format version 2).
//!
//! Layout inside `section::RANKING` (all integers little-endian; every array
//! starts on a 4-byte boundary):
//!
//! ```text
//! mini-header:
//!   version 1: 36 bytes (9 x 4 bytes)
//!   version 2: 56 bytes (14 x 4 bytes; extends v1 with morphosyntax header)
//!   0   4  ranking_version (1 or 2)
//!   4   4  word_count
//!   8   4  stem_count
//!  12   4  pair_count
//!  16   4  max_stem_chars (longest stem surface, in Unicode scalar values)
//!  20   4  rerank_n (default 30)
//!  24   4  pair_bonus i32 (default 800)
//!  28   4  pref_bonus i32 (default 50)
//!  32   4  window_and_flags: bits 0..16 = window (default 3),
//!                            bit 16 = FLAG_DECOMPOSE (default 1),
//!                            bit 17 = FLAG_GUARD_TE_AUX (default 1),
//!                            bit 18 = FLAG_MORPHOSYNTAX (v2 only, default 1),
//!                            bits 19..32 = reserved (0)
//!  -- version 2 extension (20 bytes) --
//!  36   4  pos_class_count u32
//!  40   4  w_invalid_hojo i32 (default 1200)
//!  44   4  w_bos_func i32 (default 800)
//!  48   4  w_dangling_garu i32 (default 1200)
//!  52   4  w_mid_shujoshi i32 (default 800)
//!
//! contiguous 4-byte-aligned arrays
//!   1. words          word_count x 16 bytes:
//!                     stem_surf_off u32, stem_surf_len u16, stem_read_len u16,
//!                     stem_read_off u32, flags u8 (bit 0 = exact),
//!                     pref_weight u8 (0..=3), pad u16 (0)
//!   2. stem_index     stem_count x 12 bytes, strictly sorted by stem_surface UTF-8 bytes:
//!                     stem_surf_off u32, stem_surf_len u16,
//!                     word_ref_count u16, first_word_ref u32
//!   3. stem_word_refs word_count x 4 bytes (u32 word ids, grouped by stem_index)
//!   4. pairs          pair_count x 12 bytes, strictly sorted by (target_id, cue_id):
//!                     target_id u32, cue_id u32, w_before u8 (0..=3),
//!                     w_after u8 (0..=3), pad u16 (0)
//!   5. string_pool    deduplicated UTF-8 bytes (padded to 4-byte boundary in v2)
//!   6. pos_classes    (v2 only) pos_class_count x 1 byte (each in 0..=13)
//! ```
//!
//! Opening a dictionary parses only the mini-header and computes the slice
//! bounds with zero heap allocation. Lookups are binary searches over
//! `stem_index` and `pairs` plus O(1) indexed reads in `pos_classes`, with
//! full bounds checks.

use std::collections::HashMap;
use std::ops::Range;

use super::compile::BuildError;
use super::format::{i32_at, u16_at, u32_at};
use super::DictionaryError;

pub const RANKING_VERSION_V1: u32 = 1;
pub const RANKING_VERSION: u32 = 2;
pub const DEFAULT_RERANK_N: u32 = 30;
pub const DEFAULT_PAIR_BONUS: i32 = 800;
pub const DEFAULT_PREF_BONUS: i32 = 50;
pub const DEFAULT_WINDOW: u16 = 3;
pub const FLAG_DECOMPOSE: u32 = 1 << 16;
pub const FLAG_GUARD_TE_AUX: u32 = 1 << 17;
pub const FLAG_MORPHOSYNTAX: u32 = 1 << 18;
pub const MAX_WEIGHT: u8 = 3;

/// Default morphosyntactic structural penalty weights (System A).
pub const DEFAULT_W_INVALID_HOJO: i32 = 1_200;
pub const DEFAULT_W_BOS_FUNC: i32 = 800;
pub const DEFAULT_W_DANGLING_GARU: i32 = 1_200;
pub const DEFAULT_W_MID_SHUJOSHI: i32 = 800;

/// Compact per-POS-id structural classes (`0..=12`) for morphosyntactic
/// penalties (System A) and gauge-invariant cross-POS nominal heteronym priors.
/// Any POS id outside the table maps to [`POS_OTHER`].
pub const POS_OTHER: u8 = 0;
pub const POS_VERB: u8 = 1;
pub const POS_VERB_HOJO: u8 = 2;
pub const POS_VERB_HOJO_CONTRACTED: u8 = 3;
pub const POS_VERB_HOJO_POLITE: u8 = 4;
pub const POS_ADJ: u8 = 5;
pub const POS_ADJ_GARU: u8 = 6;
pub const POS_AUX: u8 = 7;
pub const POS_PART_CONJ: u8 = 8;
pub const POS_PART_CASE_TOPIC: u8 = 9;
pub const POS_PART_FINAL: u8 = 10;
pub const POS_SYMBOL: u8 = 11;
/// Standalone common nominals (`名詞,{一般,サ変接続,形容動詞語幹,副詞可能,ナイ形容詞語幹,代名詞,非自立}`),
/// excluding bound affixes (`接尾`/`接頭詞`), proper nouns (`固有名詞`), and numerals (`数`).
pub const POS_NOMINAL: u8 = 12;
/// Proper nouns (`名詞,固有名詞,*`).
pub const POS_PROPER_NOUN: u8 = 13;
pub const MAX_POS_CLASS: u8 = POS_PROPER_NOUN;

const KNOWN_FLAGS_MASK_V1: u32 = 0x0000_FFFF | FLAG_DECOMPOSE | FLAG_GUARD_TE_AUX;
const KNOWN_FLAGS_MASK_V2: u32 = KNOWN_FLAGS_MASK_V1 | FLAG_MORPHOSYNTAX;

pub(crate) const RANKING_HEADER_SIZE_V1: usize = 36;
pub(crate) const RANKING_HEADER_SIZE_V2: usize = 56;
pub(crate) const WORD_RECORD: usize = 16;
pub(crate) const STEM_RECORD: usize = 12;
pub(crate) const WORD_REF_RECORD: usize = 4;
pub(crate) const PAIR_RECORD: usize = 12;

/// Configuration stored in `section::RANKING`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankingConfig {
    pub rerank_n: u32,
    pub pair_bonus: i32,
    pub pref_bonus: i32,
    pub window: u16,
    pub decompose: bool,
    pub guard_te_aux: bool,
    pub morphosyntax: bool,
    pub w_invalid_hojo: i32,
    pub w_bos_func: i32,
    pub w_dangling_garu: i32,
    pub w_mid_shujoshi: i32,
}

impl Default for RankingConfig {
    fn default() -> RankingConfig {
        RankingConfig {
            rerank_n: DEFAULT_RERANK_N,
            pair_bonus: DEFAULT_PAIR_BONUS,
            pref_bonus: DEFAULT_PREF_BONUS,
            window: DEFAULT_WINDOW,
            decompose: true,
            guard_te_aux: true,
            morphosyntax: true,
            w_invalid_hojo: DEFAULT_W_INVALID_HOJO,
            w_bos_func: DEFAULT_W_BOS_FUNC,
            w_dangling_garu: DEFAULT_W_DANGLING_GARU,
            w_mid_shujoshi: DEFAULT_W_MID_SHUJOSHI,
        }
    }
}

/// Direction of a pair relation: where `cue` appears relative to `target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairPosition {
    /// `cue` appears before `target`.
    Before,
    /// `cue` appears after `target`.
    After,
    /// `cue` may appear either before or after `target`.
    Either,
}

/// One word-pair entry to compile into `section::RANKING`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankingPair {
    pub target_surface: String,
    pub target_reading: String,
    pub cue_surface: String,
    pub cue_reading: String,
    pub position: PairPosition,
    pub weight: u8,
}

/// One standalone word-preference entry to compile into `section::RANKING`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankingPreference {
    pub surface: String,
    pub reading: String,
    pub weight: u8,
}

/// Uncompiled ranking table inputs attached to [`super::compile::Parts`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RankingParts {
    pub config: RankingConfig,
    pub pairs: Vec<RankingPair>,
    pub preferences: Vec<RankingPreference>,
    /// Compact per-POS-id structural class table (`0..=MAX_POS_CLASS`).
    /// Empty encodes `ranking_version = 1`; non-empty encodes `ranking_version = 2`.
    pub pos_classes: Vec<u8>,
}

/// Summary of a compiled `section::RANKING`, returned by
/// [`super::Dictionary::ranking_info`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankingInfo {
    pub version: u32,
    pub word_count: u32,
    pub stem_count: u32,
    pub pair_count: u32,
    pub max_stem_chars: u32,
    pub pos_class_count: u32,
    pub config: RankingConfig,
}

/// One decoded word record from `section::RANKING`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankingWord<'a> {
    pub stem_surface: &'a str,
    pub stem_reading: &'a str,
    pub exact: bool,
    pub pref_weight: u8,
}

/// True for any hiragana or katakana character (including the prolonged sound
/// mark `ー`). Used to identify pure-kana words that should not be decomposed
/// as multi-word compounds or receive bogus katakana prefix matches.
pub fn is_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}')
}

/// True for hiragana characters stripped from the tail when extracting a
/// verb/adjective okurigana stem. Strictly hiragana (never katakana), because
/// Japanese inflectional suffixes use hiragana (`見る`→`見て`, `サボる`→`サボった`),
/// whereas appending katakana creates a different loanword (`ビル` vs `ビルド`).
pub fn is_stem_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{309F}')
}

/// Strips the longest common trailing hiragana suffix from `surface` and `reading`.
///
/// Returns `(stem_surface, stem_reading, exact)`. When stripping would leave
/// either side empty, or when nothing was stripped from a pure-kana word
/// (such as a katakana loanword like `ビル` or `ポスター`), returns
/// `(surface, reading, true)` so only an exact match on both surface and
/// reading triggers.
pub fn extract_stem<'a>(surface: &'a str, reading: &'a str) -> (&'a str, &'a str, bool) {
    let mut surf = surface;
    let mut read = reading;
    while let (Some(sc), Some(rc)) = (surf.chars().next_back(), read.chars().next_back()) {
        if sc == rc && is_stem_kana(sc) {
            surf = &surf[..surf.len() - sc.len_utf8()];
            read = &read[..read.len() - rc.len_utf8()];
        } else {
            break;
        }
    }
    if surf.is_empty()
        || read.is_empty()
        || (surf.len() == surface.len() && surface.chars().all(is_kana))
    {
        (surface, reading, true)
    } else {
        (surf, read, false)
    }
}

/// Parsed layout of `section::RANKING` (relative to the start of the section).
#[derive(Clone, Debug)]
pub(crate) struct RankingLayout {
    pub info: RankingInfo,
    pub words: Range<usize>,
    pub stem_index: Range<usize>,
    pub stem_word_refs: Range<usize>,
    pub pairs: Range<usize>,
    pub string_pool: Range<usize>,
    pub pos_classes: Range<usize>,
}

impl RankingLayout {
    /// Parses and bounds-checks the mini-header (`ranking_version = 1` or `2`)
    /// and array sizes with zero heap allocation.
    pub(crate) fn parse(section: &[u8]) -> Result<RankingLayout, DictionaryError> {
        let bad = DictionaryError::BadHeader;
        if section.len() < RANKING_HEADER_SIZE_V1 {
            return Err(bad);
        }
        let version = u32_at(section, 0).ok_or(bad)?;
        let (header_size, known_flags_mask) = match version {
            RANKING_VERSION_V1 => (RANKING_HEADER_SIZE_V1, KNOWN_FLAGS_MASK_V1),
            RANKING_VERSION => (RANKING_HEADER_SIZE_V2, KNOWN_FLAGS_MASK_V2),
            _ => return Err(bad),
        };
        if section.len() < header_size {
            return Err(bad);
        }
        let word_count = u32_at(section, 4).ok_or(bad)?;
        let stem_count = u32_at(section, 8).ok_or(bad)?;
        let pair_count = u32_at(section, 12).ok_or(bad)?;
        let max_stem_chars = u32_at(section, 16).ok_or(bad)?;
        let rerank_n = u32_at(section, 20).ok_or(bad)?;
        let pair_bonus = i32_at(section, 24).ok_or(bad)?;
        let pref_bonus = i32_at(section, 28).ok_or(bad)?;
        let window_and_flags = u32_at(section, 32).ok_or(bad)?;

        if window_and_flags & !known_flags_mask != 0 {
            return Err(bad);
        }
        if stem_count > word_count
            || (word_count == 0) != (stem_count == 0)
            || (word_count == 0 && (pair_count != 0 || max_stem_chars != 0))
        {
            return Err(bad);
        }

        let (pos_class_count, w_invalid_hojo, w_bos_func, w_dangling_garu, w_mid_shujoshi) =
            if version == RANKING_VERSION {
                let pos_class_count = u32_at(section, 36).ok_or(bad)?;
                let w_invalid_hojo = i32_at(section, 40).ok_or(bad)?;
                let w_bos_func = i32_at(section, 44).ok_or(bad)?;
                let w_dangling_garu = i32_at(section, 48).ok_or(bad)?;
                let w_mid_shujoshi = i32_at(section, 52).ok_or(bad)?;
                if w_invalid_hojo < 0 || w_bos_func < 0 || w_dangling_garu < 0 || w_mid_shujoshi < 0
                {
                    return Err(bad);
                }
                (
                    pos_class_count,
                    w_invalid_hojo,
                    w_bos_func,
                    w_dangling_garu,
                    w_mid_shujoshi,
                )
            } else {
                (0, 0, 0, 0, 0)
            };

        let words_bytes = (word_count as usize).checked_mul(WORD_RECORD).ok_or(bad)?;
        let stems_bytes = (stem_count as usize).checked_mul(STEM_RECORD).ok_or(bad)?;
        let refs_bytes = (word_count as usize)
            .checked_mul(WORD_REF_RECORD)
            .ok_or(bad)?;
        let pairs_bytes = (pair_count as usize).checked_mul(PAIR_RECORD).ok_or(bad)?;

        let words_start = header_size;
        let words_end = words_start.checked_add(words_bytes).ok_or(bad)?;
        let stems_end = words_end.checked_add(stems_bytes).ok_or(bad)?;
        let refs_end = stems_end.checked_add(refs_bytes).ok_or(bad)?;
        let pairs_end = refs_end.checked_add(pairs_bytes).ok_or(bad)?;
        if pairs_end > section.len() {
            return Err(bad);
        }

        let (string_pool, pos_classes) = if version == RANKING_VERSION {
            let pos_len = pos_class_count as usize;
            let pos_start = section.len().checked_sub(pos_len).ok_or(bad)?;
            if pos_start < pairs_end || !pos_start.is_multiple_of(4) {
                return Err(bad);
            }
            (pairs_end..pos_start, pos_start..section.len())
        } else {
            (pairs_end..section.len(), 0..0)
        };

        let morphosyntax = version == RANKING_VERSION
            && (window_and_flags & FLAG_MORPHOSYNTAX != 0)
            && pos_class_count > 0;

        let config = RankingConfig {
            rerank_n,
            pair_bonus,
            pref_bonus,
            window: (window_and_flags & 0xFFFF) as u16,
            decompose: window_and_flags & FLAG_DECOMPOSE != 0,
            guard_te_aux: window_and_flags & FLAG_GUARD_TE_AUX != 0,
            morphosyntax,
            w_invalid_hojo,
            w_bos_func,
            w_dangling_garu,
            w_mid_shujoshi,
        };
        Ok(RankingLayout {
            info: RankingInfo {
                version,
                word_count,
                stem_count,
                pair_count,
                max_stem_chars,
                pos_class_count,
                config,
            },
            words: words_start..words_end,
            stem_index: words_end..stems_end,
            stem_word_refs: stems_end..refs_end,
            pairs: refs_end..pairs_end,
            string_pool,
            pos_classes,
        })
    }
}

/// Borrowed zero-allocation view over `section::RANKING`. Every method is
/// total and bounds-checked so damaged content never panics.
#[derive(Clone, Copy)]
pub struct RankingView<'a> {
    section: &'a [u8],
    layout: &'a RankingLayout,
}

impl<'a> RankingView<'a> {
    pub(crate) fn new(section: &'a [u8], layout: &'a RankingLayout) -> RankingView<'a> {
        RankingView { section, layout }
    }

    pub fn info(&self) -> RankingInfo {
        self.layout.info
    }

    pub fn config(&self) -> RankingConfig {
        self.layout.info.config
    }

    pub fn word_count(&self) -> u32 {
        self.layout.info.word_count
    }

    pub fn stem_count(&self) -> u32 {
        self.layout.info.stem_count
    }

    pub fn pair_count(&self) -> u32 {
        self.layout.info.pair_count
    }

    pub fn max_stem_chars(&self) -> usize {
        self.layout.info.max_stem_chars as usize
    }

    pub fn rerank_n(&self) -> u32 {
        self.layout.info.config.rerank_n
    }

    pub fn pair_bonus(&self) -> i32 {
        self.layout.info.config.pair_bonus
    }

    pub fn pref_bonus(&self) -> i32 {
        self.layout.info.config.pref_bonus
    }

    pub fn window(&self) -> u16 {
        self.layout.info.config.window
    }

    pub fn decompose(&self) -> bool {
        self.layout.info.config.decompose
    }

    pub fn guard_te_aux(&self) -> bool {
        self.layout.info.config.guard_te_aux
    }

    pub fn morphosyntax(&self) -> bool {
        self.layout.info.config.morphosyntax && self.layout.info.pos_class_count > 0
    }

    pub fn pos_class_count(&self) -> u32 {
        self.layout.info.pos_class_count
    }

    pub fn w_invalid_hojo(&self) -> i32 {
        self.layout.info.config.w_invalid_hojo
    }

    pub fn w_bos_func(&self) -> i32 {
        self.layout.info.config.w_bos_func
    }

    pub fn w_dangling_garu(&self) -> i32 {
        self.layout.info.config.w_dangling_garu
    }

    pub fn w_mid_shujoshi(&self) -> i32 {
        self.layout.info.config.w_mid_shujoshi
    }

    fn pos_classes_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.pos_classes.clone())
            .unwrap_or(&[])
    }

    /// O(1) lookup of the morphosyntactic class (`0..=12`) for a dictionary
    /// POS id. Out-of-range ids (or v1 ranking tables) map to [`POS_OTHER`].
    #[inline]
    pub fn pos_class(&self, id: u16) -> u8 {
        self.pos_classes_bytes()
            .get(usize::from(id))
            .copied()
            .filter(|&c| c <= MAX_POS_CLASS)
            .unwrap_or(POS_OTHER)
    }

    fn words_bytes(&self) -> &'a [u8] {
        self.section.get(self.layout.words.clone()).unwrap_or(&[])
    }

    fn stems_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.stem_index.clone())
            .unwrap_or(&[])
    }

    fn refs_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.stem_word_refs.clone())
            .unwrap_or(&[])
    }

    fn pairs_bytes(&self) -> &'a [u8] {
        self.section.get(self.layout.pairs.clone()).unwrap_or(&[])
    }

    fn pool_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.string_pool.clone())
            .unwrap_or(&[])
    }

    fn pool_slice(&self, offset: u32, len: u16) -> Option<&'a [u8]> {
        let start = offset as usize;
        let end = start.checked_add(usize::from(len))?;
        self.pool_bytes().get(start..end)
    }

    fn stem_key_bytes(&self, stem: u32) -> &'a [u8] {
        let stems = self.stems_bytes();
        let at = stem as usize * STEM_RECORD;
        let (Some(off), Some(len)) = (u32_at(stems, at), u16_at(stems, at + 4)) else {
            return &[];
        };
        self.pool_slice(off, len).unwrap_or(&[])
    }

    /// Binary search in `stem_index` for an exact `stem_surface`.
    pub fn find_stem(&self, stem_surface: &str) -> Option<u32> {
        let needle = stem_surface.as_bytes();
        let mut low = 0u32;
        let mut high = self.layout.info.stem_count;
        while low < high {
            let mid = low + (high - low) / 2;
            match self.stem_key_bytes(mid).cmp(needle) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Greater => high = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// Calls `visit` with each `word_id` belonging to `stem`.
    pub fn for_each_stem_word(&self, stem: u32, visit: &mut dyn FnMut(u32)) {
        let stems = self.stems_bytes();
        let at = stem as usize * STEM_RECORD;
        let (Some(count), Some(first)) = (u16_at(stems, at + 6), u32_at(stems, at + 8)) else {
            return;
        };
        let refs = self.refs_bytes();
        let end = first.saturating_add(u32::from(count));
        for index in first..end {
            match u32_at(refs, index as usize * WORD_REF_RECORD) {
                Some(word_id) if word_id < self.layout.info.word_count => visit(word_id),
                _ => return,
            }
        }
    }

    /// Decodes word `id`, or `None` when out of range or damaged.
    pub fn word(&self, id: u32) -> Option<RankingWord<'a>> {
        let words = self.words_bytes();
        let at = id as usize * WORD_RECORD;
        let record = words.get(at..at + WORD_RECORD)?;
        let surf_off = u32_at(record, 0)?;
        let surf_len = u16_at(record, 4)?;
        let read_len = u16_at(record, 6)?;
        let read_off = u32_at(record, 8)?;
        let flags = *record.get(12)?;
        let pref_weight = *record.get(13)?;
        let stem_surface = std::str::from_utf8(self.pool_slice(surf_off, surf_len)?).ok()?;
        let stem_reading = std::str::from_utf8(self.pool_slice(read_off, read_len)?).ok()?;
        Some(RankingWord {
            stem_surface,
            stem_reading,
            exact: flags & 1 != 0,
            pref_weight: pref_weight.min(MAX_WEIGHT),
        })
    }

    /// Standalone preference weight (`0..=3`) of word `id`.
    pub fn word_pref_weight(&self, id: u32) -> u8 {
        let words = self.words_bytes();
        let at = id as usize * WORD_RECORD;
        words
            .get(at + 13)
            .copied()
            .map_or(0, |weight| weight.min(MAX_WEIGHT))
    }

    /// Binary search in `pairs` for `(target_id, cue_id)`. Returns
    /// `(w_before, w_after)`, each in `0..=3`, or `(0, 0)` if absent.
    pub fn pair_weights(&self, target_id: u32, cue_id: u32) -> (u8, u8) {
        let pairs = self.pairs_bytes();
        let needle = (target_id, cue_id);
        let mut low = 0u32;
        let mut high = self.layout.info.pair_count;
        while low < high {
            let mid = low + (high - low) / 2;
            let at = mid as usize * PAIR_RECORD;
            let (Some(t), Some(c)) = (u32_at(pairs, at), u32_at(pairs, at + 4)) else {
                return (0, 0);
            };
            match (t, c).cmp(&needle) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Greater => high = mid,
                std::cmp::Ordering::Equal => {
                    let w_before = pairs.get(at + 8).copied().unwrap_or(0).min(MAX_WEIGHT);
                    let w_after = pairs.get(at + 9).copied().unwrap_or(0).min(MAX_WEIGHT);
                    return (w_before, w_after);
                }
            }
        }
        (0, 0)
    }

    /// Deep verification of every record in `section::RANKING`.
    pub(crate) fn verify(&self) -> Option<()> {
        let info = self.layout.info;
        let words = self.words_bytes();
        let stems = self.stems_bytes();
        let refs = self.refs_bytes();
        let pairs = self.pairs_bytes();

        // 1. Verify all words and remember each word's stem_surface bytes.
        let mut word_stems: Vec<&[u8]> = Vec::with_capacity(info.word_count as usize);
        let mut actual_max_stem_chars = 0usize;
        for id in 0..info.word_count {
            let at = id as usize * WORD_RECORD;
            let record = words.get(at..at + WORD_RECORD)?;
            let surf_off = u32_at(record, 0)?;
            let surf_len = u16_at(record, 4)?;
            let read_len = u16_at(record, 6)?;
            let read_off = u32_at(record, 8)?;
            let flags = *record.get(12)?;
            let pref_weight = *record.get(13)?;
            let pad = u16_at(record, 14)?;

            if flags & !1 != 0 || pref_weight > MAX_WEIGHT || pad != 0 {
                return None;
            }
            let surf_bytes = self.pool_slice(surf_off, surf_len)?;
            let read_bytes = self.pool_slice(read_off, read_len)?;
            let surf = std::str::from_utf8(surf_bytes).ok()?;
            let read = std::str::from_utf8(read_bytes).ok()?;
            let surf_chars = surf.chars().count();
            if surf.is_empty()
                || read.is_empty()
                || surf.chars().any(char::is_control)
                || read.chars().any(char::is_control)
                || surf_chars > info.max_stem_chars as usize
            {
                return None;
            }
            actual_max_stem_chars = actual_max_stem_chars.max(surf_chars);
            word_stems.push(surf_bytes);
        }
        if info.word_count > 0 && actual_max_stem_chars == 0 {
            return None;
        }

        // 2. Verify stem_index (strict UTF-8 byte order) and stem_word_refs
        //    (covering every word id 0..word_count exactly once).
        let mut previous_stem: Option<&[u8]> = None;
        let mut next_ref = 0u32;
        let mut seen_word = vec![false; info.word_count as usize];
        for stem in 0..info.stem_count {
            let at = stem as usize * STEM_RECORD;
            let record = stems.get(at..at + STEM_RECORD)?;
            let surf_off = u32_at(record, 0)?;
            let surf_len = u16_at(record, 4)?;
            let ref_count = u16_at(record, 6)?;
            let first_ref = u32_at(record, 8)?;

            let surf_bytes = self.pool_slice(surf_off, surf_len)?;
            let surf = std::str::from_utf8(surf_bytes).ok()?;
            let ordered = previous_stem.is_none_or(|before| before < surf_bytes);
            if surf.is_empty()
                || surf.chars().count() > info.max_stem_chars as usize
                || !ordered
                || ref_count == 0
                || first_ref != next_ref
            {
                return None;
            }
            previous_stem = Some(surf_bytes);
            let end_ref = first_ref.checked_add(u32::from(ref_count))?;
            for r in first_ref..end_ref {
                let word_id = u32_at(refs, r as usize * WORD_REF_RECORD)?;
                let slot = seen_word.get_mut(word_id as usize)?;
                if *slot {
                    return None;
                }
                *slot = true;
                if *word_stems.get(word_id as usize)? != surf_bytes {
                    return None;
                }
            }
            next_ref = end_ref;
        }
        if next_ref != info.word_count {
            return None;
        }

        // 3. Verify pairs (strict ascending (target_id, cue_id), valid ids & weights).
        let mut previous_pair: Option<(u32, u32)> = None;
        for index in 0..info.pair_count {
            let at = index as usize * PAIR_RECORD;
            let record = pairs.get(at..at + PAIR_RECORD)?;
            let target_id = u32_at(record, 0)?;
            let cue_id = u32_at(record, 4)?;
            let w_before = *record.get(8)?;
            let w_after = *record.get(9)?;
            let pad = u16_at(record, 10)?;

            let key = (target_id, cue_id);
            let ordered = previous_pair.is_none_or(|before| before < key);
            if target_id >= info.word_count
                || cue_id >= info.word_count
                || !ordered
                || w_before > MAX_WEIGHT
                || w_after > MAX_WEIGHT
                || (w_before == 0 && w_after == 0)
                || pad != 0
            {
                return None;
            }
            previous_pair = Some(key);
        }

        // 4. Verify v2 morphosyntax table alignment, bounds, and class range.
        if info.version == RANKING_VERSION {
            let pos = self.section.get(self.layout.pos_classes.clone())?;
            if !self.layout.pos_classes.start.is_multiple_of(4)
                || pos.len() != info.pos_class_count as usize
                || info.config.w_invalid_hojo < 0
                || info.config.w_bos_func < 0
                || info.config.w_dangling_garu < 0
                || info.config.w_mid_shujoshi < 0
                || pos.iter().any(|&c| c > MAX_POS_CLASS)
            {
                return None;
            }
        }
        Some(())
    }
}

fn check_text(text: &str) -> Result<(), BuildError> {
    if text.is_empty() || text.chars().any(char::is_control) {
        return Err(BuildError::BadText);
    }
    if u16::try_from(text.len()).is_err() {
        return Err(BuildError::TextTooLong);
    }
    Ok(())
}

/// Encodes [`RankingParts`] into the binary content of `section::RANKING`.
/// Returns an empty `Vec` when `pairs`, `preferences`, and `pos_classes` are
/// all empty. Encodes `ranking_version = 1` when `pos_classes` is empty, and
/// `ranking_version = 2` when `pos_classes` is non-empty.
pub(crate) fn encode(parts: &RankingParts) -> Result<Vec<u8>, BuildError> {
    if parts.pairs.is_empty() && parts.preferences.is_empty() && parts.pos_classes.is_empty() {
        return Ok(Vec::new());
    }
    let has_v2 = !parts.pos_classes.is_empty();
    if has_v2 {
        let cfg = parts.config;
        if cfg.w_invalid_hojo < 0
            || cfg.w_bos_func < 0
            || cfg.w_dangling_garu < 0
            || cfg.w_mid_shujoshi < 0
            || parts.pos_classes.iter().any(|&c| c > MAX_POS_CLASS)
        {
            return Err(BuildError::BadRanking);
        }
    }

    // Deduplicate words by `(stem_surface, stem_reading, exact)`, merging
    // preference weights by maximum.
    #[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
    struct WordKey {
        stem_surface: String,
        stem_reading: String,
        exact: bool,
    }

    let mut word_prefs: HashMap<WordKey, u8> = HashMap::new();
    let intern_key = |surface: &str, reading: &str| -> Result<WordKey, BuildError> {
        check_text(surface)?;
        check_text(reading)?;
        let (stem_surf, stem_read, exact) = extract_stem(surface, reading);
        check_text(stem_surf)?;
        check_text(stem_read)?;
        Ok(WordKey {
            stem_surface: stem_surf.to_owned(),
            stem_reading: stem_read.to_owned(),
            exact,
        })
    };

    for pref in &parts.preferences {
        if pref.weight == 0 || pref.weight > MAX_WEIGHT {
            return Err(BuildError::BadRanking);
        }
        let key = intern_key(&pref.surface, &pref.reading)?;
        let slot = word_prefs.entry(key).or_insert(0);
        *slot = (*slot).max(pref.weight);
    }

    let mut raw_pairs: HashMap<(WordKey, WordKey), (u8, u8)> = HashMap::new();
    for pair in &parts.pairs {
        if pair.weight == 0 || pair.weight > MAX_WEIGHT {
            return Err(BuildError::BadRanking);
        }
        let target = intern_key(&pair.target_surface, &pair.target_reading)?;
        let cue = intern_key(&pair.cue_surface, &pair.cue_reading)?;
        word_prefs.entry(target.clone()).or_insert(0);
        word_prefs.entry(cue.clone()).or_insert(0);
        let entry = raw_pairs.entry((target, cue)).or_insert((0, 0));
        match pair.position {
            PairPosition::Before => entry.0 = entry.0.max(pair.weight),
            PairPosition::After => entry.1 = entry.1.max(pair.weight),
            PairPosition::Either => {
                entry.0 = entry.0.max(pair.weight);
                entry.1 = entry.1.max(pair.weight);
            }
        }
    }

    // Sort words deterministically by (stem_surface bytes, stem_reading bytes, exact).
    // Words sharing a stem_surface are contiguous in this order.
    let mut words: Vec<(WordKey, u8)> = word_prefs.into_iter().collect();
    words.sort_by(|(a, _), (b, _)| {
        a.stem_surface
            .as_bytes()
            .cmp(b.stem_surface.as_bytes())
            .then_with(|| a.stem_reading.as_bytes().cmp(b.stem_reading.as_bytes()))
            .then(a.exact.cmp(&b.exact))
    });

    let narrow = |value: usize| u32::try_from(value).map_err(|_| BuildError::TooLarge);
    let word_count = narrow(words.len())?;

    let mut id_of: HashMap<&WordKey, u32> = HashMap::with_capacity(words.len());
    for (index, (key, _)) in words.iter().enumerate() {
        id_of.insert(key, index as u32);
    }

    // Build deduplicated string pool in deterministic order.
    let mut string_pool: Vec<u8> = Vec::new();
    let mut pool_offsets: HashMap<&str, u32> = HashMap::new();
    fn intern_str<'a>(
        text: &'a str,
        pool: &mut Vec<u8>,
        offsets: &mut HashMap<&'a str, u32>,
    ) -> Result<u32, BuildError> {
        if let Some(&off) = offsets.get(text) {
            return Ok(off);
        }
        let off = u32::try_from(pool.len()).map_err(|_| BuildError::TooLarge)?;
        pool.extend_from_slice(text.as_bytes());
        u32::try_from(pool.len()).map_err(|_| BuildError::TooLarge)?;
        offsets.insert(text, off);
        Ok(off)
    }

    let mut word_bytes: Vec<u8> = Vec::with_capacity(words.len() * WORD_RECORD);
    let mut stem_bytes: Vec<u8> = Vec::new();
    let mut ref_bytes: Vec<u8> = Vec::with_capacity(words.len() * WORD_REF_RECORD);
    let mut max_stem_chars = 0usize;

    for (key, pref_weight) in &words {
        let surf_off = intern_str(&key.stem_surface, &mut string_pool, &mut pool_offsets)?;
        let read_off = intern_str(&key.stem_reading, &mut string_pool, &mut pool_offsets)?;
        let surf_len =
            u16::try_from(key.stem_surface.len()).map_err(|_| BuildError::TextTooLong)?;
        let read_len =
            u16::try_from(key.stem_reading.len()).map_err(|_| BuildError::TextTooLong)?;
        max_stem_chars = max_stem_chars.max(key.stem_surface.chars().count());

        word_bytes.extend_from_slice(&surf_off.to_le_bytes());
        word_bytes.extend_from_slice(&surf_len.to_le_bytes());
        word_bytes.extend_from_slice(&read_len.to_le_bytes());
        word_bytes.extend_from_slice(&read_off.to_le_bytes());
        word_bytes.push(u8::from(key.exact));
        word_bytes.push(*pref_weight);
        word_bytes.extend_from_slice(&0u16.to_le_bytes());
    }

    // Group contiguous words by stem_surface into stem_index and stem_word_refs.
    let mut stem_count = 0u32;
    let mut pos = 0usize;
    while pos < words.len() {
        let stem = words[pos].0.stem_surface.as_str();
        let mut end = pos;
        while end < words.len() && words[end].0.stem_surface == stem {
            end += 1;
        }
        let surf_off = *pool_offsets.get(stem).ok_or(BuildError::TooLarge)?;
        let surf_len = u16::try_from(stem.len()).map_err(|_| BuildError::TextTooLong)?;
        let ref_count = u16::try_from(end - pos).map_err(|_| BuildError::TooLarge)?;
        let first_ref = narrow(pos)?;

        stem_bytes.extend_from_slice(&surf_off.to_le_bytes());
        stem_bytes.extend_from_slice(&surf_len.to_le_bytes());
        stem_bytes.extend_from_slice(&ref_count.to_le_bytes());
        stem_bytes.extend_from_slice(&first_ref.to_le_bytes());
        for word_id in pos..end {
            ref_bytes.extend_from_slice(&(word_id as u32).to_le_bytes());
        }
        stem_count += 1;
        pos = end;
    }

    // Resolve and sort pairs strictly by (target_id, cue_id).
    let mut pairs: Vec<(u32, u32, u8, u8)> = Vec::with_capacity(raw_pairs.len());
    for ((target, cue), (w_before, w_after)) in &raw_pairs {
        if *w_before == 0 && *w_after == 0 {
            continue;
        }
        let target_id = *id_of.get(target).ok_or(BuildError::BadRanking)?;
        let cue_id = *id_of.get(cue).ok_or(BuildError::BadRanking)?;
        pairs.push((target_id, cue_id, *w_before, *w_after));
    }
    pairs.sort_unstable_by_key(|&(t, c, _, _)| (t, c));
    let pair_count = narrow(pairs.len())?;

    let mut pair_bytes: Vec<u8> = Vec::with_capacity(pairs.len() * PAIR_RECORD);
    for (target_id, cue_id, w_before, w_after) in pairs {
        pair_bytes.extend_from_slice(&target_id.to_le_bytes());
        pair_bytes.extend_from_slice(&cue_id.to_le_bytes());
        pair_bytes.push(w_before);
        pair_bytes.push(w_after);
        pair_bytes.extend_from_slice(&0u16.to_le_bytes());
    }

    let config = parts.config;
    let mut window_and_flags = u32::from(config.window);
    if config.decompose {
        window_and_flags |= FLAG_DECOMPOSE;
    }
    if config.guard_te_aux {
        window_and_flags |= FLAG_GUARD_TE_AUX;
    }
    if has_v2 && config.morphosyntax {
        window_and_flags |= FLAG_MORPHOSYNTAX;
    }

    let version = if has_v2 {
        RANKING_VERSION
    } else {
        RANKING_VERSION_V1
    };
    let header_size = if has_v2 {
        RANKING_HEADER_SIZE_V2
    } else {
        RANKING_HEADER_SIZE_V1
    };
    let pool_pad = if has_v2 {
        (4 - (string_pool.len() % 4)) % 4
    } else {
        0
    };
    let total_size = header_size
        + word_bytes.len()
        + stem_bytes.len()
        + ref_bytes.len()
        + pair_bytes.len()
        + string_pool.len()
        + pool_pad
        + parts.pos_classes.len();
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&word_count.to_le_bytes());
    out.extend_from_slice(&stem_count.to_le_bytes());
    out.extend_from_slice(&pair_count.to_le_bytes());
    out.extend_from_slice(&narrow(max_stem_chars)?.to_le_bytes());
    out.extend_from_slice(&config.rerank_n.to_le_bytes());
    out.extend_from_slice(&config.pair_bonus.to_le_bytes());
    out.extend_from_slice(&config.pref_bonus.to_le_bytes());
    out.extend_from_slice(&window_and_flags.to_le_bytes());
    if has_v2 {
        out.extend_from_slice(&narrow(parts.pos_classes.len())?.to_le_bytes());
        out.extend_from_slice(&config.w_invalid_hojo.to_le_bytes());
        out.extend_from_slice(&config.w_bos_func.to_le_bytes());
        out.extend_from_slice(&config.w_dangling_garu.to_le_bytes());
        out.extend_from_slice(&config.w_mid_shujoshi.to_le_bytes());
    }
    out.extend_from_slice(&word_bytes);
    out.extend_from_slice(&stem_bytes);
    out.extend_from_slice(&ref_bytes);
    out.extend_from_slice(&pair_bytes);
    out.extend_from_slice(&string_pool);
    if has_v2 {
        out.resize(out.len() + pool_pad, 0);
        out.extend_from_slice(&parts.pos_classes);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stem_extraction_strips_common_trailing_kana_and_marks_empty_stems_exact() {
        assert_eq!(extract_stem("見る", "みる"), ("見", "み", false));
        assert_eq!(extract_stem("見て", "みて"), ("見", "み", false));
        assert_eq!(extract_stem("食べる", "たべる"), ("食", "た", false));
        assert_eq!(extract_stem("雨", "あめ"), ("雨", "あめ", false));
        assert_eq!(extract_stem("みる", "みる"), ("みる", "みる", true));
        assert_eq!(extract_stem("する", "する"), ("する", "する", true));
        assert_eq!(extract_stem("ビル", "びる"), ("ビル", "びる", true));
        assert_eq!(extract_stem("サボる", "さぼる"), ("サボ", "さぼ", false));
        assert_eq!(
            extract_stem("ポスター", "ぽすたー"),
            ("ポスター", "ぽすたー", true)
        );
        assert_eq!(extract_stem("ー", "ー"), ("ー", "ー", true));
        // If reading empties before surface, treat as exact so stem_reading is never empty.
        assert_eq!(extract_stem("見る", "る"), ("見る", "る", true));
    }

    #[test]
    fn encoded_ranking_roundtrips_merges_and_verifies() {
        let parts = RankingParts {
            config: RankingConfig::default(),
            pairs: vec![
                RankingPair {
                    target_surface: "観る".to_owned(),
                    target_reading: "みる".to_owned(),
                    cue_surface: "映画".to_owned(),
                    cue_reading: "えいが".to_owned(),
                    position: PairPosition::Before,
                    weight: 2,
                },
                RankingPair {
                    target_surface: "観て".to_owned(),
                    target_reading: "みて".to_owned(),
                    cue_surface: "映画".to_owned(),
                    cue_reading: "えいが".to_owned(),
                    position: PairPosition::After,
                    weight: 1,
                },
                RankingPair {
                    target_surface: "みる".to_owned(),
                    target_reading: "みる".to_owned(),
                    cue_surface: "夢".to_owned(),
                    cue_reading: "ゆめ".to_owned(),
                    position: PairPosition::Either,
                    weight: 3,
                },
            ],
            preferences: vec![
                RankingPreference {
                    surface: "見る".to_owned(),
                    reading: "みる".to_owned(),
                    weight: 1,
                },
                RankingPreference {
                    surface: "見て".to_owned(),
                    reading: "みて".to_owned(),
                    weight: 2,
                },
            ],
            pos_classes: Vec::new(),
        };
        let bytes = encode(&parts).unwrap();
        let layout = RankingLayout::parse(&bytes).unwrap();
        let view = RankingView::new(&bytes, &layout);
        assert_eq!(view.verify(), Some(()));
        assert_eq!(view.info().version, RANKING_VERSION_V1);
        assert_eq!(view.word_count(), 5); // 映画, 観, 見, 夢, みる
        assert_eq!(view.stem_count(), 5);
        assert_eq!(view.pair_count(), 2); // (観, 映画) merged + (みる, 夢)
        assert_eq!(view.max_stem_chars(), 2);
        assert_eq!(view.pos_class_count(), 0);
        assert!(!view.morphosyntax());
        assert_eq!(view.w_invalid_hojo(), 0);
        assert_eq!(view.w_bos_func(), 0);
        assert_eq!(view.w_dangling_garu(), 0);
        assert_eq!(view.w_mid_shujoshi(), 0);
        assert_eq!(view.pos_class(0), POS_OTHER);
        assert_eq!(view.pos_class(999), POS_OTHER);
        assert_eq!(view.rerank_n(), DEFAULT_RERANK_N);
        assert_eq!(view.pair_bonus(), DEFAULT_PAIR_BONUS);
        assert_eq!(view.pref_bonus(), DEFAULT_PREF_BONUS);
        assert_eq!(view.window(), DEFAULT_WINDOW);
        assert!(view.decompose());
        assert!(view.guard_te_aux());

        // Check merged pair weights on (観, 映画): w_before=2, w_after=1.
        let mut watch_id = None;
        let stem = view.find_stem("観").unwrap();
        view.for_each_stem_word(stem, &mut |id| watch_id = Some(id));
        let mut movie_id = None;
        let stem = view.find_stem("映画").unwrap();
        view.for_each_stem_word(stem, &mut |id| movie_id = Some(id));
        assert_eq!(
            view.pair_weights(watch_id.unwrap(), movie_id.unwrap()),
            (2, 1)
        );

        // Check exact flag on みる and merged preference weight on 見.
        let mut miru_id = None;
        view.for_each_stem_word(view.find_stem("みる").unwrap(), &mut |id| {
            miru_id = Some(id)
        });
        assert!(view.word(miru_id.unwrap()).unwrap().exact);
        let mut see_id = None;
        view.for_each_stem_word(view.find_stem("見").unwrap(), &mut |id| see_id = Some(id));
        assert_eq!(view.word_pref_weight(see_id.unwrap()), 2);

        // Encoding is deterministic regardless of input order.
        let mut reversed = parts.clone();
        reversed.pairs.reverse();
        reversed.preferences.reverse();
        assert_eq!(encode(&reversed).unwrap(), bytes);
    }

    #[test]
    fn verify_detects_corrupt_ranking_section() {
        let parts = RankingParts {
            config: RankingConfig::default(),
            pairs: vec![
                RankingPair {
                    target_surface: "雨".to_owned(),
                    target_reading: "あめ".to_owned(),
                    cue_surface: "降る".to_owned(),
                    cue_reading: "ふる".to_owned(),
                    position: PairPosition::After,
                    weight: 2,
                },
                RankingPair {
                    target_surface: "降る".to_owned(),
                    target_reading: "ふる".to_owned(),
                    cue_surface: "雨".to_owned(),
                    cue_reading: "あめ".to_owned(),
                    position: PairPosition::Before,
                    weight: 1,
                },
            ],
            preferences: Vec::new(),
            pos_classes: Vec::new(),
        };
        let good = encode(&parts).unwrap();
        let layout = RankingLayout::parse(&good).unwrap();
        assert_eq!(RankingView::new(&good, &layout).verify(), Some(()));

        // 1. Out-of-order stems.
        let mut bad = good.clone();
        let start = layout.stem_index.start;
        let (a, b) = bad[start..start + 2 * STEM_RECORD].split_at_mut(STEM_RECORD);
        a.swap_with_slice(b);
        assert_eq!(RankingView::new(&bad, &layout).verify(), None);

        // 2. Out-of-order pairs.
        let mut bad = good.clone();
        let start = layout.pairs.start;
        let (a, b) = bad[start..start + 2 * PAIR_RECORD].split_at_mut(PAIR_RECORD);
        a.swap_with_slice(b);
        assert_eq!(RankingView::new(&bad, &layout).verify(), None);

        // 3. Invalid preference weight (> 3).
        let mut bad = good.clone();
        bad[layout.words.start + 13] = 4;
        assert_eq!(RankingView::new(&bad, &layout).verify(), None);

        // 4. Invalid pair weight (> 3).
        let mut bad = good.clone();
        bad[layout.pairs.start + 8] = 5;
        assert_eq!(RankingView::new(&bad, &layout).verify(), None);

        // 5. Out-of-range string pool offset.
        let mut bad = good.clone();
        bad[layout.words.start..layout.words.start + 4].copy_from_slice(&999_999u32.to_le_bytes());
        assert_eq!(RankingView::new(&bad, &layout).verify(), None);

        // 6. Reserved header flag bit rejected at parse time (including bit 18 on v1).
        for bit in [18u32, 20] {
            let mut bad = good.clone();
            let flags = u32_at(&bad, 32).unwrap() | (1 << bit);
            bad[32..36].copy_from_slice(&flags.to_le_bytes());
            assert_eq!(
                RankingLayout::parse(&bad).err(),
                Some(DictionaryError::BadHeader),
                "v1 bit {bit}"
            );
        }
    }

    #[test]
    fn v2_morphosyntax_roundtrips_aligns_and_detects_corruption() {
        // v2 with both word pairs and pos_classes (odd string_pool length tests padding).
        let pos_classes = vec![
            POS_OTHER,
            POS_VERB,
            POS_VERB_HOJO,
            POS_VERB_HOJO_CONTRACTED,
            POS_VERB_HOJO_POLITE,
            POS_ADJ,
            POS_ADJ_GARU,
            POS_AUX,
            POS_PART_CONJ,
            POS_PART_CASE_TOPIC,
            POS_PART_FINAL,
            POS_SYMBOL,
            POS_NOMINAL,
            POS_PROPER_NOUN,
        ];
        let parts = RankingParts {
            config: RankingConfig::default(),
            pairs: vec![RankingPair {
                target_surface: "雨".to_owned(),
                target_reading: "あめ".to_owned(),
                cue_surface: "降る".to_owned(),
                cue_reading: "ふる".to_owned(),
                position: PairPosition::After,
                weight: 2,
            }],
            preferences: Vec::new(),
            pos_classes: pos_classes.clone(),
        };
        let bytes = encode(&parts).unwrap();
        let layout = RankingLayout::parse(&bytes).unwrap();
        assert_eq!(layout.pos_classes.start % 4, 0);
        let view = RankingView::new(&bytes, &layout);
        assert_eq!(view.verify(), Some(()));
        assert_eq!(view.info().version, RANKING_VERSION);
        assert_eq!(view.config(), RankingConfig::default());
        assert!(view.morphosyntax());
        assert_eq!(view.pos_class_count(), pos_classes.len() as u32);
        for (id, &expected) in pos_classes.iter().enumerate() {
            assert_eq!(view.pos_class(id as u16), expected);
        }
        assert_eq!(view.pos_class(100), POS_OTHER);

        // v2 morphosyntax-only (0 words, 0 pairs, non-empty pos_classes).
        let morph_only = RankingParts {
            config: RankingConfig::default(),
            pairs: Vec::new(),
            preferences: Vec::new(),
            pos_classes: pos_classes.clone(),
        };
        let morph_bytes = encode(&morph_only).unwrap();
        let morph_layout = RankingLayout::parse(&morph_bytes).unwrap();
        assert_eq!(morph_layout.pos_classes.start, RANKING_HEADER_SIZE_V2);
        let morph_view = RankingView::new(&morph_bytes, &morph_layout);
        assert_eq!(morph_view.verify(), Some(()));
        assert_eq!(morph_view.word_count(), 0);
        assert_eq!(morph_view.pair_count(), 0);
        assert!(morph_view.morphosyntax());

        // Corruption checks on v2:
        // 1. Out-of-range POS class (> 11) rejected by encode and verify.
        let mut bad_parts = morph_only.clone();
        bad_parts.pos_classes[3] = MAX_POS_CLASS + 1;
        assert_eq!(encode(&bad_parts).err(), Some(BuildError::BadRanking));
        let mut bad = bytes.clone();
        bad[layout.pos_classes.start + 3] = MAX_POS_CLASS + 1;
        assert_eq!(RankingView::new(&bad, &layout).verify(), None);
        // Defensive fallback on damaged read never panics and maps invalid class to POS_OTHER.
        assert_eq!(RankingView::new(&bad, &layout).pos_class(3), POS_OTHER);

        // 2. Negative weight rejected at parse time.
        let mut bad = bytes.clone();
        bad[40..44].copy_from_slice(&(-1i32).to_le_bytes());
        assert_eq!(
            RankingLayout::parse(&bad).err(),
            Some(DictionaryError::BadHeader)
        );

        // 3. Unaligned pos_classes start rejected at parse time.
        let mut bad = bytes.clone();
        bad.push(0); // shifts pos_start by +1 -> not divisible by 4
        assert_eq!(
            RankingLayout::parse(&bad).err(),
            Some(DictionaryError::BadHeader)
        );

        // 4. pos_class_count larger than remaining section rejected at parse time.
        let mut bad = bytes.clone();
        bad[36..40].copy_from_slice(&100_000u32.to_le_bytes());
        assert_eq!(
            RankingLayout::parse(&bad).err(),
            Some(DictionaryError::BadHeader)
        );

        // 5. Reserved v2 flag bit 19 rejected at parse time.
        let mut bad = bytes.clone();
        let flags = u32_at(&bad, 32).unwrap() | (1 << 19);
        bad[32..36].copy_from_slice(&flags.to_le_bytes());
        assert_eq!(
            RankingLayout::parse(&bad).err(),
            Some(DictionaryError::BadHeader)
        );
    }
}
