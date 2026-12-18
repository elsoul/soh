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
//!                            bit 19 = FLAG_HETERONYM_PRIORS (v2 only),
//!                            bits 20..32 = reserved (0)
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
//!   6. heteronym_priors (v2 FLAG_HETERONYM_PRIORS only):
//!                     hp_count x 12 bytes (codepoint u32, read_off u32,
//!                     read_len u16, delta_cost u16) + trailing hp_count u32
//!   7. pos_classes    (v2 only) pos_class_count x 1 byte (each in 0..=13)
//! ```
//!
//! Opening a dictionary parses only the mini-header and computes the slice
//! bounds with zero heap allocation. Lookups are binary searches over
//! `stem_index` and `pairs` plus O(1) indexed reads in `pos_classes`, with
//! full bounds checks.

mod encode;
mod layout;
mod verify;
mod view;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use encode::encode;
pub(crate) use encode::encode_with_heteronym_priors;
pub(crate) use layout::RankingLayout;
pub use view::RankingView;

pub const RANKING_VERSION_V1: u32 = 1;
pub const RANKING_VERSION: u32 = 2;
pub const DEFAULT_RERANK_N: u32 = 30;
pub const DEFAULT_PAIR_BONUS: i32 = 800;
pub const DEFAULT_PREF_BONUS: i32 = 50;
pub const DEFAULT_WINDOW: u16 = 3;
pub const FLAG_DECOMPOSE: u32 = 1 << 16;
pub const FLAG_GUARD_TE_AUX: u32 = 1 << 17;
pub const FLAG_MORPHOSYNTAX: u32 = 1 << 18;
pub const FLAG_HETERONYM_PRIORS: u32 = 1 << 19;
pub const MAX_WEIGHT: u8 = 3;

/// Default morphosyntactic structural penalty weights (System A).
pub const DEFAULT_W_INVALID_HOJO: i32 = 1_200;
pub const DEFAULT_W_BOS_FUNC: i32 = 800;
pub const DEFAULT_W_DANGLING_GARU: i32 = 1_200;
pub const DEFAULT_W_MID_SHUJOSHI: i32 = 800;

/// Compact per-POS-id structural classes (`0..=13`) for morphosyntactic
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

pub(super) const KNOWN_FLAGS_MASK_V1: u32 = 0x0000_FFFF | FLAG_DECOMPOSE | FLAG_GUARD_TE_AUX;
pub(super) const KNOWN_FLAGS_MASK_V2: u32 =
    KNOWN_FLAGS_MASK_V1 | FLAG_MORPHOSYNTAX | FLAG_HETERONYM_PRIORS;

pub(crate) const RANKING_HEADER_SIZE_V1: usize = 36;
pub(crate) const RANKING_HEADER_SIZE_V2: usize = 56;
pub(crate) const WORD_RECORD: usize = 16;
pub(crate) const STEM_RECORD: usize = 12;
pub(crate) const WORD_REF_RECORD: usize = 4;
pub(crate) const PAIR_RECORD: usize = 12;
pub(crate) const HETERONYM_PRIOR_RECORD: usize = 12;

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

/// One 1-kanji standalone reading-prior cost delta (`>= 1`, in Mozc cost units)
/// derived from Apache-2.0 `SudachiDict` standalone `普通名詞` frequencies to
/// recover true `P(reading | surface)` log-odds where MeCab compound splitting
/// flattened Mozc's standalone 1-kanji unigram costs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeteronymReadingPrior {
    pub surface: char,
    pub reading: String,
    pub delta_cost: u16,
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
