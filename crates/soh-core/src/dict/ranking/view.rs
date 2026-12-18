//! Zero-allocation borrowed view ([`RankingView`]) over `section::RANKING`.

use crate::dict::format::{u16_at, u32_at};

use super::{
    RankingConfig, RankingInfo, RankingLayout, RankingWord, HETERONYM_PRIOR_RECORD, MAX_POS_CLASS,
    MAX_WEIGHT, PAIR_RECORD, POS_OTHER, STEM_RECORD, WORD_RECORD, WORD_REF_RECORD,
};

/// Borrowed zero-allocation view over `section::RANKING`. Every method is
/// total and bounds-checked so damaged content never panics.
#[derive(Clone, Copy)]
pub struct RankingView<'a> {
    pub(super) section: &'a [u8],
    pub(super) layout: &'a RankingLayout,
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

    /// O(1) lookup of the morphosyntactic class (`0..=13`) for a dictionary
    /// POS id. Out-of-range ids (or v1 ranking tables) map to [`POS_OTHER`].
    #[inline]
    pub fn pos_class(&self, id: u16) -> u8 {
        self.pos_classes_bytes()
            .get(usize::from(id))
            .copied()
            .filter(|&c| c <= MAX_POS_CLASS)
            .unwrap_or(POS_OTHER)
    }

    pub(super) fn words_bytes(&self) -> &'a [u8] {
        self.section.get(self.layout.words.clone()).unwrap_or(&[])
    }

    pub(super) fn stems_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.stem_index.clone())
            .unwrap_or(&[])
    }

    pub(super) fn refs_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.stem_word_refs.clone())
            .unwrap_or(&[])
    }

    pub(super) fn pairs_bytes(&self) -> &'a [u8] {
        self.section.get(self.layout.pairs.clone()).unwrap_or(&[])
    }

    fn pool_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.string_pool.clone())
            .unwrap_or(&[])
    }

    fn heteronym_priors_bytes(&self) -> &'a [u8] {
        self.section
            .get(self.layout.heteronym_priors.clone())
            .unwrap_or(&[])
    }

    /// Binary-search lookup of the calibrated 1-kanji standalone reading-prior
    /// delta (`>= 1` Mozc cost units, or `0` if uncalibrated) for `(surface, reading)`.
    pub fn heteronym_prior_delta(&self, surface: char, reading: &str) -> u16 {
        let count = self.layout.heteronym_prior_count;
        if count == 0 || reading.is_empty() {
            return 0;
        }
        let priors = self.heteronym_priors_bytes();
        let target_cp = surface as u32;
        let target_read = reading.as_bytes();
        let mut low = 0u32;
        let mut high = count;
        while low < high {
            let mid = low + (high - low) / 2;
            let at = mid as usize * HETERONYM_PRIOR_RECORD;
            let (Some(cp), Some(r_off), Some(r_len), Some(delta)) = (
                u32_at(priors, at),
                u32_at(priors, at + 4),
                u16_at(priors, at + 8),
                u16_at(priors, at + 10),
            ) else {
                return 0;
            };
            let Some(r_bytes) = self.pool_slice(r_off, r_len) else {
                return 0;
            };
            match cp.cmp(&target_cp).then_with(|| r_bytes.cmp(target_read)) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Greater => high = mid,
                std::cmp::Ordering::Equal => return delta,
            }
        }
        0
    }

    pub(super) fn pool_slice(&self, offset: u32, len: u16) -> Option<&'a [u8]> {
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
}
