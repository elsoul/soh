//! Mini-header parsing and slice range layout for `section::RANKING`.

use std::ops::Range;

use crate::dict::format::{i32_at, u32_at};
use crate::dict::DictionaryError;

use super::{
    RankingConfig, RankingInfo, FLAG_DECOMPOSE, FLAG_GUARD_TE_AUX, FLAG_HETERONYM_PRIORS,
    FLAG_MORPHOSYNTAX, HETERONYM_PRIOR_RECORD, KNOWN_FLAGS_MASK_V1, KNOWN_FLAGS_MASK_V2,
    PAIR_RECORD, RANKING_HEADER_SIZE_V1, RANKING_HEADER_SIZE_V2, RANKING_VERSION,
    RANKING_VERSION_V1, STEM_RECORD, WORD_RECORD, WORD_REF_RECORD,
};

/// Parsed layout of `section::RANKING` (relative to the start of the section).
#[derive(Clone, Debug)]
pub(crate) struct RankingLayout {
    pub info: RankingInfo,
    pub words: Range<usize>,
    pub stem_index: Range<usize>,
    pub stem_word_refs: Range<usize>,
    pub pairs: Range<usize>,
    pub string_pool: Range<usize>,
    pub heteronym_priors: Range<usize>,
    pub heteronym_prior_count: u32,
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

        let (string_pool, heteronym_priors, heteronym_prior_count, pos_classes) =
            if version == RANKING_VERSION {
                let pos_len = pos_class_count as usize;
                let pos_start = section.len().checked_sub(pos_len).ok_or(bad)?;
                if pos_start < pairs_end || !pos_start.is_multiple_of(4) {
                    return Err(bad);
                }
                if window_and_flags & FLAG_HETERONYM_PRIORS != 0 {
                    let count_off = pos_start.checked_sub(4).ok_or(bad)?;
                    if count_off < pairs_end {
                        return Err(bad);
                    }
                    let hp_count = u32_at(section, count_off).ok_or(bad)?;
                    if hp_count == 0 {
                        return Err(bad);
                    }
                    let hp_bytes = (hp_count as usize)
                        .checked_mul(HETERONYM_PRIOR_RECORD)
                        .ok_or(bad)?;
                    let hp_start = count_off.checked_sub(hp_bytes).ok_or(bad)?;
                    if hp_start < pairs_end || !hp_start.is_multiple_of(4) {
                        return Err(bad);
                    }
                    (
                        pairs_end..hp_start,
                        hp_start..count_off,
                        hp_count,
                        pos_start..section.len(),
                    )
                } else {
                    (pairs_end..pos_start, 0..0, 0, pos_start..section.len())
                }
            } else {
                (pairs_end..section.len(), 0..0, 0, 0..0)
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
            heteronym_priors,
            heteronym_prior_count,
            pos_classes,
        })
    }
}
