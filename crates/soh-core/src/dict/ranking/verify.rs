//! Deep structural verifier for every record inside `section::RANKING`.

use crate::dict::format::{u16_at, u32_at};

use super::{
    RankingView, HETERONYM_PRIOR_RECORD, MAX_POS_CLASS, MAX_WEIGHT, PAIR_RECORD, RANKING_VERSION,
    STEM_RECORD, WORD_RECORD, WORD_REF_RECORD,
};

impl<'a> RankingView<'a> {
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

        // 4. Verify v2 morphosyntax & optional 1-kanji heteronym-prior tables.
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
            let hp_count = self.layout.heteronym_prior_count;
            if hp_count > 0 {
                let priors = self.section.get(self.layout.heteronym_priors.clone())?;
                if !self.layout.heteronym_priors.start.is_multiple_of(4)
                    || priors.len() != (hp_count as usize) * HETERONYM_PRIOR_RECORD
                {
                    return None;
                }
                let mut prev_hp: Option<(u32, &[u8])> = None;
                for i in 0..hp_count {
                    let at = i as usize * HETERONYM_PRIOR_RECORD;
                    let cp = u32_at(priors, at)?;
                    let r_off = u32_at(priors, at + 4)?;
                    let r_len = u16_at(priors, at + 8)?;
                    let delta = u16_at(priors, at + 10)?;
                    let ch = char::from_u32(cp)?;
                    let r_bytes = self.pool_slice(r_off, r_len)?;
                    let r_str = std::str::from_utf8(r_bytes).ok()?;
                    if ch.is_control()
                        || r_str.is_empty()
                        || r_str.chars().any(char::is_control)
                        || delta == 0
                        || prev_hp.is_some_and(|(p_cp, p_rb)| (p_cp, p_rb) >= (cp, r_bytes))
                    {
                        return None;
                    }
                    prev_hp = Some((cp, r_bytes));
                }
            }
        }
        Some(())
    }
}
