//! Deterministic binary encoder for `section::RANKING` (`encode_with_heteronym_priors`).

use std::collections::HashMap;

use crate::dict::compile::BuildError;

use super::{
    extract_stem, HeteronymReadingPrior, PairPosition, RankingParts, FLAG_DECOMPOSE,
    FLAG_GUARD_TE_AUX, FLAG_HETERONYM_PRIORS, FLAG_MORPHOSYNTAX, HETERONYM_PRIOR_RECORD,
    MAX_POS_CLASS, MAX_WEIGHT, PAIR_RECORD, RANKING_HEADER_SIZE_V1, RANKING_HEADER_SIZE_V2,
    RANKING_VERSION, RANKING_VERSION_V1, WORD_RECORD, WORD_REF_RECORD,
};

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
#[cfg(test)]
pub(crate) fn encode(parts: &RankingParts) -> Result<Vec<u8>, BuildError> {
    encode_with_heteronym_priors(parts, &[])
}

pub(crate) fn encode_with_heteronym_priors(
    parts: &RankingParts,
    heteronym_priors: &[HeteronymReadingPrior],
) -> Result<Vec<u8>, BuildError> {
    if parts.pairs.is_empty()
        && parts.preferences.is_empty()
        && parts.pos_classes.is_empty()
        && heteronym_priors.is_empty()
    {
        return Ok(Vec::new());
    }
    let has_v2 = !parts.pos_classes.is_empty() || !heteronym_priors.is_empty();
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

    let mut hp_map: HashMap<(u32, &str), u16> = HashMap::new();
    for hp in heteronym_priors {
        if hp.surface.is_control() || hp.delta_cost == 0 {
            return Err(BuildError::BadRanking);
        }
        check_text(&hp.reading)?;
        let slot = hp_map
            .entry((hp.surface as u32, hp.reading.as_str()))
            .or_insert(0);
        *slot = (*slot).max(hp.delta_cost);
    }
    let mut sorted_hp: Vec<(u32, &str, u16)> =
        hp_map.into_iter().map(|((cp, r), d)| (cp, r, d)).collect();
    sorted_hp.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.as_bytes().cmp(b.1.as_bytes()))
    });
    let hp_count = narrow(sorted_hp.len())?;
    let mut hp_bytes: Vec<u8> = Vec::with_capacity(sorted_hp.len() * HETERONYM_PRIOR_RECORD);
    for (cp, r_str, delta) in &sorted_hp {
        let r_off = intern_str(r_str, &mut string_pool, &mut pool_offsets)?;
        let r_len = u16::try_from(r_str.len()).map_err(|_| BuildError::TextTooLong)?;
        hp_bytes.extend_from_slice(&cp.to_le_bytes());
        hp_bytes.extend_from_slice(&r_off.to_le_bytes());
        hp_bytes.extend_from_slice(&r_len.to_le_bytes());
        hp_bytes.extend_from_slice(&delta.to_le_bytes());
    }

    let config = parts.config;
    let mut window_and_flags = u32::from(config.window);
    if config.decompose {
        window_and_flags |= FLAG_DECOMPOSE;
    }
    if config.guard_te_aux {
        window_and_flags |= FLAG_GUARD_TE_AUX;
    }
    if has_v2 && config.morphosyntax && !parts.pos_classes.is_empty() {
        window_and_flags |= FLAG_MORPHOSYNTAX;
    }
    if has_v2 && hp_count > 0 {
        window_and_flags |= FLAG_HETERONYM_PRIORS;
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
    let hp_footer_len = if hp_count > 0 { hp_bytes.len() + 4 } else { 0 };
    let total_size = header_size
        + word_bytes.len()
        + stem_bytes.len()
        + ref_bytes.len()
        + pair_bytes.len()
        + string_pool.len()
        + pool_pad
        + hp_footer_len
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
        if hp_count > 0 {
            out.extend_from_slice(&hp_bytes);
            out.extend_from_slice(&hp_count.to_le_bytes());
        }
        out.extend_from_slice(&parts.pos_classes);
    }
    Ok(out)
}
