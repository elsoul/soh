#![cfg(test)]

use crate::dict::compile::BuildError;
use crate::dict::format::u32_at;
use crate::dict::DictionaryError;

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

    // 5. Reserved v2 flag bit 19 rejected at parse time when footer is absent/invalid.
    let mut bad = bytes.clone();
    let flags = u32_at(&bad, 32).unwrap() | (1 << 19);
    bad[32..36].copy_from_slice(&flags.to_le_bytes());
    assert_eq!(
        RankingLayout::parse(&bad).err(),
        Some(DictionaryError::BadHeader)
    );
}

#[test]
fn heteronym_priors_roundtrip_lookup_and_verify() {
    let parts = RankingParts {
        config: RankingConfig::default(),
        pairs: Vec::new(),
        preferences: Vec::new(),
        pos_classes: vec![POS_OTHER, POS_NOMINAL],
    };
    let priors = vec![
        HeteronymReadingPrior {
            surface: '頭',
            reading: "ず".to_owned(),
            delta_cost: 5_280,
        },
        HeteronymReadingPrior {
            surface: '歯',
            reading: "し".to_owned(),
            delta_cost: 4_470,
        },
        HeteronymReadingPrior {
            surface: '家',
            reading: "け".to_owned(),
            delta_cost: 7_219,
        },
    ];
    let bytes = encode_with_heteronym_priors(&parts, &priors).unwrap();
    let layout = RankingLayout::parse(&bytes).unwrap();
    let view = RankingView::new(&bytes, &layout);
    assert_eq!(view.verify(), Some(()));
    assert_eq!(view.heteronym_prior_delta('頭', "ず"), 5_280);
    assert_eq!(view.heteronym_prior_delta('頭', "あたま"), 0);
    assert_eq!(view.heteronym_prior_delta('歯', "し"), 4_470);
    assert_eq!(view.heteronym_prior_delta('家', "け"), 7_219);
    assert_eq!(view.heteronym_prior_delta('図', "ず"), 0);

    // Zero delta_cost rejected by encoder and verifier.
    let bad_priors = vec![HeteronymReadingPrior {
        surface: '頭',
        reading: "ず".to_owned(),
        delta_cost: 0,
    }];
    assert_eq!(
        encode_with_heteronym_priors(&parts, &bad_priors).err(),
        Some(BuildError::BadRanking)
    );
    let mut damaged = bytes.clone();
    let hp_start = layout.heteronym_priors.start;
    damaged[hp_start + 10..hp_start + 12].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(RankingView::new(&damaged, &layout).verify(), None);
}
