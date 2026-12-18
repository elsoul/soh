#![cfg(test)]

use crate::dict::format::checksum;

use super::*;

#[test]
fn learner_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PersonalLearner>();
}

#[test]
fn record_overwrite_forget_last_forget_reading_and_clear() {
    let learner = PersonalLearner::new();
    assert_eq!(learner.stats().unwrap(), LearnerStats::default());
    assert!(!learner.forget_last().unwrap());

    // Record ("宇宙", "こうせき") -> "鉱石": writes ONLY pairs, zero unigram pollution!
    learner
        .record_explicit_choice(Some("宇宙"), "こうせき", "鉱石")
        .unwrap();
    let st1 = learner.stats().unwrap();
    assert_eq!(st1.unigram_count, 0);
    assert_eq!(st1.pair_count, 1);
    assert_eq!(st1.revision, 1);

    // Repeat same choice increments pair count, still 0 unigrams.
    learner
        .record_explicit_choice(Some("宇宙"), "こうせき", "鉱石")
        .unwrap();
    let snap = learner.snapshot_for("うちゅうこうせき").unwrap();
    assert!(snap.unigram_entry("こうせき").is_none());
    assert_eq!(snap.pair_entry("宇宙", "こうせき").unwrap().count, 2);
    assert_eq!(
        snap.segment_bonus(Some("宇宙"), "こうせき", "鉱石", true, false),
        PERSONAL_PAIR_BONUS
    );
    // Without "宇宙" left context, bonus is strictly 0 (zero contamination!).
    assert_eq!(snap.segment_bonus(None, "こうせき", "鉱石", true, false), 0);
    assert_eq!(
        snap.segment_bonus(Some("大きな"), "こうせき", "鉱石", true, false),
        0
    );

    // 1-step overwrite recovery on pair: choosing "功績" resets count to 1.
    learner
        .record_explicit_choice(Some("宇宙"), "こうせき", "功績")
        .unwrap();
    let snap2 = learner.snapshot_for("うちゅうこうせき").unwrap();
    assert!(snap2.unigram_entry("こうせき").is_none());
    assert_eq!(
        snap2.pair_entry("宇宙", "こうせき").unwrap().surface,
        "功績"
    );
    assert_eq!(snap2.pair_entry("宇宙", "こうせき").unwrap().count, 1);

    // forget_last restores ("宇宙", "こうせき") -> "鉱石" (count 2)!
    assert!(learner.forget_last().unwrap());
    let snap3 = learner.snapshot_for("うちゅうこうせき").unwrap();
    assert!(snap3.unigram_entry("こうせき").is_none());
    assert_eq!(
        snap3.pair_entry("宇宙", "こうせき").unwrap().surface,
        "鉱石"
    );
    assert_eq!(snap3.pair_entry("宇宙", "こうせき").unwrap().count, 2);

    // Now also record a standalone unigram for "こうせき" -> "功績", then
    // record a different pair and undo it: forget_last must preserve the unigram!
    learner
        .record_explicit_choice(None, "こうせき", "功績")
        .unwrap();
    assert_eq!(learner.stats().unwrap().unigram_count, 1);
    assert_eq!(learner.stats().unwrap().pair_count, 1);
    learner
        .record_explicit_choice(Some("銀河"), "こうせき", "鉱石")
        .unwrap();
    assert_eq!(learner.stats().unwrap().pair_count, 2);
    assert!(learner.forget_last().unwrap());
    let snap4 = learner.snapshot_for("こうせき").unwrap();
    assert_eq!(snap4.unigram_entry("こうせき").unwrap().surface, "功績");
    assert!(snap4.pair_entry("銀河", "こうせき").is_none());
    assert_eq!(
        snap4.pair_entry("宇宙", "こうせき").unwrap().surface,
        "鉱石"
    );

    // forget_reading removes both unigram and pair and cleans history so
    // forget_last cannot resurrect it.
    assert_eq!(learner.forget_reading("こうせき").unwrap(), 2);
    assert_eq!(learner.forget_reading("こうせき").unwrap(), 0);
    assert!(!learner.forget_last().unwrap());
    assert!(learner.snapshot_for("うちゅうこうせき").is_none());

    // Clear wipes everything and bumps revision only when non-empty.
    learner
        .record_explicit_choice(None, "かんじ", "幹事")
        .unwrap();
    let before = learner.stats().unwrap();
    assert_eq!(before.unigram_count, 1);
    assert_eq!(before.pair_count, 0);
    learner.clear().unwrap();
    let after = learner.stats().unwrap();
    assert_eq!(after.unigram_count, 0);
    assert_eq!(after.pair_count, 0);
    assert_eq!(after.revision, before.revision + 1);
    learner.clear().unwrap();
    assert_eq!(learner.stats().unwrap().revision, after.revision);
}

#[test]
fn unigram_bonus_decays_smoothly_and_invalid_inputs_are_ignored() {
    let learner = PersonalLearner::new();
    // Empty, control chars, or >32 chars are ignored (including invalid prev_surface).
    learner.record_explicit_choice(None, "", "あ").unwrap();
    learner.record_explicit_choice(None, "あ", "").unwrap();
    learner
        .record_explicit_choice(None, "あ\nい", "愛")
        .unwrap();
    let too_long = "あ".repeat(MAX_LEARNER_TEXT_CHARS + 1);
    learner
        .record_explicit_choice(None, &too_long, "愛")
        .unwrap();
    learner
        .record_explicit_choice(Some(&too_long), "こうせき", "鉱石")
        .unwrap();
    assert_eq!(learner.stats().unwrap().unigram_count, 0);
    assert_eq!(learner.stats().unwrap().pair_count, 0);

    // Fresh standalone choice (age=0) -> PERSONAL_UNIGRAM_BASE_BONUS (6000).
    learner
        .record_explicit_choice(None, "こうせき", "鉱石")
        .unwrap();
    let fresh = learner.snapshot_for("こうせき").unwrap();
    assert_eq!(
        fresh.segment_bonus(None, "こうせき", "鉱石", true, false),
        PERSONAL_UNIGRAM_BASE_BONUS
    );
    assert_eq!(
        fresh.segment_bonus(None, "こうせき", "鉱石", false, false),
        PERSONAL_UNIGRAM_CROSS_BOUNDARY_BONUS
    );

    // Advance seq by 256 unrelated recordings -> age=256 halves 6000 -> 3000.
    for i in 0..256u32 {
        learner
            .record_explicit_choice(None, &format!("よみ{i}"), "語")
            .unwrap();
    }
    let aged = learner.snapshot_for("こうせき").unwrap();
    assert_eq!(
        aged.segment_bonus(None, "こうせき", "鉱石", true, false),
        3_000
    );

    // Advance much further -> clamped at PERSONAL_UNIGRAM_MIN_BONUS (1800).
    for i in 256..1000u32 {
        learner
            .record_explicit_choice(None, &format!("よみ{i}"), "語")
            .unwrap();
    }
    let very_aged = learner.snapshot_for("こうせき").unwrap();
    assert_eq!(
        very_aged.segment_bonus(None, "こうせき", "鉱石", true, false),
        PERSONAL_UNIGRAM_MIN_BONUS
    );

    // 1-step overwrite recovery immediately restores full 6000 bonus (age=0).
    learner
        .record_explicit_choice(None, "こうせき", "功績")
        .unwrap();
    let recovered = learner.snapshot_for("こうせき").unwrap();
    assert_eq!(
        recovered.segment_bonus(None, "こうせき", "功績", true, false),
        PERSONAL_UNIGRAM_BASE_BONUS
    );
}

#[test]
fn lru_bounds_unigrams_pairs_and_history() {
    let learner = PersonalLearner::new();
    for i in 0..(MAX_LEARNER_UNIGRAMS + 10) {
        learner
            .record_explicit_choice(None, &format!("単{i}"), "表")
            .unwrap();
    }
    for i in 0..(MAX_LEARNER_PAIRS + 10) {
        learner
            .record_explicit_choice(Some(&format!("前{i}")), &format!("対{i}"), "表")
            .unwrap();
    }
    let st = learner.stats().unwrap();
    assert_eq!(st.unigram_count as usize, MAX_LEARNER_UNIGRAMS);
    assert_eq!(st.pair_count as usize, MAX_LEARNER_PAIRS);
    // Oldest entries (0..10) were evicted, newest retained.
    assert!(learner.snapshot_for("単0").is_none());
    assert!(learner
        .snapshot_for(&format!("単{}", MAX_LEARNER_UNIGRAMS + 9))
        .is_some());
    assert!(learner.snapshot_for("対0").is_none());
    assert!(learner
        .snapshot_for(&format!("対{}", MAX_LEARNER_PAIRS + 9))
        .is_some());

    // Only MAX_LEARNER_HISTORY events can be undone.
    let mut undone = 0;
    while learner.forget_last().unwrap() {
        undone += 1;
    }
    assert_eq!(undone, MAX_LEARNER_HISTORY);
}

#[test]
fn binary_format_roundtrips_deterministically_and_rejects_corruption() {
    let learner = PersonalLearner::new();
    learner
        .record_explicit_choice(Some("宇宙"), "こうせき", "鉱石")
        .unwrap();
    learner
        .record_explicit_choice(None, "かんじ", "幹事")
        .unwrap();
    learner
        .record_explicit_choice(Some("宇宙"), "こうせき", "功績")
        .unwrap();

    let bytes = learner.to_bytes().unwrap();
    assert_eq!(bytes, learner.to_bytes().unwrap());
    assert_eq!(
        PersonalLearner::check_header(&bytes).unwrap(),
        bytes.len() as u64
    );

    let restored = PersonalLearner::from_bytes(&bytes).unwrap();
    let st = restored.stats().unwrap();
    assert_eq!(st.unigram_count, 1);
    assert_eq!(st.pair_count, 1);
    assert_eq!(st.revision, 0);
    // History survives serialization so forget_last restores 鉱石 without
    // disturbing the unigram table!
    assert!(restored.forget_last().unwrap());
    let snap = restored.snapshot_for("うちゅうこうせき").unwrap();
    assert!(snap.unigram_entry("こうせき").is_none());
    assert_eq!(snap.pair_entry("宇宙", "こうせき").unwrap().surface, "鉱石");
    assert_eq!(
        restored
            .snapshot_for("かんじ")
            .unwrap()
            .unigram_entry("かんじ")
            .unwrap()
            .surface,
        "幹事"
    );

    // Corruption checks: truncated, bad magic, unsupported version, bad checksum, trailing byte.
    assert_eq!(
        PersonalLearner::from_bytes(&bytes[..20]).err(),
        Some(LearnerError::TooSmall)
    );
    assert_eq!(
        PersonalLearner::from_bytes(&bytes[..bytes.len() - 1]).err(),
        Some(LearnerError::SizeMismatch)
    );
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        PersonalLearner::from_bytes(&bad_magic).err(),
        Some(LearnerError::BadMagic)
    );
    let mut bad_ver = bytes.clone();
    bad_ver[at::VERSION..at::VERSION + 4].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        PersonalLearner::from_bytes(&bad_ver).err(),
        Some(LearnerError::UnsupportedVersion(2))
    );
    let mut bad_csum = bytes.clone();
    let last = bad_csum.len() - 1;
    bad_csum[last] ^= 0xFF;
    assert_eq!(
        PersonalLearner::from_bytes(&bad_csum).err(),
        Some(LearnerError::BadChecksum)
    );
    // Trailing garbage with updated file_size + checksum -> BadPayload.
    let mut extra = bytes.clone();
    extra.push(0);
    let new_sz = extra.len() as u64;
    extra[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&new_sz.to_le_bytes());
    let new_sum = checksum(&extra[at::CHECKSUM_START..]);
    extra[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&new_sum.to_le_bytes());
    assert_eq!(
        PersonalLearner::from_bytes(&extra).err(),
        Some(LearnerError::BadPayload)
    );
}

#[test]
fn pair_generalizes_across_attached_particles_and_copulas_without_unigram_pollution() {
    let learner = PersonalLearner::new();
    // Forward: bare stem ("次の", "かい") -> "解" generalizes to attached particles/copulas.
    learner
        .record_explicit_choice(Some("次の"), "かい", "解")
        .unwrap();
    // Reverse & cross-particle: ("この", "かいが") -> "解が" generalizes to bare stem & other particles.
    learner
        .record_explicit_choice(Some("この"), "かいが", "解が")
        .unwrap();
    // Pure-hiragana stem ("この", "からは") -> "からは" must NOT generalize.
    learner
        .record_explicit_choice(Some("この"), "からは", "からは")
        .unwrap();

    assert_eq!(learner.stats().unwrap().unigram_count, 0);

    let snap_fwd = learner.snapshot_for("つぎのかいでした").unwrap();
    for (q_read, expected) in [
        ("かい", "解"),
        ("かいが", "解が"),
        ("かいは", "解は"),
        ("かいを", "解を"),
        ("かいの", "解の"),
        ("かいに", "解に"),
        ("かいです", "解です"),
        ("かいでした", "解でした"),
    ] {
        assert_eq!(
            snap_fwd.effective_pair_surface("次の", q_read).as_deref(),
            Some(expected)
        );
        assert_eq!(
            snap_fwd.segment_bonus(Some("次の"), q_read, expected, true, false),
            PERSONAL_PAIR_BONUS
        );
        // Zero leakage to unrelated prev_surface or standalone None context.
        assert_eq!(
            snap_fwd.segment_bonus(Some("別の"), q_read, expected, true, false),
            0
        );
        assert_eq!(
            snap_fwd.segment_bonus(None, q_read, expected, true, false),
            0
        );
    }

    // Snapshot lookup for "このかいを" must include ("この", "かいが") via stripped stem "かい".
    let snap_rev = learner.snapshot_for("このかいを").unwrap();
    for (q_read, expected) in [
        ("かい", "解"),
        ("かいは", "解は"),
        ("かいを", "解を"),
        ("かいの", "解の"),
        ("かいに", "解に"),
        ("かいです", "解です"),
        ("かいだった", "解だった"),
        ("かいからも", "解からも"),
        ("かいでは", "解では"),
    ] {
        assert_eq!(
            snap_rev.effective_pair_surface("この", q_read).as_deref(),
            Some(expected)
        );
    }
    for invalid_q in [
        "からを",
        "かいかを",
        "かいかも",
        "かいかは",
        "かいがを",
        "かいはに",
        "かいだに",
        "かいのに",
    ] {
        assert!(
            snap_rev.effective_pair_surface("この", invalid_q).is_none(),
            "unexpected M4 pair tail leakage on {invalid_q:?}"
        );
    }
}

#[test]
fn pair_tail_stripping_never_mutilates_lexical_okurigana_or_injects_bogus_oov_stems() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::{Dictionary, Image};

    let meta = "\
label\tlearner-okurigana-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
    let entries = "\
この\tこの\t1\t1\t2000
とても\tとても\t1\t1\t2000
はなやか\t華やか\t1\t1\t3000
すみやか\t速やか\t1\t1\t3000
たしか\t確か\t1\t1\t3000
しずか\t静か\t1\t1\t3000
しず\t静\t1\t1\t3500
めもと\t目もと\t1\t1\t3000
むね\t胸\t1\t1\t3000
もと\tもと\t1\t1\t2500
はなや\t花屋\t1\t1\t3000
めも\tメモ\t1\t1\t3000
かい\t解\t1\t1\t3000
が\tが\t2\t2\t1000
に\tに\t2\t2\t1000
は\tは\t2\t2\t1000
を\tを\t2\t2\t1000
か\tか\t2\t2\t1000
です\tです\t2\t2\t1000
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection: "3 3\n* * 100\n",
        boundary: "* * 1\n",
    })
    .expect("compile test dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).expect("open test dict");
    let view = dict.view();

    let learner = PersonalLearner::new();
    for (r, s) in [
        ("はなやか", "華やか"),
        ("すみやか", "速やか"),
        ("たしか", "確か"),
        ("しずか", "静か"),
        ("めもと", "目もと"),
        ("むねもと", "胸もと"),
        ("とてもしずか", "とても静か"),
        ("あきらか", "明か"),
        ("はるか", "遙か"),
        ("ふたしか", "不慥か"),
        ("はなやかです", "華やかです"),
        ("とてもしずかです", "とても静かです"),
        ("むねもとに", "胸もとに"),
        ("かいが", "解が"),
    ] {
        learner.record_explicit_choice(Some("この"), r, s).unwrap();
    }

    for probe in [
        "このはなや",
        "このすみやに",
        "このたしは",
        "このしずを",
        "このめもを",
        "このむねもを",
        "このとてもしずは",
        "このあきらに",
        "このはるは",
        "このふたしは",
    ] {
        if let Some(snap) = learner.snapshot_for(probe) {
            let tail_r = probe.strip_prefix("この").unwrap();
            assert!(
                snap.effective_pair_surface_in(Some(view), "この", tail_r)
                    .is_none(),
                "okurigana was mutilated on {probe:?}"
            );
        }
        let bias = crate::context::ConversionBias::from_session(
            crate::SessionFeatures::PERSONAL_LEARNING,
            &crate::context::WorkContext::default(),
            "",
            &crate::context::AdaptationTable::default(),
            Some(&learner),
            probe,
        );
        if let Some(b) = bias {
            assert!(
                b.personal_oov_words(view, probe, false).is_empty(),
                "bogus synthetic OOV stem injected for {probe:?}"
            );
        }
    }

    // Genuine `[base/compound_entry + particle/copula]` generalizes cleanly across particles.
    let snap_ok = learner
        .snapshot_for("このはなやかにこのとてもしずかにこのむねもとがこのかいを")
        .unwrap();
    assert_eq!(
        snap_ok
            .effective_pair_surface_in(Some(view), "この", "はなやかに")
            .as_deref(),
        Some("華やかに")
    );
    assert_eq!(
        snap_ok
            .effective_pair_surface_in(Some(view), "この", "とてもしずかに")
            .as_deref(),
        Some("とても静かに")
    );
    assert_eq!(
        snap_ok
            .effective_pair_surface_in(Some(view), "この", "むねもとが")
            .as_deref(),
        Some("胸もとが")
    );
    assert_eq!(
        snap_ok
            .effective_pair_surface_in(Some(view), "この", "かいを")
            .as_deref(),
        Some("解を")
    );
}
