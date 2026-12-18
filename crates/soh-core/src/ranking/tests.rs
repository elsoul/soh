#![cfg(test)]

use super::*;
use crate::composer::Reading;
use crate::dict::compile::{build, PartEntry, Parts};
use crate::dict::ranking::{
    PairPosition, RankingConfig, RankingPair, RankingParts, RankingPreference,
};
use crate::dict::{Image, Specials, WordClass};
use crate::engine::Engine;

// Synthetic miniature dictionary with POS ids:
// 0: BOS/EOS, 1: noun, 2: particle, 3: verb, 4: unknown
fn synthetic_dict(entries: &[(&str, &str, u16, i16)], ranking: Option<RankingParts>) -> Dictionary {
    let mut connection = vec![500i16; 25];
    for &(r, l, cost) in &[
        (0, 1, 100),
        (0, 3, 100),
        (1, 2, 0),
        (2, 1, 50),
        (2, 3, 50),
        (3, 2, 0),
        (3, 0, 100),
        (1, 0, 100),
        (2, 0, 100),
    ] {
        connection[r * 5 + l] = cost;
    }
    let mut boundary = vec![true; 25];
    // Particles join the word before them.
    for r in 1..5 {
        boundary[r * 5 + 2] = false;
    }
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 4,
            right: 4,
            cost: 4000,
        },
        unknown_kana_per_char: 2000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 1000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 1000,
        },
        symbol: WordClass {
            left: 1,
            right: 1,
            cost: 1000,
        },
        path_cost_margin: 7000,
    };
    let parts = Parts {
        label: "pair-ranker-test".to_owned(),
        specials,
        right_count: 5,
        left_count: 5,
        connection,
        boundary,
        entries: entries
            .iter()
            .map(|&(r, s, id, cost)| PartEntry {
                reading: r.to_owned(),
                surface: s.to_owned(),
                left: id,
                right: id,
                cost,
            })
            .collect(),
        ranking,
    };
    let compiled = build(parts).unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dict.verify(), Ok(()));
    dict
}

fn shown(engine: &Engine, text: &str) -> String {
    let reading = Reading::untyped(text);
    engine
        .convert(&reading, 0..reading.len())
        .into_iter()
        .map(|seg| seg.candidates[0].surface.clone())
        .collect::<Vec<_>>()
        .join("｜")
}

fn pair(ts: &str, tr: &str, cs: &str, cr: &str, position: PairPosition, weight: u8) -> RankingPair {
    RankingPair {
        target_surface: ts.to_owned(),
        target_reading: tr.to_owned(),
        cue_surface: cs.to_owned(),
        cue_reading: cr.to_owned(),
        position,
        weight,
    }
}

fn pref(s: &str, r: &str, weight: u8) -> RankingPreference {
    RankingPreference {
        surface: s.to_owned(),
        reading: r.to_owned(),
        weight,
    }
}

#[test]
fn stem_matching_directions_window_and_single_pair_cap() {
    let entries = [
        ("えいが", "映画", 1, 1000),
        ("を", "を", 2, 100),
        ("みる", "見る", 3, 1000),
        ("みる", "観る", 3, 1500),
        ("みた", "見た", 3, 1000),
        ("みた", "観た", 3, 1500),
        ("あめ", "飴", 1, 1000),
        ("あめ", "雨", 1, 1500),
        ("が", "が", 2, 100),
        ("ふる", "降る", 3, 1000),
        ("ふった", "降った", 3, 1000),
        ("きょう", "今日", 1, 1000),
        ("は", "は", 2, 100),
    ];

    // 1. Before: cue 映画 precedes target 観る (matches conjugated 観た via stem 観).
    // 2. After: cue 降る follows target 雨 (matches conjugated 降った via stem 降).
    let dict = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                window: 2,
                ..RankingConfig::default()
            },
            pairs: vec![
                pair("観る", "みる", "映画", "えいが", PairPosition::Before, 1),
                pair("雨", "あめ", "降る", "ふる", PairPosition::After, 1),
            ],
            preferences: Vec::new(),
            ..RankingParts::default()
        }),
    );
    assert!(dict.has_ranking());
    let engine = Engine::with_dictionary(dict);
    // Distance 2 (映画 -> を -> 観た) is within window 2.
    assert_eq!(shown(&engine, "えいがをみた"), "映画を｜観た");
    // Distance 2 (雨 -> が -> 降った) is within window 2.
    assert_eq!(shown(&engine, "あめがふった"), "雨が｜降った");
    // Outside window 2: 映画(0) は(1) 今日(2) を(3) 見る(4) -> distance 4 > 2, so 見る stays #1.
    assert_eq!(
        shown(&engine, "えいがはきょうをみる"),
        "映画は｜今日を｜見る"
    );

    // Either direction works both ways.
    let dict_either = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig::default(),
            pairs: vec![pair("雨", "あめ", "降る", "ふる", PairPosition::Either, 1)],
            ..RankingParts::default()
        }),
    );
    let engine_either = Engine::with_dictionary(dict_either);
    assert_eq!(shown(&engine_either, "あめがふる"), "雨が｜降る");
    assert_eq!(shown(&engine_either, "ふるあめ"), "降る｜雨");

    // Same position pair (i, j) awards only max weight once even if two pairs match it.
    let dict_once = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                pair_bonus: 400,
                ..RankingConfig::default()
            },
            pairs: vec![
                // Both (target=観る, cue=映画, Before, w=1) and (target=映画, cue=観る, After, w=1)
                // match (映画, 観る). Max weight is 1 -> bonus 400 (< 500 gap), so 見る stays #1.
                pair("観る", "みる", "映画", "えいが", PairPosition::Before, 1),
                pair("映画", "えいが", "観る", "みる", PairPosition::After, 1),
            ],
            ..RankingParts::default()
        }),
    );
    let engine_once = Engine::with_dictionary(dict_once);
    assert_eq!(shown(&engine_once, "えいがをみる"), "映画を｜見る");
}

#[test]
fn empty_stem_matches_exact_only_and_preference_breaks_close_ties() {
    let entries = [
        ("みる", "見る", 3, 1000),
        ("みる", "みる", 3, 1080),
        ("みるく", "みるく", 1, 1080),
        ("みるく", "ミルク", 1, 1000),
    ];
    let dict = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                pref_bonus: 50,
                ..RankingConfig::default()
            },
            preferences: vec![pref("みる", "みる", 2)], // +100 beats 80 gap
            ..RankingParts::default()
        }),
    );
    let engine = Engine::with_dictionary(dict);
    // Exact match on ("みる", "みる") gets +100 and beats 見る.
    assert_eq!(shown(&engine, "みる"), "みる");
    // ("みるく", "みるく") must NOT match exact ("みる", "みる"): ミルク stays #1.
    assert_eq!(shown(&engine, "みるく"), "ミルク");
}

#[test]
fn compound_word_decomposition_picks_up_component_pairs() {
    // Compound word 朝から雨 (single dictionary entry) paired with 降る via component 雨.
    let entries = [
        ("あさ", "朝", 1, 1000),
        ("から", "から", 2, 100),
        ("あめ", "雨", 1, 1000),
        ("あさからあめ", "朝から飴", 1, 1000),
        ("あさからあめ", "朝から雨", 1, 1500),
        ("が", "が", 2, 100),
        ("ふる", "降る", 3, 1000),
    ];
    let dict_on = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                decompose: true,
                ..RankingConfig::default()
            },
            pairs: vec![pair("雨", "あめ", "降る", "ふる", PairPosition::After, 1)],
            ..RankingParts::default()
        }),
    );
    let engine_on = Engine::with_dictionary(dict_on);
    assert_eq!(shown(&engine_on, "あさからあめがふる"), "朝から雨が｜降る");

    // With decompose disabled, 朝から雨 does not match 雨, so cheaper 朝から飴 stays #1.
    let dict_off = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                decompose: false,
                ..RankingConfig::default()
            },
            pairs: vec![pair("雨", "あめ", "降る", "ふる", PairPosition::After, 1)],
            ..RankingParts::default()
        }),
    );
    let engine_off = Engine::with_dictionary(dict_off);
    assert_eq!(shown(&engine_off, "あさからあめがふる"), "朝から飴が｜降る");
}

#[test]
fn compound_decomposition_collects_all_valid_splits_not_just_longest_prefix() {
    // Dictionary contains BOTH `朝早 + く` (longest stem + inflection) AND
    // `朝 + 早く` (semantic constituents) alongside the whole word `朝早く`.
    let entries = [
        ("あさはや", "朝早", 1, 1000),
        ("く", "く", 2, 100),
        ("あさ", "朝", 1, 1000),
        ("はやく", "早く", 1, 1000),
        // Lower cost so the lattice chooses the compound entry 朝早く as one word.
        ("あさはやく", "朝早く", 1, 500),
        ("おきる", "起きる", 3, 1500),
        ("おきる", "置切る", 3, 1000),
        ("いく", "行く", 3, 1500),
        ("いく", "逝く", 3, 1000),
    ];
    let dict = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                decompose: true,
                ..RankingConfig::default()
            },
            pairs: vec![
                // Triggered via component 朝/あさ of 朝早く.
                pair("起きる", "おきる", "朝", "あさ", PairPosition::Before, 1),
                // Triggered via component 早く/はやく of 朝早く.
                pair("行く", "いく", "早く", "はやく", PairPosition::Before, 1),
            ],
            ..RankingParts::default()
        }),
    );

    // Direct constituent collection returns both splits without duplicates.
    let mut parts = Vec::new();
    assert!(decompose_word(
        dict.view(),
        "朝早く",
        "あさはやく",
        &mut parts
    ));
    assert!(parts.contains(&("朝", "あさ")), "{parts:?}");
    assert!(parts.contains(&("早く", "はやく")), "{parts:?}");
    assert!(parts.contains(&("朝早", "あさはや")), "{parts:?}");
    assert!(parts.contains(&("く", "く")), "{parts:?}");
    let unique_count = {
        let mut sorted = parts.clone();
        sorted.sort_unstable();
        sorted.dedup();
        sorted.len()
    };
    assert_eq!(parts.len(), unique_count, "no duplicate parts: {parts:?}");

    // End-to-end: both 朝 and 早く match inside 朝早く despite 朝早 + く existing.
    let engine = Engine::with_dictionary(dict);
    assert_eq!(shown(&engine, "あさはやくおきる"), "朝早く｜起きる");
    assert_eq!(shown(&engine, "あさはやくいく"), "朝早く｜行く");
}

#[test]
fn te_aux_guard_suppresses_auxiliary_verbs_after_te_de_without_blocking_main_verbs() {
    let entries = [
        ("ゆめ", "夢", 1, 1000),
        ("えいが", "映画", 1, 1000),
        ("を", "を", 2, 100),
        ("み", "見", 3, 1000),
        ("み", "観", 3, 1500),
        ("て", "て", 2, 100),
        ("で", "で", 2, 100),
        ("みる", "みる", 3, 1000),
        ("みる", "見る", 3, 1050),
        ("なく", "泣く", 3, 1500),
        ("なく", "鳴く", 3, 1000),
        ("よん", "読ん", 3, 1000),
        ("おく", "おく", 3, 1000),
        ("おく", "置く", 3, 1050),
    ];
    let dict = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                window: 4,
                pair_bonus: 800,
                pref_bonus: 100,
                guard_te_aux: true,
                ..RankingConfig::default()
            },
            pairs: vec![
                pair("見る", "みる", "夢", "ゆめ", PairPosition::Before, 2),
                pair("観る", "みる", "映画", "えいが", PairPosition::Before, 2),
                pair("泣く", "なく", "映画", "えいが", PairPosition::Before, 2),
                pair("置く", "おく", "読ん", "よん", PairPosition::Before, 2),
            ],
            preferences: vec![pref("見る", "みる", 2), pref("置く", "おく", 2)],
            ..RankingParts::default()
        }),
    );
    let engine = Engine::with_dictionary(dict);

    // 夢を見てみる: main verb 見 before て gets pair bonus; auxiliary 見る after て is guarded.
    assert_eq!(shown(&engine, "ゆめをみてみる"), "夢を｜見て｜みる");
    // 映画を観てみる: main verb 観 before て gets pair bonus; auxiliary 見る after て is guarded.
    assert_eq!(shown(&engine, "えいがをみてみる"), "映画を｜観て｜みる");
    // 映画を観て泣く: 泣く after て is NOT an auxiliary verb, so pair bonus still applies.
    assert_eq!(shown(&engine, "えいがをみてなく"), "映画を｜観て｜泣く");
    // 読んでおく: auxiliary 置く after で is also guarded.
    assert_eq!(shown(&engine, "よんでおく"), "読んで｜おく");
}

#[test]
fn segment_ranking_orders_secondary_homophones_by_context_and_preserves_invariants() {
    // In 映画をみる: 観る wins #1, 視る (pair weight 1) beats 見 (weight 0) at #2
    // even though 見る had lower base cost than 視る.
    let entries = [
        ("えいが", "映画", 1, 1000),
        ("を", "を", 2, 100),
        ("みる", "見る", 3, 1000),
        ("みる", "視る", 3, 1400),
        ("みる", "観る", 3, 1500),
    ];
    let dict = synthetic_dict(
        &entries,
        Some(RankingParts {
            config: RankingConfig {
                pair_bonus: 800,
                ..RankingConfig::default()
            },
            pairs: vec![
                pair("観る", "みる", "映画", "えいが", PairPosition::Before, 2),
                pair("視る", "みる", "映画", "えいが", PairPosition::Before, 1),
            ],
            ..RankingParts::default()
        }),
    );
    let engine = Engine::with_dictionary(dict.clone());
    let reading = Reading::untyped("えいがをみる");
    let segments = engine.convert(&reading, 0..reading.len());
    assert_eq!(segments.len(), 2);
    let verb_cands: Vec<&str> = segments[1]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(verb_cands[0], "観る");
    assert_eq!(verb_cands[1], "視る");
    assert_eq!(verb_cands[2], "見る");
    // Script forms remain after dictionary candidates.
    let kata_pos = verb_cands.iter().position(|&s| s == "ミル").unwrap();
    assert!(kata_pos > 2, "{verb_cands:?}");

    // Direct rank() invariants matching DictionaryFirstRanker:
    // 1. Permutation only (never adds/drops/rewrites).
    // 2. KanaFallback leads when cheaper than dictionary candidates.
    // 3. Split candidates (inner_boundaries > usual) follow whole ones.
    // 4. Script forms follow dictionary candidates.
    let ranker = PairRanker::new(dict);
    let req = SegmentRequest::new("よみ", "yomi");
    let candidates = vec![
        Candidate {
            surface: "よみ".to_owned(),
            source: CandidateSource::KanaFallback,
            cost: 40,
            inner_boundaries: 0,
            words: Vec::new(),
        },
        Candidate {
            surface: "読み".to_owned(),
            source: CandidateSource::BaseVocabulary,
            cost: 45,
            inner_boundaries: 0,
            words: Vec::new(),
        },
        Candidate {
            surface: "ヨミ".to_owned(),
            source: CandidateSource::KatakanaFallback,
            cost: UNRANKED_COST,
            inner_boundaries: 0,
            words: Vec::new(),
        },
        Candidate {
            surface: "よ見".to_owned(),
            source: CandidateSource::Composed,
            cost: 50,
            inner_boundaries: 1,
            words: Vec::new(),
        },
        Candidate {
            surface: "黄泉".to_owned(),
            source: CandidateSource::BaseVocabulary,
            cost: 60,
            inner_boundaries: 0,
            words: Vec::new(),
        },
    ];
    // KanaFallback (40) leads; whole dictionary candidates (読み 45, 黄泉 60)
    // precede split candidate (よ見 50, b=1); script form (ヨミ) comes last.
    assert_eq!(ranker.rank(&req, &candidates), vec![0, 1, 4, 3, 2]);
    assert_eq!(
        ranker.rank(&req, &candidates),
        DictionaryFirstRanker.rank(&req, &candidates)
    );
}

#[test]
fn te_aux_verb_matcher_covers_all_standard_stems_and_skips_non_aux() {
    for (s, r) in [
        ("見る", "みる"),
        ("見た", "みた"),
        ("行く", "いく"),
        ("行った", "いった"),
        ("来る", "くる"),
        ("来た", "きた"),
        ("来ない", "こない"),
        ("置く", "おく"),
        ("仕舞う", "しまう"),
        ("上げる", "あげる"),
        ("貰う", "もらう"),
        ("呉れる", "くれる"),
        ("下さる", "くださる"),
        ("過ぎる", "すぎる"),
    ] {
        assert!(is_te_aux_verb(s, r), "{s}/{r} should be guarded");
    }
    for (s, r) in [
        ("みる", "みる"),
        ("行う", "おこなう"),
        ("来年", "らいねん"),
        ("上がる", "あがる"),
        ("過ごす", "すごす"),
        ("見送る", "みおくる"),
        ("泣く", "なく"),
    ] {
        assert!(!is_te_aux_verb(s, r), "{s}/{r} should not be guarded");
    }
}

#[test]
fn pair_ranker_demotes_unattached_kana_digit_composed_while_keeping_counter_compounds() {
    // POS ids: 0 BOS/EOS, 1 noun, 2 counter (joins after number), 3 number, 4 unknown.
    let mut connection = vec![200i16; 25];
    connection[3 * 5 + 2] = 0; // number -> counter
    let mut boundary = vec![true; 25];
    boundary[3 * 5 + 2] = false; // number + counter has no boundary

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 4,
            right: 4,
            cost: 4000,
        },
        unknown_kana_per_char: 2000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 3,
            right: 3,
            cost: 1000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 1000,
        },
        symbol: WordClass {
            left: 1,
            right: 1,
            cost: 1000,
        },
        path_cost_margin: 7000,
    };
    let entries = [
        ("にほんご", "日本語", 1, 1000),
        ("にほん", "日本", 1, 1000),
        ("に", "2", 3, 1000),
        ("ほん", "本", 2, 1000),
        ("ご", "5", 3, 1000),
        ("ご", "後", 1, 1600),
        ("ご", "碁", 1, 1800),
        ("にん", "人", 2, 1000),
        ("にん", "忍", 1, 1200),
        ("さん", "3", 3, 1000),
        ("さんにん", "三人", 1, 2200),
    ];
    let parts = Parts {
        label: "digit-demote-test".to_owned(),
        specials,
        right_count: 5,
        left_count: 5,
        connection,
        boundary,
        entries: entries
            .iter()
            .map(|&(r, s, id, cost)| PartEntry {
                reading: r.to_owned(),
                surface: s.to_owned(),
                left: id,
                right: id,
                cost,
            })
            .collect(),
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            preferences: vec![pref("日本語", "にほんご", 1)],
            ..RankingParts::default()
        }),
    };
    let compiled = build(parts).unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    // In にほんご: 日本5 and 2本5 have unattached `5`, so they demote behind
    // normal split paths 日本後 and 日本碁, yet stay ahead of script forms.
    let reading = Reading::untyped("にほんご");
    let segs = engine.convert(&reading, 0..reading.len());
    let surfs: Vec<&str> = segs[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
    assert_eq!(surfs[0], "日本語");
    assert!(pos("日本後") < pos("日本5"), "{surfs:?}");
    assert!(pos("日本碁") < pos("日本5"), "{surfs:?}");
    assert!(pos("日本碁") < pos("2本5"), "{surfs:?}");
    assert!(pos("日本5") < pos("にほんご"), "{surfs:?}");
    assert!(pos("2本5") < pos("にほんご"), "{surfs:?}");

    // Legitimate counter compounds stay untouched: 2本 in にほん, 3人 in さんにん.
    let reading = Reading::untyped("にほん");
    let segs = engine.convert(&reading, 0..reading.len());
    let surfs: Vec<&str> = segs[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(surfs[0], "日本");
    assert_eq!(surfs[1], "2本");

    let reading = Reading::untyped("さんにん");
    let segs = engine.convert(&reading, 0..reading.len());
    let surfs: Vec<&str> = segs[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(surfs[0], "3人");
    assert_eq!(surfs[1], "三人");
    // 3忍 has unattached 3 (boundary before noun 忍) -> demoted ahead of script forms.
    assert!(surfs.contains(&"3忍"), "{surfs:?}");
    let shinobi = surfs.iter().position(|&x| x == "3忍").unwrap();
    let kana = surfs.iter().position(|&x| x == "さんにん").unwrap();
    assert!(shinobi < kana, "{surfs:?}");

    // Typed ASCII digits (`3にん`) are never affected by Fix 3.
    let reading = Reading::untyped("3にん");
    let segs = engine.convert(&reading, 0..reading.len());
    let surfs: Vec<&str> = segs[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(surfs[0], "3人");
    assert!(surfs.contains(&"3忍"), "{surfs:?}");

    // Single-word kana->digit (`に` -> `2`) is BaseVocabulary and never demoted.
    assert_eq!(shown(&engine, "に"), "2");
}

#[test]
fn pair_ranker_demotes_high_cost_three_word_digit_composed_while_keeping_close_numerals() {
    // POS ids:
    //   0 BOS/EOS
    //   1 noun
    //   2 counter (attaches after number without boundary)
    //   3 number
    //   4 suffix (attaches after counter without boundary)
    //   5 unknown
    let n = 6;
    let mut connection = vec![200i16; n * n];
    connection[3 * n + 2] = 0; // number -> counter
    connection[2 * n + 4] = 0; // counter -> suffix
    let mut boundary = vec![true; n * n];
    boundary[3 * n + 2] = false; // number + counter: no boundary
    boundary[2 * n + 4] = false; // counter + suffix: no boundary

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 5,
            right: 5,
            cost: 4000,
        },
        unknown_kana_per_char: 2000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 3,
            right: 3,
            cost: 1000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 1000,
        },
        symbol: WordClass {
            left: 1,
            right: 1,
            cost: 1000,
        },
        // Leave path_cost_margin unset so LatticeGenerator hands high-cost
        // 3-word digit Composed paths to PairRanker for demotion testing.
        path_cost_margin: 0,
    };
    let entries = [
        // Case 1: にほんご (日本語 Base best -> 2本語 & 2本後 > +3000 demote)
        ("にほんご", "日本語", 1, 1000),
        ("にほん", "日本", 1, 1500),
        ("に", "2", 3, 1500),
        ("ほん", "本", 2, 1500),
        ("ご", "語", 4, 2200), // 2+本+語 = 1500+1500+2200+400 = 5600 (+4200 vs 日本語 1400)
        ("ご", "後", 1, 1800), // 2+本+後 = 1500+1500+1800+600 = 5400 (+4000); 日本+後 = 3900
        ("ご", "碁", 1, 2000), // 日本+碁 = 4100
        // Case 2: にせんねん (二千年 Base best -> 2千年 <= +3000 kept, 2戦年 > +3000 demoted)
        ("にせんねん", "二千年", 1, 3000), // total 3400
        ("せん", "千", 2, 1200),           // 2+千+年(4) = 4100 (+700, kept!)
        ("せん", "戦", 2, 4600),           // 2+戦+年(4) = 7500 (+4100, demoted!)
        ("ねん", "年", 4, 1000),
        ("せんねん", "専念", 1, 2500),
        ("に", "似", 1, 2500), // 似+専念 = 5600 (b=1 split)
        // Case 3: いちばんめ (1番目 digit Composed best -> 3-word digit Composed NOT demoted)
        ("いち", "1", 3, 800),
        ("ばんめ", "番目", 2, 800), // 1+番目 = 2000 (best, digit Composed)
        ("ばん", "番", 2, 1000),
        ("め", "芽", 4, 3800), // 1+番+芽 = 6000 (+4000, b=0) -> stays ahead of split!
        ("いちばん", "一番", 1, 2000),
        ("め", "眼", 1, 2000), // 一番+眼 = 4600 (b=1 split)
    ];
    let parts = Parts {
        label: "three-word-digit-demote-test".to_owned(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries: entries
            .iter()
            .map(|&(r, s, id, cost)| PartEntry {
                reading: r.to_owned(),
                surface: s.to_owned(),
                left: id,
                right: id,
                cost,
            })
            .collect(),
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            preferences: vec![pref("日本語", "にほんご", 1)],
            ..RankingParts::default()
        }),
    };
    let compiled = build(parts).unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    // Case 1: にほんご — 2本語 (b=0, 3 words) and 2本後 (b=1, 3 words) both demote
    // behind normal splits 日本後 and 日本碁, while remaining selectable before script forms.
    let reading = Reading::untyped("にほんご");
    let segs = engine.convert(&reading, 0..reading.len());
    let surfs: Vec<&str> = segs[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
    assert_eq!(surfs[0], "日本語");
    assert!(pos("日本後") < pos("2本語"), "{surfs:?}");
    assert!(pos("日本碁") < pos("2本語"), "{surfs:?}");
    assert!(pos("日本碁") < pos("2本後"), "{surfs:?}");
    assert!(pos("2本語") < pos("にほんご"), "{surfs:?}");
    assert!(pos("2本後") < pos("にほんご"), "{surfs:?}");

    // Case 2: にせんねん — close-cost 2千年 stays ahead of split 似専念 and demoted 2戦年;
    // high-cost 2戦年 demotes behind split 似専念 and stays ahead of script forms.
    let reading = Reading::untyped("にせんねん");
    let segs = engine.convert(&reading, 0..reading.len());
    let surfs: Vec<&str> = segs[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
    assert_eq!(surfs[0], "二千年");
    assert_eq!(surfs[1], "2千年", "{surfs:?}");
    assert!(pos("似専念") < pos("2戦年"), "{surfs:?}");
    assert!(pos("2戦年") < pos("にせんねん"), "{surfs:?}");

    // Case 3: いちばんめ — best is digit Composed `1番目`, so high-cost 3-word `1番芽`
    // (b=0) is NOT demoted behind split `一番眼` (b=1).
    let reading = Reading::untyped("いちばんめ");
    let segs = engine.convert(&reading, 0..reading.len());
    let surfs: Vec<&str> = segs[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
    assert_eq!(surfs[0], "1番目");
    assert!(pos("1番芽") < pos("一番眼"), "{surfs:?}");
}

#[test]
fn morphosyntax_penalties_enforce_all_four_rules_and_keep_valid_forms_intact() {
    use crate::dict::ranking::{
        DEFAULT_W_BOS_FUNC, DEFAULT_W_DANGLING_GARU, DEFAULT_W_INVALID_HOJO,
        DEFAULT_W_MID_SHUJOSHI, POS_OTHER,
    };

    // POS ids mirror the 12 classes directly (0=BOS/EOS/OTHER .. 11=SYMBOL).
    let n = 12usize;
    let pos_classes: Vec<u8> = (0..n as u8).collect();
    let mut connection = vec![200i16; n * n];
    // Make common grammatical transitions low-cost.
    for &(r, l) in &[
        (POS_VERB, POS_AUX),
        (POS_VERB, POS_VERB_HOJO_CONTRACTED),
        (POS_VERB, POS_PART_CONJ),
        (POS_VERB, POS_PART_CASE_TOPIC),
        (POS_PART_CONJ, POS_VERB_HOJO),
        (POS_PART_CONJ, POS_VERB_HOJO_CONTRACTED),
        (POS_PART_CASE_TOPIC, POS_VERB_HOJO_POLITE),
        (POS_AUX, POS_PART_CASE_TOPIC),
        (POS_ADJ_GARU, POS_PART_FINAL),
        (POS_PART_FINAL, POS_VERB_HOJO_CONTRACTED),
        (POS_VERB_HOJO_CONTRACTED, POS_SYMBOL),
        (POS_OTHER, POS_VERB),
        (POS_OTHER, POS_VERB_HOJO_CONTRACTED),
    ] {
        connection[usize::from(r) * n + usize::from(l)] = 0;
    }
    connection[usize::from(POS_AUX) * n + usize::from(POS_AUX)] = 1000;
    let mut boundary = vec![true; n * n];
    for &(r, l) in &[
        (POS_VERB, POS_AUX),
        (POS_VERB, POS_VERB_HOJO_CONTRACTED),
        (POS_VERB, POS_PART_CONJ),
        (POS_VERB, POS_PART_CASE_TOPIC),
        (POS_PART_CONJ, POS_VERB_HOJO),
        (POS_PART_CONJ, POS_VERB_HOJO_CONTRACTED),
        (POS_AUX, POS_PART_CASE_TOPIC),
        (POS_VERB_HOJO_CONTRACTED, POS_SYMBOL),
    ] {
        boundary[usize::from(r) * n + usize::from(l)] = false;
    }

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 0,
            right: 0,
            cost: 6000,
        },
        unknown_kana_per_char: 2000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 0,
            right: 0,
            cost: 1000,
        },
        literal: WordClass {
            left: 0,
            right: 0,
            cost: 1000,
        },
        symbol: WordClass {
            left: u16::from(POS_SYMBOL),
            right: u16::from(POS_SYMBOL),
            cost: 500,
        },
        path_cost_margin: 7000,
    };
    let entries = [
        // Case 1: こうかてた (効果 + てた [contracted hojo after noun] vs こう + 勝て + た)
        ("こうか", "効果", POS_OTHER, 1000),
        ("てた", "てた", POS_VERB_HOJO_CONTRACTED, 1000),
        ("こう", "こう", POS_OTHER, 1300),
        ("かて", "勝て", POS_VERB, 1000),
        ("た", "た", POS_AUX, 300),
        // Controls: こうかでた (効果 + 出た) & こうかあった (効果 + あった)
        ("で", "出", POS_VERB, 1000),
        ("あっ", "あっ", POS_VERB, 1000),
        // Case 2: でたのしってる？ (で[AUX BOS] + 楽し[ADJ_GARU] + っ[PART_FINAL] + てる[CONTRACTED] + ？
        //   vs 出[VERB] + た[AUX] + の[PART_CASE_TOPIC] + 知っ[VERB] + てる[CONTRACTED] + ？)
        ("で", "で", POS_AUX, 300),
        ("たのし", "楽し", POS_ADJ_GARU, 400),
        ("っ", "っ", POS_PART_FINAL, 400),
        ("てる", "てる", POS_VERB_HOJO_CONTRACTED, 400),
        ("？", "？", POS_SYMBOL, 200),
        ("の", "の", POS_PART_CASE_TOPIC, 400),
        ("しっ", "知っ", POS_VERB, 1200),
    ];
    let build_with = |with_morph: bool| {
        let parts = Parts {
            label: "morph-test".to_owned(),
            specials,
            right_count: n,
            left_count: n,
            connection: connection.clone(),
            boundary: boundary.clone(),
            entries: entries
                .iter()
                .map(|&(r, s, cls, cost)| PartEntry {
                    reading: r.to_owned(),
                    surface: s.to_owned(),
                    left: u16::from(cls),
                    right: u16::from(cls),
                    cost,
                })
                .collect(),
            ranking: Some(RankingParts {
                config: RankingConfig {
                    morphosyntax: with_morph,
                    ..RankingConfig::default()
                },
                pos_classes: if with_morph {
                    pos_classes.clone()
                } else {
                    Vec::new()
                },
                // Include one dummy pref so v1 (without morphosyntax) still has a ranking section.
                preferences: vec![pref("効果", "こうか", 1)],
                ..RankingParts::default()
            }),
        };
        let compiled = build(parts).unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dict.verify(), Ok(()));
        dict
    };

    // Without morphosyntax (v1 ranking): lower-cost ungrammatical parses win.
    let dict_v1 = build_with(false);
    assert_eq!(dict_v1.ranking_info().unwrap().version, 1);
    assert!(!dict_v1.ranking_view().unwrap().morphosyntax());
    let engine_v1 = Engine::with_dictionary(dict_v1);
    assert_eq!(shown(&engine_v1, "こうかてた"), "効果｜てた");
    assert_eq!(
        shown(&engine_v1, "でたのしってる？"),
        "で｜楽し｜っ｜てる？"
    );

    // With morphosyntax (v2 ranking): structural penalties fix both while
    // keeping controls untouched and never banning any candidate.
    let dict_v2 = build_with(true);
    assert_eq!(dict_v2.ranking_info().unwrap().version, 2);
    assert!(dict_v2.ranking_view().unwrap().morphosyntax());
    let engine_v2 = Engine::with_dictionary(dict_v2.clone());
    assert_eq!(shown(&engine_v2, "こうかてた"), "こう｜勝てた");
    assert_eq!(shown(&engine_v2, "でたのしってる？"), "出たの｜知ってる？");
    assert_eq!(shown(&engine_v2, "こうかでた"), "効果｜出た");
    assert_eq!(shown(&engine_v2, "こうかあった"), "効果｜あった");

    // Direct rule-by-rule verification of morphosyntax_penalty:
    let rv = dict_v2.ranking_view().unwrap();
    let word = |r: &str, s: &str, cls: u16| Word {
        reading: r.to_owned(),
        surface: s.to_owned(),
        left: cls,
        right: cls,
        cost: 0,
        from_dictionary: true,
    };
    let path_of = |words: Vec<Word>, segments: &[(usize, usize)]| SentencePath {
        cost: 0,
        words,
        segments: segments.iter().map(|&(a, b)| a..b).collect(),
    };

    // Rule 1a: polite hojo exempt after case/topic particle (を + ください), penalized after noun.
    let polite_ok = path_of(
        vec![
            word("を", "を", u16::from(POS_PART_CASE_TOPIC)),
            word("ください", "ください", u16::from(POS_VERB_HOJO_POLITE)),
        ],
        &[(0, 1), (1, 2)],
    );
    assert_eq!(morphosyntax_penalty(rv, &polite_ok), 0);
    let polite_bad = path_of(
        vec![
            word("ほん", "本", u16::from(POS_OTHER)),
            word("ください", "ください", u16::from(POS_VERB_HOJO_POLITE)),
        ],
        &[(0, 1), (1, 2)],
    );
    assert_eq!(
        morphosyntax_penalty(rv, &polite_bad),
        i64::from(DEFAULT_W_INVALID_HOJO)
    );

    // Rule 1b: contracted hojo after verb without boundary is valid (0), with boundary is penalized.
    let contr_ok = path_of(
        vec![
            word("しっ", "知っ", u16::from(POS_VERB)),
            word("てる", "てる", u16::from(POS_VERB_HOJO_CONTRACTED)),
        ],
        &[(0, 2)],
    );
    assert_eq!(morphosyntax_penalty(rv, &contr_ok), 0);
    let contr_bnd = path_of(
        vec![
            word("しっ", "知っ", u16::from(POS_VERB)),
            word("てる", "てる", u16::from(POS_VERB_HOJO_CONTRACTED)),
        ],
        &[(0, 1), (1, 2)],
    );
    assert_eq!(
        morphosyntax_penalty(rv, &contr_bnd),
        i64::from(DEFAULT_W_INVALID_HOJO)
    );

    // Rule 2: BOS aux / conj / final particle penalized; BOS verb/noun is 0.
    for cls in [POS_AUX, POS_PART_CONJ, POS_PART_FINAL] {
        let bos_bad = path_of(vec![word("で", "で", u16::from(cls))], &[(0, 1)]);
        assert_eq!(
            morphosyntax_penalty(rv, &bos_bad),
            i64::from(DEFAULT_W_BOS_FUNC)
        );
    }

    // Rule 3: ガル接続 followed by が* is valid (0); otherwise penalized.
    let garu_ok = path_of(
        vec![
            word("たのし", "楽し", u16::from(POS_ADJ_GARU)),
            word("がる", "がる", u16::from(POS_VERB)),
        ],
        &[(0, 2)],
    );
    assert_eq!(morphosyntax_penalty(rv, &garu_ok), 0);
    let garu_bad = path_of(
        vec![word("たのし", "楽し", u16::from(POS_ADJ_GARU))],
        &[(0, 1)],
    );
    assert_eq!(
        morphosyntax_penalty(rv, &garu_bad),
        i64::from(DEFAULT_W_DANGLING_GARU)
    );

    // Rule 4: 終助詞 before EOS / symbol / final / quotative (と/って/なんて) is 0; before noun is penalized.
    for (next_r, next_cls, expected) in [
        ("？", POS_SYMBOL, 0),
        ("ね", POS_PART_FINAL, 0),
        ("と", POS_PART_CASE_TOPIC, 0),
        ("って", POS_PART_CASE_TOPIC, 0),
        ("なんて", POS_PART_CASE_TOPIC, 0),
        ("ほん", POS_OTHER, i64::from(DEFAULT_W_MID_SHUJOSHI)),
    ] {
        let p = path_of(
            vec![
                word("いく", "行く", u16::from(POS_VERB)),
                word("よ", "よ", u16::from(POS_PART_FINAL)),
                word(next_r, next_r, u16::from(next_cls)),
            ],
            &[(0, 2), (2, 3)],
        );
        assert_eq!(morphosyntax_penalty(rv, &p), expected, "next={next_r}");
    }

    // Out-of-range POS id safely maps to POS_OTHER without panicking.
    let oor = path_of(vec![word("あ", "あ", 9999)], &[(0, 1)]);
    assert_eq!(morphosyntax_penalty(rv, &oor), 0);
}

#[test]
fn katakana_cue_does_not_prefix_match_longer_katakana_loanword() {
    let dict = synthetic_dict(
        &[
            ("びる", "ビル", 1, 1000),
            ("ど", "ド", 1, 1000),
            ("びるど", "ビルド", 1, 1000),
            ("まち", "街", 1, 1000),
            ("まち", "待ち", 1, 900),
        ],
        Some(RankingParts {
            config: RankingConfig::default(),
            pairs: vec![RankingPair {
                target_surface: "街".to_owned(),
                target_reading: "まち".to_owned(),
                cue_surface: "ビル".to_owned(),
                cue_reading: "びる".to_owned(),
                position: PairPosition::Either,
                weight: 3,
            }],
            preferences: Vec::new(),
            pos_classes: Vec::new(),
        }),
    );
    let dv = dict.view();
    let rv = dv.ranking().expect("ranking");

    let mut cache = HashMap::new();
    // Exact katakana cue ("ビル") fires pair bonus for "街".
    let biru_bonus = score_span(
        dv,
        rv,
        &[("ビル", "びる"), ("街", "まち")],
        0..2,
        None,
        &mut cache,
    );
    assert_eq!(
        biru_bonus,
        3 * i64::from(RankingConfig::default().pair_bonus)
    );

    // Longer katakana loanword ("ビルド") must NOT match "ビル" (neither via
    // katakana prefix matching nor via pure-katakana decomposition "ビル"+"ド").
    let build_bonus = score_span(
        dv,
        rv,
        &[("ビルド", "びるど"), ("街", "まち")],
        0..2,
        None,
        &mut cache,
    );
    assert_eq!(build_bonus, 0);
}

#[test]
fn detached_kana_digit_guard_treats_trailing_particle_as_detached_not_counter() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::POS_OTHER;
    use crate::dict::{Image, Specials, WordClass};

    // POS 0: BOS/EOS, POS 1: number (`2`), POS 2: particle (`は`),
    // POS 3: counter (`人`), POS 4: verb (`行く`), POS 5: particle (`に`).
    let n = 6usize;
    let connection = vec![100i16; n * n];
    let mut boundary = vec![true; n * n];
    // Particle `は` attaches without boundary to both `2` and `に` (Mozc `* ^助詞 false`).
    boundary[n + 2] = false;
    boundary[5 * n + 2] = false;
    // Counter `人` attaches without boundary to `2`.
    boundary[n + 3] = false;
    boundary[3 * n + 2] = false;

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 0,
            right: 0,
            cost: 6_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 1_000,
        },
        literal: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        symbol: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        path_cost_margin: 7_000,
    };
    let entries = vec![
        PartEntry {
            reading: "に".into(),
            surface: "2".into(),
            left: 1,
            right: 1,
            cost: 900,
        },
        PartEntry {
            reading: "に".into(),
            surface: "に".into(),
            left: 5,
            right: 5,
            cost: 1_800,
        },
        PartEntry {
            reading: "は".into(),
            surface: "は".into(),
            left: 2,
            right: 2,
            cost: 500,
        },
        PartEntry {
            reading: "にん".into(),
            surface: "人".into(),
            left: 3,
            right: 3,
            cost: 800,
        },
        PartEntry {
            reading: "いく".into(),
            surface: "行く".into(),
            left: 4,
            right: 4,
            cost: 1_000,
        },
    ];
    let pos_classes = vec![
        POS_OTHER,
        POS_OTHER,
        POS_PART_CASE_TOPIC,
        POS_OTHER,
        POS_VERB,
        POS_PART_CASE_TOPIC,
    ];
    let compiled = build(Parts {
        label: "digit-part-guard".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: Vec::new(),
            preferences: vec![pref("行く", "いく", 1)],
            pos_classes,
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    // `にはいく` -> `には｜行く` (NOT `2は｜行く`), even though `2` is 900 cheaper than `に`.
    assert_eq!(shown(&engine, "にはいく"), "には｜行く");
    // Counter attachment `ににんはいく` -> `2人は｜行く` remains completely untouched.
    assert_eq!(shown(&engine, "ににんはいく"), "2人は｜行く");
}

#[test]
fn bound_prefix_bridges_across_single_inline_ascii_identifier_without_adversarial_leakage() {
    use crate::composer::Reading;
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::POS_OTHER;
    use crate::dict::{Image, Specials, WordClass};

    // POS 0: BOS/EOS/Literal, POS 1: bound noun-prefix (`接頭詞,名詞接続`, `旧`),
    // POS 2: common nominal (`退役`, `体液`, `血液`), POS 3: particle (`の`, `だけ`).
    let n = 4usize;
    let connection = vec![100i16; n * n];
    let mut boundary = vec![true; n * n];
    // Mozc `接頭詞,名詞接続 * false`: bound prefix attaches without bunsetsu boundary.
    for dst in 0..n {
        boundary[n + dst] = false;
    }
    // Particle attaches to preceding word without boundary.
    for src in 0..n {
        boundary[src * n + 3] = false;
    }

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 0,
            right: 0,
            cost: 8_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        literal: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        symbol: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        path_cost_margin: 8_000,
    };
    let entries = vec![
        PartEntry {
            reading: "きゅう".into(),
            surface: "旧".into(),
            left: 1,
            right: 1,
            cost: 1_400,
        },
        PartEntry {
            reading: "けつえき".into(),
            surface: "血液".into(),
            left: 2,
            right: 2,
            cost: 2_000,
        },
        // Make `体液` cheaper statically so `退役` only wins when `旧` pair bonus bridges.
        PartEntry {
            reading: "たいえき".into(),
            surface: "体液".into(),
            left: 2,
            right: 2,
            cost: 3_000,
        },
        PartEntry {
            reading: "たいえき".into(),
            surface: "退役".into(),
            left: 2,
            right: 2,
            cost: 4_200,
        },
        PartEntry {
            reading: "の".into(),
            surface: "の".into(),
            left: 3,
            right: 3,
            cost: 500,
        },
        PartEntry {
            reading: "だけ".into(),
            surface: "だけ".into(),
            left: 3,
            right: 3,
            cost: 600,
        },
    ];
    let pos_classes = vec![POS_OTHER, POS_OTHER, POS_NOMINAL, POS_PART_CASE_TOPIC];
    let compiled = build(Parts {
        label: "ascii-id-bridge".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: vec![
                RankingPair {
                    target_surface: "退役".into(),
                    target_reading: "たいえき".into(),
                    cue_surface: "旧".into(),
                    cue_reading: "きゅう".into(),
                    position: PairPosition::Before,
                    weight: 3,
                },
                RankingPair {
                    target_surface: "体液".into(),
                    target_reading: "たいえき".into(),
                    cue_surface: "血液".into(),
                    cue_reading: "けつえき".into(),
                    position: PairPosition::Either,
                    weight: 3,
                },
            ],
            preferences: Vec::new(),
            pos_classes,
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    let convert_ctx = |ctx: Option<&str>, r_str: &str| -> String {
        let r = Reading::untyped(r_str);
        let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), ctx, None);
        plan.segments.iter().map(|s| s.shown.as_str()).collect()
    };

    // Baseline without context prefers cheaper `体液だけ`.
    assert_eq!(convert_ctx(None, "たいえきだけ"), "体液だけ");

    // Positive bridges: direct prefix + inline ASCII identifier spans (with or without space / particle).
    assert_eq!(convert_ctx(Some("旧"), "たいえきだけ"), "退役だけ");
    assert_eq!(convert_ctx(Some("旧SWQoS"), "たいえきだけ"), "退役だけ");
    assert_eq!(
        convert_ctx(Some("このスレッドの、旧SWQoS "), "たいえきだけ"),
        "退役だけ"
    );
    assert_eq!(convert_ctx(Some("旧 API v2 "), "たいえきだけ"), "退役だけ");
    assert_eq!(convert_ctx(Some("旧 API v2 の"), "たいえき"), "退役");
    assert_eq!(convert_ctx(Some("旧SWQoS"), "のたいえき"), "の退役");
    assert_eq!(convert_ctx(Some("旧 v0.7.2 "), "たいえきだけ"), "退役だけ");
    assert_eq!(convert_ctx(Some("旧v0.7.2の"), "たいえき"), "退役");
    assert_eq!(convert_ctx(Some("旧 .sohlm の"), "たいえき"), "退役");
    assert_eq!(
        convert_ctx(Some("旧 API-v2.1 "), "たいえきだけ"),
        "退役だけ"
    );
    assert_eq!(convert_ctx(Some("旧 TLS 1.3 の"), "たいえき"), "退役");

    // Adversarial / boundary isolation checks:
    // 1. Standalone noun (`血液`, `is_boundary == true`) before ASCII ID must NOT bridge,
    //    and comma/ellipsis break (`旧、SWQoS `, `旧...`) or trailing space after Japanese (`旧 `) must NOT bridge.
    assert_eq!(convert_ctx(Some("旧、SWQoS "), "たいえきだけ"), "体液だけ");
    assert_eq!(convert_ctx(Some("旧..."), "たいえきだけ"), "体液だけ");
    assert_eq!(convert_ctx(Some("旧 "), "たいえきだけ"), "体液だけ");
    assert_eq!(
        convert_ctx(Some("旧 one two three four five six "), "たいえきだけ"),
        "体液だけ"
    );
    assert_eq!(
        convert_ctx(
            Some("旧 This is an unrelated multi word English clause "),
            "たいえきだけ"
        ),
        "体液だけ"
    );
    // 2. Non-prefix noun `血液 CSV ` / `血液の CSV ` must NOT forward `血液` across `CSV`!
    let _ = Reading::untyped("たいえきだけ");
    let dv = engine.dictionary.view();
    let lw_adv1 = extract_intra_clause_left_words(dv, Some("血液 CSV "), Some("血液 CSV"));
    let lw_adv2 = extract_intra_clause_left_words(dv, Some("血液の CSV "), Some("血液の CSV"));
    let mk_word = |r: &str, s: &str, id: u16| Word {
        reading: r.to_owned(),
        surface: s.to_owned(),
        left: id,
        right: id,
        cost: 1_000,
        from_dictionary: true,
    };
    let paths = vec![
        SentencePath {
            words: vec![mk_word("たいえき", "体液", 2)],
            segments: std::iter::once(0..1).collect(),
            cost: 1_000,
        },
        SentencePath {
            words: vec![mk_word("たいえき", "退役", 2)],
            segments: std::iter::once(0..1).collect(),
            cost: 1_000,
        },
    ];
    assert_eq!(
        intra_clause_sentence_pair_deltas(&engine.dictionary, &paths, &lw_adv1),
        vec![0, 0]
    );
    assert_eq!(
        intra_clause_sentence_pair_deltas(&engine.dictionary, &paths, &lw_adv2),
        vec![0, 0]
    );
}

#[test]
fn direct_compound_noun_join_bridges_across_commit_boundary_without_delimiter_or_hiragana_leakage()
{
    use crate::composer::Reading;
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{POS_NOMINAL, POS_OTHER};
    use crate::dict::{Image, Specials, WordClass};

    let n = 2usize;
    let connection = vec![100i16; n * n];
    let boundary = vec![true; n * n];
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 0,
            right: 0,
            cost: 8_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        literal: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        symbol: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        path_cost_margin: 8_000,
    };
    let entries = vec![
        PartEntry {
            reading: "りーじょん".into(),
            surface: "リージョン".into(),
            left: 1,
            right: 1,
            cost: 2_000,
        },
        PartEntry {
            reading: "ふか".into(),
            surface: "負荷".into(),
            left: 1,
            right: 1,
            cost: 2_000,
        },
        PartEntry {
            reading: "こと".into(),
            surface: "こと".into(),
            left: 1,
            right: 1,
            cost: 2_000,
        },
        PartEntry {
            reading: "ぞうだい".into(),
            surface: "増大".into(),
            left: 1,
            right: 1,
            cost: 3_000,
        },
        PartEntry {
            reading: "ぞうだい".into(),
            surface: "増台".into(),
            left: 1,
            right: 1,
            cost: 4_100,
        },
    ];
    let compiled = build(Parts {
        label: "compound-noun-bridge".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: vec![
                pair(
                    "増台",
                    "ぞうだい",
                    "リージョン",
                    "りーじょん",
                    PairPosition::Either,
                    3,
                ),
                pair("増大", "ぞうだい", "負荷", "ふか", PairPosition::Either, 3),
                pair("増台", "ぞうだい", "こと", "こと", PairPosition::Either, 3),
            ],
            preferences: Vec::new(),
            pos_classes: vec![POS_OTHER, POS_NOMINAL],
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    let convert_ctx = |ctx: Option<&str>, r_str: &str| -> String {
        let r = Reading::untyped(r_str);
        let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), ctx, None);
        plan.segments.iter().map(|s| s.shown.as_str()).collect()
    };

    assert_eq!(convert_ctx(None, "ぞうだい"), "増大");
    assert_eq!(
        convert_ctx(Some("フランクフルトリージョン"), "ぞうだい"),
        "増台"
    );
    assert_eq!(convert_ctx(Some("負荷"), "ぞうだい"), "増大");
    // Delimiters and pure-hiragana formal nouns do not bridge.
    assert_eq!(convert_ctx(Some("リージョン "), "ぞうだい"), "増大");
    assert_eq!(convert_ctx(Some("リージョン、"), "ぞうだい"), "増大");
    assert_eq!(convert_ctx(Some("リージョン。"), "ぞうだい"), "増大");
    assert_eq!(convert_ctx(Some("こと"), "ぞうだい"), "増大");
}
