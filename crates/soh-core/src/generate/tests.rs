use super::*;
use crate::candidate::UNRANKED_COST;

fn generate_with(
    generator: &dyn CandidateGenerator,
    reading: &str,
    spelling: &str,
    with_words: bool,
) -> Vec<Candidate> {
    let dictionary = Dictionary::builtin();
    let specials = *dictionary.specials();
    let mut out = Vec::new();
    generator.generate(
        &dictionary,
        &SegmentRequest {
            left_context: Some(specials.bos_right),
            right_context: Some(specials.eos_left),
            with_words,
            ..SegmentRequest::new(reading, spelling)
        },
        &mut out,
    );
    out
}

fn generate(generator: &dyn CandidateGenerator, reading: &str, spelling: &str) -> Vec<Candidate> {
    generate_with(generator, reading, spelling, false)
}

fn surfaces(candidates: &[Candidate]) -> Vec<&str> {
    candidates.iter().map(|c| c.surface.as_str()).collect()
}

#[test]
fn exact_entries_are_base_vocabulary_candidates_in_cost_order() {
    let candidates = generate(&LatticeGenerator, "かんじ", "kanji");
    let entries: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.source == CandidateSource::BaseVocabulary)
        .collect();
    assert_eq!(entries.first().map(|c| c.surface.as_str()), Some("漢字"));
    for name in ["漢字", "感じ", "幹事"] {
        assert!(entries.iter().any(|c| c.surface == name), "{name}");
    }
    // The first candidate is the cheapest of all.
    let lowest = candidates.iter().map(|c| c.cost).min().unwrap();
    assert_eq!(candidates[0].cost, lowest);
    assert!(candidates.iter().all(|c| c.words.is_empty()));
}

#[test]
fn a_reading_no_entry_covers_gives_only_itself() {
    let candidates = generate(&LatticeGenerator, "へにょ", "henyo");
    assert_eq!(surfaces(&candidates), ["へにょ"]);
    assert_eq!(candidates[0].source, CandidateSource::KanaFallback);
    assert!(candidates[0].cost < UNRANKED_COST);
    assert!(generate(&LatticeGenerator, "", "").is_empty());
}

#[test]
fn joined_words_give_composed_candidates_with_their_words_on_request() {
    let candidates = generate(&LatticeGenerator, "ぽすたーを", "posuta-wo");
    assert_eq!(candidates[0].surface, "ポスターを");
    assert_eq!(candidates[0].source, CandidateSource::Composed);
    assert_eq!(candidates[0].inner_boundaries, 0);
    assert!(candidates[0].words.is_empty());

    let candidates = generate_with(&LatticeGenerator, "ぽすたーを", "posuta-wo", true);
    let words: Vec<(&str, &str, bool)> = candidates[0]
        .words
        .iter()
        .map(|w| (w.reading.as_str(), w.surface.as_str(), w.from_dictionary))
        .collect();
    assert_eq!(words, [("ぽすたー", "ポスター", true), ("を", "を", true)]);
    // An unknown word is marked as such.
    let candidates = generate_with(&LatticeGenerator, "へにょがある", "henyogaaru", true);
    let words: Vec<(&str, bool)> = candidates[0]
        .words
        .iter()
        .map(|w| (w.surface.as_str(), w.from_dictionary))
        .collect();
    assert_eq!(words, [("へにょ", false), ("が", true), ("ある", true)]);
}

#[test]
fn paths_split_into_more_segments_than_the_best_are_marked_and_limited() {
    // きょうはいしゃに as one segment: the best path is two segments
    // (今日は|医者に), so one boundary is the usual number here.
    let candidates = generate(&LatticeGenerator, "きょうはいしゃに", "");
    assert_eq!(candidates[0].surface, "今日は医者に");
    assert_eq!(candidates[0].inner_boundaries, 1);
    let more: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.inner_boundaries > 1)
        .collect();
    assert!(more.len() <= MAX_SPLIT_PATH_CANDIDATES);
    // In a natural segment whole candidates have no boundary inside.
    let candidates = generate(&LatticeGenerator, "きょうは", "kyouha");
    assert_eq!(candidates[0].surface, "今日は");
    assert_eq!(candidates[0].inner_boundaries, 0);
    let split: Vec<&str> = candidates
        .iter()
        .filter(|c| c.inner_boundaries > 0)
        .map(|c| c.surface.as_str())
        .collect();
    assert!(split.len() <= MAX_SPLIT_PATH_CANDIDATES);
    assert!(split.contains(&"今日歯"), "{split:?}");
}

#[test]
fn paths_beyond_the_cost_margin_are_not_listed_but_exact_entries_are() {
    let dictionary = Dictionary::builtin();
    let margin = i64::from(dictionary.specials().path_cost_margin);
    assert!(margin > 0, "the built-in dictionary sets a margin");
    for reading in ["きょうは", "かんじ", "わたしの", "なかのです", "する"] {
        let candidates = generate(&LatticeGenerator, reading, "");
        let best = candidates[0].cost;
        for candidate in &candidates {
            let exact = candidate.source == CandidateSource::BaseVocabulary;
            assert!(
                exact || candidate.cost <= best + margin,
                "{reading}: {} costs {} against {best}",
                candidate.surface,
                candidate.cost
            );
        }
    }
    // 🍣 costs far more than 寿司 and is still offered: it is an entry
    // for exactly this reading.
    let candidates = generate(&LatticeGenerator, "すし", "sushi");
    assert!(surfaces(&candidates).contains(&"🍣"));
}

#[test]
fn a_reading_over_the_length_limit_is_not_searched() {
    let at_limit = "あ".repeat(MAX_READING_CHARS);
    let over_limit = "あ".repeat(MAX_READING_CHARS + 1);
    assert!(!generate(&LatticeGenerator, &at_limit, "").is_empty());
    assert!(generate(&LatticeGenerator, &over_limit, "").is_empty());
}

#[test]
fn numbers_in_other_notations() {
    assert_eq!(number_forms("123", "123"), ["１２３", "百二十三", "一二三"]);
    assert_eq!(number_forms("3にん", "3人"), ["３人", "三人"]);
    assert_eq!(
        number_forms("2026ねん11がつ", "2026年11月"),
        ["２０２６年１１月", "二千二十六年十一月", "二〇二六年一一月"]
    );
    // A number that is not written the usual way has no 百二十三 form.
    assert_eq!(number_forms("007", "007"), ["００７", "〇〇七"]);
    assert_eq!(number_forms("0", "0"), ["０", "〇"]);
    // Separators are not part of a number.
    assert_eq!(number_forms("3.5", "3.5"), ["３.５", "三.五"]);
    // Nothing when there is no digit, or when the conversion does not
    // show the digits as they were typed.
    assert!(number_forms("にん", "人").is_empty());
    assert!(number_forms("3にん", "三人").is_empty());
    assert!(number_forms("3にん", "3人2").is_empty());
    assert!(number_forms("12", "1２").is_empty());
    assert!(number_forms("にわ", "2羽").is_empty());

    // From the generator: after the path candidates, as character forms.
    let candidates = generate(&LatticeGenerator, "3にん", "3nin");
    assert_eq!(candidates[0].surface, "3人");
    let forms: Vec<&str> = candidates
        .iter()
        .filter(|c| c.source == CandidateSource::CharacterForm)
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(forms, ["３人", "三人"]);
    let candidates = generate(&LatticeGenerator, "123", "123");
    assert_eq!(
        surfaces(&candidates),
        ["123", "１２３", "百二十三", "一二三"]
    );
}

#[test]
fn script_forms_are_generated_in_their_fixed_order() {
    let candidates = generate(&ScriptFormGenerator, "へにょ", "henyo");
    assert_eq!(
        surfaces(&candidates),
        ["へにょ", "ヘニョ", "ﾍﾆｮ", "ｈｅｎｙｏ", "henyo"]
    );
    assert_eq!(candidates[0].source, CandidateSource::KanaFallback);
    assert_eq!(candidates[1].source, CandidateSource::KatakanaFallback);
    assert!(candidates[2..]
        .iter()
        .all(|c| c.source == CandidateSource::CharacterForm));
    assert!(candidates.iter().all(|c| c.cost == UNRANKED_COST));
    assert!(generate(&ScriptFormGenerator, "", "").is_empty());
}

#[test]
fn non_kana_readings_omit_kana_and_half_width_katakana_forms() {
    for (reading, spelling, expected) in [
        (".", ".", vec!["．", "."]),
        ("。", ".", vec!["．", "."]),
        ("-", "-", vec!["－", "-"]),
        ("ー", "-", vec!["－", "-"]),
        ("123", "123", vec!["１２３", "123"]),
        ("Mac", "Mac", vec!["Ｍａｃ", "Mac"]),
        ("\u{301C}", "~", vec!["\u{FF5E}", "~"]),
        ("§", "§", vec!["§", "§"]),
    ] {
        let candidates = generate(&ScriptFormGenerator, reading, spelling);
        assert_eq!(surfaces(&candidates), expected, "{reading}/{spelling}");
        assert!(
            candidates
                .iter()
                .all(|c| c.source == CandidateSource::CharacterForm),
            "{reading}/{spelling}"
        );
        assert!(
            !surfaces(&candidates)
                .iter()
                .any(|s| s.contains('｡') || s.contains('ｰ')),
            "{reading}/{spelling}: no half-width katakana punctuation"
        );
    }
}

#[test]
fn tail_composed_noise_is_pruned_without_dropping_exact_entries_or_valid_splits() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::{Image, Specials, WordClass};

    // POS ids: 0 BOS/EOS, 1 noun, 2 suffix (joins noun without boundary),
    // 3 verb/split-target (boundary after noun), 4 unknown.
    let n = 5;
    let connection = vec![0i16; n * n];
    let mut boundary = vec![true; n * n];
    boundary[n + 2] = false; // noun (1) + suffix (2): no boundary

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 4,
            right: 4,
            cost: 5000,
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

    let mut entries: Vec<(&str, &str, u16, i16)> = vec![
        // Case 1: short (2-char) Base-best (`すし`): keep exact entries (including high-cost
        // rare word and emoji) and close-cost 2-word Composed; prune high-cost 2-word noise.
        ("すし", "寿司", 1, 1000),
        ("すし", "鮨", 1, 2000),
        ("すし", "酸し", 1, 5500), // exact entry beyond margin -> kept!
        ("すし", "🍣", 1, 31000),  // exact emoji -> kept!
        ("す", "素", 1, 1500),     // 素+し = 3500 (+2500 <= 3200, b=0) -> kept!
        ("す", "巣", 1, 3000),     // 巣+し = 5000 (+4000 > 3200, b=0) -> pruned!
        ("し", "し", 2, 2000),
        ("し", "氏", 3, 2500), // 素+氏 = 4000 (+3000), 巣+氏 = 5500 (+4500 > 3000) -> pruned!
        // Case 2: 4-char Base-best (`こうする`): prune high-cost non-split Composed while
        // still reaching split path `こう刷る` (+5500 <= 7000). Even if `口する` also has
        // a higher-cost split parse, the skipped non-split surface must not re-enter as
        // a split candidate.
        ("こうする", "こうする", 1, 1000),
        ("こう", "航", 1, 1500), // 航+する(2) = 2500 (+1500 <= 3200) -> kept
        ("こう", "口", 1, 4500), // 口+する(2) = 5500 (+4500 > 3200) -> pruned
        ("する", "する", 2, 1000),
        ("する", "する", 3, 1200), // 口+する(3) = 5700 (b=1) -> must NOT slip in!
        ("こう", "こう", 1, 1000),
        ("する", "刷る", 3, 5500), // こう+刷る(3) = 6500 (+5500, b=1) -> kept!
        // Case 3: Composed-best (`うっている`): cap non-split Composed and prune high-cost
        // split noise (`売って入る` +4800 > 3800) while keeping close split (`売って居` +2000).
        ("てい", "てい", 2, 0),
        ("る", "る", 2, 0),
        ("うっ", "売っ", 1, 1000), // best: 売っ+てい+る = 1000 (b=0)
        ("うっ", "打っ", 1, 1500), // +500 -> kept
        ("うっ", "撃っ", 1, 2000), // +1000 -> kept
        ("うっ", "賣っ", 1, 6000), // +5000 > 4500 -> pruned
        ("て", "て", 2, 0),
        ("いる", "居", 3, 2000), // 売っ+て+居 = 3000 (+2000 <= 3800, b=1) -> kept
        ("いる", "入る", 3, 4800), // 売っ+て+入る = 5800 (+4800 > 3800, b=1) -> pruned
    ];
    // Add 25 extra close-cost stems for `うっ` to verify MAX_COMPOSED_PATH_CANDIDATES cap.
    let extra_stems = [
        "あ", "い", "う", "え", "お", "か", "き", "く", "け", "こ", "さ", "し", "す", "せ", "そ",
        "た", "ち", "つ", "て", "と", "な", "に", "ぬ", "ね", "の",
    ];
    for (idx, stem) in extra_stems.iter().enumerate() {
        entries.push(("うっ", stem, 1, 2100 + idx as i16 * 10));
    }
    boundary[2 * n + 2] = false; // suffix + suffix: no boundary

    let parts = Parts {
        label: "prune-test".to_owned(),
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
        ranking: None,
    };
    let compiled = build(parts).unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let gen_for = |reading: &str| {
        let mut out = Vec::new();
        LatticeGenerator.generate(
            &dict,
            &SegmentRequest {
                left_context: Some(0),
                right_context: Some(0),
                ..SegmentRequest::new(reading, reading)
            },
            &mut out,
        );
        out
    };

    // Case 1: `すし`
    let sushi = gen_for("すし");
    let s = surfaces(&sushi);
    assert!(s.contains(&"寿司"), "{s:?}");
    assert!(s.contains(&"鮨"), "{s:?}");
    assert!(s.contains(&"酸し"), "{s:?}");
    assert!(s.contains(&"🍣"), "{s:?}");
    assert!(s.contains(&"素し"), "{s:?}");
    assert!(!s.contains(&"巣し"), "high-cost CompNS pruned: {s:?}");
    assert!(
        !s.contains(&"巣氏"),
        "high-cost short-Base split pruned: {s:?}"
    );

    // Case 2: `こうする`
    let kousuru = gen_for("こうする");
    let k = surfaces(&kousuru);
    assert!(k.contains(&"こうする"), "{k:?}");
    assert!(k.contains(&"航する"), "{k:?}");
    assert!(
        !k.contains(&"口する"),
        "high-cost Base-best CompNS pruned: {k:?}"
    );
    assert!(
        k.contains(&"こう刷る"),
        "4-char Base-best split preserved: {k:?}"
    );

    // Case 3: `うっている`
    let utteiru = gen_for("うっている");
    let u = surfaces(&utteiru);
    let non_split_composed = utteiru
        .iter()
        .filter(|c| c.source == CandidateSource::Composed && c.inner_boundaries == 0)
        .count();
    assert_eq!(non_split_composed, MAX_COMPOSED_PATH_CANDIDATES, "{u:?}");
    assert!(u.contains(&"売っている"), "{u:?}");
    assert!(u.contains(&"打っている"), "{u:?}");
    assert!(u.contains(&"撃っている"), "{u:?}");
    assert!(
        !u.contains(&"賣っている"),
        "beyond COMPOSED_PATH_COST_MARGIN pruned: {u:?}"
    );
    assert!(u.contains(&"売って居"), "close split kept: {u:?}");
    assert!(!u.contains(&"売って入る"), "high-cost split pruned: {u:?}");
}

#[test]
fn pure_katakana_loanword_suppresses_shredded_hiragana_katakana_chimeras() {
    use crate::context::{is_eligible_personal_oov_surface, is_shredded_katakana_chimera_surface};
    use crate::dict::compile::{compile, Source};
    use crate::Image;

    let meta = "label generate-chimera-test\nbos_right_id 0\neos_left_id 0\n\
        unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n";
    let compiled = compile(&Source {
        meta,
        entries: &["れびゅわー\tレビュワー\t1\t1\t5200\n\
             れ\tれ\t2\t2\t0\n\
             びゅわー\tビュワー\t1\t1\t5400\n\
             れびゅ\tレビュ\t1\t1\t6000\n\
             わー\tわー\t1\t1\t4000\n"],
        connection: "4 4\n* * 300\n",
        boundary: "* * 0\n",
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let mut out = Vec::new();
    LatticeGenerator.generate(
        &dict,
        &SegmentRequest::new("れびゅわー", "rebyuwa-"),
        &mut out,
    );
    let s = surfaces(&out);
    assert!(s.contains(&"レビュワー"), "{s:?}");
    assert!(
        !s.contains(&"れビュワー"),
        "chimera `れビュワー` must be suppressed: {s:?}"
    );
    assert!(
        !s.contains(&"レビュわー"),
        "chimera `レビュわー` must be suppressed: {s:?}"
    );

    assert!(is_shredded_katakana_chimera_surface("れビュワー"));
    assert!(is_shredded_katakana_chimera_surface("れビュワーが"));
    assert!(is_shredded_katakana_chimera_surface("レビュわー"));
    assert!(is_shredded_katakana_chimera_surface("インタビューわー"));
    assert!(!is_eligible_personal_oov_surface("れビュワー"));
    assert!(!is_eligible_personal_oov_surface("れビュワーが"));
    assert!(!is_shredded_katakana_chimera_surface("これビュワー"));
    assert!(!is_shredded_katakana_chimera_surface("レビュワー"));
    assert!(!is_shredded_katakana_chimera_surface("レビュワーが"));
    assert!(!is_shredded_katakana_chimera_surface("コピーする"));
    assert!(!is_shredded_katakana_chimera_surface("おパーティー"));
    assert!(!is_shredded_katakana_chimera_surface("どストレート"));
}

#[test]
fn base_best_prunes_three_morpheme_suffix_stack_chimera_while_keeping_two_word_composed() {
    use crate::dict::compile::{compile, Source};
    use crate::Image;

    let meta = "label generate-multi3-suffix-test\nbos_right_id 0\neos_left_id 0\n\
        unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n\
        path_cost_margin 7000\n";
    let compiled = compile(&Source {
        meta,
        entries: &["けんきゅうろんぶん\t研究論文\t1\t1\t6200\n\
             けんきゅう\t研究\t1\t1\t2900\n\
             ろん\t論\t2\t2\t2300\n\
             ぶん\t分\t2\t2\t2100\n\
             ろんぶん\t論文\t1\t1\t4200\n"],
        connection: "4 4\n* * 0\n",
        boundary: "1 1 1\n* * 0\n",
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let mut out = Vec::new();
    LatticeGenerator.generate(
        &dict,
        &SegmentRequest {
            left_context: Some(0),
            right_context: Some(0),
            ..SegmentRequest::new("けんきゅうろんぶん", "kenkyuuronbun")
        },
        &mut out,
    );
    let s = surfaces(&out);
    assert!(s.contains(&"研究論文"), "{s:?}");
    assert!(
        !s.contains(&"研究論分"),
        "3-morpheme stacked-suffix chimera `研究論分` (+1100 > 800) must be pruned: {s:?}"
    );
}

#[test]
fn base_best_retains_two_word_stem_plus_particle_behind_homophone_noun() {
    use crate::dict::compile::{compile, Source};
    use crate::Image;

    // `絵画` (POS 1851) is the single-word BaseVocabulary winner for `かいが`.
    // Six cheaper non-particle 2-word noun compounds fill MAX_COMPOSED_WITH_BASE_BEST (4),
    // while `[stem + POS_PART_CASE (147)]` (`解が`, `界が`) must still survive pruning.
    let meta = "label generate-stem-particle-test\nbos_right_id 0\neos_left_id 0\n\
        unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n\
        path_cost_margin 7000\n";
    let compiled = compile(&Source {
        meta,
        entries: &["かいが\t絵画\t1851\t1851\t3000\n\
             かい\t甲\t1851\t1851\t2100\n\
             かい\t乙\t1851\t1851\t2150\n\
             かい\t丙\t1851\t1851\t2200\n\
             かい\t丁\t1851\t1851\t2250\n\
             かい\t戊\t1851\t1851\t2300\n\
             かい\t己\t1851\t1851\t2350\n\
             が\t雅\t1851\t1851\t1400\n\
             かい\t解\t1851\t1851\t3600\n\
             が\tが\t147\t147\t2200\n"],
        connection: "2000 2000\n* * 0\n",
        boundary: "* * 0\n",
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let mut out = Vec::new();
    LatticeGenerator.generate(
        &dict,
        &SegmentRequest {
            left_context: Some(0),
            right_context: Some(0),
            ..SegmentRequest::new("かいが", "kaiga")
        },
        &mut out,
    );
    let s = surfaces(&out);
    assert_eq!(s.first().copied(), Some("絵画"), "{s:?}");
    assert!(
        s.contains(&"解が"),
        "`[stem + case particle]` `解が` must not be pruned behind 4 non-particle chimeras: {s:?}"
    );
    assert!(
        !s.contains(&"戊雅") && !s.contains(&"己雅"),
        "5th/6th non-particle 2-word chimeras must stay capped at MAX_COMPOSED_WITH_BASE_BEST=4: {s:?}"
    );
}

#[test]
fn within_margin_composed_cap_overflow_does_not_poison_valid_split_candidates() {
    use crate::dict::compile::{compile, Source};
    use crate::Image;

    // POS 1 = noun (boundary before POS 1), POS 2 = bound suffix (no boundary after POS 1).
    let meta = "label generate-cap-overflow-split-test\nbos_right_id 0\neos_left_id 0\n\
        unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n\
        path_cost_margin 7000\n";
    let compiled = compile(&Source {
        meta,
        entries: &["ぞうだい\t増大\t1\t1\t3000\n\
             ぞう\t像\t1\t1\t2000\n\
             ぞう\t蔵\t1\t1\t2100\n\
             ぞう\t象\t1\t1\t2200\n\
             ぞう\t造\t1\t1\t2300\n\
             ぞう\t増\t1\t1\t2500\n\
             ぞう\t雑\t1\t1\t5600\n\
             だい\t台\t2\t2\t2000\n\
             だい\t台\t1\t1\t2200\n"],
        connection: "4 4\n* * 0\n",
        boundary: "1 2 0\n* * 1\n",
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let mut out = Vec::new();
    LatticeGenerator.generate(
        &dict,
        &SegmentRequest {
            left_context: Some(0),
            right_context: Some(0),
            ..SegmentRequest::new("ぞうだい", "zoudai")
        },
        &mut out,
    );
    let s = surfaces(&out);
    assert_eq!(s.first().copied(), Some("増大"), "{s:?}");
    assert!(
        s.contains(&"増台"),
        "within-margin 5th Composed `増台` (+1500 <= 3200) must not be poisoned out of valid split candidates: {s:?}"
    );
    assert!(
        !s.contains(&"雑台"),
        "over-margin Composed `雑台` (+4600 > 3200) must still be blocked from slipping into split: {s:?}"
    );
}
