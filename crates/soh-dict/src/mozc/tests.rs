use super::*;
use soh_core::dict::compile::build;
use soh_core::dict::ranking::{
    POS_ADJ, POS_ADJ_GARU, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ,
    POS_PART_FINAL, POS_PROPER_NOUN, POS_SYMBOL, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED,
    POS_VERB_HOJO_POLITE,
};
use soh_core::{Dictionary, Engine, Image, Reading};

// A made-up data set in the upstream formats. The parts of speech are
// invented for the test, apart from the ones the converter looks for by
// name. Everything below is synthetic.
const ID_DEF: &str = "0 BOS/EOS,*,*,*,*,*,*\n\
        1 助詞,格助詞,*,*,*,*,が\n\
        2 助詞,格助詞,*,*,*,*,を\n\
        3 動詞,自立,*,*,*,基本形,*\n\
        4 名詞,サ変接続,*,*,*,*,*\n\
        5 名詞,一般,*,*,*,*,*\n\
        6 名詞,固有名詞,一般,*,*,*,*\n\
        7 名詞,接尾,助数詞,*,*,*,*\n\
        8 名詞,数,アラビア数字,*,*,*,*\n\
        9 記号,一般,*,*,*,*,*\n";

fn connection() -> String {
    // 10 x 10, every cost 1000, except noun -> particle (0) and
    // particle -> verb (100).
    let mut text = String::from("10\n");
    for right in 0..10 {
        for left in 0..10 {
            let cost = match (right, left) {
                (0, 0) => 777, // replaced by 0
                (5 | 6, 1 | 2) => 0,
                (1 | 2, 3) => 100,
                (8, 7) => 50,
                _ => 1000,
            };
            text.push_str(&format!("{cost}\n"));
        }
    }
    text
}

const SEGMENTER: &str = "# comment\n\
        名詞,数 名詞,接尾,助数詞 true\n\
        * ^助詞 false\n\
        ^助詞,格助詞,*,*,*,*,(が|を) ^動詞,自立 true\n\
        * * true\n";
const BOUNDARY: &str = "# comment\n\
        PREFIX 助詞,格助詞 3000\n\
        PREFIX 助詞 9000\n\
        SUFFIX 名詞,(一般|固有名詞), 300\n\
        SUFFIX 動詞,自立,*,*,*,基本形 0\n";
const DICTIONARY_A: &str = "ねこ\t5\t5\t2000\t猫\n\
        ねこ\t5\t5\t4000\t寝子\n\
        が\t1\t1\t100\tが\n\
        を\t2\t2\t100\tを\n\
        みる\t3\t3\t1500\t見る\n\
        みる\t3\t3\t1800\t観る\tSPELLING_CORRECTION\n";
const DICTIONARY_B: &str = "にん\t7\t7\t1200\t人\n\
        ねこ\t5\t6\t5000\tネコ\n\
        いぬ\t5\t5\t2600\t犬\n\
        いぬ\t5\t5\t5200\t狗\n\
        とくべつ\t99\t99\t10\t特別\n";
const FILTER: &str = "# reading\tsurface\nねこ?\t寝.*\n";
const AUX: &str = "# reading\tsurface\tbase reading\tbase surface\toffset\n\
        にゃんこ\tにゃんこ\tねこ\t猫\t-5\n\
        ねこ\t猫\tねこ\t猫\t0\n";
const USER_POS: &str = "# name\n\
        名詞\tNOUN\t*\t名詞,一般,*,*,*,*\t2500\n\
        固有名詞\tPROPER\t*\t名詞,固有名詞,一般,*,*,*\t1500\n\
        動詞一段\tVERB\t一段\t動詞,自立,*,*,一段,<cform>,*\t0\n";
const MANUAL: &str = "# reading\tsurface\tpos\n\
        とり\t鳥\t名詞\n\
        ねこ\t猫\t名詞\n";

fn inputs() -> Inputs {
    Inputs {
        id_def: ID_DEF.to_owned(),
        connection: connection(),
        dictionaries: vec![DICTIONARY_A.to_owned(), DICTIONARY_B.to_owned()],
        filter: FILTER.to_owned(),
        aux: AUX.to_owned(),
        segmenter: SEGMENTER.to_owned(),
        boundary: BOUNDARY.to_owned(),
        manual: Some(ManualWords {
            user_pos: USER_POS.to_owned(),
            files: vec![MANUAL.to_owned()],
        }),
        extra_words: None,
        sudachi: None,
        symbols: None,
        emoji: None,
        ranking: None,
    }
}

fn entry<'a>(parts: &'a Parts, reading: &str, surface: &str) -> Vec<&'a PartEntry> {
    parts
        .entries
        .iter()
        .filter(|entry| entry.reading == reading && entry.surface == surface)
        .collect()
}

#[test]
fn words_are_filtered_and_added_as_upstream_builds_them() {
    let (parts, report) = convert(&inputs(), "test").unwrap();
    assert_eq!(report.ids, 10);
    assert_eq!(report.dictionary_lines, 11);
    // 寝子 matches the filter (reading ねこ?, surface 寝.*).
    assert_eq!(report.filtered_out, 1);
    assert!(entry(&parts, "ねこ", "寝子").is_empty());
    // 特別 has ids outside the matrix.
    assert_eq!(report.outside_matrix, 1);
    assert!(entry(&parts, "とくべつ", "特別").is_empty());
    // The sixth field does not keep a word out.
    assert_eq!(report.spelling_corrections, 1);
    assert_eq!(entry(&parts, "みる", "観る").len(), 1);

    // にゃんこ takes the ids of 猫 and its cost minus 5; the second aux
    // row names a word that exists and adds nothing.
    assert_eq!(report.aux_added, 1);
    let added = entry(&parts, "にゃんこ", "にゃんこ");
    assert_eq!((added[0].left, added[0].right, added[0].cost), (5, 5, 1995));
    assert_eq!(entry(&parts, "ねこ", "猫").len(), 1);

    // 鳥 gets the median cost of the nouns with ids (5, 5), filtered or
    // not: 2000, 2600, 4000, 5200 -> 2600. ネコ has ids (5, 6) and does
    // not count. 猫 exists already.
    assert_eq!(report.manual_already_present, 1);
    let bird = entry(&parts, "とり", "鳥");
    assert_eq!((bird[0].left, bird[0].right, bird[0].cost), (5, 5, 2600));
    assert_eq!(report.entries, parts.entries.len());
}

#[test]
fn a_manual_word_needs_a_word_of_its_part_of_speech_for_its_cost() {
    // The made-up data has no word with ids (6, 6) to take a cost from.
    let mut inputs = inputs();
    if let Some(manual) = &mut inputs.manual {
        manual.files[0].push_str("そう\tSoh\t固有名詞\n");
    }
    assert_eq!(
        convert(&inputs, "test").err(),
        Some(MozcError {
            file: InputFile::Manual(0),
            line: 4,
            kind: MozcErrorKind::UnknownPartOfSpeech,
        })
    );
}

#[test]
fn the_matrix_gets_the_boundary_costs_at_the_sentence_edges() {
    let (parts, report) = convert(&inputs(), "test").unwrap();
    assert_eq!((report.prefix_rules, report.suffix_rules), (2, 2));
    let cost = |right: usize, left: usize| parts.connection[right * 10 + left];
    assert_eq!(cost(0, 0), 0, "edge to edge is 0 whatever the file says");
    // After the sentence start: 1000 plus the PREFIX cost of the first
    // matching rule (the case particles 3000; nothing else matches).
    assert_eq!(cost(0, 1), 4000);
    assert_eq!(cost(0, 2), 4000);
    assert_eq!(cost(0, 5), 1000);
    // Before the sentence end: 1000 plus the SUFFIX cost.
    assert_eq!(cost(5, 0), 1300);
    assert_eq!(cost(6, 0), 1300);
    assert_eq!(cost(3, 0), 1000);
    assert_eq!(cost(4, 0), 1000);
    // Everything else is as written.
    assert_eq!(cost(5, 1), 0);
    assert_eq!(cost(1, 3), 100);
    assert_eq!(cost(8, 7), 50);
    assert_eq!(cost(4, 4), 1000);
}

#[test]
fn the_first_matching_segmenter_rule_decides_and_the_edges_always_split() {
    let (parts, report) = convert(&inputs(), "test").unwrap();
    assert_eq!(report.segmenter_rules, 4);
    let starts = |right: usize, left: usize| parts.boundary[right * 10 + left];
    // `* ^助詞 false`: a particle joins the word before it.
    assert!(!starts(5, 1));
    assert!(!starts(3, 2));
    // A particle and a verb: the third rule.
    assert!(starts(1, 3));
    // No specific rule: the default.
    assert!(starts(5, 5));
    // The edges split, also where a rule would join.
    assert!(starts(0, 1));
    assert!(starts(5, 0));
    // Own rule: digits and a counter are joined although the first rule
    // of the file splits them.
    assert_eq!(report.counter_cells_joined, 1);
    assert!(!starts(8, 7));
    assert!(starts(5, 7));
}

#[test]
fn the_converted_dictionary_converts_text() {
    let (parts, report) = convert(&inputs(), "made-up@test").unwrap();
    assert_eq!(
        (report.unknown_id, report.number_id, report.symbol_id),
        (4, 8, 9)
    );
    let compiled = build(parts).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.label(), "made-up@test");
    assert_eq!(dictionary.verify(), Ok(()));
    let engine = Engine::with_dictionary(dictionary);
    let shown = |text: &str| {
        let reading = Reading::untyped(text);
        let segments = engine.convert(&reading, 0..reading.len());
        let texts: Vec<&str> = segments
            .iter()
            .map(|segment| segment.candidates[0].surface.as_str())
            .collect();
        texts.join("|")
    };
    assert_eq!(shown("ねこがいぬをみる"), "猫が|犬を|見る");
    assert_eq!(shown("3にん"), "3人");
    assert_eq!(shown("にゃんこ"), "にゃんこ");
    assert_eq!(shown("とり"), "鳥");
}

#[test]
fn problems_are_reported_by_file_line_and_kind() {
    use MozcErrorKind::*;
    let check = |change: &dyn Fn(&mut Inputs), file: InputFile, line: usize, kind| {
        let mut inputs = inputs();
        change(&mut inputs);
        assert_eq!(
            convert(&inputs, "test").err(),
            Some(MozcError { file, line, kind })
        );
    };
    check(
        &|i| i.id_def = i.id_def.replace("2 助詞", "7 助詞"),
        InputFile::IdDef,
        3,
        BadIdOrder,
    );
    check(
        &|i| i.id_def = i.id_def.replace("3 動詞,自立", "3 CCC,自立"),
        InputFile::IdDef,
        4,
        BadIdOrder,
    );
    check(
        &|i| i.id_def = i.id_def.replace("記号,一般", "記号,特殊"),
        InputFile::IdDef,
        0,
        MissingPartOfSpeech,
    );
    check(
        &|i| i.connection = i.connection.replacen("10\n", "9\n", 1),
        InputFile::Connection,
        1,
        BadMatrixSize,
    );
    check(
        &|i| i.connection.push_str("5\n"),
        InputFile::Connection,
        0,
        BadMatrixSize,
    );
    check(
        &|i| i.connection = i.connection.replacen("777", "x", 1),
        InputFile::Connection,
        2,
        BadNumber,
    );
    check(
        &|i| i.segmenter.push_str("* 動詞 maybe\n"),
        InputFile::Segmenter,
        6,
        BadKeyword,
    );
    check(
        &|i| i.segmenter.push_str("* 動詞{2} true\n"),
        InputFile::Segmenter,
        6,
        BadPattern,
    );
    check(
        &|i| i.segmenter.push_str("* 形容詞 true\n"),
        InputFile::Segmenter,
        6,
        PatternMatchesNothing,
    );
    check(
        &|i| i.boundary.push_str("MIDDLE 名詞 1\n"),
        InputFile::Boundary,
        6,
        BadKeyword,
    );
    check(
        &|i| i.boundary.push_str("PREFIX 名詞 70000\n"),
        InputFile::Boundary,
        6,
        BadNumber,
    );
    check(
        &|i| i.boundary.push_str("PREFIX 名詞,数 32000\n"),
        InputFile::Boundary,
        0,
        CostOutOfRange,
    );
    check(
        &|i| i.dictionaries[1].push_str("あ\t5\t5\t100\n"),
        InputFile::Dictionary(1),
        6,
        FieldCount,
    );
    check(
        &|i| i.dictionaries[0].push_str("あ\t5\t5\t-1\t亜\n"),
        InputFile::Dictionary(0),
        7,
        BadNumber,
    );
    check(
        &|i| i.dictionaries[0].push_str("あ\t0\t5\t1\t亜\n"),
        InputFile::Dictionary(0),
        7,
        WordUsesEdgeId,
    );
    check(
        &|i| i.filter.push_str("あ(\tい\n"),
        InputFile::Filter,
        3,
        BadPattern,
    );
    check(
        &|i| i.aux.push_str("あ\t亜\tない\t無い\t0\n"),
        InputFile::Aux,
        4,
        MissingBaseWord,
    );
    check(
        &|i| i.aux.push_str("あ\t亜\tねこ\t猫\n"),
        InputFile::Aux,
        4,
        FieldCount,
    );
    check(
        &|i| {
            if let Some(manual) = &mut i.manual {
                manual.files[0].push_str("あ\t亜\t形容詞\n");
            }
        },
        InputFile::Manual(0),
        4,
        UnknownPartOfSpeech,
    );
    check(
        &|i| i.symbols = Some("POS\tCHAR\tReading\n記号\t€\n".to_owned()),
        InputFile::Symbols,
        2,
        FieldCount,
    );
    check(
        &|i| i.emoji = Some("# header\n\n1F525\t🔥\n".to_owned()),
        InputFile::Emoji,
        3,
        FieldCount,
    );
    check(
        &|i| {
            i.ranking = Some(RankingInputs {
                pairs: Some("# header\n観る\tみる\t犬\tいぬ\tbefore\n".to_owned()),
                ..RankingInputs::default()
            });
        },
        InputFile::RankingPairs,
        2,
        FieldCount,
    );
    check(
        &|i| {
            i.ranking = Some(RankingInputs {
                pairs: Some("観る\tみる\t犬\tいぬ\tsideways\t1\n".to_owned()),
                ..RankingInputs::default()
            });
        },
        InputFile::RankingPairs,
        1,
        BadKeyword,
    );
    check(
        &|i| {
            i.ranking = Some(RankingInputs {
                pairs: Some("観る\tみる\t犬\tいぬ\tbefore\t4\n".to_owned()),
                ..RankingInputs::default()
            });
        },
        InputFile::RankingPairs,
        1,
        BadNumber,
    );
    check(
        &|i| {
            i.ranking = Some(RankingInputs {
                pairs: Some("\tみる\t犬\tいぬ\tbefore\t1\n".to_owned()),
                ..RankingInputs::default()
            });
        },
        InputFile::RankingPairs,
        1,
        BadText,
    );
    check(
        &|i| {
            i.ranking = Some(RankingInputs {
                preferences: Some("# header\n\n観る\tみる\t0\n".to_owned()),
                ..RankingInputs::default()
            });
        },
        InputFile::RankingPreferences,
        3,
        BadNumber,
    );
    check(
        &|i| {
            i.ranking = Some(RankingInputs {
                preferences: Some("観る\tみる\n".to_owned()),
                ..RankingInputs::default()
            });
        },
        InputFile::RankingPreferences,
        1,
        FieldCount,
    );
}

#[test]
fn leaving_the_manual_words_out() {
    let mut inputs = inputs();
    inputs.manual = None;
    let (parts, report) = convert(&inputs, "test").unwrap();
    assert_eq!(report.manual_added, 0);
    assert!(entry(&parts, "とり", "鳥").is_empty());
    assert_eq!(report.aux_added, 1);
}

#[test]
fn fullwidth_tilde_in_readings_becomes_wave_dash_while_surfaces_stay_unchanged() {
    let mut inputs = inputs();
    // Base dictionary, aux dictionary and manual words all rewrite U+FF5E
    // in readings to U+301C, keeping surfaces as the data wrote them.
    inputs.dictionaries[0].push_str("\u{FF5E}\t9\t9\t1200\t\u{FF5E}\n");
    inputs.dictionaries[0].push_str("ま\u{FF5E}す\t5\t5\t1800\tま\u{FF5E}す\n");
    inputs
        .aux
        .push_str("で\u{FF5E}す\tで\u{FF5E}す\tねこ\t猫\t10\n");
    if let Some(manual) = &mut inputs.manual {
        manual.files[0].push_str("ね\u{FF5E}\tね\u{FF5E}\t名詞\n");
    }
    let (parts, report) = convert(&inputs, "tilde-test").unwrap();
    assert_eq!(report.readings_rewritten, 4);
    assert!(entry(&parts, "\u{FF5E}", "\u{FF5E}").is_empty());
    assert_eq!(entry(&parts, "\u{301C}", "\u{FF5E}").len(), 1);
    assert_eq!(entry(&parts, "ま\u{301C}す", "ま\u{FF5E}す").len(), 1);
    assert_eq!(entry(&parts, "で\u{301C}す", "で\u{FF5E}す").len(), 1);
    assert_eq!(entry(&parts, "ね\u{301C}", "ね\u{FF5E}").len(), 1);

    // Specials and own_rules reflect the provisional constants and rewrite rule.
    assert_eq!(parts.specials.unknown_kana.cost, UNKNOWN_KANA_COST);
    assert_eq!(
        parts.specials.unknown_kana_per_char,
        UNKNOWN_KANA_COST_PER_CHAR
    );
    assert_eq!(
        parts.specials.unknown_kana_max_chars,
        UNKNOWN_KANA_MAX_CHARS
    );
    assert_eq!(parts.specials.number.cost, NUMBER_COST);
    assert_eq!(parts.specials.literal.cost, LITERAL_COST);
    assert_eq!(parts.specials.symbol.cost, SYMBOL_COST);
    assert_eq!(parts.specials.path_cost_margin, PATH_COST_MARGIN);
    let rules = own_rules();
    assert!(rules.contains("U+FF5E in a reading is written as U+301C"));
    assert!(rules.contains(&format!(
        "cost {UNKNOWN_KANA_COST} + {UNKNOWN_KANA_COST_PER_CHAR} per character"
    )));
    assert!(rules.contains(&format!("at most {UNKNOWN_KANA_MAX_CHARS} characters")));

    // Converting a typed `~` reading (U+301C) finds the rewritten entry.
    let compiled = build(parts).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dictionary);
    let reading = Reading::untyped("\u{301C}");
    let segments = engine.convert(&reading, 0..reading.len());
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].candidates[0].surface, "\u{FF5E}");
    // Reconversion reads the U+FF5E surface back to U+301C.
    assert_eq!(engine.reading_of("\u{FF5E}").as_deref(), Some("\u{301C}"));
}

#[test]
fn emoji_data_filters_readings_assigns_symbol_id_and_orders_non_zwj_before_zwj() {
    let mut inputs = inputs();
    // Synthetic TSV: ZWJ entry deliberately precedes non-ZWJ for `ねこ` and
    // `ほのお` so candidate ordering proves cost separation rather than file order.
    inputs.emoji = Some(
        "# comment\n\
             \n\
             23 FE0F 20E3\t#️⃣\t# 0 ０ Cまーく ！ あ\u{FF5E} ネコ しゃーぷ\tNAME\n\
             0000\t   \tねこ\tEMPTY_SURFACE\n\
             1F408 200D 2B1B\t🐈\u{200D}⬛\t ねこ  にゃー \tZWJ_CAT\n\
             1F431\t🐱\tねこ ぁゖゝゞー\tCAT\n\
             2764 FE0F 200D 1F525\t❤\u{FE0F}\u{200D}🔥\tほのお\tZWJ_FIRE\n\
             1F525\t🔥\tほのお\tFIRE\n"
            .to_owned(),
    );
    let (parts, report) = convert(&inputs, "emoji-test").unwrap();
    assert_eq!(report.emoji_added, 7);
    assert_eq!(report.emoji_readings_skipped, 7);
    // Skipped U+FF5E emoji tokens must not inflate readings_rewritten.
    assert_eq!(report.readings_rewritten, 0);
    assert_eq!(report.entries, parts.entries.len());

    // Symbol id (9) and non-ZWJ vs ZWJ costs.
    let cat = entry(&parts, "ねこ", "🐱");
    assert_eq!(cat.len(), 1);
    assert_eq!((cat[0].left, cat[0].right, cat[0].cost), (9, 9, EMOJI_COST));
    let zwj_cat = entry(&parts, "ねこ", "🐈\u{200D}⬛");
    assert_eq!(zwj_cat.len(), 1);
    assert_eq!(
        (zwj_cat[0].left, zwj_cat[0].right, zwj_cat[0].cost),
        (9, 9, EMOJI_ZWJ_COST)
    );
    assert_eq!(entry(&parts, "ぁゖゝゞー", "🐱").len(), 1);
    assert_eq!(entry(&parts, "しゃーぷ", "#️⃣").len(), 1);
    // Non-hiragana / symbol / ASCII-mixed readings are dropped.
    for rejected in ["#", "0", "０", "Cまーく", "！", "あ\u{301C}", "ネコ"] {
        assert!(
            entry(&parts, rejected, "#️⃣").is_empty(),
            "rejected reading {rejected} must not be added"
        );
    }

    let rules = own_rules();
    assert!(rules.contains(&format!("cost {EMOJI_COST} (ZWJ {EMOJI_ZWJ_COST})")));

    let compiled = build(parts).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.verify(), Ok(()));
    let engine = Engine::with_dictionary(dictionary);

    // Normal word stays #1; exact-reading lookup offers non-ZWJ before ZWJ.
    let reading = Reading::untyped("ねこ");
    let segments = engine.convert(&reading, 0..reading.len());
    assert_eq!(segments.len(), 1);
    let surfaces: Vec<&str> = segments[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(surfaces[0], "猫");
    let cat_pos = surfaces.iter().position(|&s| s == "🐱").unwrap();
    let zwj_pos = surfaces.iter().position(|&s| s == "🐈\u{200D}⬛").unwrap();
    assert!(cat_pos < zwj_pos, "{surfaces:?}");

    // Reading absent from base dictionary keeps hiragana #1, with non-ZWJ before ZWJ.
    let reading = Reading::untyped("ほのお");
    let segments = engine.convert(&reading, 0..reading.len());
    assert_eq!(segments.len(), 1);
    let surfaces: Vec<&str> = segments[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(surfaces[0], "ほのお");
    let fire_pos = surfaces.iter().position(|&s| s == "🔥").unwrap();
    let zwj_fire_pos = surfaces
        .iter()
        .position(|&s| s == "❤\u{FE0F}\u{200D}🔥")
        .unwrap();
    assert!(fire_pos < zwj_fire_pos, "{surfaces:?}");

    // Sentence conversion stays intact without emoji intrusion.
    let reading = Reading::untyped("ねこがいぬをみる");
    let segments = engine.convert(&reading, 0..reading.len());
    let shown: Vec<&str> = segments
        .iter()
        .map(|s| s.candidates[0].surface.as_str())
        .collect();
    assert_eq!(shown, vec!["猫が", "犬を", "見る"]);
}

#[test]
fn leaving_emoji_out_adds_no_emoji_entries() {
    let inputs = inputs();
    assert!(inputs.emoji.is_none());
    let (_, report) = convert(&inputs, "no-emoji").unwrap();
    assert_eq!(report.emoji_added, 0);
    assert_eq!(report.emoji_readings_skipped, 0);
}

#[test]
fn ranking_tsvs_compile_into_v2_section_and_drive_pair_ranker() {
    let mut inputs = inputs();
    // In DICTIONARY_A: 見る costs 1500, 観る costs 1800 (gap 300).
    // Pair (観る, 犬, before, weight 1) with B=800 lifts 観る ahead of 見る for ねこがいぬをみる.
    inputs.ranking = Some(RankingInputs {
        config: RankingConfig::default(),
        pairs: Some(
            "# target_surface\ttarget_reading\tcue_surface\tcue_reading\tposition\tweight\tgroup\n\
                 観る\tみる\t犬\tいぬ\tbefore\t1\tsynthetic\n"
                .to_owned(),
        ),
        preferences: Some(
            "# surface\treading\tweight\tnote\n\
                 猫\tねこ\t1\tsynthetic\n"
                .to_owned(),
        ),
    });
    let (parts, report) = convert(&inputs, "ranked@test").unwrap();
    assert_eq!(report.ranking_pair_rows, 1);
    assert_eq!(report.ranking_pref_rows, 1);

    let compiled = build(parts).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.format_version(), 2);
    assert!(dictionary.has_ranking());
    assert_eq!(dictionary.verify(), Ok(()));
    let info = dictionary.ranking_info().unwrap();
    assert_eq!(info.version, 2);
    assert_eq!(info.word_count, 3);
    assert_eq!(info.pair_count, 1);
    assert_eq!(info.pos_class_count, 10);
    assert_eq!(info.config, RankingConfig::default());

    let engine = Engine::with_dictionary(dictionary);
    let reading = Reading::untyped("ねこがいぬをみる");
    let shown: Vec<String> = engine
        .convert(&reading, 0..reading.len())
        .into_iter()
        .map(|s| s.candidates[0].surface.clone())
        .collect();
    assert_eq!(shown, vec!["猫が", "犬を", "観る"]);

    let rules = own_rules_with_ranking(Some(RankingConfig::default()));
    assert!(rules.contains("soh from-mozc rules 15"));
    assert!(rules.contains("rerank_n=30, pair_bonus=800, pref_bonus=50, window=3"));
    assert!(rules.contains("morphosyntax=true"));
}

#[test]
fn classify_pos_feature_covers_all_morphosyntax_and_nominal_classes() {
    assert_eq!(classify_pos_feature("BOS/EOS,*,*,*,*,*,*"), POS_OTHER);
    assert_eq!(classify_pos_feature("名詞,一般,*,*,*,*,*"), POS_NOMINAL);
    assert_eq!(classify_pos_feature("名詞,サ変接続,*,*,*,*,*"), POS_NOMINAL);
    assert_eq!(
        classify_pos_feature("名詞,形容動詞語幹,*,*,*,*,*"),
        POS_NOMINAL
    );
    assert_eq!(
        classify_pos_feature("名詞,非自立,副詞可能,*,*,*,外"),
        POS_NOMINAL
    );
    assert_eq!(classify_pos_feature("名詞,接尾,一般,*,*,*,*"), POS_OTHER);
    assert_eq!(
        classify_pos_feature("名詞,固有名詞,一般,*,*,*,*"),
        POS_PROPER_NOUN
    );
    assert_eq!(
        classify_pos_feature("名詞,数,アラビア数字,*,*,*,*"),
        POS_OTHER
    );
    assert_eq!(classify_pos_feature("接頭詞,名詞接続,*,*,*,*,*"), POS_OTHER);
    assert_eq!(
        classify_pos_feature("動詞,自立,*,*,五段・カ行イ音便,基本形,*"),
        POS_VERB
    );
    assert_eq!(
        classify_pos_feature("動詞,非自立,*,*,一段,連用形,いる"),
        POS_VERB_HOJO
    );
    for base in ["てる", "ちゃう", "じゃう", "とく", "どく", "てく"] {
        let feat = format!("動詞,非自立,*,*,一段,基本形,{base}");
        assert_eq!(
            classify_pos_feature(&feat),
            POS_VERB_HOJO_CONTRACTED,
            "{base}"
        );
    }
    for base in ["くださる", "いただく"] {
        let feat = format!("動詞,非自立,*,*,五段,連用形,{base}");
        assert_eq!(classify_pos_feature(&feat), POS_VERB_HOJO_POLITE, "{base}");
    }
    assert_eq!(
        classify_pos_feature("形容詞,自立,*,*,形容詞・イ段,基本形,*"),
        POS_ADJ
    );
    assert_eq!(
        classify_pos_feature("形容詞,自立,*,*,形容詞・イ段,ガル接続,*"),
        POS_ADJ_GARU
    );
    assert_eq!(
        classify_pos_feature("助動詞,*,*,*,特殊・ダ,連用形,だ"),
        POS_AUX
    );
    assert_eq!(
        classify_pos_feature("助詞,接続助詞,*,*,*,*,て"),
        POS_PART_CONJ
    );
    assert_eq!(
        classify_pos_feature("助詞,終助詞,*,*,*,*,よ"),
        POS_PART_FINAL
    );
    for p2 in ["格助詞", "係助詞", "副助詞"] {
        let feat = format!("助詞,{p2},*,*,*,*,*");
        assert_eq!(classify_pos_feature(&feat), POS_PART_CASE_TOPIC, "{p2}");
    }
    assert_eq!(classify_pos_feature("助詞,連体化,*,*,*,*,の"), POS_OTHER);
    assert_eq!(classify_pos_feature("記号,一般,*,*,*,*,*"), POS_SYMBOL);
}

#[test]
fn ranking_tsvs_skip_uncommented_header_row_after_leading_comments() {
    let mut inputs = inputs();
    inputs.ranking = Some(RankingInputs {
            config: RankingConfig::default(),
            pairs: Some(
                "# Synthetic word pairs\n\
                 # Leading comment 2\n\
                 # Leading comment 3\n\
                 target_surface\ttarget_reading\tcue_surface\tcue_reading\tposition\tweight\tgroup\n\
                 観る\tみる\t犬\tいぬ\tbefore\t2\tsynthetic\n"
                    .to_owned(),
            ),
            preferences: Some(
                "# Synthetic word preferences\n\
                 # Leading comment 2\n\
                 # Leading comment 3\n\
                 \n\
                 surface\treading\tweight\tnote\n\
                 猫\tねこ\t1\tsynthetic\n"
                    .to_owned(),
            ),
        });
    let (parts, report) = convert(&inputs, "header@test").unwrap();
    assert_eq!(report.ranking_pair_rows, 1);
    assert_eq!(report.ranking_pref_rows, 1);
    let compiled = build(parts).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.verify(), Ok(()));
    assert_eq!(dictionary.ranking_info().unwrap().pair_count, 1);

    // A stray header row after data rows is still rejected with its line number.
    let mut bad = inputs.clone();
    if let Some(ranking) = &mut bad.ranking {
        ranking.pairs.as_mut().unwrap().push_str(
            "target_surface\ttarget_reading\tcue_surface\tcue_reading\tposition\tweight\n",
        );
    }
    assert_eq!(
        convert(&bad, "header-bad").err(),
        Some(MozcError {
            file: InputFile::RankingPairs,
            line: 6,
            kind: MozcErrorKind::BadKeyword,
        })
    );
}

#[test]
fn extra_words_supports_median_and_explicit_costs_and_rejects_bad_cost() {
    let mut inp = inputs();
    let user_pos = inp.manual.as_ref().unwrap().user_pos.clone();
    inp.extra_words = Some(ManualWords {
        user_pos: user_pos.clone(),
        files: vec!["# Soh supplement test\n\
                 みたつ\t未達\t名詞\t5200\n\
                 ぬけもれ\t抜け漏れ\t名詞\n\
                 みたつ\t未達\t名詞\t5200\n"
            .to_owned()],
    });
    let (parts, report) = convert(&inp, "extra@test").unwrap();
    assert_eq!(report.extra_words_added, 2);
    assert_eq!(report.extra_words_already_present, 1);

    let compiled = build(parts).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.verify(), Ok(()));
    let view = dictionary.view();
    let key = view
        .find(soh_core::dict::IndexKind::Reading, "みたつ")
        .unwrap();
    let mut found_cost = None;
    view.for_each_entry(soh_core::dict::IndexKind::Reading, key, &mut |e| {
        if view.entry_surface(e) == "未達" {
            found_cost = Some(view.entry_class(e).unwrap().cost);
        }
    });
    assert_eq!(found_cost, Some(5200));

    // Negative explicit cost is rejected with InputFile::ExtraWords.
    let mut bad = inputs();
    bad.extra_words = Some(ManualWords {
        user_pos,
        files: vec!["みたつ\t未達\t名詞\t-1\n".to_owned()],
    });
    assert_eq!(
        convert(&bad, "extra@bad").err(),
        Some(MozcError {
            file: InputFile::ExtraWords(0),
            line: 1,
            kind: MozcErrorKind::BadNumber,
        })
    );
}

#[test]
fn adnominal_to_productive_noun_prefix_normalizes_sparsity_penalty() {
    // Features in strictly sorted UTF-8 byte order (matching Mozc id.def).
    let id_def = "\
0 BOS/EOS,*,*,*,*,*,*
1 助詞,係助詞,*,*,*,*,は
2 助詞,格助詞,一般,*,*,*,が
3 名詞,サ変接続,*,*,*,*,*
4 名詞,一般,*,*,*,*,*
5 名詞,数,アラビア数字,*,*,*,*
6 名詞,非自立,副詞可能,*,*,*,日
7 接頭詞,名詞接続,*,*,*,*,各
8 接頭詞,名詞接続,*,*,*,*,非
9 記号,一般,*,*,*,*,*
10 連体詞,*,*,*,*,*,この
";
    let ids = 11usize;
    let mut matrix = vec![1000i16; ids * ids];
    // Normal noun attraction from この (10 -> 4): 343
    matrix[10 * ids + 4] = 343;
    // Particle offsets for 非 (8) vs 名詞一般 (4):
    // は (1): 4238 - 920 = +3318; が (2): 4632 - 1183 = +3449 -> avg = +3383
    matrix[ids + 4] = 920;
    matrix[ids + 8] = 4238;
    matrix[2 * ids + 4] = 1183;
    matrix[2 * ids + 8] = 4632;
    // Particle offsets for determiner prefix 各 (7): must NOT be normalized.
    matrix[ids + 7] = 3663;
    matrix[2 * ids + 7] = 4404;
    // Sparse Mozc penalties after この (10):
    matrix[10 * ids + 8] = 4781; // excessive (+1055 over 343 + 3383 = 3726)
    matrix[10 * ids + 7] = 5361; // determiner prefix — stays 5361
                                 // Competing path この -> 日 (6) -> 効率 (4):
    matrix[10 * ids + 6] = 2077;
    matrix[6 * ids + 4] = 1847;

    let mut conn_text = format!("{ids}\n");
    for c in &matrix {
        conn_text.push_str(&format!("{c}\n"));
    }
    let dict_text = "\
この\t10\t10\t0\tこの
ひこうりつてき\t8\t4\t4385\t非効率的
ひ\t6\t6\t20\t日
こうりつてき\t4\t4\t4285\t効率的
";
    let inp = Inputs {
        id_def: id_def.to_owned(),
        connection: conn_text,
        dictionaries: vec![dict_text.to_owned()],
        filter: String::new(),
        aux: String::new(),
        segmenter: "BOS/EOS *\ttrue\n* BOS/EOS\ttrue\n".to_owned(),
        boundary: String::new(),
        manual: None,
        extra_words: None,
        sudachi: None,
        symbols: None,
        emoji: None,
        ranking: None,
    };

    let (parts, report) = convert(&inp, "prefix-norm@test").unwrap();
    assert_eq!(report.adnominal_prefix_cells_normalized, 1);
    // `この -> 非` is capped at `343 + (3318 + 3449) / 2 = 3726`.
    assert_eq!(parts.connection[10 * ids + 8], 3726);
    // Determiner prefix `この -> 各` is intentionally untouched.
    assert_eq!(parts.connection[10 * ids + 7], 5361);

    let compiled = build(parts).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dictionary);

    // `この非効率的` now beats `この日効率的`, while `この日` stays intact.
    let r1 = Reading::untyped("このひこうりつてき");
    let s1: String = engine
        .convert(&r1, 0..r1.len())
        .into_iter()
        .map(|seg| seg.candidates[0].surface.clone())
        .collect();
    assert_eq!(s1, "この非効率的");

    let r2 = Reading::untyped("このひ");
    let s2: String = engine
        .convert(&r2, 0..r2.len())
        .into_iter()
        .map(|seg| seg.candidates[0].surface.clone())
        .collect();
    assert_eq!(s2, "この日");
}

#[test]
fn hen_suffix_cost_offset_calibrates_only_suffix_general_hen() {
    let id_def = "\
0 BOS/EOS,*,*,*,*,*,*
1 名詞,サ変接続,*,*,*,*,*
2 名詞,一般,*,*,*,*,*
3 名詞,接尾,一般,*,*,*,*
4 名詞,数,アラビア数字,*,*,*,*
5 記号,一般,*,*,*,*,*
";
    let ids = 6usize;
    let mut conn_text = format!("{ids}\n");
    for _ in 0..(ids * ids) {
        conn_text.push_str("1000\n");
    }
    let dict_text = "\
へん\t3\t3\t2786\t編
へん\t2\t2\t5544\t編
へん\t3\t3\t4098\t片
";
    let inp = Inputs {
        id_def: id_def.to_owned(),
        connection: conn_text,
        dictionaries: vec![dict_text.to_owned()],
        filter: String::new(),
        aux: String::new(),
        segmenter: "BOS/EOS *\ttrue\n* BOS/EOS\ttrue\n".to_owned(),
        boundary: String::new(),
        manual: None,
        extra_words: None,
        sudachi: None,
        symbols: None,
        emoji: None,
        ranking: None,
    };
    let (parts, _) = convert(&inp, "hen-offset@test").unwrap();
    let cost_of = |left: u16, surf: &str| {
        parts
            .entries
            .iter()
            .find(|e| e.left == left && e.surface == surf)
            .map(|e| e.cost)
    };
    assert_eq!(cost_of(3, "編"), Some(2786 + HEN_SUFFIX_COST_OFFSET as i16));
    assert_eq!(cost_of(2, "編"), Some(5544));
    assert_eq!(cost_of(3, "片"), Some(4098));
}

#[test]
fn v033_ninatte_heiki_and_fullwidth_punct_calibrations() {
    let id_def = "\
0 BOS/EOS,*,*,*,*,*,*
1 動詞,自立,*,*,五段・ワ行促音便,連用タ接続,*
2 名詞,サ変接続,*,*,*,*,*
3 名詞,一般,*,*,*,*,*
4 名詞,一般,*,*,*,*,気
5 名詞,形容動詞語幹,*,*,*,*,*
6 名詞,接尾,サ変接続,*,*,*,化
7 名詞,数,アラビア数字,*,*,*,*
8 名詞,非自立,一般,*,*,*,せい
9 名詞,非自立,副詞可能,*,*,*,外
10 接頭詞,名詞接続,*,*,*,*,再
11 記号,一般,*,*,*,*,*
12 記号,句点,*,*,*,*,!
13 記号,句点,*,*,*,*,?
14 記号,括弧閉,*,*,*,*,*
15 記号,括弧開,*,*,*,*,*
";
    let ids = 16usize;
    let mut conn_text = format!("{ids}\n");
    for _ in 0..(ids * ids) {
        conn_text.push_str("1000\n");
    }
    let dict_text = "\
になっ\t1\t1\t2600\t担っ
になっ\t1\t1\t4577\tになっ
へいき\t5\t5\t4277\t平気
へいき\t3\t3\t5097\t平気
へいき\t3\t3\t4751\t兵器
きのせい\t4\t8\t5599\t気のせい
きのせい\t4\t3\t3964\t気の所為
ほか\t9\t9\t20\t外
ほか\t3\t3\t5814\t外
そと\t3\t3\t4212\t外
さいしんか\t3\t6\t7764\t最新化
さいしんか\t10\t2\t5274\t再進化
!\t12\t12\t0\t!
?\t13\t13\t0\t?
)\t14\t14\t504\t)
(\t15\t15\t492\t(
";
    let inp = Inputs {
        id_def: id_def.to_owned(),
        connection: conn_text,
        dictionaries: vec![dict_text.to_owned()],
        filter: String::new(),
        aux: String::new(),
        segmenter: "BOS/EOS *\ttrue\n* BOS/EOS\ttrue\n".to_owned(),
        boundary: String::new(),
        manual: None,
        extra_words: None,
        sudachi: None,
        symbols: None,
        emoji: None,
        ranking: None,
    };
    let (parts, report) = convert(&inp, "v033-cal@test").unwrap();
    assert_eq!(report.fullwidth_punct_mirrored, 2);
    let cost_of = |reading: &str, left: u16, surf: &str| {
        parts
            .entries
            .iter()
            .find(|e| e.reading == reading && e.left == left && e.surface == surf)
            .map(|e| e.cost)
    };
    assert_eq!(
        cost_of("になっ", 1, "担っ"),
        Some(2600 + NINATTE_VERB_COST_OFFSET as i16)
    );
    assert_eq!(cost_of("になっ", 1, "になっ"), Some(4577));
    assert_eq!(
        cost_of("へいき", 5, "平気"),
        Some(4277 + HEIKI_NA_ADJ_COST_OFFSET as i16)
    );
    // General-noun `平気` and `兵器` remain untouched.
    assert_eq!(cost_of("へいき", 3, "平気"), Some(5097));
    assert_eq!(cost_of("へいき", 3, "兵器"), Some(4751));
    assert_eq!(
        cost_of("きのせい", 4, "気のせい"),
        Some(5599 + KINOSEI_IDIOM_COST_OFFSET as i16)
    );
    assert_eq!(cost_of("きのせい", 4, "気の所為"), Some(3964));
    assert_eq!(
        cost_of("ほか", 9, "外"),
        Some(20 + HOKA_GAI_DEPENDENT_COST_OFFSET as i16)
    );
    assert_eq!(cost_of("ほか", 3, "外"), Some(5814));
    assert_eq!(cost_of("そと", 3, "外"), Some(4212));
    assert_eq!(
        cost_of("さいしんか", 3, "最新化"),
        Some(7764 + SAISHINKA_VERBAL_NOUN_COST_OFFSET as i16)
    );
    // `再進化` remains completely untouched.
    assert_eq!(cost_of("さいしんか", 10, "再進化"), Some(5274));
    // Fullwidth closing punctuation mirrored with exact POS and cost;
    // parentheses are intentionally left unmirrored.
    assert_eq!(cost_of("！", 12, "！"), Some(0));
    assert_eq!(cost_of("？", 13, "？"), Some(0));
    assert_eq!(cost_of("）", 14, "）"), None);
    assert_eq!(cost_of("（", 15, "（"), None);
}

#[test]
fn calibrate_connection_rules_and_hiragana_kyou_pos_alignment() {
    let id_def = "\
0 BOS/EOS,*,*,*,*,*,*
1 助動詞,*,*,*,特殊・ダ,体言接続,だ
2 助詞,係助詞,*,*,*,*,は
3 助詞,連体化,*,*,*,*,の
4 動詞,自立,*,*,五段動詞,連用形,*
5 名詞,サ変接続,*,*,*,*,*
6 名詞,一般,*,*,*,*,*
7 名詞,副詞可能,*,*,*,*,*
8 名詞,副詞可能,*,*,*,*,今日
9 名詞,接尾,一般,*,*,*,*
10 名詞,接尾,一般,*,*,*,人
11 名詞,接尾,助数詞,*,*,*,*
12 名詞,接尾,助数詞,*,*,*,回
13 名詞,数,アラビア数字,*,*,*,*
14 形容詞,自立,*,*,形容詞・イ段,基本形,*
15 接頭詞,名詞接続,*,*,*,*,お
16 接頭詞,名詞接続,*,*,*,*,両
17 記号,一般,*,*,*,*,*
18 連体詞,*,*,*,*,*,*
";
    let ids = 19usize;
    let mut grid = vec![1000i16; ids * ids];
    // BOS -> 名詞,サ変接続 (5) = 1200; BOS -> 名詞,一般 (6) = 1000 (+200);
    // BOS -> 名詞,副詞可能 (7) = 2176; BOS -> 今日 (8) = 4229 (+2053).
    grid[5] = 1200;
    grid[6] = 1000;
    grid[7] = 2176;
    grid[8] = 4229;
    // 連体詞 (18) -> 名詞,一般 (6) = 343, -> 名詞,サ変接続 (5) = 2600 (capped to 343 + 200 = 543);
    // 連体詞 (18) / 連体化 の (3) / 体言接続 だ (1) -> 今日 (8) capped at min(->adv + 2053, ->noun + 3229).
    grid[18 * ids + 6] = 343;
    grid[18 * ids + 5] = 2600;
    grid[18 * ids + 7] = 1698;
    grid[18 * ids + 8] = 6021;
    grid[3 * ids + 6] = 401;
    grid[3 * ids + 7] = 1854;
    grid[3 * ids + 8] = 4836;
    grid[ids + 6] = 452;
    grid[ids + 7] = 2499;
    grid[ids + 8] = 5278;
    // 名詞,副詞可能 (7) -> 今日 (8) = 5268 gently capped to 2096 + 2053 + 700 = 4849;
    // 助数詞,* (11) -> 今日 (8) = 5281 gently capped to 1487 + 2053 + 1450 = 4990;
    // discrete counters 人 (10) / 回 (12) -> 今日 (8) capped at +700 over BOS offset.
    grid[7 * ids + 7] = 2096;
    grid[7 * ids + 8] = 5268;
    grid[10 * ids + 7] = 3078;
    grid[10 * ids + 8] = 6134;
    grid[11 * ids + 7] = 1487;
    grid[11 * ids + 8] = 5281;
    grid[12 * ids + 7] = 2382;
    grid[12 * ids + 8] = 5404;
    // 名詞,一般 (6) -> 動詞 (4) = 3000, -> 形容詞 (14) = 3100, -> 助詞 (2) = 500.
    grid[6 * ids + 4] = 3000;
    grid[6 * ids + 14] = 3100;
    grid[6 * ids + 2] = 500;
    for r in [15usize, 16usize] {
        grid[r * ids + 4] = 900;
        grid[r * ids + 14] = 950;
        grid[r * ids + 2] = 400;
    }
    let mut conn_text = format!("{ids}\n");
    for c in &grid {
        conn_text.push_str(&format!("{c}\n"));
    }
    let dict_text = "\
きょう\t7\t7\t3464\tきょう
きょう\t8\t8\t121\t今日
きょう\t6\t6\t4844\t教
きょう\t9\t9\t4247\t教
おしえ\t6\t6\t5290\t教
すうじかん\t6\t6\t4963\t数時間
";
    let inp = Inputs {
        id_def: id_def.to_owned(),
        connection: conn_text,
        dictionaries: vec![dict_text.to_owned()],
        filter: String::new(),
        aux: String::new(),
        segmenter: "BOS/EOS *\ttrue\n* BOS/EOS\ttrue\n* *\ttrue\n".to_owned(),
        boundary: String::new(),
        manual: None,
        extra_words: None,
        sudachi: None,
        symbols: None,
        emoji: None,
        ranking: None,
    };
    let (parts, _) = convert(&inp, "cal-conn@test").unwrap();
    let conn = |r: usize, l: usize| parts.connection[r * ids + l];
    assert_eq!(
        conn(18, 5),
        343 + 200,
        "連体詞 -> 名詞,サ変接続 capped by BOS offset"
    );
    assert_eq!(
        conn(18, 8),
        343 + (4229 - 1000),
        "連体詞 -> 今日 capped by BOS offset over 名詞,一般"
    );
    assert_eq!(
        conn(3, 8),
        401 + (4229 - 1000),
        "助詞,連体化,の -> 今日 capped by BOS offset over 名詞,一般"
    );
    assert_eq!(
        conn(1, 8),
        452 + (4229 - 1000),
        "助動詞,体言接続,だ -> 今日 capped by BOS offset over 名詞,一般"
    );
    assert_eq!(
        conn(7, 8),
        4849,
        "名詞,副詞可能 -> 今日 gently capped preserving 半分強"
    );
    assert_eq!(
        conn(11, 8),
        4990,
        "助数詞 -> 今日 gently capped preserving 1時間強"
    );
    assert_eq!(
        conn(12, 8),
        2382 + 2053 + 700,
        "discrete counter 回 -> 今日 capped at +700 over BOS offset"
    );
    assert_eq!(
        conn(10, 8),
        3078 + 2053 + 700,
        "person counter 人 -> 今日 capped at +700 over BOS offset"
    );
    let floor_off = NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET as i16;
    assert_eq!(conn(16, 4), 3000 + floor_off);
    assert_eq!(conn(16, 14), 3100 + floor_off);
    assert_eq!(conn(16, 2), 500 + floor_off);
    // Honorific `お` exempt on predicates (動詞/形容詞) while floored before particles (助詞).
    assert_eq!(conn(15, 4), 900);
    assert_eq!(conn(15, 14), 950);
    assert_eq!(conn(15, 2), 500 + floor_off);
    // Hiragana `きょう` aligned to `(8, 8)` preserving exact BOS energy `2176 + 3464 == 4229 + 1411`.
    let hira_kyou = parts
        .entries
        .iter()
        .find(|e| e.reading == "きょう" && e.surface == "きょう")
        .unwrap();
    assert_eq!(
        (hira_kyou.left, hira_kyou.right, hira_kyou.cost),
        (8, 8, 1411)
    );
    // `教` entries keep exact upstream costs (not altered or banned).
    let kyou_noun = parts
        .entries
        .iter()
        .find(|e| e.reading == "きょう" && e.surface == "教" && e.left == 6)
        .unwrap();
    assert_eq!(kyou_noun.cost, 4844);
    let kyou_suffix = parts
        .entries
        .iter()
        .find(|e| e.reading == "きょう" && e.surface == "教" && e.left == 9)
        .unwrap();
    assert_eq!(kyou_suffix.cost, 4247);
    let suujikan = parts
        .entries
        .iter()
        .find(|e| e.reading == "すうじかん" && e.surface == "数時間")
        .unwrap();
    assert_eq!(suujikan.cost, 4963 + SUUJIKAN_NOUN_COST_OFFSET as i16);
}

#[test]
fn sudachi_1kanji_nominal_calibration_covers_dependent_nouns_and_bound_suffix_bos() {
    let features = [
        "BOS/EOS,*,*,*,*,*,*",
        "名詞,一般,*,*,*,*,*",
        "名詞,非自立,副詞可能,*,*,*,中",
        "名詞,接尾,副詞可能,*,*,*,中",
        "名詞,接尾,一般,*,*,*,者",
        "名詞,接尾,一般,*,*,*,人",
        "名詞,接尾,一般,*,*,*,点",
    ];
    let mut standalone = HashMap::new();
    standalone.insert(('中', "なか".to_owned()), 4_900);
    standalone.insert(('人', "ひと".to_owned()), 4_200);
    standalone.insert(('者', "もの".to_owned()), 6_100);
    standalone.insert(('点', "てん".to_owned()), 5_000);

    let mut lead_kanji_stats = crate::sudachi::SudachiLeadKanjiStats::default();
    lead_kanji_stats
        .affix_min
        .insert(('中', "じゅう".to_owned()), 8_277);
    lead_kanji_stats
        .affix_min
        .insert(('人', "にん".to_owned()), 7_264);
    lead_kanji_stats
        .affix_min
        .insert(('者', "しゃ".to_owned()), 5_600);
    lead_kanji_stats
        .affix_min
        .insert(('点', "てん".to_owned()), 5_500);

    let sudachi = SudachiInputs {
        user_pos: String::new(),
        batches: Vec::new(),
        single_kanji_standalone: standalone,
        single_kanji_any: HashMap::new(),
        lead_kanji_stats,
    };
    let mut entries = vec![
        PartEntry {
            reading: "なか".into(),
            surface: "中".into(),
            left: 1,
            right: 1,
            cost: 4_161,
        },
        PartEntry {
            reading: "じゅう".into(),
            surface: "中".into(),
            left: 1,
            right: 1,
            cost: 4_517,
        },
        PartEntry {
            reading: "なか".into(),
            surface: "中".into(),
            left: 2,
            right: 2,
            cost: 360,
        },
        PartEntry {
            reading: "じゅう".into(),
            surface: "中".into(),
            left: 2,
            right: 2,
            cost: 717,
        },
        PartEntry {
            reading: "じゅう".into(),
            surface: "中".into(),
            left: 3,
            right: 3,
            cost: 717,
        },
        PartEntry {
            reading: "しゃ".into(),
            surface: "者".into(),
            left: 4,
            right: 4,
            cost: 348,
        },
        PartEntry {
            reading: "もの".into(),
            surface: "者".into(),
            left: 4,
            right: 4,
            cost: 344,
        },
        PartEntry {
            reading: "もの".into(),
            surface: "者".into(),
            left: 1,
            right: 1,
            cost: 3_911,
        },
        PartEntry {
            reading: "ひと".into(),
            surface: "人".into(),
            left: 1,
            right: 1,
            cost: 2_574,
        },
        PartEntry {
            reading: "にん".into(),
            surface: "人".into(),
            left: 1,
            right: 1,
            cost: 2_813,
        },
        PartEntry {
            reading: "にん".into(),
            surface: "人".into(),
            left: 5,
            right: 5,
            cost: 649,
        },
        PartEntry {
            reading: "ひと".into(),
            surface: "人".into(),
            left: 5,
            right: 5,
            cost: 411,
        },
        PartEntry {
            reading: "てん".into(),
            surface: "点".into(),
            left: 1,
            right: 1,
            cost: 3_710,
        },
        PartEntry {
            reading: "てん".into(),
            surface: "点".into(),
            left: 6,
            right: 6,
            cost: 8,
        },
    ];
    let mut connection = vec![0, 1_067, 3_845, 4_810, 4_378, 5_227, 5_596];
    let mut report = Report::default();
    calibrate_sudachi_1kanji_general_noun_costs(
        Some(&sudachi),
        Some(1),
        &mut entries,
        &mut connection,
        &features,
        &mut report,
    );
    assert_eq!(report.sudachi_1kanji_general_nouns_calibrated, 3);
    // Both `1851` (1) and dependent `POS_NOMINAL` (2) `中[じゅう]` are calibrated (+4600),
    // while `中[なか]` (1, 2) and post-noun suffix `名詞,接尾` (3) `中[じゅう]` keep unigram cost.
    assert_eq!(entries[0].cost, 4_161);
    assert_eq!(entries[1].cost, 9_117);
    assert_eq!(entries[2].cost, 360);
    assert_eq!(entries[3].cost, 5_317);
    assert_eq!(entries[4].cost, 717);
    assert_eq!(entries[9].cost, 7_413);
    // Bound lexicalized suffixes `中` (3), `者` (4), and `人` (5) receive BOS floor 6500,
    // while primary-attested `点` (6) stays untouched.
    assert_eq!(connection[3], 6_500);
    assert_eq!(connection[4], 6_500);
    assert_eq!(connection[5], 6_500);
    assert_eq!(connection[6], 5_596);
}
