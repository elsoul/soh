use super::*;

struct Fixed(Vec<(&'static str, CandidateSource, i64)>);

impl CandidateGenerator for Fixed {
    fn generate(
        &self,
        _dictionary: &Dictionary,
        _request: &SegmentRequest<'_>,
        out: &mut Vec<Candidate>,
    ) {
        for &(surface, source, cost) in &self.0 {
            out.push(Candidate {
                cost,
                ..Candidate::form(surface.to_owned(), source)
            });
        }
    }
}

struct FixedOrder(Vec<usize>);

impl Ranker for FixedOrder {
    fn rank(&self, _request: &SegmentRequest<'_>, _candidates: &[Candidate]) -> Vec<usize> {
        self.0.clone()
    }
}

const REQUEST: SegmentRequest<'static> = SegmentRequest {
    reading: "よみ",
    spelling: "yomi",
    left_context: None,
    right_context: None,
    with_words: false,
    sentence: None,
};

fn engine(generators: Vec<Box<dyn CandidateGenerator>>, ranker: Box<dyn Ranker>) -> Engine {
    Engine::with_parts(Dictionary::builtin(), generators, ranker)
}

fn summary(listed: &[ListedCandidate]) -> Vec<(u64, &str)> {
    listed.iter().map(|c| (c.id, c.surface.as_str())).collect()
}

fn displayed(engine: &Engine, reading: &str) -> String {
    let reading = Reading::untyped(reading);
    let segments = engine.convert(&reading, 0..reading.len());
    let texts: Vec<&str> = segments
        .iter()
        .map(|segment| segment.candidates[0].surface.as_str())
        .collect();
    texts.join("|")
}

#[test]
fn engine_is_shareable_between_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Engine>();
}

#[test]
fn duplicates_are_merged_keeping_the_lowest_cost_and_its_source() {
    let engine = engine(
        vec![
            Box::new(Fixed(vec![
                ("甲", CandidateSource::Composed, 300),
                ("乙", CandidateSource::BaseVocabulary, 200),
            ])),
            Box::new(Fixed(vec![
                ("甲", CandidateSource::BaseVocabulary, 100),
                ("乙", CandidateSource::KanaFallback, 900),
                ("", CandidateSource::KanaFallback, 0),
            ])),
        ],
        Box::new(DictionaryFirstRanker),
    );
    let listed = engine.candidates(&REQUEST);
    assert_eq!(summary(&listed), [(1, "甲"), (2, "乙")]);
    assert_eq!(listed[0].source, CandidateSource::BaseVocabulary);
    assert_eq!(listed[0].cost, 100);
    assert_eq!(listed[1].source, CandidateSource::BaseVocabulary);
    assert_eq!(listed[1].cost, 200);
}

#[test]
fn ids_follow_generation_order_not_display_order() {
    let engine = engine(
        vec![Box::new(Fixed(vec![
            ("高", CandidateSource::BaseVocabulary, 3),
            ("低", CandidateSource::BaseVocabulary, 1),
            ("中", CandidateSource::BaseVocabulary, 2),
        ]))],
        Box::new(DictionaryFirstRanker),
    );
    assert_eq!(
        summary(&engine.candidates(&REQUEST)),
        [(2, "低"), (3, "中"), (1, "高")]
    );
}

#[test]
fn the_list_is_never_empty() {
    let engine = engine(Vec::new(), Box::new(DictionaryFirstRanker));
    let listed = engine.candidates(&REQUEST);
    assert_eq!(summary(&listed), [(1, "よみ")]);
    assert_eq!(listed[0].source, CandidateSource::KanaFallback);
}

#[test]
fn a_ranker_cannot_add_drop_or_repeat_candidates() {
    let generators = || -> Vec<Box<dyn CandidateGenerator>> {
        vec![Box::new(Fixed(vec![
            ("一", CandidateSource::BaseVocabulary, 0),
            ("二", CandidateSource::BaseVocabulary, 0),
            ("三", CandidateSource::BaseVocabulary, 0),
        ]))]
    };
    // A valid permutation is applied.
    let valid = engine(generators(), Box::new(FixedOrder(vec![2, 0, 1])));
    assert_eq!(
        summary(&valid.candidates(&REQUEST)),
        [(3, "三"), (1, "一"), (2, "二")]
    );
    // Anything else falls back to generation order.
    for bad in [
        vec![],
        vec![0, 1],
        vec![0, 0, 1],
        vec![0, 1, 3],
        vec![0, 1, 2, 2],
    ] {
        let invalid = engine(generators(), Box::new(FixedOrder(bad)));
        assert_eq!(
            summary(&invalid.candidates(&REQUEST)),
            [(1, "一"), (2, "二"), (3, "三")]
        );
    }
}

#[test]
fn segments_cover_the_reading_without_gaps() {
    let engine = Engine::new();
    for text in [
        "きょうはいしゃにいく",
        "へにょ",
        "3にん",
        "Mac",
        "。",
        "へにょがあるMac123。きょう",
    ] {
        let reading = Reading::untyped(text);
        let segments = engine.convert(&reading, 0..reading.len());
        assert!(!segments.is_empty());
        let mut next = 0;
        for segment in &segments {
            assert_eq!(segment.range.start, next, "{text}");
            assert!(segment.range.end > segment.range.start);
            assert!(!segment.candidates.is_empty());
            next = segment.range.end;
        }
        assert_eq!(next, reading.len(), "{text}");
    }
    let empty = Reading::untyped("");
    assert!(engine.convert(&empty, 0..0).is_empty());
}

#[test]
fn a_plan_names_the_segments_and_what_they_show_without_listing_candidates() {
    let engine = Engine::new();
    let reading = Reading::untyped("きょうはいしゃにいく");
    let plan = engine.plan(&reading, 0..reading.len());
    let planned: Vec<(Range<usize>, &str)> = plan
        .segments
        .iter()
        .map(|segment| (segment.range.clone(), segment.shown.as_str()))
        .collect();
    assert_eq!(
        planned,
        [(0..4, "今日は"), (4..8, "医者に"), (8..10, "行く")]
    );
    // Each list starts with what the plan shows, and listing is the
    // same as converting at once.
    let at_once = engine.convert(&reading, 0..reading.len());
    for (index, segment) in plan.segments.iter().enumerate() {
        let listed = engine.list(&reading, &plan, index).unwrap();
        assert_eq!(listed.candidates[0].surface, segment.shown);
        assert_eq!(listed, at_once[index]);
        assert_eq!(engine.list(&reading, &plan, index).unwrap(), listed);
    }
    assert!(engine.list(&reading, &plan, 3).is_none());

    // A part of the reading: ranges are positions in the whole reading.
    let plan = engine.plan(&reading, 4..10);
    let ranges: Vec<Range<usize>> = plan.segments.iter().map(|s| s.range.clone()).collect();
    assert_eq!(ranges, [4..8, 8..10]);
    assert!(engine.plan(&reading, 3..3).segments.is_empty());

    // Too long to search: one segment that shows the reading.
    let text = "か".repeat(MAX_READING_CHARS + 1);
    let long = Reading::untyped(&text);
    let plan = engine.plan(&long, 0..long.len());
    assert_eq!(plan.segments.len(), 1);
    assert_eq!(plan.segments[0].shown, text);
    assert_eq!(engine.list(&long, &plan, 0).unwrap().candidates.len(), 2);
}

#[test]
fn the_same_reading_gives_the_same_segments_and_lists() {
    let engine = Engine::new();
    let reading = Reading::untyped("わたしのなまえはなかのです");
    let first = engine.convert(&reading, 0..reading.len());
    for _ in 0..3 {
        assert_eq!(engine.convert(&reading, 0..reading.len()), first);
    }
    // A second engine too: nothing depends on the instance.
    assert_eq!(Engine::new().convert(&reading, 0..reading.len()), first);
}

#[test]
fn a_reading_over_the_limit_is_one_segment_with_the_reading_and_its_katakana() {
    let engine = Engine::new();
    let text = "か".repeat(MAX_READING_CHARS + 1);
    let reading = Reading::untyped(&text);
    let segments = engine.convert(&reading, 0..reading.len());
    assert_eq!(segments.len(), 1);
    assert_eq!(
        summary(&segments[0].candidates),
        [(1, text.as_str()), (2, to_katakana(&text).as_str())]
    );
    let latin = Reading::untyped(&"A".repeat(MAX_READING_CHARS + 1));
    let segments = engine.convert(&latin, 0..latin.len());
    assert_eq!(segments[0].candidates.len(), 1);
    // At the limit the reading is still searched.
    let at_limit = Reading::untyped(&"か".repeat(MAX_READING_CHARS));
    let segments = engine.convert(&at_limit, 0..at_limit.len());
    assert!(segments.iter().all(|s| s.range.len() <= MAX_READING_CHARS));
    assert!(segments[0].candidates.len() > 2);
}

#[test]
fn a_fixed_range_is_one_segment_whatever_the_boundary_rules_say() {
    let engine = Engine::new();
    let reading = Reading::untyped("きょうはいしゃにいく");
    let one = engine.convert_as_one(&reading, 0..8);
    assert_eq!(one.range, 0..8);
    assert_eq!(one.candidates[0].surface, "今日は医者に");
    assert_eq!(
        displayed(&engine, "きょうはいしゃにいく"),
        "今日は|医者に|行く"
    );
}

#[test]
fn readings_are_derived_from_committed_text() {
    let engine = Engine::new();
    assert_eq!(
        engine.reading_of("今日は医者に行く").as_deref(),
        Some("きょうはいしゃにいく")
    );
    assert_eq!(engine.reading_of("ポスター").as_deref(), Some("ぽすたー"));
    assert_eq!(
        engine.reading_of("3人でMac。").as_deref(),
        Some("3にんでMac。")
    );
    assert_eq!(engine.reading_of("𠮷野家").as_deref(), Some("よしのや"));
    // A character no entry has, and nothing at all.
    assert_eq!(engine.reading_of("鬱"), None);
    assert_eq!(engine.reading_of(""), None);
}

#[test]
fn the_builtin_engine_never_emits_the_reserved_ephemeral_source() {
    let engine = Engine::new();
    for text in [
        "にほんご",
        "かんじ",
        "こうするひつようがある",
        "すし",
        "へにょ",
        "123",
    ] {
        let reading = Reading::untyped(text);
        for segment in engine.convert(&reading, 0..reading.len()) {
            assert!(segment
                .candidates
                .iter()
                .all(|c| c.source != CandidateSource::EphemeralVocabulary));
        }
    }
}

#[test]
fn non_kana_segments_keep_reading_and_widths_without_half_width_katakana_symbols() {
    let engine = Engine::new();
    for (reading, spelling, expected_present) in [
        (".", ".", vec![".", "．"]),
        ("。", ".", vec!["。", "．", "."]),
        ("-", "-", vec!["-", "－"]),
        ("ー", "-", vec!["ー", "－", "-"]),
        ("123", "123", vec!["123", "１２３"]),
        ("Mac", "Mac", vec!["Mac", "Ｍａｃ"]),
        ("\u{301C}", "~", vec!["\u{301C}", "\u{FF5E}", "~"]),
        ("§", "§", vec!["§"]),
    ] {
        let listed = engine.candidates(&SegmentRequest::new(reading, spelling));
        let surfs: Vec<&str> = listed.iter().map(|c| c.surface.as_str()).collect();
        for wanted in expected_present {
            assert!(
                surfs.contains(&wanted),
                "{reading}/{spelling}: missing {wanted} in {surfs:?}"
            );
        }
        assert!(
            !surfs.iter().any(|s| s.contains('｡') || s.contains('ｰ')),
            "{reading}/{spelling}: unexpected half-width katakana symbol in {surfs:?}"
        );
    }
}

#[test]
fn ephemeral_promotion_compares_effective_costs_consistently_in_plan_and_one_segment() {
    use crate::context::{AdaptationTable, SessionFeatures, WorkContext};

    let engine = Engine::new();
    let reading = Reading::untyped("かんじ");
    let multi = Reading::untyped("きょうはかんじ");

    // Context has BOTH base word 漢字 (cheaper) and OOV ephemeral カンジ:
    // plan_with (Space) and convert_as_one_with (Ctrl+J) must agree on 漢字 #1,
    // both for a single segment and inside a multi-segment sentence.
    let both_ctx = WorkContext::extract(engine.dictionary().view(), 1, "カンジと漢字");
    let both_bias = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT,
        &both_ctx,
        "",
        &AdaptationTable::default(),
        None,
        "きょうはかんじ",
    )
    .map(Arc::new);

    let plan = engine.plan_with(&reading, 0..reading.len(), both_bias.clone(), None);
    let listed = engine.list(&reading, &plan, 0).unwrap();
    let one = engine.convert_as_one_with(&reading, 0..reading.len(), None, both_bias.clone());
    assert_eq!(plan.segments[0].shown, "漢字");
    assert_eq!(listed.candidates[0].surface, "漢字");
    assert_eq!(one.candidates[0].surface, "漢字");
    assert!(listed
        .candidates
        .iter()
        .any(|c| c.surface == "カンジ" && c.source == CandidateSource::EphemeralVocabulary));

    // Multi-segment case exercises the per-segment loop directly.
    let multi_plan = engine.plan_with(&multi, 0..multi.len(), both_bias, None);
    assert_eq!(multi_plan.segments.len(), 2);
    assert_eq!(multi_plan.segments[1].shown, "漢字");
    let seg1_list = engine.list(&multi, &multi_plan, 1).unwrap();
    assert_eq!(seg1_list.candidates[0].surface, "漢字");

    // Context has ONLY OOV ephemeral カンジ (without 漢字):
    // both plan_with and convert_as_one_with promote カンジ cleanly to #1.
    let eph_only_ctx = WorkContext::extract(engine.dictionary().view(), 1, "カンジ");
    let eph_only_bias = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT,
        &eph_only_ctx,
        "",
        &AdaptationTable::default(),
        None,
        "きょうはかんじ",
    )
    .map(Arc::new);

    let plan = engine.plan_with(&reading, 0..reading.len(), eph_only_bias.clone(), None);
    let listed = engine.list(&reading, &plan, 0).unwrap();
    let one = engine.convert_as_one_with(&reading, 0..reading.len(), None, eph_only_bias.clone());
    assert_eq!(plan.segments[0].shown, "カンジ");
    assert_eq!(listed.candidates[0].surface, "カンジ");
    assert_eq!(
        listed.candidates[0].source,
        CandidateSource::EphemeralVocabulary
    );
    assert_eq!(one.candidates[0].surface, "カンジ");
    assert_eq!(
        one.candidates[0].source,
        CandidateSource::EphemeralVocabulary
    );

    let multi_plan = engine.plan_with(&multi, 0..multi.len(), eph_only_bias, None);
    assert_eq!(multi_plan.segments.len(), 2);
    assert_eq!(multi_plan.segments[1].shown, "カンジ");
    let seg1_list = engine.list(&multi, &multi_plan, 1).unwrap();
    assert_eq!(seg1_list.candidates[0].surface, "カンジ");
    assert_eq!(
        seg1_list.candidates[0].source,
        CandidateSource::EphemeralVocabulary
    );
}

#[test]
fn lm_reranker_promotes_preferred_path_falls_back_on_error_and_floors_unscored_paths() {
    struct MockLm {
        mode: MockMode,
    }
    enum MockMode {
        Prefer(&'static str, f32),
        Timeout,
        BadLen,
        NonFinite,
    }
    impl SentenceReranker for MockLm {
        fn score_candidates(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>> {
            assert_eq!(budget_ms, LM_RERANK_BUDGET_MS);
            assert!(surfaces.len() <= LM_RERANK_TOP_K);
            match self.mode {
                MockMode::Prefer(target, boost) => Some(
                    surfaces
                        .iter()
                        .map(|&s| if s == target { boost } else { -20.0 })
                        .collect(),
                ),
                MockMode::Timeout => None,
                MockMode::BadLen => Some(vec![0.0]),
                MockMode::NonFinite => Some(vec![f32::NAN; surfaces.len()]),
            }
        }

        fn label(&self) -> &str {
            "mock-lm"
        }
    }

    let engine = Engine::new();
    let reading = Reading::untyped("ぽすたーをする");
    // Baseline chooses ポスターをする.
    assert_eq!(displayed(&engine, "ぽすたーをする"), "ポスターを|する");

    // Mock LM strongly prefers ポスターを刷る -> promoted to top1!
    let prefer = MockLm {
        mode: MockMode::Prefer("ポスターを刷る", 50.0),
    };
    let segs = engine.convert_with_lm(&reading, 0..reading.len(), Some(&prefer));
    let shown: Vec<&str> = segs
        .iter()
        .map(|s| s.candidates[0].surface.as_str())
        .collect();
    assert_eq!(shown, ["ポスターを", "刷る"]);

    // Timeout / wrong length / NaN fall back cleanly to baseline.
    for mode in [MockMode::Timeout, MockMode::BadLen, MockMode::NonFinite] {
        let lm = MockLm { mode };
        let segs = engine.convert_with_lm(&reading, 0..reading.len(), Some(&lm));
        let shown: Vec<&str> = segs
            .iter()
            .map(|s| s.candidates[0].surface.as_str())
            .collect();
        assert_eq!(shown, ["ポスターを", "する"]);
    }

    // Direct check of unscored-path floor: 10 paths where top-8 get LM
    // penalties and paths 8..10 are unscored. Unscored paths must stay
    // strictly worse than best_topk.
    let make_path = |cost: i64, name: &str| SentencePath {
        cost,
        words: vec![crate::candidate::Word {
            reading: name.to_owned(),
            surface: name.to_owned(),
            left: 0,
            right: 0,
            cost: cost as i32,
            from_dictionary: true,
        }],
        segments: std::iter::once(0..1).collect(),
    };
    let paths: Vec<SentencePath> = (0..10)
        .map(|i| make_path(1000 + i as i64 * 10, &format!("p{i}")))
        .collect();
    let mut costs: Vec<i64> = paths.iter().map(|p| p.cost).collect();
    // Make p7 score highest (0.0) while p0..p6 score -50.0 (penalty 10000).
    // Best top-K becomes p7 = 1070 + 0 = 1070.
    // Without flooring, unscored p8 (1080) would beat p0..p6, and if p7
    // had cost 1090 while p8 had 1085 (Wait: p8 >= p7 initially, but if
    // p7 also gets a non-zero penalty because p0 had higher LM score but
    // higher base cost, e.g. p0=1000 score=-2.0 -> 1400, p7=1070 score=0 ->
    // 1070, or p0=1000 score=-10 -> 3000 and p7=1070 score=-9 -> 2870? No,
    // max is -9 so p7 penalty is 0; try p0=1000 score=-10 (pen 2000 -> 3000),
    // p7=1070 score=-5 (pen 1000 -> 2070) vs max=0 at p6=1060? No max=0 gives
    // p6 cost 1060 <= 1080. What if p7=1070 has score=0 and p0..p6 have -5,
    // OR what if p6 has base=1060, p7 has base=1070, p8 has base=1075, and
    // p7 has score=0 (cost 1070)? Wait: when can unscored p8 beat best_topk?
    // When best_topk > base[8]! Example: p0..p7 have base 1000..1070, p8 has
    // base 1080; p7 (1070) gets score=0 -> 1070, still < 1080! Wait: what if
    // p7 has base 1070, score -1 (penalty 200 -> 1270), and p0 has base 1000,
    // score -2 (penalty 400 -> 1400), and max is at p6 (base 1060, score 0 -> 1060)?
    // Wait: max_score always has penalty 0! So best_topk <= base[argmax] <= base[unscored]!
    // Actually if base[argmax] == base[unscored] (tie at boundary), flooring
    // raises unscored to best_topk + 1 so top-K strictly wins ties too!
    let engine = Engine::new();
    let view = engine.dictionary().view();
    let mut tied_costs = vec![1000i64; 10];
    let tie_lm = MockLm {
        mode: MockMode::Prefer("p3", 10.0),
    };
    apply_lm_rerank(view, &mut tied_costs, &paths, &tie_lm, None);
    assert_eq!(tied_costs[3], 1000);
    assert!(tied_costs[8] >= 1001);
    assert!(tied_costs[9] >= 1001);

    let lm = MockLm {
        mode: MockMode::Prefer("p7", 10.0),
    };
    apply_lm_rerank(view, &mut costs, &paths, &lm, None);
    let winner = costs
        .iter()
        .enumerate()
        .min_by_key(|&(i, &c)| (c, i))
        .unwrap()
        .0;
    assert_eq!(winner, 7);
}

#[test]
fn heteronym_reading_prior_penalizes_rare_same_pos_readings_only() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    let meta = "label\theteronym-test\nbos_right_id\t0\neos_left_id\t0\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "3 3\n* * 100\n";
    let boundary = "* * 1\n";
    // Surface "汚し" has two POS=(1,1) readings ("よごし" common cost 2000,
    // "けがし" rarer cost 3500) plus an unrelated POS=(2,2) reading
    // ("きたなし" cost 100) that MUST NOT pollute POS=(1,1).
    // Surface "怪我" is monosemous under POS=(1,1).
    let entries = "よごし\t汚し\t1\t1\t2000\n\
        けがし\t汚し\t1\t1\t3500\n\
        きたなし\t汚し\t2\t2\t100\n\
        けが\t怪我\t1\t1\t2500\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile heteronym test dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open heteronym test dict");
    let view = dict.view();

    let word_path =
        |reading: &str, surface: &str, pos: u16, cost: i32, from_dict: bool| SentencePath {
            cost: i64::from(cost),
            words: vec![crate::candidate::Word {
                reading: reading.to_owned(),
                surface: surface.to_owned(),
                left: pos,
                right: pos,
                cost,
                from_dictionary: from_dict,
            }],
            segments: std::iter::once(0..1).collect(),
        };

    // 1. Monosemous kanji word, kana word, and non-dictionary word -> exact 0.0.
    let p_kega = word_path("けが", "怪我", 1, 2500, true);
    let p_kana = word_path("けが", "けが", 1, 2500, true);
    let p_synth = word_path("けがし", "汚し", 1, 3500, false);
    assert_eq!(heteronym_log_reading_prior(view, &p_kega), 0.0);
    assert_eq!(heteronym_log_reading_prior(view, &p_kana), 0.0);
    assert_eq!(heteronym_log_reading_prior(view, &p_synth), 0.0);

    // 2. Same-POS heteronym "汚し" at POS=(1,1): ignores cross-POS "きたなし" (cost 100);
    //    primary reading "よごし" pays exact 0.0 (zero rendaku/primary bias),
    //    while rarer secondary reading "けがし" pays -(3500 - 2000)/500 = -3.0.
    let p_yogoshi = word_path("よごし", "汚し", 1, 2000, true);
    let p_kegashi = word_path("けがし", "汚し", 1, 3500, true);
    let lp_yogoshi = heteronym_log_reading_prior(view, &p_yogoshi);
    let lp_kegashi = heteronym_log_reading_prior(view, &p_kegashi);
    assert_eq!(lp_yogoshi, 0.0);
    assert!((lp_kegashi - (-3.0)).abs() < 1e-6);

    // 3. Through apply_lm_rerank: moderate surface-LM boost (+1.2 nats) to rare-reading
    //    "汚し" is offset by the Bayesian reading prior -> "怪我" stays top-1;
    //    a genuinely strong contextual boost (+10.0 nats) still promotes "汚し" (no banning).
    struct FixedScores(Vec<f32>);
    impl SentenceReranker for FixedScores {
        fn score_candidates(&self, _surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(self.0.clone())
        }
        fn label(&self) -> &str {
            "fixed"
        }
    }
    let paths = vec![
        word_path("けが", "怪我", 1, 2500, true),
        word_path("けがし", "汚し", 1, 3500, true),
    ];
    let mut moderate_costs = vec![2500i64, 2550i64];
    apply_lm_rerank(
        view,
        &mut moderate_costs,
        &paths,
        &FixedScores(vec![-20.0, -18.8]),
        None,
    );
    assert!(
        moderate_costs[0] < moderate_costs[1],
        "moderate surface-only heteronym inflation must not override monosemous candidate: {moderate_costs:?}"
    );

    let mut strong_costs = vec![2500i64, 2550i64];
    apply_lm_rerank(
        view,
        &mut strong_costs,
        &paths,
        &FixedScores(vec![-20.0, -10.0]),
        None,
    );
    assert!(
        strong_costs[1] < strong_costs[0],
        "strong contextual LM evidence must still promote valid heteronym reading: {strong_costs:?}"
    );
}

#[test]
fn kana_word_split_into_secondary_heteronym_is_not_lm_promoted() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    let meta = "label\tkana-split-test\nbos_right_id\t0\neos_left_id\t0\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "3 3\n* * 100\n";
    let boundary = "* * 1\n";
    // "今日" has primary reading "きょう" (cost 121) and secondary reading
    // "こんにち" (cost 785) at the same POS=(1,1).
    // "こんにちは" is a lexicalized kana entry at POS=(2,2).
    let entries = "きょう\t今日\t1\t1\t121\n\
        こんにち\t今日\t1\t1\t785\n\
        は\tは\t2\t2\t500\n\
        こんにちは\tこんにちは\t2\t2\t1316\n\
        の\tの\t2\t2\t500\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile kana-split test dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open kana-split test dict");
    let view = dict.view();

    let make_word = |reading: &str, surface: &str, pos: u16, cost: i32| crate::candidate::Word {
        reading: reading.to_owned(),
        surface: surface.to_owned(),
        left: pos,
        right: pos,
        cost,
        from_dictionary: true,
    };

    // 1. Standalone "こんにちは": splitting the base #1 lexicalized kana word
    //    into secondary heteronym "今日(こんにち) + は" must not be promoted
    //    by a surface-only LM scoring "きょうは", while keeping "今日は" in paths.
    let p_greet = SentencePath {
        cost: 1500,
        words: vec![make_word("こんにちは", "こんにちは", 2, 1316)],
        segments: std::iter::once(0..1).collect(),
    };
    let p_kyouwa = SentencePath {
        cost: 2200,
        words: vec![
            make_word("こんにち", "今日", 1, 785),
            make_word("は", "は", 2, 500),
        ],
        segments: std::iter::once(0..2).collect(),
    };
    assert!(splits_kana_word_into_secondary_heteronym(
        view, &p_greet, &p_kyouwa
    ));
    struct FixedScores(Vec<f32>);
    impl SentenceReranker for FixedScores {
        fn score_candidates(&self, _surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(self.0.clone())
        }
        fn label(&self) -> &str {
            "fixed"
        }
    }
    let mut costs = vec![1500i64, 2200i64];
    apply_lm_rerank(
        view,
        &mut costs,
        &[p_greet, p_kyouwa],
        &FixedScores(vec![-19.25, -7.12]),
        None,
    );
    assert!(
        costs[0] < costs[1],
        "surface-only LM must not replace base #1 こんにちは with split heteronym 今日は: {costs:?}"
    );

    // 2. Primary reading "きょうは" -> "今日(きょう) + は" has prior 0.0 -> never clamped.
    let p_kyou_kana = SentencePath {
        cost: 1800,
        words: vec![
            make_word("きょう", "きょう", 1, 1200),
            make_word("は", "は", 2, 500),
        ],
        segments: std::iter::once(0..2).collect(),
    };
    let p_kyou_kanji = SentencePath {
        cost: 1900,
        words: vec![
            make_word("きょう", "今日", 1, 121),
            make_word("は", "は", 2, 500),
        ],
        segments: std::iter::once(0..2).collect(),
    };
    assert!(!splits_kana_word_into_secondary_heteronym(
        view,
        &p_kyou_kana,
        &p_kyou_kanji
    ));

    // 3. Genuine "こんにちの" where base is already "今日(こんにち) + の" is untouched.
    let p_konnichi_kanji = SentencePath {
        cost: 1400,
        words: vec![
            make_word("こんにち", "今日", 1, 785),
            make_word("の", "の", 2, 500),
        ],
        segments: std::iter::once(0..2).collect(),
    };
    let p_konnichi_kana = SentencePath {
        cost: 1900,
        words: vec![
            make_word("こんにち", "こんにち", 1, 1400),
            make_word("の", "の", 2, 500),
        ],
        segments: std::iter::once(0..2).collect(),
    };
    assert!(!splits_kana_word_into_secondary_heteronym(
        view,
        &p_konnichi_kanji,
        &p_konnichi_kana
    ));
}

#[test]
fn lm_sanity_veto_blocks_catastrophic_uncontextualized_bias_only() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;
    use crate::key::{Key, KeyEvent};
    use crate::learner::PersonalLearner;
    use crate::session::Session;
    use crate::SessionFeatures;

    let meta = "label\tveto-test\nbos_right_id\t0\neos_left_id\t0\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "3 3\n* * 100\n";
    let boundary = "* * 1\n";
    // Two readings: "そう" -> "そう" (cost 1000) / "沿う" (cost 2000),
    //               "かんじ" -> "感じ" (cost 1000),
    //               "しよう" -> "仕様" (cost 1000) / "使用" (cost 1500),
    //               "を" -> "を" (cost 500).
    let entries = "そう\tそう\t1\t1\t1000\n\
        そう\t沿う\t2\t2\t2000\n\
        かんじ\t感じ\t1\t1\t1000\n\
        しよう\t仕様\t1\t1\t1000\n\
        しよう\t使用\t1\t1\t1500\n\
        を\tを\t1\t1\t500\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile veto test dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open veto test dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    struct ScoreTableLm;
    impl SentenceReranker for ScoreTableLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "そう感じ" => -10.0,
                        "沿う感じ" => -25.0, // -15.0 nats -> catastrophic veto
                        "感じそう" => -10.0,
                        "感じ沿う" => -25.0, // -15.0 nats -> allowed when explicit M4 pair
                        "仕様を" => -10.0,
                        "使用を" => -13.0, // -3.0 nats -> legitimate homophone
                        "そう" => -5.0,
                        "沿う" => -20.0, // standalone single segment -> never vetoed
                        _ => -15.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "score-table"
        }
    }
    let lm: Arc<dyn SentenceReranker> = Arc::new(ScoreTableLm);

    let type_str = |s: &mut Session, text: &str| {
        for ch in text.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
    };

    // 1. B2 work-context ("沿う") on multi-segment "そうかんじ" is vetoed by LM (-15 nats).
    let mut s_b2 = Session::new(Arc::clone(&engine));
    s_b2.set_lm(Some(Arc::clone(&lm)));
    s_b2.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    s_b2.set_context(1, "沿う");
    type_str(&mut s_b2, "soukanji");
    let (b2_preedit, b2_count) = {
        let b2_resp = s_b2.handle_key(KeyEvent::plain(Key::Space));
        (b2_resp.preedit.to_owned(), b2_resp.candidate_count as usize)
    };
    assert_eq!(b2_preedit, "そう感じ");
    assert!(
        (0..b2_count)
            .filter_map(|i| s_b2.candidate(i))
            .any(|c| c.text == "沿う"),
        "vetoed candidate must remain selectable (never banned)"
    );

    // 2. Legitimate same-POS homophone B2 ("使用") at -3 nats STILL succeeds.
    let mut s_ok = Session::new(Arc::clone(&engine));
    s_ok.set_lm(Some(Arc::clone(&lm)));
    s_ok.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    s_ok.set_context(1, "使用");
    type_str(&mut s_ok, "shiyouwo");
    assert_eq!(
        s_ok.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "使用を"
    );

    // 3. M3 session adaptation + M4 unigram learning ("そう" -> "沿う"):
    //    - Standalone single-segment "そう" still promotes "沿う".
    //    - Multi-segment "そうかんじ" is vetoed back to "そう感じ".
    let learner = Arc::new(PersonalLearner::new());
    let mut s_learn = Session::new(Arc::clone(&engine));
    s_learn.set_lm(Some(Arc::clone(&lm)));
    s_learn.set_learner(Some(Arc::clone(&learner)));
    s_learn.set_features(
        SessionFeatures::SESSION_ADAPTATION
            | SessionFeatures::PERSONAL_LEARNING
            | SessionFeatures::LM_RERANK,
    );
    type_str(&mut s_learn, "sou");
    let (list_id, count) = {
        let resp = s_learn.handle_key(KeyEvent::plain(Key::Space));
        (resp.candidate_list_id, resp.candidate_count as usize)
    };
    let sou_id = (0..count)
        .filter_map(|i| s_learn.candidate(i))
        .find(|c| c.text == "沿う")
        .expect("沿う candidate")
        .id;
    s_learn
        .select_candidate(list_id, sou_id)
        .expect("select 沿う");
    s_learn.handle_key(KeyEvent::plain(Key::Enter));

    // Standalone single-segment still honors M3/M4 choice.
    type_str(&mut s_learn, "sou");
    assert_eq!(
        s_learn.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "沿う"
    );
    s_learn.cancel();

    // Multi-segment under M3+M4 is vetoed back to "そう感じ".
    type_str(&mut s_learn, "soukanji");
    assert_eq!(
        s_learn.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "そう感じ"
    );

    // Fresh session with M4 personal unigram only (no M3) is also vetoed.
    let mut s_m4 = Session::new(Arc::clone(&engine));
    s_m4.set_lm(Some(Arc::clone(&lm)));
    s_m4.set_learner(Some(Arc::clone(&learner)));
    s_m4.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
    type_str(&mut s_m4, "soukanji");
    assert_eq!(
        s_m4.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "そう感じ"
    );

    // 4. Explicit M4 (prev_surface="感じ", reading="そう") -> "沿う" pair is NOT vetoed.
    let pair_learner = Arc::new(PersonalLearner::new());
    let mut s_pair = Session::new(Arc::clone(&engine));
    s_pair.set_lm(Some(Arc::clone(&lm)));
    s_pair.set_learner(Some(Arc::clone(&pair_learner)));
    s_pair.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
    type_str(&mut s_pair, "kanjisou");
    s_pair.handle_key(KeyEvent::plain(Key::Space));
    let (pair_list_id, pair_count) = {
        let r = s_pair.handle_key(KeyEvent::plain(Key::Right));
        (r.candidate_list_id, r.candidate_count as usize)
    };
    let pair_sou_id = (0..pair_count)
        .filter_map(|i| s_pair.candidate(i))
        .find(|c| c.text == "沿う")
        .expect("沿う candidate on second segment")
        .id;
    s_pair
        .select_candidate(pair_list_id, pair_sou_id)
        .expect("select 沿う");
    s_pair.handle_key(KeyEvent::plain(Key::Enter));

    type_str(&mut s_pair, "kanjisou");
    assert_eq!(
        s_pair.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "感じ沿う"
    );
}

#[test]
fn context_free_veto_fast_path_catches_induction_head_and_skips_normal_homophones() {
    use crate::dict::compile::{compile, Source};
    use crate::{Image, Key, KeyEvent, Session, SessionFeatures};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let meta = "label\tveto-ctx-test\nbos_right_id\t0\neos_left_id\t0\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "3 3\n* * 100\n";
    let boundary = "* * 1\n";
    let entries = "そう\tそう\t1\t1\t1000\n\
        そう\t沿う\t2\t2\t2000\n\
        かんじ\t感じ\t1\t1\t1000\n\
        しよう\t仕様\t1\t1\t1000\n\
        しよう\t使用\t1\t1\t1500\n\
        を\tを\t1\t1\t500\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile veto ctx test dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open veto ctx test dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    struct InductionHeadMockLm {
        ctx_free_calls: AtomicUsize,
    }
    impl SentenceReranker for InductionHeadMockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.ctx_free_calls.fetch_add(1, Ordering::Relaxed);
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "そう感じ" => -10.0,
                        "沿う感じ" => -26.0, // -16.0 nats context-free -> vetoed!
                        "仕様を" => -10.0,
                        "使用を" => -13.0,
                        _ => -15.0,
                    })
                    .collect(),
            )
        }
        fn score_candidates_with_context(
            &self,
            _left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "そう感じ" => -10.0,
                        // Induction head compresses -16.0 nats to -7.0 nats (< -4.0 suspect, >= -9.0 veto).
                        "沿う感じ" => -17.0,
                        "仕様を" => -10.0,
                        // Normal same-POS homophone at -3.0 nats (>= -4.0) skips extra pass.
                        "使用を" => -13.0,
                        _ => -15.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "induction-mock"
        }
    }

    let mock = Arc::new(InductionHeadMockLm {
        ctx_free_calls: AtomicUsize::new(0),
    });
    let lm: Arc<dyn SentenceReranker> = Arc::clone(&mock) as Arc<dyn SentenceReranker>;
    let type_str = |s: &mut Session, text: &str| {
        for ch in text.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
    };

    // (a1) Passive B2 cross-POS -7.0 nat drop is now rejected immediately by
    // B2's bounded LM-override budget / cross-POS veto with zero extra LM calls!
    let mut s_veto = Session::new(Arc::clone(&engine));
    s_veto.set_lm(Some(Arc::clone(&lm)));
    s_veto.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    s_veto.set_context(1, "沿う");
    type_str(&mut s_veto, "soukanji");
    assert_eq!(
        s_veto.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "そう感じ"
    );
    assert_eq!(
        mock.ctx_free_calls.load(Ordering::Relaxed),
        0,
        "passive B2 -7.0 nat cross-POS drop should be blocked without an extra LM call"
    );

    // (a2) Explicit M4 unigram with -7.0 nat drop under left context
    // (< -LM_UNIGRAM_OVERRIDE_VETO_NATS) is rejected immediately from the
    // primary Stage 4 LM score with zero extra LM calls.
    let learner = Arc::new(crate::learner::PersonalLearner::new());
    learner
        .record_explicit_choice(None, "そう", "沿う")
        .expect("record unigram");
    let mut s_veto_m4 = Session::new(Arc::clone(&engine));
    s_veto_m4.set_lm(Some(Arc::clone(&lm)));
    s_veto_m4.set_learner(Some(Arc::clone(&learner)));
    s_veto_m4.set_features(
        SessionFeatures::WORK_CONTEXT
            | SessionFeatures::LM_RERANK
            | SessionFeatures::PERSONAL_LEARNING,
    );
    s_veto_m4.set_context(1, "直前文脈");
    type_str(&mut s_veto_m4, "soukanji");
    assert_eq!(
        s_veto_m4.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "そう感じ"
    );
    assert_eq!(
        mock.ctx_free_calls.load(Ordering::Relaxed),
        0,
        "decisive -7.0 nat M4 drop (< -5.5 nats) should be vetoed directly from cached score"
    );

    // (b) Context-conditioned -3.0 nats (>= -LM_CTX_VETO_SUSPECT_NATS) skips the
    // extra context-free pass completely and allows the legitimate homophone.
    mock.ctx_free_calls.store(0, Ordering::Relaxed);
    let mut s_ok = Session::new(Arc::clone(&engine));
    s_ok.set_lm(Some(Arc::clone(&lm)));
    s_ok.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
    s_ok.set_context(1, "使用");
    type_str(&mut s_ok, "shiyouwo");
    assert_eq!(
        s_ok.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "使用を"
    );
    assert_eq!(
        mock.ctx_free_calls.load(Ordering::Relaxed),
        0,
        "normal -3.0 nat homophone must not trigger a second LM pass"
    );
}

#[test]
fn v035_unigram_veto_clause_recheck_and_single_segment_boundaries() {
    use crate::dict::compile::{compile, Source};
    use crate::{Image, Key, KeyEvent, Session, SessionFeatures};
    use std::sync::Mutex;

    let meta = "label\tv035-veto-test\nbos_right_id\t0\neos_left_id\t0\n\
        path_cost_margin\t4000\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "3 3\n* * 100\n";
    let boundary = "* * 1\n";
    let entries = "よんで\t読んで\t1\t1\t1000\n\
        よんで\t呼んで\t1\t1\t1200\n\
        いきたい\tいきたい\t1\t1\t1000\n\
        いきたい\t生きたい\t1\t1\t1500\n\
        いきたい\t活きたい\t1\t1\t5500\n\
        そう\tそう\t1\t1\t1000\n\
        そう\t沿う\t2\t2\t2000\n\
        かんじ\t感じ\t1\t1\t1000\n\
        ため\tため\t1\t1\t1000\n\
        ため\t為\t1\t1\t1010\n\
        ため\t溜め\t1\t1\t1020\n\
        ため\t矯め\t1\t1\t1030\n\
        ため\t溜\t1\t1\t1040\n\
        ため\t貯め\t1\t1\t1050\n\
        ため\t田目\t1\t1\t1060\n\
        ため\t多目\t1\t1\t1070\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile v035 veto test dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open v035 veto test dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    // Pure helper unit assertions (including Unicode whitespace & quoted sentence boundaries).
    assert_eq!(current_clause_left_context(None), None);
    assert_eq!(
        current_clause_left_context(Some("   \u{3000}\u{00A0}")),
        None
    );
    assert_eq!(current_clause_left_context(Some("確認した。")), None);
    assert_eq!(current_clause_left_context(Some("質問？\n\u{3000}")), None);
    assert_eq!(current_clause_left_context(Some("「確認した。」")), None);
    assert_eq!(
        current_clause_left_context(Some("「確認した。」\u{3000}")),
        None
    );
    assert_eq!(
        current_clause_left_context(Some("「確認した。」進めて\u{3000}")),
        Some("進めて")
    );
    assert_eq!(
        current_clause_left_context(Some("論文も\u{3000}")),
        Some("論文も")
    );
    assert_eq!(
        current_clause_left_context(Some("論文も\u{00A0}")),
        Some("論文も")
    );
    assert_eq!(
        current_clause_left_context(Some("進めて生きたいです。進めて\u{3000}")),
        Some("進めて")
    );
    assert_eq!(
        veto_recheck_left_context(1, Some("論文も\u{3000}"), Some("論文も"), false),
        Some("論文も")
    );
    assert_eq!(
        veto_recheck_left_context(
            1,
            Some("進めて生きたいです。進めて\u{3000}"),
            Some("進めて"),
            false
        ),
        Some("進めて")
    );
    assert_eq!(
        veto_recheck_left_context(2, Some("進めて生きたいです。進めて"), Some("進めて"), false),
        Some("進めて")
    );
    assert_eq!(
        veto_recheck_left_context(2, Some("方針を確認した。沿う"), Some("沿う"), true),
        None
    );
    assert_eq!(
        veto_recheck_left_context(2, Some("沿う\u{3000}"), Some("沿う"), false),
        None
    );
    assert_eq!(
        veto_recheck_left_context(2, Some("沿う\u{00A0}"), Some("沿う"), false),
        None
    );

    struct ClauseMockLm {
        calls: Mutex<Vec<Option<String>>>,
    }
    impl SentenceReranker for ClauseMockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.calls.lock().unwrap().push(None);
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "そう感じ" => -10.0,
                        // Context-free drop is -8.0 nats (< -5.5 veto).
                        "沿う感じ" => -18.0,
                        // Context-free gives +1.0 nats so stripping "進めて" -> None would fail!
                        "いきたいため" => -10.0,
                        s if s.starts_with("生きたい") || s.starts_with("活きたい") => -9.0,
                        _ => -10.0,
                    })
                    .collect(),
            )
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.calls
                .lock()
                .unwrap()
                .push(Some(left_context.to_string()));
            Some(
                surfaces
                    .iter()
                    .map(|&s| match (left_context, s) {
                        // Multi-segment induction-head: -4.5 nats under ctx (suspect), -8.0 context-free.
                        ("沿う", "そう感じ") | ("沿う\u{3000}", "そう感じ") => -10.0,
                        ("沿う", "沿う感じ") | ("沿う\u{3000}", "沿う感じ") => -14.5,
                        // Single-segment unfinished clause: -6.5 nats -> vetoed directly.
                        ("論文も", "読んで") => -10.0,
                        ("論文も", "呼んで") => -16.5,
                        // Single-segment unfinished clause with -4.5 nats (same ctx): must NOT re-check redundantly.
                        ("名前も", "読んで") | ("名前も\u{3000}", "読んで") => -10.0,
                        ("名前も", "呼んで") | ("名前も\u{3000}", "呼んで") => -14.5,
                        // Unscored multi-segment M4 override (Stage 5 out-of-top-K & Stage 7)
                        // after single unfinished clause: -8.0 nats under "進めて",
                        // +1.0 context-free -> must keep "進めて" and veto!
                        ("進めて", "いきたいため") => -10.0,
                        ("進めて", s) if s.starts_with("生きたい") || s.starts_with("活きたい") => {
                            -18.0
                        }
                        // Cross-sentence induction head: -4.5 nats under full ctx, -7.5 nats under stripped "進めて".
                        ("進めて生きたいです。進めて", "いきたい") => -10.0,
                        ("進めて生きたいです。進めて", "生きたい") => -14.5,
                        ("進めて", "いきたい") => -10.0,
                        ("進めて", "生きたい") => -17.5,
                        // Sentence-terminated context: standalone unigram must stay unvetoed.
                        ("確認した。", "読んで") => -10.0,
                        ("確認した。", "呼んで") => -18.0,
                        _ => -10.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "v035-clause-mock"
        }
    }

    let mock = Arc::new(ClauseMockLm {
        calls: Mutex::new(Vec::new()),
    });
    let lm: Arc<dyn SentenceReranker> = Arc::clone(&mock) as Arc<dyn SentenceReranker>;
    let learner = Arc::new(crate::learner::PersonalLearner::new());
    learner
        .record_explicit_choice(None, "そう", "沿う")
        .expect("record そう->沿う");
    learner
        .record_explicit_choice(None, "よんで", "呼んで")
        .expect("record よんで->呼んで");
    learner
        .record_explicit_choice(None, "いきたい", "生きたい")
        .expect("record いきたい->生きたい");

    let type_str = |s: &mut Session, text: &str| {
        for ch in text.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
    };
    let run = |ctx: Option<&str>, input: &str| -> (String, Vec<Option<String>>) {
        mock.calls.lock().unwrap().clear();
        let mut s = Session::new(Arc::clone(&engine));
        s.set_lm(Some(Arc::clone(&lm)));
        s.set_learner(Some(Arc::clone(&learner)));
        s.set_features(
            SessionFeatures::WORK_CONTEXT
                | SessionFeatures::LM_RERANK
                | SessionFeatures::PERSONAL_LEARNING,
        );
        if let Some(c) = ctx {
            s.set_context(1, c);
        }
        type_str(&mut s, input);
        let preedit = s
            .handle_key(KeyEvent::plain(Key::Space))
            .preedit
            .to_string();
        let calls = mock.calls.lock().unwrap().clone();
        (preedit, calls)
    };

    // 1. Multi-segment -4.5 nat suspect drop triggers 1 context-free recheck and vetoes
    //    (including with trailing Unicode fullwidth space U+3000).
    let (out, calls) = run(Some("沿う"), "soukanji");
    assert_eq!(out, "そう感じ");
    assert_eq!(calls, vec![Some("沿う".to_string()), None]);

    let (out, calls) = run(Some("沿う\u{3000}"), "soukanji");
    assert_eq!(out, "そう感じ");
    assert_eq!(calls, vec![Some("沿う\u{3000}".to_string()), None]);

    // 2. Single-segment unfinished clause with -6.5 nat drop vetoes immediately (1 LM call).
    let (out, calls) = run(Some("論文も"), "yonnde");
    assert_eq!(out, "読んで");
    assert_eq!(calls, vec![Some("論文も".to_string())]);

    // 3. Single-segment unfinished clause with -4.5 nat drop does NOT re-call LM with identical ctx
    //    (including when trailing fullwidth space U+3000 is present).
    let (out, calls) = run(Some("名前も"), "yonnde");
    assert_eq!(out, "呼んで");
    assert_eq!(calls, vec![Some("名前も".to_string())]);

    let (out, calls) = run(Some("名前も\u{3000}"), "yonnde");
    assert_eq!(out, "呼んで");
    assert_eq!(calls, vec![Some("名前も\u{3000}".to_string())]);

    // 3b. Stage 5 out-of-top-K (cached_delta == None) multi-segment M4 override after a
    //     single unfinished clause ("進めて") preserves clause_left_ctx rather than stripping
    //     to None (where context-free delta is +1.0 and would erroneously allow).
    let (out, calls) = run(Some("進めて"), "ikitaitame");
    assert_eq!(out, "いきたいため");
    assert!(calls.len() >= 2 && calls.iter().all(|c| c.as_deref() == Some("進めて")));

    // 3c. Stage 7 (outside lattice path margin -> segment_override_vetoed_by_lm) also
    //     preserves clause_left_ctx ("進めて") on multi-segment M4 unigram overrides.
    let stage7_learner = Arc::new(crate::learner::PersonalLearner::new());
    stage7_learner
        .record_explicit_choice(None, "いきたい", "活きたい")
        .expect("record いきたい->活きたい");
    mock.calls.lock().unwrap().clear();
    let mut s_stage7 = Session::new(Arc::clone(&engine));
    s_stage7.set_lm(Some(Arc::clone(&lm)));
    s_stage7.set_learner(Some(stage7_learner));
    s_stage7.set_features(
        SessionFeatures::WORK_CONTEXT
            | SessionFeatures::LM_RERANK
            | SessionFeatures::PERSONAL_LEARNING,
    );
    s_stage7.set_context(1, "進めて");
    type_str(&mut s_stage7, "ikitaitame");
    assert_eq!(
        s_stage7.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "いきたいため"
    );
    assert_eq!(
        *mock.calls.lock().unwrap(),
        vec![Some("進めて".to_string()), Some("進めて".to_string())]
    );

    // 4. Cross-sentence induction head re-checks against stripped trailing clause "進めて" and vetoes.
    let (out, calls) = run(Some("進めて生きたいです。進めて"), "ikitai");
    assert_eq!(out, "いきたい");
    assert_eq!(
        calls,
        vec![
            Some("進めて生きたいです。進めて".to_string()),
            Some("進めて".to_string()),
        ]
    );

    // 5. Standalone empty context, sentence-terminated, and quoted sentence-terminated contexts
    //    still honor learned unigrams.
    let (out, _) = run(None, "yonnde");
    assert_eq!(out, "呼んで");
    let (out, _) = run(Some("確認した。"), "yonnde");
    assert_eq!(out, "呼んで");
    let (out, _) = run(Some("「確認した。」"), "yonnde");
    assert_eq!(out, "呼んで");
}

#[test]
fn top_k_single_segment_recombination_combines_non_overlapping_lm_winners() {
    use crate::candidate::Word;

    let dict = Dictionary::builtin();

    let make_path = |a: &str, b: &str, cost: i64| SentencePath {
        words: vec![
            Word {
                reading: "じき".into(),
                surface: a.into(),
                left: 1,
                right: 1,
                cost: 1000,
                from_dictionary: true,
            },
            Word {
                reading: "こうてい".into(),
                surface: b.into(),
                left: 1,
                right: 1,
                cost: 1000,
                from_dictionary: true,
            },
        ],
        segments: vec![0..1, 1..2],
        cost,
    };

    // Suppose Top-K contains baseline (時期+工程) plus two single-segment
    // neighbors (次期+工程) and (時期+皇帝), while the combined (次期+皇帝)
    // fell outside Top-K.
    let paths = vec![
        make_path("時期", "工程", 2000),
        make_path("次期", "工程", 2300),
        make_path("時期", "皇帝", 2400),
    ];
    let mut costs = vec![2000, 2300, 2400];

    struct RecombMock;
    impl SentenceReranker for RecombMock {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "時期工程" => -20.0,
                        // +4.0 nats -> net_delta = +300 - 280*4 = -820 < 0
                        "次期工程" => -16.0,
                        // +5.0 nats -> net_delta = +400 - 280*5 = -1000 < 0
                        "時期皇帝" => -15.0,
                        // Joint candidate present with conflicting low score
                        "次期皇帝" => -25.0,
                        _ => -30.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "recomb-mock"
        }
    }

    let (_outcome, override_plan) =
        apply_lm_rerank_factorized(dict.view(), &mut costs, &paths, &RecombMock, None, true);
    let ov = override_plan.expect("two non-overlapping single-segment winners must recombine");
    assert_eq!(ov.base_path_idx, 0);
    assert_eq!(
        ov.replacements,
        vec![(0, "次期".to_owned()), (1, "皇帝".to_owned())]
    );

    // When the combined sentence is ALREADY inside top_k and directly
    // scored worse by the LM, never override the exact joint evaluation.
    let paths_with_joint = vec![
        make_path("時期", "工程", 2000),
        make_path("次期", "工程", 2300),
        make_path("時期", "皇帝", 2400),
        make_path("次期", "皇帝", 2700),
    ];
    let mut costs_with_joint = vec![2000, 2300, 2400, 2700];
    let (_outcome2, override_plan2) = apply_lm_rerank_factorized(
        dict.view(),
        &mut costs_with_joint,
        &paths_with_joint,
        &RecombMock,
        None,
        true,
    );
    assert!(
        override_plan2.is_none(),
        "must not synthesize a combination already directly evaluated inside top_k"
    );
}

#[test]
fn stray_romaji_recovery_gates_counterfactual_probes_and_keeps_raw_fallback() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::composer::Composer;
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    let meta = "\
label\tsynthetic-stray
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t4000\t1200
number\t1\t1\t3000
literal\t2\t2\t3000
symbol\t1\t1\t2500
path_cost_margin\t10000
";
    let entries = "\
たとえば\t例えば\t1\t1\t1000
たとえば\t譬えば\t1\t1\t1500
このように\tこのように\t1\t1\t1000
この\tこの\t1\t1\t1000
さいず\tサイズ\t1\t1\t1000
かくにん\t確認\t1\t1\t1000
しました\tしました\t1\t1\t1000
かくにんしました\t確認しました\t1\t1\t800
";
    let connection = "\
3 3
row 0  0 500 500
row 1  0 500 500
row 2  0 500 500
";
    let boundary = "\
* * 1
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile synthetic stray dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).expect("open");
    let engine = Engine::with_dictionary(dict);

    let compose = |keys: &str| -> Reading {
        let mut c = Composer::new();
        for ch in keys.chars() {
            c.insert(ch, engine.romaji());
        }
        c.reading()
    };

    struct MockStrayLm {
        calls: AtomicUsize,
        timeout_on_second: bool,
    }
    impl SentenceReranker for MockStrayLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if self.timeout_on_second && n >= 1 {
                return None;
            }
            assert!(
                surfaces.len() <= LM_RERANK_TOP_K,
                "stray batch must stay within K={LM_RERANK_TOP_K}, got {}",
                surfaces.len()
            );
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        // 1. Adjacent prose typo (`tatoebaskonoyouni`): clean beats all probes by +16 nats.
                        "例えばこのように" => -10.0,
                        "譬えばこのように" => -15.0,
                        "例えばsこのように"
                        | "例えばSこのように"
                        | "例えばAこのように"
                        | "例えばXこのように" => -26.0,
                        // 2. Protected adjacent label (`konolsaizu`): `L` probe scores high -> delta_slot = +8 < 13.
                        "このサイズ" => -10.0,
                        "このlサイズ" => -27.0,
                        "このLサイズ" => -18.0,
                        "このAサイズ" | "このXサイズ" => -20.0,
                        // 3. Non-adjacent intra-word (`kakuninshidmashita`, d=4.61): clean beats all probes by +22 >= 18.
                        "確認しました" => -8.0,
                        "確認しdました" | "確認しDました" | "確認しAました" | "確認しXました" => {
                            -30.0
                        }
                        // 4. Non-adjacent moderate delta (`tatoebapkonoyouni`, d>1.35): delta_slot = +15 < 18 -> blocked.
                        "例えばpこのように" | "例えばPこのように" => -25.0,
                        // 5. Mixed 2-stray sentence (`konolsaizukakuninshikmashita`): keep `l`, delete `k`.
                        "このlサイズ確認しkました" => -40.0,
                        "このサイズ確認しkました" => -24.0,
                        "このLサイズ確認しkました" => -31.0,
                        "このAサイズ確認しkました" | "このXサイズ確認しkました" => {
                            -33.0
                        }
                        "このlサイズ確認しました" => -14.0,
                        "このlサイズ確認しKました"
                        | "このlサイズ確認しAました"
                        | "このlサイズ確認しXました" => -39.0,
                        _ => -50.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "mock-stray-lm"
        }
    }

    let lm = MockStrayLm {
        calls: AtomicUsize::new(0),
        timeout_on_second: false,
    };

    // 0. Normal clean Japanese triggers ZERO stray passes (only 1 LM call for raw rerank).
    let clean = compose("tatoebakonoyouni");
    let clean_plan = engine.plan_with_lm(&clean, 0..clean.len(), Some(&lm));
    assert_eq!(
        clean_plan
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect::<String>(),
        "例えばこのように"
    );
    assert_eq!(lm.calls.load(Ordering::SeqCst), 1);

    // 1. Adjacent prose typo (`tatoebaskonoyouni`) is recovered AND keeps `例えばs` at index 1.
    let typo = compose("tatoebaskonoyouni");
    let plan = engine.plan_with_lm(&typo, 0..typo.len(), Some(&lm));
    let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
    assert_eq!(shown, "例えばこのように");
    // Segments cover 0..typo.len() without gaps.
    assert_eq!(plan.segments.first().unwrap().range.start, 0);
    assert_eq!(plan.segments.last().unwrap().range.end, typo.len());
    for pair in plan.segments.windows(2) {
        assert_eq!(pair[0].range.end, pair[1].range.start);
    }
    // `Engine::list` on segment 0 puts clean #1, raw stray-preserving #2, unique IDs & surfaces.
    let seg0 = engine.list(&typo, &plan, 0).expect("segment 0");
    assert_eq!(seg0.candidates[0].surface, "例えば");
    assert_eq!(seg0.candidates[1].surface, "例えばs");
    assert!(seg0.candidates.iter().any(|c| c.surface == "譬えば"));
    assert!(seg0.candidates.iter().any(|c| c.surface == "たとえばs"));
    assert!(seg0.candidates.iter().any(|c| c.surface == "tatoebas"));
    let mut ids = HashSet::new();
    let mut surfs = HashSet::new();
    for c in &seg0.candidates {
        assert!(c.id > 0 && ids.insert(c.id));
        assert!(surfs.insert(&c.surface));
    }

    // 2. Counterfactual uppercase probe protects `konolsaizu` (d=1.03, raw delta=+17, L delta=+8 < 13).
    let label = compose("konolsaizu");
    let plan_label = engine.plan_with_lm(&label, 0..label.len(), Some(&lm));
    assert_eq!(
        plan_label
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect::<String>(),
        "このlサイズ"
    );

    // 3. Non-adjacent intra-word typo (`kakuninshidmashita`, d=4.61, delta=+22 >= 18) is recovered.
    let intra = compose("kakuninshidmashita");
    let plan_intra = engine.plan_with_lm(&intra, 0..intra.len(), Some(&lm));
    assert_eq!(
        plan_intra
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect::<String>(),
        "確認しました"
    );
    let intra_seg = engine.list(&intra, &plan_intra, 0).expect("intra seg");
    assert_eq!(intra_seg.candidates[0].surface, "確認しました");
    assert_eq!(intra_seg.candidates[1].surface, "確認しdました");

    // 4. Non-adjacent moderate delta (`tatoebapkonoyouni`, d>1.35, delta=+15 < 18) stays untouched.
    let non_adj = compose("tatoebapkonoyouni");
    let plan_non_adj = engine.plan_with_lm(&non_adj, 0..non_adj.len(), Some(&lm));
    assert_eq!(
        plan_non_adj
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect::<String>(),
        "例えばpこのように"
    );

    // 5. Mixed 2-stray sentence: keeps protected `l`, deletes typo `k`.
    let mixed = compose("konolsaizukakuninshikmashita");
    let plan_mixed = engine.plan_with_lm(&mixed, 0..mixed.len(), Some(&lm));
    assert_eq!(
        plan_mixed
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect::<String>(),
        "このlサイズ確認しました"
    );

    // 6. Reconverted / untyped reading is 100% immune.
    let untyped = Reading::untyped("たとえばsこのように");
    let plan_untyped = engine.plan_with_lm(&untyped, 0..untyped.len(), Some(&lm));
    assert_eq!(
        plan_untyped
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect::<String>(),
        "例えばsこのように"
    );

    // 7. Timeout during single-pass stray rerank fails closed cleanly.
    let lm_timeout = MockStrayLm {
        calls: AtomicUsize::new(0),
        timeout_on_second: true,
    };
    let _ = engine.plan_with_lm(&clean, 0..clean.len(), Some(&lm_timeout));
    let plan_to = engine.plan_with_lm(&typo, 0..typo.len(), Some(&lm_timeout));
    assert_eq!(
        plan_to
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect::<String>(),
        "例えばsこのように"
    );
}

#[test]
fn unpunctuated_clause_final_virtual_period_disambiguates_noun_vs_predicate() {
    // Synthetic dictionary reproducing Mozc's EOS-vs-period distortion:
    // - `使用` (id 2): cheap EOS (300), expensive `。` (2091) -> gap = +1,791
    // - `しよ` (id 3) + `う` (id 4): EOS (259), `。` (848) -> gap = +589
    // - `おなじに` (id 1): connects cheaper to `使用` (3199) than `しよ` (3629)
    //   so without `。`, base lattice puts `同じに使用` ahead by 389 points.
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    let meta = "label\tclause-final-test\nbos_right_id\t0\neos_left_id\t0\n\
        unknown_kana\t1\t1\t15000\t500\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let entries = "\
        おなじに\t同じに\t1\t1\t0\n\
        しよう\t使用\t2\t2\t0\n\
        しよ\tしよ\t3\t3\t26\n\
        う\tう\t4\t4\t0\n\
        。\t。\t5\t5\t0\n";
    let connection = "\
        6 6\n\
        * * 9000\n\
        0 1 1000\n\
        0 2 1000\n\
        0 3 1200\n\
        1 2 3199\n\
        1 3 3629\n\
        3 4 0\n\
        2 0 300\n\
        2 5 2091\n\
        4 0 259\n\
        4 5 848\n\
        5 0 0\n";
    let boundary = "* * 1\n3 4 0\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile clause-final dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open clause-final dict");
    let engine = Engine::with_dictionary(dict);

    struct PeriodAwareLm {
        seen_surfaces: std::sync::Mutex<Vec<String>>,
        timeout: bool,
    }
    impl SentenceReranker for PeriodAwareLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            *self.seen_surfaces.lock().unwrap() =
                surfaces.iter().map(|s| (*s).to_owned()).collect();
            if self.timeout {
                return None;
            }
            // Bare prefix suffers phantom-`する` bias (`同じに使用` > `同じにしよう`),
            // while virtual period flips decisively to `同じにしよう。`.
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "同じに使用" => -20.0,
                        "同じにしよう" => -21.0,
                        "同じに使用。" => -28.0,
                        "同じにしよう。" => -24.0,
                        "使用" => -7.0,
                        "しよう" => -17.0,
                        _ => -40.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "period-aware-mock"
        }
    }

    // 1. Base lattice (no LM) still prefers `同じに使用` due to EOS bias.
    let r = Reading::untyped("おなじにしよう");
    let base_plan = engine.plan(&r, 0..r.len());
    let base_str: String = base_plan
        .segments
        .iter()
        .map(|s| s.shown.as_str())
        .collect();
    assert_eq!(base_str, "同じに使用");

    // 2. With LM, virtual `。` is passed to the single LM call and rescues `同じにしよう`.
    let lm = PeriodAwareLm {
        seen_surfaces: std::sync::Mutex::new(Vec::new()),
        timeout: false,
    };
    let lm_plan = engine.plan_with_lm(&r, 0..r.len(), Some(&lm));
    let lm_str: String = lm_plan.segments.iter().map(|s| s.shown.as_str()).collect();
    assert_eq!(lm_str, "同じにしよう");
    let seen = lm.seen_surfaces.lock().unwrap().clone();
    assert!(
        seen.iter().all(|s| s.ends_with('。')),
        "expected virtual trailing period on scored surfaces, got {seen:?}"
    );

    // 3. Standalone 1-word lookup (`しよう`) must NOT trigger virtual `。` and stays `使用`.
    let solo = Reading::untyped("しよう");
    let solo_plan = engine.plan_with_lm(&solo, 0..solo.len(), Some(&lm));
    let solo_str: String = solo_plan
        .segments
        .iter()
        .map(|s| s.shown.as_str())
        .collect();
    assert_eq!(solo_str, "使用");
    let solo_seen = lm.seen_surfaces.lock().unwrap().clone();
    assert!(
        solo_seen.iter().all(|s| !s.ends_with('。')),
        "standalone 1-word lookup must stay unpunctuated, got {solo_seen:?}"
    );

    // 4. Already-punctuated reading (`おなじにしよう。`) must NOT double-append `。`.
    let punct = Reading::untyped("おなじにしよう。");
    let _ = engine.plan_with_lm(&punct, 0..punct.len(), Some(&lm));
    let punct_seen = lm.seen_surfaces.lock().unwrap().clone();
    assert!(
        punct_seen.iter().all(|s| !s.ends_with("。。")),
        "already-punctuated reading must never double-append period: {punct_seen:?}"
    );

    // 5. LM timeout fails closed cleanly to base lattice without mutating base costs.
    let lm_to = PeriodAwareLm {
        seen_surfaces: std::sync::Mutex::new(Vec::new()),
        timeout: true,
    };
    let to_plan = engine.plan_with_lm(&r, 0..r.len(), Some(&lm_to));
    let to_str: String = to_plan.segments.iter().map(|s| s.shown.as_str()).collect();
    assert_eq!(to_str, "同じに使用");
}

#[test]
fn personal_learning_oov_lattice_injection_bunsetsu_head_and_compound_fusion() {
    use crate::dict::compile::{compile, Source};
    use crate::key::Modifiers;
    use crate::learner::PersonalLearner;
    use crate::{Image, Key, KeyEvent, Session, SessionFeatures};

    // Synthetic dictionary where `みたつ -> 未達` is strictly OOV:
    // POS ids: 0=BOS/EOS, 1=noun/unknown_kana, 2=verb, 3=particle/aux, 4=prefix.
    // Bunsetsu boundary: noun(1) -> particle(3) stays ONE segment (`0`),
    // noun(1) -> noun(1) starts a new segment (`1`).
    let meta = "label\tm4-oov-test\nbos_right_id\t0\neos_left_id\t0\n\
        unknown_kana\t1\t1\t9000\t2000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "5 5\n* * 500\n1 3 100\n3 1 100\n";
    let boundary = "* * 1\n1 3 0\n";
    let entries = "\
        み\t見\t1\t1\t1500\n\
        み\t未\t4\t4\t4200\n\
        たつ\t立つ\t2\t2\t1500\n\
        たつ\t達\t1\t1\t4200\n\
        みた\t見た\t2\t2\t1200\n\
        つか\t柄\t1\t1\t1200\n\
        なにが\t何が\t3\t3\t1000\n\
        か\tか\t3\t3\t1000\n\
        か\t禍\t1\t1\t5000\n\
        です\tです\t3\t3\t1000\n\
        です\tデス\t1\t1\t5000\n\
        みなみたつみ\t南巽\t1\t1\t1500\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile m4 oov test dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open m4 oov test dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    let type_str = |s: &mut Session, text: &str| {
        for ch in text.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
    };
    let pick_cand = |s: &mut Session, target: &str| -> String {
        let (lid, cnt) = {
            let r = s.handle_key(KeyEvent::plain(Key::Space));
            (r.candidate_list_id, r.candidate_count as usize)
        };
        let cid = (0..cnt)
            .filter_map(|i| s.candidate(i))
            .find(|c| c.text == target)
            .unwrap_or_else(|| panic!("candidate {target:?} missing"))
            .id;
        s.choose_candidate(lid, cid)
            .expect("choose candidate")
            .commit
            .to_owned()
    };
    let convert_fresh = |learner: &Arc<PersonalLearner>, features: SessionFeatures, input: &str| {
        let mut s = Session::new(Arc::clone(&engine));
        s.set_features(features);
        s.set_learner(Some(Arc::clone(learner)));
        type_str(&mut s, input);
        let out = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
        s.cancel();
        out
    };

    // 1. Baseline without learning splits `みたつ` and `なにがみたつか`.
    let learner = Arc::new(PersonalLearner::new());
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
        "見立つ"
    );
    assert_eq!(
        convert_fresh(
            &learner,
            SessionFeatures::PERSONAL_LEARNING,
            "nanigamitatsuka"
        ),
        "何が見た柄"
    );

    // 2. Fixing adjacent 1-char bound morphemes `見|立つ` -> `未` + `達`
    //    fuses atomically into 1 unigram `みたつ -> 未達` (zero `み -> 未` pollution).
    {
        let mut s = Session::new(Arc::clone(&engine));
        s.set_features(SessionFeatures::PERSONAL_LEARNING);
        s.set_learner(Some(Arc::clone(&learner)));
        type_str(&mut s, "mitatsu");
        assert_eq!(s.handle_key(KeyEvent::plain(Key::Space)).preedit, "見立つ");
        let _ = pick_cand(&mut s, "未");
        assert_eq!(pick_cand(&mut s, "達"), "未達");
    }
    let st = learner.stats().expect("stats");
    assert_eq!(st.unigram_count, 1);
    assert_eq!(st.pair_count, 0);

    // Recalls standalone, in-sentence bunsetsu (without breaking particles!),
    // never splits longer base dictionary word `南巽`, and never pollutes `み`.
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
        "未達"
    );
    assert_eq!(
        convert_fresh(
            &learner,
            SessionFeatures::PERSONAL_LEARNING,
            "nanigamitatsuka"
        ),
        "何が未達か"
    );
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsudesu"),
        "未達です"
    );
    assert_eq!(
        convert_fresh(
            &learner,
            SessionFeatures::PERSONAL_LEARNING,
            "minamitatsumi"
        ),
        "南巽"
    );
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mi"),
        "見"
    );

    // 3. Disabling PERSONAL_LEARNING (e.g. secure input) disables OOV injection.
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::NONE, "mitatsu"),
        "見立つ"
    );
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::NONE, "nanigamitatsuka"),
        "何が見た柄"
    );

    // 4. Single-segment candidate list exposes learned OOV as non-script Composed.
    {
        let mut s = Session::new(Arc::clone(&engine));
        s.set_features(SessionFeatures::PERSONAL_LEARNING);
        s.set_learner(Some(Arc::clone(&learner)));
        type_str(&mut s, "mitatsu");
        let r = s.handle_key(KeyEvent::plain(Key::Space));
        assert_eq!(r.preedit, "未達");
        let first = s.candidate(0).expect("first candidate");
        assert_eq!(first.text, "未達");
        assert_eq!(first.source, CandidateSource::Composed);
    }

    // 5. One `forget_last()` cleanly undoes the fused compound entry.
    assert!(learner.forget_last().expect("forget_last"));
    assert_eq!(learner.stats().expect("stats").unigram_count, 0);
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
        "見立つ"
    );
    assert_eq!(
        convert_fresh(
            &learner,
            SessionFeatures::PERSONAL_LEARNING,
            "nanigamitatsuka"
        ),
        "何が見た柄"
    );

    // 6. Resizing `みたつ` to 1 segment and selecting composed `未達` also
    //    learns and recalls identically across fresh sessions.
    {
        let mut s = Session::new(Arc::clone(&engine));
        s.set_features(SessionFeatures::PERSONAL_LEARNING);
        s.set_learner(Some(Arc::clone(&learner)));
        type_str(&mut s, "mitatsu");
        s.handle_key(KeyEvent::plain(Key::Space));
        let shift_right = KeyEvent {
            key: Key::Right,
            modifiers: Modifiers {
                shift: true,
                ..Modifiers::NONE
            },
        };
        s.handle_key(shift_right);
        s.handle_key(shift_right);
        assert_eq!(pick_cand(&mut s, "未達"), "未達");
    }
    assert_eq!(
        convert_fresh(&learner, SessionFeatures::PERSONAL_LEARNING, "mitatsu"),
        "未達"
    );
    assert_eq!(
        convert_fresh(
            &learner,
            SessionFeatures::PERSONAL_LEARNING,
            "nanigamitatsuka"
        ),
        "何が未達か"
    );

    // 7. Accumulating >= MAX_EXTRA_LATTICE_WORDS (32) unrelated session
    //    adaptations must NEVER crowd out matching persisted M4 OOV words
    //    in either lattice injection or single-segment candidate listing.
    {
        let mut adapt_table = crate::context::AdaptationTable::default();
        for i in 0..40usize {
            adapt_table.record(&format!("むかんけい{i}"), &format!("無関係{i}"));
        }
        let empty_wc = crate::context::WorkContext::default();
        let bias = ConversionBias::from_session(
            SessionFeatures::SESSION_ADAPTATION | SessionFeatures::PERSONAL_LEARNING,
            &empty_wc,
            "",
            &adapt_table,
            Some(learner.as_ref()),
            "なにがみたつか",
        )
        .expect("bias with adaptations + learner");
        let oov = bias.personal_oov_words(engine.dictionary().view(), "なにがみたつか", false);
        assert_eq!(oov.len(), 1);
        assert_eq!(oov[0].reading, "みたつ");
        assert_eq!(oov[0].surface, "未達");

        let plan = engine.plan_with(
            &Reading::untyped("なにがみたつか"),
            0..7,
            Some(Arc::new(bias)),
            None,
        );
        let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
        assert_eq!(shown, "何が未達か");
    }
}

#[test]
fn current_clause_left_context_handles_english_periods_and_unicode_separators() {
    // English sentence-ending periods (Direct mode / bilingual editing) reset clause context.
    assert_eq!(current_clause_left_context(Some("Fixed bug.")), None);
    assert_eq!(current_clause_left_context(Some("Fixed bug. ")), None);
    assert_eq!(current_clause_left_context(Some("\"Fixed bug.\" ")), None);
    assert_eq!(
        current_clause_left_context(Some("Updated README.md. ")),
        None
    );
    assert_eq!(
        current_clause_left_context(Some("Merged PR. 進めて")),
        Some("進めて")
    );
    // Halfwidth / fullwidth Japanese periods and Unicode line/paragraph separators.
    assert_eq!(current_clause_left_context(Some("確認した｡ ")), None);
    assert_eq!(
        current_clause_left_context(Some("提案手法を実装した．進めて")),
        Some("進めて")
    );
    assert_eq!(
        current_clause_left_context(Some("前の行\u{2028}進めて")),
        Some("進めて")
    );
    assert_eq!(current_clause_left_context(Some("段落終端\u{2029} ")), None);
    // Version numbers, decimals, filenames, initialisms, and abbreviations must NOT split.
    assert_eq!(
        current_clause_left_context(Some("v0.3.5 進めて")),
        Some("v0.3.5 進めて")
    );
    assert_eq!(
        current_clause_left_context(Some("3.14 進めて")),
        Some("3.14 進めて")
    );
    assert_eq!(
        current_clause_left_context(Some("３．１４は")),
        Some("３．１４は")
    );
    assert_eq!(
        current_clause_left_context(Some("Next.js 進めて")),
        Some("Next.js 進めて")
    );
    assert_eq!(
        current_clause_left_context(Some("e.g. 進めて")),
        Some("e.g. 進めて")
    );
    assert_eq!(
        current_clause_left_context(Some("Prof. James ")),
        Some("Prof. James")
    );
    assert_eq!(current_clause_left_context(Some("Fig. 1 ")), Some("Fig. 1"));
}

#[test]
fn preceding_sentence_passive_b2_and_lexical_repetition_veto_bypasses_are_blocked() {
    use crate::dict::compile::{compile, Source};
    use crate::{Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures};
    use std::sync::Mutex;

    let meta = "label\tpreceding-repeat-test\nbos_right_id\t0\neos_left_id\t0\n\
        path_cost_margin\t4000\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "3 3\n* * 100\n";
    let boundary = "* * 1\n";
    let entries = "そう\tそう\t1\t1\t1000\n\
        そう\t沿う\t2\t2\t2000\n\
        かんじ\t感じ\t1\t1\t1000\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile preceding repeat dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open preceding repeat dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    struct RepeatInductionMockLm {
        calls: Mutex<Vec<Option<String>>>,
    }
    impl SentenceReranker for RepeatInductionMockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.calls.lock().unwrap().push(None);
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "そう感じ" => -10.0,
                        "沿う感じ" => -26.8, // -16.8 nats context-free -> vetoed!
                        _ => -15.0,
                    })
                    .collect(),
            )
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.calls
                .lock()
                .unwrap()
                .push(Some(left_context.to_owned()));
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "そう感じ" => -10.0,
                        // Whenever left_context contains "沿う" (even stripped to "沿う"),
                        // induction head compresses drop to -3.5 nats (>= -5.5 M4, >= -7.2 B2).
                        "沿う感じ" if left_context.contains("沿う") => -13.5,
                        "沿う感じ" => -26.8,
                        _ => -15.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "repeat-induction-mock"
        }
    }

    let mock = Arc::new(RepeatInductionMockLm {
        calls: Mutex::new(Vec::new()),
    });
    let lm: Arc<dyn SentenceReranker> = Arc::clone(&mock) as Arc<dyn SentenceReranker>;
    let learner = Arc::new(PersonalLearner::new());
    learner
        .record_explicit_choice(None, "そう", "沿う")
        .expect("record unigram");

    let run = |ctx: &str, use_m4: bool| -> (String, Vec<Option<String>>) {
        mock.calls.lock().unwrap().clear();
        let mut s = Session::new(Arc::clone(&engine));
        s.set_lm(Some(Arc::clone(&lm)));
        if use_m4 {
            s.set_learner(Some(Arc::clone(&learner)));
            s.set_features(
                SessionFeatures::WORK_CONTEXT
                    | SessionFeatures::LM_RERANK
                    | SessionFeatures::PERSONAL_LEARNING,
            );
        } else {
            s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        }
        s.set_context(1, ctx);
        for ch in "soukanji".chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
        let out = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
        let calls = mock.calls.lock().unwrap().clone();
        (out, calls)
    };

    // 1. Preceding sentence + bare repeated clause ("方針を確認した。沿う"):
    //    both passive B2 and M4 unigram must strip to context-free None and veto!
    let (out_b2, calls_b2) = run("方針を確認した。沿う", false);
    assert_eq!(out_b2, "そう感じ");
    assert_eq!(
        calls_b2,
        vec![Some("方針を確認した。沿う".to_owned()), None]
    );

    let (out_m4, calls_m4) = run("方針を確認した。沿う", true);
    assert_eq!(out_m4, "そう感じ");
    assert_eq!(
        calls_m4,
        vec![Some("方針を確認した。沿う".to_owned()), None]
    );

    // 2. Completed preceding sentence containing "沿う" ("方針に沿う。"):
    //    cross-sentence lexical repetition triggers context-free recheck and vetoes!
    let (out_sent, calls_sent) = run("方針に沿う。", true);
    assert_eq!(out_sent, "そう感じ");
    assert_eq!(calls_sent, vec![Some("方針に沿う。".to_owned()), None]);
}

#[test]
fn stray_recovery_preserves_m4_oov_lm_veto_and_kana_split_guards() {
    use crate::composer::Composer;
    use crate::dict::compile::{compile, Source};
    use crate::{Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures};

    let meta = "\
label\tstray-invariants
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t6000\t1500
number\t1\t1\t3000
literal\t2\t2\t3000
symbol\t1\t1\t2500
path_cost_margin\t10000
";
    let entries = "\
きょう\t今日\t1\t1\t120
こんにち\t今日\t1\t1\t780
は\tは\t3\t3\t400
こんにちは\tこんにちは\t3\t3\t1300
よんで\t読んで\t1\t1\t1000
よんで\t呼んで\t1\t1\t1200
もらって\tもらって\t3\t3\t1000
み\t見\t1\t1\t1500
たつ\t立つ\t1\t1\t1500
です\tです\t3\t3\t800
";
    let connection = "4 4\n* * 300\n";
    let boundary = "* * 1\n1 3 0\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile stray invariants dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).expect("open");
    let engine = Arc::new(Engine::with_dictionary(dict));

    struct StrayInvariantLm;
    impl SentenceReranker for StrayInvariantLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        // Surface-only LM scores "今日は" higher than "こんにちは",
                        // which must be clamped by splits_kana_word_into_secondary_heteronym!
                        "今日は" => -5.0,
                        "こんにちは" => -12.0,
                        s if s.contains('s')
                            || s.contains('S')
                            || s.contains('A')
                            || s.contains('X') =>
                        {
                            -35.0
                        }
                        "読んでもらって" => -10.0,
                        "呼んでもらって" => -20.0, // -10.0 nats -> vetoed by 5.5-nat guard!
                        "未達です" | "今日は未達です" => -10.0,
                        "見立つです" | "今日は見立つです" => -16.0,
                        _ => -20.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "stray-invariant-lm"
        }
    }
    let lm: Arc<dyn SentenceReranker> = Arc::new(StrayInvariantLm);

    // 1. "konnsnichiha" (intra-word `s` before `ni`) recovers to "こんにちは", NOT split heteronym "今日は".
    let mut comp = Composer::new();
    for ch in "konnsnichiha".chars() {
        comp.insert(ch, engine.romaji());
    }
    let r_greet = comp.reading();
    let plan_greet = engine.plan_with_lm(&r_greet, 0..r_greet.len(), Some(lm.as_ref()));
    let shown_greet: String = plan_greet
        .segments
        .iter()
        .map(|s| s.shown.as_str())
        .collect();
    assert_eq!(shown_greet, "こんにちは");

    // 2. Stray recovery with active M4 learning preserves BOTH M4 OOV ("みたつ -> 未達")
    //    AND the 5.5-nat LM sanity veto against uncontextualized M4 unigram ("よんで -> 呼んで").
    let learner = Arc::new(PersonalLearner::new());
    learner
        .record_explicit_choice(None, "みたつ", "未達")
        .expect("record OOV");
    learner
        .record_explicit_choice(None, "よんで", "呼んで")
        .expect("record unigram");

    let run_session = |keys: &str| -> String {
        let mut s = Session::new(Arc::clone(&engine));
        s.set_lm(Some(Arc::clone(&lm)));
        s.set_learner(Some(Arc::clone(&learner)));
        s.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
        for ch in keys.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
        s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned()
    };

    assert_eq!(run_session("mitatsusdesu"), "未達です");
    assert_eq!(run_session("mitastsudesu"), "未達です");
    assert_eq!(run_session("yonndesmoratte"), "読んでもらって");

    // 3. Segment resize (`Shift+Left` then `Shift+Right`) on a multi-segment
    //    conversion also preserves stray-split M4 OOV recovery in the tail.
    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(Arc::clone(&lm)));
    s.set_learner(Some(Arc::clone(&learner)));
    s.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
    for ch in "kyouhamitastsudesu".chars() {
        s.handle_key(KeyEvent::plain(Key::Char(ch)));
    }
    assert_eq!(
        s.handle_key(KeyEvent::plain(Key::Space)).preedit,
        "今日は未達です"
    );
    s.handle_key(KeyEvent {
        key: Key::Left,
        modifiers: crate::Modifiers::SHIFT,
    });
    let resized = s
        .handle_key(KeyEvent {
            key: Key::Right,
            modifiers: crate::Modifiers::SHIFT,
        })
        .preedit
        .to_owned();
    assert_eq!(resized, "今日は未達です");
}

#[test]
fn stage7_veto_applies_virtual_period_and_heteronym_reading_prior() {
    use crate::dict::compile::{compile, Source};
    use crate::{Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures};
    use std::sync::Mutex;

    // `path_cost_margin = 500` keeps `けが -> 汚` (cost 3800 vs `怪我` 2000) outside
    // lattice `paths`, forcing Stage 7 `segment_override_vetoed_by_lm` to evaluate it!
    // Meanwhile `汚` has primary reading `よご` (cost 1000) at the same POS=(1,1), giving
    // `けが -> 汚` a heteronym reading log-prior of -(3800 - 1000)/500 = -5.6 nats
    // (0.5 * -5.6 = -2.8 nats after gamma), AND `おなじにしよう` triggers `virtual_period`.
    let meta = "label\tstage7-prior-period\nbos_right_id\t0\neos_left_id\t0\n\
        path_cost_margin\t1200\n\
        unknown_kana\t1\t1\t9000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let entries = "\
        けが\t怪我\t1\t1\t2000\n\
        けが\t汚\t1\t1\t4200\n\
        よご\t汚\t1\t1\t1000\n\
        おなじに\t同じに\t1\t1\t0\n\
        しよう\t使用\t2\t2\t0\n\
        しよ\tしよ\t3\t3\t26\n\
        う\tう\t4\t4\t0\n\
        。\t。\t5\t5\t0\n";
    let connection = "\
        6 6\n\
        * * 500\n\
        2 0 300\n\
        2 5 2091\n\
        4 0 259\n\
        4 5 848\n\
        5 0 0\n";
    let boundary = "* * 1\n3 4 0\n";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile stage7 dict")
    .image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open stage7 dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    struct Stage7MockLm {
        last_pair: Mutex<Vec<String>>,
    }
    impl SentenceReranker for Stage7MockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            if surfaces.len() == 2 {
                *self.last_pair.lock().unwrap() =
                    surfaces.iter().map(|s| (*s).to_owned()).collect();
            }
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "怪我同じに使用。" => -25.0,
                        "怪我同じにしよう。" => -20.0,
                        // Surface LM drop is -4.0 nats (>= -5.5 without reading prior!),
                        // BEFORE adding gamma * (-6.4) = -3.2 nats -> adjusted -7.2 < -5.5 -> VETO!
                        "汚同じにしよう。" => -24.0,
                        _ => -30.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "stage7-mock"
        }
    }

    let mock = Arc::new(Stage7MockLm {
        last_pair: Mutex::new(Vec::new()),
    });
    let lm: Arc<dyn SentenceReranker> = Arc::clone(&mock) as Arc<dyn SentenceReranker>;
    let learner = Arc::new(PersonalLearner::new());
    learner
        .record_explicit_choice(None, "けが", "汚")
        .expect("record けが->汚");

    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(lm));
    s.set_learner(Some(learner));
    s.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
    for ch in "kegaonajinishiyou".chars() {
        s.handle_key(KeyEvent::plain(Key::Char(ch)));
    }
    let out = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
    assert_eq!(out, "怪我同じにしよう");
    let pair = mock.last_pair.lock().unwrap().clone();
    assert_eq!(pair, vec!["怪我同じにしよう。", "汚同じにしよう。"]);
}

#[test]
fn resize_focused_demotes_detached_kana_digit_and_forwards_lm_prefix() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::RankingParts;
    use crate::dict::{Specials, WordClass};
    use crate::{Image, Key, KeyEvent, Modifiers, Session, SessionFeatures};
    use std::sync::Mutex;

    // Reproduces the `向こうにお願い` + `Shift+←` detached-digit trap under PairRanker:
    // - `BOS(0) -> 2(pos=3 [number])` (`100`) is cheaper than `BOS(0) -> に(pos=2)` (`2500`),
    //   which previously turned `におねがい` after `Shift+←` into `2お願い`!
    // - Because `2` (`number`) has a segment boundary before `お願い` (`3 -> 1` boundary = true),
    //   `detached_kana_digit_path_penalty` penalizes the detached kana-to-ASCII-digit
    //   `2` by `+3,000`, keeping `に｜お願い` cleanly at #1 while leaving typed digits
    //   (`2おねがい`) and counter-attached numerals (`2にん`) completely untouched.
    let mut connection = vec![500i16; 25];
    connection[2] = 2500; // 0 -> 2 (BOS -> particle に)
    connection[3] = 100; // 0 -> 3 (BOS -> number 2)
    connection[5 + 2] = -400; // 1 -> 2 (noun -> particle に)
    connection[5 + 3] = 1800; // 1 -> 3 (noun -> number 2)
    connection[2 * 5 + 1] = 0; // 2 -> 1 (particle に -> noun お願い)
    connection[3 * 5 + 4] = 0; // 3 -> 4 (number 2 -> counter 人)
    let mut boundary = vec![true; 25];
    boundary[5 + 2] = false; // 1 -> 2 (向こう + に is one segment initially)
    boundary[3 * 5 + 4] = false; // 3 -> 4 (2 + 人 is one segment)

    let parts = Parts {
        label: "resize-pos-test".to_owned(),
        specials: Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 1,
                right: 1,
                cost: 9000,
            },
            unknown_kana_per_char: 1000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 3,
                right: 3,
                cost: 900,
            },
            literal: WordClass {
                left: 1,
                right: 1,
                cost: 900,
            },
            symbol: WordClass {
                left: 1,
                right: 1,
                cost: 900,
            },
            path_cost_margin: 5000,
        },
        right_count: 5,
        left_count: 5,
        connection,
        boundary,
        entries: vec![
            PartEntry {
                reading: "むこう".to_owned(),
                surface: "向こう".to_owned(),
                left: 1,
                right: 1,
                cost: 1000,
            },
            PartEntry {
                reading: "に".to_owned(),
                surface: "に".to_owned(),
                left: 2,
                right: 2,
                cost: 500,
            },
            PartEntry {
                reading: "に".to_owned(),
                surface: "2".to_owned(),
                left: 3,
                right: 3,
                cost: 500,
            },
            PartEntry {
                reading: "おねがい".to_owned(),
                surface: "お願い".to_owned(),
                left: 1,
                right: 1,
                cost: 1000,
            },
            PartEntry {
                reading: "にん".to_owned(),
                surface: "人".to_owned(),
                left: 4,
                right: 4,
                cost: 500,
            },
        ],
        ranking: Some(RankingParts {
            pos_classes: vec![0; 5],
            ..RankingParts::default()
        }),
    };
    let bytes = build(parts).expect("compile resize-pos dict").image;
    let dict = Dictionary::from_image(Image::new(bytes)).expect("open resize-pos dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    // Counter-attached kana numeral (`ににん` -> `2人`) stays untouched.
    let counter_r = Reading::untyped("ににん");
    assert_eq!(
        engine.plan(&counter_r, 0..counter_r.len()).segments[0].shown,
        "2人"
    );

    struct SeenCtxLm {
        seen: Mutex<Vec<Option<String>>>,
    }
    impl SentenceReranker for SeenCtxLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.seen.lock().unwrap().push(None);
            Some(vec![0.0; surfaces.len()])
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.seen
                .lock()
                .unwrap()
                .push(Some(left_context.to_owned()));
            Some(vec![0.0; surfaces.len()])
        }
        fn label(&self) -> &str {
            "seen-ctx-lm"
        }
    }

    let seen_lm = Arc::new(SeenCtxLm {
        seen: Mutex::new(Vec::new()),
    });
    let lm_trait: Arc<dyn SentenceReranker> = Arc::clone(&seen_lm) as Arc<dyn SentenceReranker>;

    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(lm_trait));
    s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);

    for ch in "mukounionegai".chars() {
        s.handle_key(KeyEvent::plain(Key::Char(ch)));
    }
    let init = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(init.preedit, "向こうにお願い");
    assert_eq!(init.segment_count, 2);
    seen_lm.seen.lock().unwrap().clear();

    // Shrink segment 0 (`むこうに` -> `むこう`): tail `におねがい` must stay `にお願い`
    // (`向こう` | `に` | `お願い`), never `向こう2お願い`, AND empty-initial-context
    // WORK_CONTEXT | LM_RERANK must pass `"向こう"` as `lm_left_context`!
    let shrunk = s.handle_key(KeyEvent::with(Key::Left, Modifiers::SHIFT));
    assert_eq!(shrunk.preedit, "向こうにお願い");
    assert_eq!(shrunk.segment_count, 3);
    assert_eq!(s.segment(0).unwrap().text, "向こう");
    assert_eq!(s.segment(1).unwrap().text, "に");
    assert_eq!(s.segment(2).unwrap().text, "お願い");
    assert_eq!(
        *seen_lm.seen.lock().unwrap(),
        vec![Some("向こう".to_owned())]
    );

    // Moving focus to segment 1 (`に`) keeps `に` at #1 while `2` remains selectable.
    let moved = s.handle_key(KeyEvent::plain(Key::Right));
    assert_eq!(moved.focused_segment, 1);
    assert_eq!(s.candidate(0).unwrap().text, "に");

    // Move back to segment 0 and grow (`Shift+→`) restores `向こうに` | `お願い`.
    let _ = s.handle_key(KeyEvent::plain(Key::Left));
    let grown = s.handle_key(KeyEvent::with(Key::Right, Modifiers::SHIFT));
    assert_eq!(grown.preedit, "向こうにお願い");
    assert_eq!(grown.segment_count, 2);
}

#[test]
fn diverse_confusion_set_probes_rescue_buried_later_clause_and_recombine_spans() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    // Build a 4-clause synthetic dictionary where Clauses 0..2 each have 3 close
    // low-cost variants (+40, +80 -> 3^3 = 27 combinations within +240 cost that
    // crowd out flat global N-best), while Clause 3 has a +1400 domain homophone
    // (`決裁` vs `決済`) that the LM strongly prefers.
    let meta = "\
label\tdiverse-probe-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
    let entries = "\
あさ\t朝\t1\t1\t1000
あさ\t麻\t1\t1\t1040
あさ\t浅\t1\t1\t1080
ひる\t昼\t1\t1\t1000
ひる\t蛭\t1\t1\t1040
ひる\t干る\t1\t1\t1080
よる\t夜\t1\t1\t1000
よる\t寄る\t1\t1\t1040
よる\t因る\t1\t1\t1080
は\tは\t2\t2\t100
も\tも\t2\t2\t100
に\tに\t2\t2\t100
けっさい\t決済\t1\t1\t2000
けっさい\t決裁\t1\t1\t3400
";
    let connection = "3 3\n* * 200\n1 2 0\n2 1 100\n";
    let boundary = "* * 1\n* 2 0\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    struct PreferKessaiLm;
    impl SentenceReranker for PreferKessaiLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        let mut score = -20.0f32;
                        if s.starts_with("朝は昼も夜に") {
                            score += 4.0;
                        }
                        if s.ends_with("決裁") {
                            score += 6.0;
                        }
                        score
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "prefer-kessai"
        }
    }

    let reading = Reading::untyped("あさはひるもよるにけっさい");
    let base_segs = engine.convert(&reading, 0..reading.len());
    let base_text: String = base_segs
        .iter()
        .map(|seg| seg.candidates[0].surface.as_str())
        .collect();
    assert_eq!(base_text, "朝は昼も夜に決済");

    let lm_segs = engine.convert_with_lm(&reading, 0..reading.len(), Some(&PreferKessaiLm));
    let lm_text: String = lm_segs
        .iter()
        .map(|seg| seg.candidates[0].surface.as_str())
        .collect();
    assert_eq!(
        lm_text, "朝は昼も夜に決裁",
        "morpheme/clause probe + diverse shortlist must rescue buried 4th-clause homophone"
    );

    // Intra-segment two-word compound recombination: `じき + こうてい` inside a
    // single compound segment (`boundary` = 0 between POS 1 and POS 1).
    let comp_boundary = "* * 0\n";
    let comp_entries = "\
じき\t時期\t1\t1\t1000
じき\t次期\t1\t1\t1300
こうてい\t工程\t1\t1\t1000
こうてい\t皇帝\t1\t1\t1350
";
    let comp_compiled = compile(&Source {
        meta,
        entries: &[comp_entries],
        connection,
        boundary: comp_boundary,
    })
    .unwrap();
    let comp_dict = Dictionary::from_image(Image::new(comp_compiled.image)).unwrap();
    let p_base = SentencePath {
        cost: 2000,
        words: vec![
            crate::candidate::Word {
                reading: "じき".into(),
                surface: "時期".into(),
                left: 1,
                right: 1,
                cost: 1000,
                from_dictionary: true,
            },
            crate::candidate::Word {
                reading: "こうてい".into(),
                surface: "工程".into(),
                left: 1,
                right: 1,
                cost: 1000,
                from_dictionary: true,
            },
        ],
        segments: std::iter::once(0..2).collect(),
    };
    let mut p_left = p_base.clone();
    p_left.cost = 2300;
    p_left.words[0].surface = "次期".into();
    let mut p_right = p_base.clone();
    p_right.cost = 2350;
    p_right.words[1].surface = "皇帝".into();

    struct IntraSegRecombLm;
    impl SentenceReranker for IntraSegRecombLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| match s {
                        "時期工程" => -20.0,
                        "次期工程" => -15.5,
                        "時期皇帝" => -15.0,
                        _ => -25.0,
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "intra-seg-recomb"
        }
    }

    let paths = vec![p_base, p_left, p_right];
    let mut costs = vec![2000, 2300, 2350];
    let (_out, ov) = super::lm_rerank::apply_lm_rerank_factorized(
        comp_dict.view(),
        &mut costs,
        &paths,
        &IntraSegRecombLm,
        None,
        true,
    );
    let ov = ov.expect("non-overlapping words inside one compound segment must recombine");
    assert_eq!(ov.replacements, vec![(0, "次期皇帝".to_owned())]);
}

#[test]
fn vc_transposition_rescues_pre_punct_clause_final_and_mid_clause_while_protecting_noun_slots() {
    use crate::composer::Composer;
    use crate::dict::compile::{compile, Source};
    use crate::{Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures};

    let meta = "\
label\tvc-transposition-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t3\t3\t900
";
    let entries = "\
こちら\tこちら\t1\t1\t800
さいかい\t再開\t1\t1\t900
かのう\t可能\t1\t1\t900
に\tに\t2\t2\t400
なって\tなって\t1\t1\t700
います\tいます\t1\t1\t600
か\tか\t2\t2\t400
？\t？\t3\t3\t400
へんこう\t変更\t1\t1\t900
して\tして\t1\t1\t600
ました\tました\t1\t1\t700
いました\tいました\t1\t1\t700
しりょう\t資料\t1\t1\t900
もんだい\t問題\t1\t1\t900
を\tを\t2\t2\t300
みる\t見る\t1\t1\t800
とく\t解く\t1\t1\t800
";
    let connection = "4 4\n* * 150\n1 2 0\n2 1 100\n2 3 0\n";
    let boundary = "* * 1\n* 2 0\n* 3 0\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile vc transposition dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Arc::new(Engine::with_dictionary(dict));

    struct MockVcLm;
    impl SentenceReranker for MockVcLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        let s = s.trim_end_matches('。');
                        match s {
                            "こちら再開可能になっていますか？" => -6.0,
                            "こちら再開可能になっています？" => -22.0,
                            "こちら再開可能になっています" => -12.0,
                            "こちら再開可能になっていますか" => -6.5,
                            "変更してました" => -6.0,
                            "変更しえました" | "変更ました" => -26.0,
                            // Noun + case particle slots (`資料kを見る`, `問題jを解く`) license
                            // canonical labels (`A`/`X`/`K`/`J`) while deletion is ungrammatical.
                            "資料Aを見る" | "資料Xを見る" | "資料Kを見る" => -9.0,
                            "資料kを見る" => -14.0,
                            "資料を見る" => -23.5,
                            "資料かを見る" => -34.0,
                            "問題Aを解く" | "問題Xを解く" | "問題Jを解く" => -9.5,
                            "問題jを解く" => -14.5,
                            "問だを解く" | "問題を解く" => -25.0,
                            "問だじを解く" => -36.0,
                            _ if s.contains('A') || s.contains('X') => -34.0,
                            _ if s.chars().any(|c| c.is_ascii_alphabetic()) => -33.0,
                            _ => -28.0,
                        }
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "mock-vc-lm"
        }
    }

    let lm: Arc<dyn SentenceReranker> = Arc::new(MockVcLm);

    // 1. Pre-punctuation V-C transposition (`...あk？` -> `...か？`) via live Session keystrokes,
    //    verifying candidate #2 raw fallback, Escape raw reading restore, and 0 M4 pollution.
    let learner = Arc::new(PersonalLearner::new());
    let mut s = Session::new(Arc::clone(&engine));
    s.set_lm(Some(Arc::clone(&lm)));
    s.set_learner(Some(Arc::clone(&learner)));
    s.set_features(
        SessionFeatures::LM_RERANK
            | SessionFeatures::SESSION_ADAPTATION
            | SessionFeatures::PERSONAL_LEARNING,
    );

    for ch in "kochirasaikaikanouninatteimasuak?".chars() {
        s.handle_key(KeyEvent::plain(Key::Char(ch)));
    }
    let out = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(out.preedit, "こちら再開可能になっていますか？");
    let last_seg = out.segment_count - 1;
    for _ in 0..last_seg {
        s.handle_key(KeyEvent::plain(Key::Right));
    }
    assert!(
        s.candidate(1).unwrap().text.contains("あk"),
        "candidate #2 must preserve raw stray `あk` surface, got {:?}",
        s.candidate(1)
    );
    // Escape restores exact raw preedit (`...あk？`), then re-pressing Space + Enter commits cleanly
    // without recording stray segments into M4 personal learner.
    let esc = s.handle_key(KeyEvent::plain(Key::Escape));
    assert_eq!(esc.preedit, "こちらさいかいかのうになっていますあk？");
    let reconv = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(reconv.preedit, "こちら再開可能になっていますか？");
    let committed = s.handle_key(KeyEvent::plain(Key::Enter));
    assert_eq!(committed.commit, "こちら再開可能になっていますか？");
    let stats = learner.stats().unwrap();
    assert_eq!(
        (stats.unigram_count, stats.pair_count),
        (0, 0),
        "stray/transposition commits must record 0 M4 entries"
    );

    // 2. Clause-final unpunctuated V-C transposition (`...あk` + Space flushes pending `k` as stray).
    for ch in "kochirasaikaikanouninatteimasuak".chars() {
        s.handle_key(KeyEvent::plain(Key::Char(ch)));
    }
    let out_final = s.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(out_final.preedit, "こちら再開可能になっていますか");
    let esc_final = s.handle_key(KeyEvent::plain(Key::Escape));
    assert_eq!(esc_final.preedit, "こちらさいかいかのうになっていますあk");
    let _ = s.handle_key(KeyEvent::plain(Key::Escape));

    // 3. Mid-clause V-C transposition (`henkoushietmashita` -> `変更してました`).
    let mut comp = Composer::new();
    for ch in "henkoushietmashita".chars() {
        comp.insert(ch, engine.romaji());
    }
    let mid_r = comp.reading();
    let mid_plan = engine.plan_with_lm(&mid_r, 0..mid_r.len(), Some(lm.as_ref()));
    let mid_shown: String = mid_plan
        .segments
        .iter()
        .map(|seg| seg.shown.as_str())
        .collect();
    assert_eq!(mid_shown, "変更してました");

    // 4. Post-noun vowel-ending variable slots (`資料kを見る`, `問題jを解く`) are strictly protected.
    for (typed, expected) in [
        ("shiryoukwomiru", "資料kを見る"),
        ("mondaijwotoku", "問題jを解く"),
    ] {
        let mut c = Composer::new();
        for ch in typed.chars() {
            c.insert(ch, engine.romaji());
        }
        let r = c.reading();
        let p = engine.plan_with_lm(&r, 0..r.len(), Some(lm.as_ref()));
        let text: String = p.segments.iter().map(|seg| seg.shown.as_str()).collect();
        assert_eq!(
            text, expected,
            "protected post-noun slot `{typed}` must stay `{expected}`"
        );
    }
}

#[test]
fn unscored_path_node_splice_and_pass2_beam_refinement_promote_multi_clause_optimum() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    // 3-clause sentence where Clause 0 (`きかん`: 期間 -> 機関) and Clause 2
    // (`こうしん`: 更新 -> 行進) each have 1-edit improvements scored in Pass 1,
    // while their 2-edit combination (`機関の記録を行進`) sits outside Pass 1's
    // `K <= 16` shortlist due to 5 intermediate variants on Clause 1 (`きろく`),
    // verifying unscored-path node splicing + Pass-2 causal verification.
    let meta = "\
label\tpass2-beam-splice-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
    let entries = "\
きかん\t期間\t1\t1\t1000
きかん\t機関\t1\t1\t1700
の\tの\t2\t2\t100
きろく\t記録\t1\t1\t1000
きろく\t貴録\t1\t1\t1030
きろく\t記禄\t1\t1\t1060
きろく\t季録\t1\t1\t1090
きろく\t希録\t1\t1\t1120
きろく\t基録\t1\t1\t1150
を\tを\t2\t2\t100
こうしん\t更新\t1\t1\t1000
こうしん\t行進\t1\t1\t1750
";
    let connection = "3 3\n* * 150\n1 2 0\n2 1 100\n";
    let boundary = "* * 1\n* 2 0\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile pass2 splice dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    struct MultiClauseSpliceLm;
    impl SentenceReranker for MultiClauseSpliceLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        let s = s.trim_end_matches('。');
                        let mut lp = -24.0f32;
                        if s.starts_with("機関の") {
                            lp += 4.5;
                        }
                        if s.contains("の記録を") {
                            lp += 3.0;
                        }
                        if s.ends_with("を行進") {
                            lp += 4.8;
                        }
                        lp
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "multi-clause-splice-lm"
        }
    }

    let r = Reading::untyped("きかんのきろくをこうしん");
    let segs = engine.convert_with_lm(&r, 0..r.len(), Some(&MultiClauseSpliceLm));
    let text: String = segs
        .iter()
        .map(|s| s.candidates[0].surface.as_str())
        .collect();
    assert_eq!(text, "機関の記録を行進");
}

#[test]
fn cross_pos_nominal_heteronym_prior_penalizes_secondary_reading_without_affix_contamination() {
    use crate::candidate::Word;
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        RankingConfig, RankingParts, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_VERB,
    };
    use crate::dict::{Image, Specials, WordClass};

    // POS 0: BOS/EOS (POS_OTHER)
    // POS 1: 名詞,一般 (POS_NOMINAL, BOS->1 = 1000, 1->EOS = 300)
    // POS 2: 名詞,非自立,副詞可能,外 (POS_NOMINAL, BOS->2 = 6900, 2->EOS = 1300)
    // POS 3: 名詞,接尾,一般 (POS_OTHER affix, BOS->3 = 3200, 3->EOS = 300)
    // POS 4: 動詞,自立 (POS_VERB, BOS->4 = 1000, 4->EOS = 300)
    // POS 5: 助詞 (POS_PART_CASE_TOPIC)
    let n = 6usize;
    let mut connection = vec![500i16; n * n];
    connection[1] = 1000;
    connection[n] = 300;
    connection[2] = 6900;
    connection[2 * n] = 1300;
    connection[3] = 3200;
    connection[3 * n] = 300;
    connection[4] = 1000;
    connection[4 * n] = 300;
    let boundary = vec![true; n * n];

    let entries = vec![
        // `外`: primary `そと` (POS 1: 1000 + 4200 + 300 = 5500),
        // secondary `ほか` (POS 1: 1000 + 5800 + 300 = 7100; POS 2: 6900 + 20 + 1300 = 8220).
        PartEntry {
            reading: "そと".into(),
            surface: "外".into(),
            left: 1,
            right: 1,
            cost: 4200,
        },
        PartEntry {
            reading: "ほか".into(),
            surface: "外".into(),
            left: 1,
            right: 1,
            cost: 5800,
        },
        PartEntry {
            reading: "ほか".into(),
            surface: "外".into(),
            left: 2,
            right: 2,
            cost: 20,
        },
        // `内`: standalone `うち` (POS 1: 1000 + 5100 + 300 = 6400) vs bound suffix `ない`
        // (POS 3: 3200 + 14 + 300 = 3514). Suffix POS 3 (`POS_OTHER`) must NOT penalize `うち`.
        PartEntry {
            reading: "うち".into(),
            surface: "内".into(),
            left: 1,
            right: 1,
            cost: 5100,
        },
        PartEntry {
            reading: "ない".into(),
            surface: "内".into(),
            left: 3,
            right: 3,
            cost: 14,
        },
        // `出`: noun `しゅつ` (POS 1: 1000 + 5100 + 300 = 6400) vs verb stem `で`
        // (POS 4 `POS_VERB`: 1000 + 2700 + 300 = 4000). Verb stem must NOT penalize noun `しゅつ`.
        PartEntry {
            reading: "しゅつ".into(),
            surface: "出".into(),
            left: 1,
            right: 1,
            cost: 5100,
        },
        PartEntry {
            reading: "で".into(),
            surface: "出".into(),
            left: 4,
            right: 4,
            cost: 2700,
        },
    ];
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 1,
            right: 1,
            cost: 8000,
        },
        unknown_kana_per_char: 2000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 3000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 6000,
        },
        symbol: WordClass {
            left: 1,
            right: 1,
            cost: 3000,
        },
        path_cost_margin: 7000,
    };
    let ranking = Some(RankingParts {
        config: RankingConfig::default(),
        pairs: Vec::new(),
        preferences: Vec::new(),
        pos_classes: vec![
            POS_OTHER,
            POS_NOMINAL,
            POS_NOMINAL,
            POS_OTHER,
            POS_VERB,
            POS_PART_CASE_TOPIC,
        ],
    });
    let compiled = build(Parts {
        label: "cross-pos-heteronym-test".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking,
    })
    .expect("build cross-pos heteronym dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let view = dict.view();

    // 1. `外` read as `ほか` via lexicalized POS 2 (`cost=20`) is no longer blind:
    //    `min_energy = 5500` (`そと`), `target_energy = 7100` (`ほか` POS 1) -> `-(1600)/500 = -3.2`.
    let w_hoka = Word {
        reading: "ほか".into(),
        surface: "外".into(),
        left: 2,
        right: 2,
        cost: 20,
        from_dictionary: true,
    };
    let prior_hoka = super::lm_rerank::word_heteronym_log_reading_prior(view, &w_hoka);
    assert!(
        (prior_hoka - (-3.2)).abs() < 1e-6,
        "expected -3.2 nats on cross-POS `ほか -> 外`, got {prior_hoka}"
    );

    // 2. Primary reading `そと -> 外` has zero penalty (`0.0`).
    let w_soto = Word {
        reading: "そと".into(),
        surface: "外".into(),
        left: 1,
        right: 1,
        cost: 4200,
        from_dictionary: true,
    };
    assert_eq!(
        super::lm_rerank::word_heteronym_log_reading_prior(view, &w_soto),
        0.0
    );

    // 3. Standalone `うち -> 内` (`POS_NOMINAL`) is NOT penalized by suffix `ない -> 内` (`POS_OTHER`).
    let w_uchi = Word {
        reading: "うち".into(),
        surface: "内".into(),
        left: 1,
        right: 1,
        cost: 5100,
        from_dictionary: true,
    };
    assert_eq!(
        super::lm_rerank::word_heteronym_log_reading_prior(view, &w_uchi),
        0.0
    );

    // 4. Noun `しゅつ -> 出` (`POS_NOMINAL`) is NOT penalized by verb stem `で -> 出` (`POS_VERB`).
    let w_shutsu = Word {
        reading: "しゅつ".into(),
        surface: "出".into(),
        left: 1,
        right: 1,
        cost: 5100,
        from_dictionary: true,
    };
    assert_eq!(
        super::lm_rerank::word_heteronym_log_reading_prior(view, &w_shutsu),
        0.0
    );
}

#[test]
fn pair_ranker_cooccurrence_margin_is_not_eroded_by_static_rarity_taper() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        PairPosition, RankingConfig, RankingPair, RankingParts, POS_NOMINAL, POS_OTHER,
        POS_PART_CASE_TOPIC, POS_VERB,
    };
    use crate::dict::{Image, Specials, WordClass};

    // `記者` has cheaper raw lattice cost (4378) than `汽車` (5606, +1228),
    // while `PairRanker` awards `(汽車, 来る, after, weight=3)` (-2400), making
    // `汽車が来る` `B0+P` leader by 1,172 points. Because `記者` is cheaper in
    // raw lattice (`lattice_gap == 0`), `static_part` is `0 <= knee`, so the
    // 1,172-point co-occurrence margin is preserved untapered against a 3.8-nat
    // (`1,064`-point) unigram-biased LM preference for `記者が来る`.
    let n = 4usize;
    let connection = vec![100i16; n * n];
    let mut boundary = vec![true; n * n];
    boundary[n + 2] = false; // noun + particle in one segment
    let entries = vec![
        PartEntry {
            reading: "きしゃ".into(),
            surface: "記者".into(),
            left: 1,
            right: 1,
            cost: 4378,
        },
        PartEntry {
            reading: "きしゃ".into(),
            surface: "汽車".into(),
            left: 1,
            right: 1,
            cost: 5606,
        },
        PartEntry {
            reading: "が".into(),
            surface: "が".into(),
            left: 2,
            right: 2,
            cost: 200,
        },
        PartEntry {
            reading: "くる".into(),
            surface: "来る".into(),
            left: 3,
            right: 3,
            cost: 2000,
        },
    ];
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 1,
            right: 1,
            cost: 8000,
        },
        unknown_kana_per_char: 2000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 3000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 6000,
        },
        symbol: WordClass {
            left: 1,
            right: 1,
            cost: 3000,
        },
        path_cost_margin: 7000,
    };
    let ranking = Some(RankingParts {
        config: RankingConfig::default(),
        pairs: vec![RankingPair {
            target_surface: "汽車".into(),
            target_reading: "きしゃ".into(),
            cue_surface: "来る".into(),
            cue_reading: "くる".into(),
            position: PairPosition::After,
            weight: 3,
        }],
        preferences: Vec::new(),
        pos_classes: vec![POS_OTHER, POS_NOMINAL, POS_PART_CASE_TOPIC, POS_VERB],
    });
    let compiled = build(Parts {
        label: "untapered-pair-margin-test".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking,
    })
    .expect("build untapered pair margin dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    struct ReporterBiasedLm;
    impl SentenceReranker for ReporterBiasedLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        let s = s.trim_end_matches('。');
                        if s.starts_with("記者") {
                            -21.33f32
                        } else if s.starts_with("汽車") {
                            -25.13f32
                        } else {
                            -35.0f32
                        }
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "reporter-biased-lm"
        }
    }

    let r = Reading::untyped("きしゃがくる");
    let segs = engine.convert_with_lm(&r, 0..r.len(), Some(&ReporterBiasedLm));
    let shown: String = segs
        .iter()
        .map(|s| s.candidates[0].surface.as_str())
        .collect();
    assert_eq!(shown, "汽車が来る");
}

#[test]
fn unpunctuated_clause_final_period_excludes_trailing_particles() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        RankingConfig, RankingParts, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_FINAL, POS_SYMBOL,
        POS_VERB,
    };
    use crate::dict::{Dictionary, Image, Specials, WordClass};

    // IDs: 0=BOS/EOS, 1=noun, 2=suffix(-下), 3=final_particle(か), 4=verb_stem(し),
    // 5=aux(よう), 6=period(。), 7=unknown
    let n = 8usize;
    let mut connection = vec![500i16; n * n];
    let idx = |r: usize, l: usize| r * n + l;
    // Noun/suffix `下` resists `。` (+1800 gap: EOS=300, period=2100)
    connection[idx(2, 0)] = 300;
    connection[idx(2, 6)] = 2_100;
    // Final particle `か` terminates cheaply (+400 gap: EOS=200, period=600)
    connection[idx(3, 0)] = 200;
    connection[idx(3, 6)] = 600;
    // Aux `よう` terminates cheaply (+400 gap: EOS=200, period=600)
    connection[idx(5, 0)] = 200;
    connection[idx(5, 6)] = 600;
    // Verbal noun `使用` (id=1) resists `。` (+1800 gap)
    connection[idx(1, 0)] = 300;
    connection[idx(1, 6)] = 2_100;

    let boundary = vec![false; n * n];
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 7,
            right: 7,
            cost: 8_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 7,
            right: 7,
            cost: 8_000,
        },
        literal: WordClass {
            left: 7,
            right: 7,
            cost: 8_000,
        },
        symbol: WordClass {
            left: 6,
            right: 6,
            cost: 8_000,
        },
        path_cost_margin: 7_000,
    };
    let entries = vec![
        PartEntry {
            reading: "。".into(),
            surface: "。".into(),
            left: 6,
            right: 6,
            cost: 1_000,
        },
        PartEntry {
            reading: "げんかいの".into(),
            surface: "限界の".into(),
            left: 1,
            right: 1,
            cost: 2_500,
        },
        PartEntry {
            reading: "じょうきょう".into(),
            surface: "状況".into(),
            left: 1,
            right: 1,
            cost: 2_500,
        },
        PartEntry {
            reading: "か".into(),
            surface: "下".into(),
            left: 2,
            right: 2,
            cost: 1_800,
        },
        PartEntry {
            reading: "か".into(),
            surface: "か".into(),
            left: 3,
            right: 3,
            cost: 2_050,
        },
        PartEntry {
            reading: "てすとを".into(),
            surface: "テストを".into(),
            left: 1,
            right: 1,
            cost: 2_500,
        },
        PartEntry {
            reading: "しよう".into(),
            surface: "使用".into(),
            left: 1,
            right: 1,
            cost: 2_500,
        },
        PartEntry {
            reading: "し".into(),
            surface: "し".into(),
            left: 4,
            right: 4,
            cost: 1_400,
        },
        PartEntry {
            reading: "よう".into(),
            surface: "よう".into(),
            left: 5,
            right: 5,
            cost: 1_400,
        },
    ];
    let ranking = Some(RankingParts {
        config: RankingConfig::default(),
        pairs: Vec::new(),
        preferences: Vec::new(),
        pos_classes: vec![
            POS_OTHER,
            POS_NOMINAL,
            POS_OTHER,
            POS_PART_FINAL,
            POS_VERB,
            POS_AUX,
            POS_SYMBOL,
            POS_OTHER,
        ],
    });
    let compiled = build(Parts {
        label: "particle-period-test".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking,
    })
    .expect("build particle period test dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    // Trailing particle `か` (`状況+か`) must NOT trigger virtual `。` against `状況下`.
    let r_particle = Reading::untyped("げんかいのじょうきょうか");
    let insp_particle = engine
        .inspect_lm_shortlist(&r_particle, 0..r_particle.len(), None)
        .expect("shortlist for particle case");
    assert!(
        !insp_particle.virtual_period,
        "particle `か` must not trigger virtual period against kanji suffix `下`"
    );

    // Trailing auxiliary `よう` (`し+よう`) MUST still trigger virtual `。` against `使用`.
    let r_aux = Reading::untyped("てすとをしよう");
    let insp_aux = engine
        .inspect_lm_shortlist(&r_aux, 0..r_aux.len(), None)
        .expect("shortlist for aux case");
    assert!(
        insp_aux.virtual_period,
        "auxiliary `よう` must still trigger virtual period against bare verbal noun `使用`"
    );
}

#[test]
fn long_loanword_katakana_oov_emits_beyond_6_chars_without_absorbing_particle() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::{Dictionary, Image, Specials, WordClass};

    let n = 4usize;
    let mut connection = vec![400i16; n * n];
    // Noun -> particle `を` connects cheaply (-400).
    connection[n + 2] = -400;
    let mut boundary = vec![false; n * n];
    boundary[2 * n + 3] = true;
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 1,
            right: 1,
            cost: 3_500,
        },
        unknown_kana_per_char: 2_300,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
        },
        symbol: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
        },
        path_cost_margin: 7_000,
    };
    let entries = vec![
        PartEntry {
            reading: "を".into(),
            surface: "を".into(),
            left: 2,
            right: 2,
            cost: 1_500,
        },
        PartEntry {
            reading: "つかう".into(),
            surface: "使う".into(),
            left: 3,
            right: 3,
            cost: 2_500,
        },
    ];
    let compiled = build(Parts {
        label: "long-oov-kata-test".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: None,
    })
    .expect("build long oov kata dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    // 9-character OOV loanword (`> unknown_kana_max_chars = 6`) containing `ー` and `でぃ`:
    let r = Reading::untyped("しゅれーでぃんがーをつかう");
    let segs = engine.convert(&r, 0..r.len());
    let shown: String = segs
        .iter()
        .map(|s| s.candidates[0].surface.as_str())
        .collect();
    assert_eq!(shown, "シュレーディンガーを使う");
}

#[test]
fn intra_clause_cross_boundary_pair_ranker_forwards_same_clause_cues_and_blocks_cross_sentence() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        PairPosition, RankingConfig, RankingPair, RankingParts, RankingPreference, POS_NOMINAL,
        POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_VERB,
    };
    use crate::dict::{Dictionary, Image, Specials, WordClass};

    let n = 6usize;
    let connection = vec![200i16; n * n];
    let mut boundary = vec![true; n * n];
    boundary[n + 2] = false;
    boundary[n + 5] = false;
    boundary[5 * n + 2] = false;
    boundary[4 * n + 3] = false;
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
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
            reading: "ないしきょう".into(),
            surface: "内視鏡".into(),
            left: 1,
            right: 1,
            cost: 2_500,
        },
        PartEntry {
            reading: "しょけん".into(),
            surface: "所見".into(),
            left: 1,
            right: 1,
            cost: 2_500,
        },
        PartEntry {
            reading: "を".into(),
            surface: "を".into(),
            left: 2,
            right: 2,
            cost: 500,
        },
        PartEntry {
            reading: "かく".into(),
            surface: "書く".into(),
            left: 4,
            right: 4,
            cost: 2_000,
        },
        PartEntry {
            reading: "かく".into(),
            surface: "欠く".into(),
            left: 4,
            right: 4,
            cost: 3_100,
        },
        PartEntry {
            reading: "よん".into(),
            surface: "読ん".into(),
            left: 4,
            right: 4,
            cost: 1_800,
        },
        PartEntry {
            reading: "で".into(),
            surface: "で".into(),
            left: 3,
            right: 3,
            cost: 400,
        },
        PartEntry {
            reading: "みる".into(),
            surface: "みる".into(),
            left: 4,
            right: 4,
            cost: 2_000,
        },
        PartEntry {
            reading: "みる".into(),
            surface: "見る".into(),
            left: 4,
            right: 4,
            cost: 2_040,
        },
        PartEntry {
            reading: "ぷれすりりーす".into(),
            surface: "プレスリリース".into(),
            left: 1,
            right: 1,
            cost: 2_400,
        },
        PartEntry {
            reading: "ちょう".into(),
            surface: "長".into(),
            left: 5,
            right: 5,
            cost: 2_600,
        },
        PartEntry {
            reading: "ちょう".into(),
            surface: "調".into(),
            left: 5,
            right: 5,
            cost: 3_500,
        },
        PartEntry {
            reading: "の".into(),
            surface: "の".into(),
            left: 2,
            right: 2,
            cost: 400,
        },
    ];
    let compiled = build(Parts {
        label: "cross-boundary-pair-test".into(),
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
                    target_surface: "欠く".into(),
                    target_reading: "かく".into(),
                    cue_surface: "所見".into(),
                    cue_reading: "しょけん".into(),
                    position: PairPosition::Before,
                    weight: 3,
                },
                RankingPair {
                    target_surface: "調".into(),
                    target_reading: "ちょう".into(),
                    cue_surface: "プレスリリース".into(),
                    cue_reading: "ぷれすりりーす".into(),
                    position: PairPosition::Before,
                    weight: 3,
                },
            ],
            preferences: vec![RankingPreference {
                surface: "見る".into(),
                reading: "みる".into(),
                weight: 2,
            }],
            pos_classes: vec![
                POS_OTHER,
                POS_NOMINAL,
                POS_PART_CASE_TOPIC,
                POS_PART_CONJ,
                POS_VERB,
                POS_OTHER,
            ],
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);

    let r = Reading::untyped("をかく");
    // 1. Without context: `を書く` wins by 1,100 static cost.
    let no_ctx: String = engine
        .plan_with_context_and_lm(&r, 0..r.len(), None, None)
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(no_ctx, "を書く");

    // 2. Unfinished same-clause left context (`内視鏡所見`): `所見 -> 欠く` (`+2,400`) crosses boundary!
    let same_clause: String = engine
        .plan_with_context_and_lm(&r, 0..r.len(), Some("臨床症状のみで内視鏡所見"), None)
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(same_clause, "を欠く");

    // 3. Completed preceding sentence (`。`) or clause comma (`、`): 0 stale-topic leakage!
    for stale_ctx in ["内視鏡所見。", "内視鏡所見、"] {
        let isolated: String = engine
            .plan_with_context_and_lm(&r, 0..r.len(), Some(stale_ctx), None)
            .segments
            .into_iter()
            .map(|s| s.shown)
            .collect();
        assert_eq!(isolated, "を書く", "ctx={stale_ctx}");
    }

    // 4. Across-boundary TE_AUX_STEMS guard: standalone `"みる"` chooses `"見る"` (+100 pref),
    //    whereas after committed `"読んで"` across boundary `"見る"`'s pref is suppressed -> `"みる"`.
    let r_miru = Reading::untyped("みる");
    let miru_isolated: String = engine
        .plan_with_context_and_lm(&r_miru, 0..r_miru.len(), None, None)
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(miru_isolated, "見る");
    let miru_after_te: String = engine
        .plan_with_context_and_lm(&r_miru, 0..r_miru.len(), Some("読んで"), None)
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(miru_after_te, "みる");

    // 5. Bridge 3 intra-bunsetsu bound-suffix forwarding (`プレスリリース` + `調の` vs `長の`):
    //    without context `長の` wins by 900 cost; after committed `プレスリリース` (no boundary
    //    between `POS_NOMINAL` and bound suffix `POS_OTHER`), `調の` wins, while sentence-ended
    //    `プレスリリース。` blocks stale cross-sentence leakage.
    let r_chou = Reading::untyped("ちょうの");
    let chou_no_ctx: String = engine
        .plan_with_context_and_lm(&r_chou, 0..r_chou.len(), None, None)
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(chou_no_ctx, "長の");
    let chou_after_noun: String = engine
        .plan_with_context_and_lm(&r_chou, 0..r_chou.len(), Some("プレスリリース"), None)
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(chou_after_noun, "調の");
    let chou_stale: String = engine
        .plan_with_context_and_lm(&r_chou, 0..r_chou.len(), Some("プレスリリース。"), None)
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(chou_stale, "長の");
}

#[test]
fn proper_kana_entity_and_truncated_compound_particle_guards_block_false_lm_flips() {
    use crate::candidate::SentenceReranker;
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        RankingConfig, RankingParts, RankingPreference, POS_NOMINAL, POS_OTHER,
        POS_PART_CASE_TOPIC, POS_PROPER_NOUN, POS_VERB,
    };
    use crate::dict::{Dictionary, Image, Specials, WordClass};

    struct BiasedMockLm;
    impl SentenceReranker for BiasedMockLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|s| {
                        if s.contains("魚くん") || s.ends_with("に対") || *s == "席に着い"
                        {
                            -2.0
                        } else {
                            -14.0
                        }
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "biased-mock"
        }
    }

    // POS 0: BOS/EOS, POS 1: proper noun, POS 2: nominal, POS 3: suffix (`POS_OTHER`),
    // POS 4: case particle, POS 5: verb.
    let n = 6usize;
    let connection = vec![200i16; n * n];
    let mut boundary = vec![true; n * n];
    boundary[n + 4] = false;
    boundary[2 * n + 3] = false;
    boundary[3 * n + 4] = false;
    boundary[2 * n + 4] = false;

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 2,
            right: 2,
            cost: 5_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 2,
            right: 2,
            cost: 5_000,
        },
        literal: WordClass {
            left: 2,
            right: 2,
            cost: 5_000,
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
            reading: "さかなくん".into(),
            surface: "さかなクン".into(),
            left: 1,
            right: 1,
            cost: 3_000,
        },
        PartEntry {
            reading: "さかな".into(),
            surface: "魚".into(),
            left: 2,
            right: 2,
            cost: 2_200,
        },
        PartEntry {
            reading: "くん".into(),
            surface: "くん".into(),
            left: 3,
            right: 3,
            cost: 2_200,
        },
        PartEntry {
            reading: "が".into(),
            surface: "が".into(),
            left: 4,
            right: 4,
            cost: 500,
        },
        PartEntry {
            reading: "ひはん".into(),
            surface: "批判".into(),
            left: 2,
            right: 2,
            cost: 2_000,
        },
        PartEntry {
            reading: "せき".into(),
            surface: "席".into(),
            left: 2,
            right: 2,
            cost: 2_000,
        },
        PartEntry {
            reading: "に".into(),
            surface: "に".into(),
            left: 4,
            right: 4,
            cost: 400,
        },
        PartEntry {
            reading: "つい".into(),
            surface: "つい".into(),
            left: 5,
            right: 5,
            cost: 1_500,
        },
        PartEntry {
            reading: "つい".into(),
            surface: "対".into(),
            left: 2,
            right: 2,
            cost: 3_200,
        },
        PartEntry {
            reading: "つい".into(),
            surface: "着い".into(),
            left: 5,
            right: 5,
            cost: 2_600,
        },
    ];
    let compiled = build(Parts {
        label: "proper-and-trunc-part-guard".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: Vec::new(),
            preferences: vec![RankingPreference {
                surface: "批判".into(),
                reading: "ひはん".into(),
                weight: 1,
            }],
            pos_classes: vec![
                POS_OTHER,
                POS_PROPER_NOUN,
                POS_NOMINAL,
                POS_OTHER,
                POS_PART_CASE_TOPIC,
                POS_VERB,
            ],
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);
    let lm = BiasedMockLm;

    // 1. `さかなクンが` is protected against splitting into `魚くんが` even under +12 nats LM bias.
    let r1 = Reading::untyped("さかなくんが");
    let p1: String = engine
        .plan_with_lm(&r1, 0..r1.len(), Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(p1, "さかなクンが");

    // 2. Truncated compound particle `批判につい` is protected against `批判に対` (`名詞`),
    //    while legitimate verb stem `席に着い` (`動詞`) can still win via LM.
    let r2 = Reading::untyped("ひはんについ");
    let p2: String = engine
        .plan_with_lm(&r2, 0..r2.len(), Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(p2, "批判につい");

    let r3 = Reading::untyped("せきについ");
    let p3: String = engine
        .plan_with_lm(&r3, 0..r3.len(), Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(p3, "席に着い");
}

#[test]
fn syntactic_compound_decomposition_rescues_clause_from_rare_multi_mora_compound() {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        RankingConfig, RankingParts, POS_ADJ, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC,
        POS_PROPER_NOUN, POS_VERB,
    };
    use crate::dict::{Image, Specials, WordClass};

    struct ClauseMockLm;
    impl SentenceReranker for ClauseMockLm {
        fn score_candidates(&self, candidates: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                candidates
                    .iter()
                    .map(|s| {
                        if s.starts_with("こう書く方がいい") || s.starts_with("こう書くほうがいい")
                        {
                            -40.5
                        } else if s.starts_with("高角砲を撃った") {
                            -22.0
                        } else {
                            -47.0
                        }
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "clause-mock-lm"
        }
    }

    // POS 0: BOS/EOS, POS 1: adverb, POS 2: nominal, POS 3: case particle,
    // POS 4: verb, POS 5: adjective, POS 6: proper noun.
    let n = 7usize;
    let mut connection = vec![1_400i16; n * n];
    // Cheap BOS -> nominal (like Mozc's `1067`) vs expensive BOS -> adverb (`4800`)
    // so 1-token `高角砲` (`300 + 7500 = 7800`) has ~2,550 lower raw CRF cost than
    // 3-token `こう + 書く + ほう` (`4800 + 0 + 1500 + 1400 + 1500 + 1150 = 10350`),
    // plus six 2-token `〜法` distractors (`300 + 5200..6200 + 1400 + 900 = 7800..8800`)
    // crowding A* ahead of the 3-token clause.
    connection[2] = 300;
    connection[1] = 4_800;
    connection[n + 4] = 1_500;
    connection[4 * n + 2] = 1_500;
    let mut boundary = vec![true; n * n];
    boundary[2 * n + 3] = false;
    boundary[4 * n + 2] = false;

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 2,
            right: 2,
            cost: 8_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 2,
            right: 2,
            cost: 8_000,
        },
        literal: WordClass {
            left: 2,
            right: 2,
            cost: 8_000,
        },
        symbol: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        path_cost_margin: 7_000,
    };
    let mut entries = vec![
        PartEntry {
            reading: "こうかくほう".into(),
            surface: "高角砲".into(),
            left: 2,
            right: 2,
            cost: 7_500,
        },
        PartEntry {
            reading: "こう".into(),
            surface: "こう".into(),
            left: 1,
            right: 1,
            cost: 0,
        },
        PartEntry {
            reading: "かく".into(),
            surface: "書く".into(),
            left: 4,
            right: 4,
            cost: 1_400,
        },
        PartEntry {
            reading: "ほう".into(),
            surface: "方".into(),
            left: 2,
            right: 2,
            cost: 700,
        },
        PartEntry {
            reading: "ほう".into(),
            surface: "ほう".into(),
            left: 2,
            right: 2,
            cost: 650,
        },
        PartEntry {
            reading: "ほう".into(),
            surface: "法".into(),
            left: 2,
            right: 2,
            cost: 900,
        },
        PartEntry {
            reading: "が".into(),
            surface: "が".into(),
            left: 3,
            right: 3,
            cost: 100,
        },
        PartEntry {
            reading: "いい".into(),
            surface: "いい".into(),
            left: 5,
            right: 5,
            cost: 200,
        },
        PartEntry {
            reading: "を".into(),
            surface: "を".into(),
            left: 3,
            right: 3,
            cost: 100,
        },
        PartEntry {
            reading: "うった".into(),
            surface: "撃った".into(),
            left: 4,
            right: 4,
            cost: 1_500,
        },
    ];
    for (surf, c) in [
        ("降格", 5_200),
        ("広角", 5_300),
        ("口角", 5_600),
        ("甲殻", 5_700),
        ("高角", 6_100),
        ("黄鶴", 6_200),
    ] {
        entries.push(PartEntry {
            reading: "こうかく".into(),
            surface: surf.into(),
            left: 2,
            right: 2,
            cost: c,
        });
    }

    let compiled = build(Parts {
        label: "syntactic-compound-decomp".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: Vec::new(),
            preferences: Vec::new(),
            pos_classes: vec![
                POS_OTHER,
                POS_OTHER,
                POS_NOMINAL,
                POS_PART_CASE_TOPIC,
                POS_VERB,
                POS_ADJ,
                POS_PROPER_NOUN,
            ],
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);
    let lm = ClauseMockLm;

    // 1. Clause decomposition (`こう書くほうがいい` / `こう書く方がいい`) enters the
    //    shortlist despite six 2-word `〜法` distractors and beats `高角砲がいい`.
    let r_clause = Reading::untyped("こうかくほうがいい");
    let got_clause: String = engine
        .plan_with_lm(&r_clause, 0..r_clause.len(), Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert!(
        got_clause == "こう書くほうがいい" || got_clause == "こう書く方がいい",
        "expected syntactic clause decomposition, got {got_clause}"
    );

    // 2. Legitimate `高角砲` usage (`高角砲を撃った`) remains intact without word bans.
    let r_cannon = Reading::untyped("こうかくほうをうった");
    let got_cannon: String = engine
        .plan_with_lm(&r_cannon, 0..r_cannon.len(), Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(got_cannon, "高角砲を撃った");
}

#[test]
fn standalone_predicate_period_sentence_clamps_bare_relational_noun_without_blocking_clause_continuation(
) {
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        RankingConfig, RankingParts, POS_NOMINAL, POS_OTHER, POS_PROPER_NOUN, POS_VERB,
    };
    use crate::dict::{Image, Specials, WordClass};

    struct IkouMockLm;
    impl SentenceReranker for IkouMockLm {
        fn score_candidates(&self, candidates: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                candidates
                    .iter()
                    .map(|&s| match s {
                        // Mimics 1-token vs 2-token subword bias (`以降。` -16.89 vs `行こう。` -20.66).
                        "以降。" => -16.89,
                        "行こう。" => -20.66,
                        "山田。" => -14.0,
                        "山だ。" => -21.0,
                        _ => -25.0,
                    })
                    .collect(),
            )
        }
        fn score_candidates_with_context(
            &self,
            _left_context: &str,
            candidates: &[&str],
            budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.score_candidates(candidates, budget_ms)
        }
        fn label(&self) -> &str {
            "ikou-mock-lm"
        }
    }

    // POS 0: BOS/EOS
    // POS 1: Verb stem (`行こ`, `動詞,自立`)
    // POS 2: Volitional aux (`う`, `period_vs_eos_gap = 600 <= 1_000`)
    // POS 3: Relational temporal noun (`以降`, `period_vs_eos_gap = 2_200 >= 2_100`)
    // POS 4: Proper/common noun (`山田`, `山`, `period_vs_eos_gap = 1_900 < 2_100`)
    // POS 5: Copula (`だ`)
    // POS 6: Period (`。`)
    let n = 7usize;
    let mut connection = vec![1_000i16; n * n];
    // `conn(right, EOS=0)` vs `conn(right, period=6)`
    connection[2 * n] = 200;
    connection[2 * n + 6] = 800; // gap = +600 (<= 1_000)
    connection[3 * n] = 200;
    connection[3 * n + 6] = 2_400; // gap = +2_200 (>= 2_100)
    connection[4 * n] = 200;
    connection[4 * n + 6] = 2_100; // gap = +1_900 (< 2_100)
    connection[5 * n] = 200;
    connection[5 * n + 6] = 800;
    connection[6 * n] = 100;
    connection[n + 2] = 100;
    connection[4 * n + 5] = 100;

    let mut boundary = vec![true; n * n];
    boundary[n + 2] = false; // `行こ` + `う` form one bunsetsu
    boundary[4 * n + 5] = false; // `山` + `だ` form one bunsetsu

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 4,
            right: 4,
            cost: 8_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 4,
            right: 4,
            cost: 8_000,
        },
        literal: WordClass {
            left: 4,
            right: 4,
            cost: 8_000,
        },
        symbol: WordClass {
            left: 6,
            right: 6,
            cost: 1_000,
        },
        path_cost_margin: 7_000,
    };

    let entries = vec![
        PartEntry {
            reading: "いこ".into(),
            surface: "行こ".into(),
            left: 1,
            right: 1,
            cost: 2_000,
        },
        PartEntry {
            reading: "う".into(),
            surface: "う".into(),
            left: 2,
            right: 2,
            cost: 0,
        },
        PartEntry {
            reading: "いこう".into(),
            surface: "以降".into(),
            left: 3,
            right: 3,
            cost: 1_360,
        },
        PartEntry {
            reading: "やま".into(),
            surface: "山".into(),
            left: 4,
            right: 4,
            cost: 2_000,
        },
        PartEntry {
            reading: "だ".into(),
            surface: "だ".into(),
            left: 5,
            right: 5,
            cost: 0,
        },
        PartEntry {
            reading: "やまだ".into(),
            surface: "山田".into(),
            left: 4,
            right: 4,
            cost: 900,
        },
        PartEntry {
            reading: "。".into(),
            surface: "。".into(),
            left: 6,
            right: 6,
            cost: 0,
        },
    ];

    let compiled = build(Parts {
        label: "standalone-predicate-period-guard".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: Vec::new(),
            preferences: Vec::new(),
            pos_classes: vec![
                POS_OTHER,
                POS_VERB,
                POS_OTHER,
                POS_NOMINAL,
                POS_PROPER_NOUN,
                POS_OTHER,
                POS_OTHER,
            ],
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let engine = Engine::with_dictionary(dict);
    let lm = IkouMockLm;

    let r = Reading::untyped("いこう。");
    // 1. Standalone context-free `"いこう。"` keeps `"行こう。"`.
    let got_empty: String = engine
        .plan_with_context_and_lm(&r, 0..r.len(), None, Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(got_empty, "行こう。");

    // 2. Completed prior sentence `"よし。"` starts a new sentence and keeps `"行こう。"`.
    let got_after_period: String = engine
        .plan_with_context_and_lm(&r, 0..r.len(), Some("よし。"), Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(got_after_period, "行こう。");

    // 3. Unfinished left clause `"2025年"` is NOT clamped and allows `"以降。"`.
    let got_clause: String = engine
        .plan_with_context_and_lm(&r, 0..r.len(), Some("2025年"), Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(got_clause, "以降。");

    // 4. Noun+copula split `"山だ。"` vs `"山田。"` is NOT clamped (`base_first` is not `POS_VERB`/`POS_ADJ`).
    let r_yamada = Reading::untyped("やまだ。");
    let got_yamada: String = engine
        .plan_with_context_and_lm(&r_yamada, 0..r_yamada.len(), None, Some(&lm))
        .segments
        .into_iter()
        .map(|s| s.shown)
        .collect();
    assert_eq!(got_yamada, "山田。");
}

#[test]
fn co_primary_nanika_unclamped_while_konnichiha_stays_clamped_and_interior_particles_guarded() {
    use crate::candidate::{SentencePath, Word};
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        RankingConfig, RankingParts, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC,
    };
    use crate::dict::{Image, Specials, WordClass};

    let n = 4usize;
    let connection = vec![100i16; n * n];
    let boundary = vec![true; n * n];
    let entries = vec![
        // Co-primary `何`: `なに` (3720) vs `なん` (3788 -> prior = -0.136 > -0.5)
        PartEntry {
            reading: "なに".into(),
            surface: "何".into(),
            left: 1,
            right: 1,
            cost: 3720,
        },
        PartEntry {
            reading: "なん".into(),
            surface: "何".into(),
            left: 1,
            right: 1,
            cost: 3788,
        },
        // Secondary heteronym `今日`: `きょう` (2900) vs `こんにち` (5300 -> prior = -4.8 < -0.5)
        PartEntry {
            reading: "きょう".into(),
            surface: "今日".into(),
            left: 1,
            right: 1,
            cost: 2900,
        },
        PartEntry {
            reading: "こんにち".into(),
            surface: "今日".into(),
            left: 1,
            right: 1,
            cost: 5300,
        },
    ];
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 1,
            right: 1,
            cost: 8000,
        },
        unknown_kana_per_char: 2000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 3000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 6000,
        },
        symbol: WordClass {
            left: 1,
            right: 1,
            cost: 3000,
        },
        path_cost_margin: 7000,
    };
    let ranking = Some(RankingParts {
        config: RankingConfig::default(),
        pairs: Vec::new(),
        preferences: Vec::new(),
        pos_classes: vec![POS_OTHER, POS_NOMINAL, POS_PART_CASE_TOPIC, POS_OTHER],
    });
    let compiled = build(Parts {
        label: "co-primary-and-particle-guard".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking,
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let view = dict.view();

    let mk_w = |r: &str, s: &str, pos: u16, cost: i32| Word {
        reading: r.to_owned(),
        surface: s.to_owned(),
        left: pos,
        right: pos,
        cost,
        from_dictionary: true,
    };

    // 1. `なんか -> 何 + か` (`prior = -0.136 > -0.5`) is NOT clamped.
    let base_nanka = SentencePath {
        cost: 3500,
        words: vec![mk_w("なんか", "なんか", 1, 3500)],
        segments: std::iter::once(0..1).collect(),
    };
    let cand_nanika = SentencePath {
        cost: 4100,
        words: vec![mk_w("なん", "何", 1, 3788), mk_w("か", "か", 2, 200)],
        segments: std::iter::once(0..2).collect(),
    };
    assert!(!splits_kana_word_into_secondary_heteronym(
        view,
        &base_nanka,
        &cand_nanika
    ));

    // 2. `こんにちは -> 今日(こんにち) + は` (`prior = -4.8 < -0.5`) stays clamped.
    let base_kon = SentencePath {
        cost: 3200,
        words: vec![mk_w("こんにちは", "こんにちは", 1, 3200)],
        segments: std::iter::once(0..1).collect(),
    };
    let cand_kon = SentencePath {
        cost: 5600,
        words: vec![mk_w("こんにち", "今日", 1, 5300), mk_w("は", "は", 2, 200)],
        segments: std::iter::once(0..2).collect(),
    };
    assert!(splits_kana_word_into_secondary_heteronym(
        view, &base_kon, &cand_kon
    ));

    // 3. Interior attached case/topic particle `は` (`POS_PART_CASE_TOPIC`) -> `派` is flagged,
    // whereas post-genitive noun `木 + の + は -> 木 + の + 葉` is NOT flagged.
    let base_kairyu = SentencePath {
        cost: 6000,
        words: vec![
            mk_w("かいりゅう", "海流", 1, 3000),
            mk_w("は", "は", 2, 200),
            mk_w("はやい", "速い", 1, 2800),
        ],
        segments: vec![0..2, 2..3],
    };
    let cand_shi = SentencePath {
        cost: 8000,
        words: vec![
            mk_w("かいりゅう", "海流", 1, 3000),
            mk_w("は", "派", 1, 2200),
            mk_w("はやい", "速い", 1, 2800),
        ],
        segments: vec![0..1, 1..2, 2..3],
    };
    assert!(
        super::lm_rerank::corrupts_interior_particle_to_content_word(view, &base_kairyu, &cand_shi)
    );

    let base_kinoha = SentencePath {
        cost: 6000,
        words: vec![
            mk_w("き", "木", 1, 2500),
            mk_w("の", "の", 3, 200),
            mk_w("は", "は", 2, 300),
            mk_w("ちる", "散る", 1, 3000),
        ],
        segments: vec![0..2, 2..3, 3..4],
    };
    let cand_kinoha = SentencePath {
        cost: 6500,
        words: vec![
            mk_w("き", "木", 1, 2500),
            mk_w("の", "の", 3, 200),
            mk_w("は", "葉", 1, 800),
            mk_w("ちる", "散る", 1, 3000),
        ],
        segments: vec![0..2, 2..3, 3..4],
    };
    assert!(
        !super::lm_rerank::corrupts_interior_particle_to_content_word(
            view,
            &base_kinoha,
            &cand_kinoha
        )
    );
}

#[test]
fn lm_lattice_admits_oov_katakana_up_to_10_chars_and_boundary_crossing_dp_finds_cross_span_path() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;
    use crate::lattice::{Lattice, NodeKind};

    let meta = "\
label\tlm-katakana-and-boundary-dp-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
    // `とるぐね` (4 chars) and `ぷろとたいぴんぐ` (8 chars, > `unknown_kana_max_chars = 6`, no `ー`)
    // have zero exact full-span dictionary entry and must receive `UnknownKatakana` in `build_for_lm`,
    // whereas `めだる` (in dict as `目垂る`) stays dictionary/hiragana so multi-word Japanese spans
    // (`にわにわとり` -> `庭+鶏`) are never merged into spurious katakana blobs.
    let entries = "\
めだる\t目垂る\t1\t1\t7800
ぷろと\tプロト\t1\t1\t5000
たいぴんぐ\tタイピング\t1\t1\t5000
がっかい\t学会\t1\t1\t2000
し\t誌\t1\t1\t2000
がっ\t合\t1\t1\t2500
かいし\t開始\t1\t1\t2100
";
    let connection = "2 2\n* * 150\n";
    let boundary = "* * 1\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile katakana + boundary dp test dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();

    // 1. 4-char OOV foreign reading gets `UnknownKatakana`, while in-dict reading does not.
    let lat_short = Lattice::build_for_lm(dict.view(), "とるぐね", &[]);
    let short_nids = lat_short.top_exact_span_nodes(0..4, Some(0), Some(0), 25_000, 16);
    assert!(
        short_nids.into_iter().any(|nid| {
            lat_short.node(nid).is_some_and(|n| {
                let mut out = String::new();
                lat_short.write_output(n, &mut out);
                n.kind == NodeKind::UnknownKatakana && out == "トルグネ"
            })
        }),
        "4-char OOV reading must admit UnknownKatakana in Lattice::build_for_lm"
    );
    // 1. 3-char reading with kanji homophone `目垂る` (and no katakana entry `メダル`) gets `UnknownKatakana`.
    let lat_in_dict = Lattice::build_for_lm(dict.view(), "めだる", &[]);
    let in_dict_nids = lat_in_dict.top_exact_span_nodes(0..3, Some(0), Some(0), 25_000, 16);
    assert!(
        in_dict_nids.into_iter().any(|nid| {
            lat_in_dict.node(nid).is_some_and(|n| {
                let mut out = String::new();
                lat_in_dict.write_output(n, &mut out);
                n.kind == NodeKind::UnknownKatakana && out == "メダル"
            })
        }),
        "reading lacking exact katakana entry must admit UnknownKatakana in Lattice::build_for_lm"
    );

    // 2. 8-char `ー`-less OOV loanword (`> unknown_kana_max_chars = 6`) gets single-word `UnknownKatakana`.
    let lat_long = Lattice::build_for_lm(dict.view(), "ぷろとたいぴんぐ", &[]);
    let long_nids = lat_long.top_exact_span_nodes(0..8, Some(0), Some(0), 40_000, 16);
    assert!(
        long_nids.into_iter().any(|nid| {
            lat_long.node(nid).is_some_and(|n| {
                let mut out = String::new();
                lat_long.write_output(n, &mut out);
                n.kind == NodeKind::UnknownKatakana && out == "プロトタイピング"
            })
        }),
        "8-char OOV loanword must admit UnknownKatakana in Lattice::build_for_lm"
    );

    // 3. `best_boundary_crossing_subspans` strictly crosses internal boundary `4` (`がっかい|し` -> `がっ|かいし`).
    let lat_cross = Lattice::build_for_lm(dict.view(), "がっかいし", &[]);
    let crossed = lat_cross.best_boundary_crossing_subspans(0..5, &[4], Some(0), Some(0), 5_000, 4);
    let crossed_surfaces: Vec<String> = crossed
        .iter()
        .map(|nids| {
            let mut out = String::new();
            for &nid in nids {
                if let Some(n) = lat_cross.node(nid) {
                    lat_cross.write_output(n, &mut out);
                }
            }
            out
        })
        .collect();
    assert!(
        crossed_surfaces.iter().any(|s| s == "合開始"),
        "boundary-crossing DP across pos 4 must find `合+開始` (`がっ|かいし`): {crossed_surfaces:?}"
    );
}

#[test]
fn heteronym_reading_prior_isolates_common_1char_nominals_from_proper_nanori_entries() {
    use super::lm_rerank::word_heteronym_log_reading_prior;
    use crate::candidate::Word;
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        RankingConfig, RankingParts, POS_NOMINAL, POS_OTHER, POS_PROPER_NOUN,
    };
    use crate::dict::{Image, Specials, WordClass};

    // POS 0: BOS/EOS, POS 1: POS_NOMINAL (`BOS/EOS` conn = 1,200),
    // POS 2: POS_PROPER_NOUN (`BOS/EOS` conn = 100, simulating Mozc's cheap standalone given-name transitions).
    let n = 3usize;
    let mut connection = vec![600i16; n * n];
    connection[1] = 1_200; // BOS -> nominal
    connection[n] = 1_200; // nominal -> EOS
    connection[2] = 100; // BOS -> proper
    connection[2 * n] = 100; // proper -> EOS
    let boundary = vec![true; n * n];

    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: WordClass {
            left: 1,
            right: 1,
            cost: 8_000,
        },
        unknown_kana_per_char: 2_000,
        unknown_kana_max_chars: 6,
        number: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
        },
        literal: WordClass {
            left: 1,
            right: 1,
            cost: 5_000,
        },
        symbol: WordClass {
            left: 0,
            right: 0,
            cost: 1_000,
        },
        path_cost_margin: 7_000,
    };
    let entries = vec![
        // `機[き]` (`POS_NOMINAL`, folded energy = 1200 + 5200 + 1200 = 7600) vs
        // given-name `機[たくみ]` (`POS_PROPER_NOUN`, folded energy = 100 + 6000 + 100 = 6200).
        PartEntry {
            reading: "き".into(),
            surface: "機".into(),
            left: 1,
            right: 1,
            cost: 5_200,
        },
        PartEntry {
            reading: "たくみ".into(),
            surface: "機".into(),
            left: 2,
            right: 2,
            cost: 6_000,
        },
        // `佐[さ]` (`POS_NOMINAL`, folded energy = 1200 + 3600 + 1200 = 6000) vs
        // given-name `佐[たすく]` (`POS_PROPER_NOUN`, folded energy = 100 + 6500 + 100 = 6700).
        PartEntry {
            reading: "さ".into(),
            surface: "佐".into(),
            left: 1,
            right: 1,
            cost: 3_600,
        },
        PartEntry {
            reading: "たすく".into(),
            surface: "佐".into(),
            left: 2,
            right: 2,
            cost: 6_500,
        },
    ];
    let compiled = build(Parts {
        label: "heteronym-prior-1char-nominal-isolation".into(),
        specials,
        right_count: n,
        left_count: n,
        connection,
        boundary,
        entries,
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: Vec::new(),
            preferences: Vec::new(),
            pos_classes: vec![POS_OTHER, POS_NOMINAL, POS_PROPER_NOUN],
        }),
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();

    let w_ki = Word {
        reading: "き".into(),
        surface: "機".into(),
        left: 1,
        right: 1,
        cost: 5_200,
        from_dictionary: true,
    };
    assert_eq!(
        word_heteronym_log_reading_prior(dict.view(), &w_ki),
        0.0,
        "common 1-kanji nominal `機[き]` must not be penalized by cheaper BOS/EOS proper-noun nanori `機[たくみ]`"
    );

    let w_tasuku = Word {
        reading: "たすく".into(),
        surface: "佐".into(),
        left: 2,
        right: 2,
        cost: 6_500,
        from_dictionary: true,
    };
    assert!(
        word_heteronym_log_reading_prior(dict.view(), &w_tasuku) < -1.0,
        "1-kanji proper-noun nanori `佐[たすく]` must still be penalized relative to common nominal `佐[さ]`"
    );
}

#[test]
fn prior_clause_passive_b2_guard_vetoes_compressed_stale_context_while_allowing_active_clause_and_m4(
) {
    use crate::dict::compile::{compile, Source};
    use crate::{Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures};

    let meta = "label\tprior-clause-passive-b2-test\nbos_right_id\t0\neos_left_id\t0\n\
        path_cost_margin\t5000\n\
        unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
    let connection = "3 3\n* * 100\n1 2 0\n2 1 100\n";
    let boundary = "* * 1\n* 2 0\n";
    let entries = "\
しよう\t使用\t1\t1\t1000
しよう\t仕様\t1\t1\t1400
を\tを\t2\t2\t200
かくにん\t確認\t1\t1\t900
へいき\t平気\t1\t1\t1000
へいき\t兵器\t1\t1\t1400
";
    let bytes = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile prior-clause passive-b2 dict")
    .image;
    let dict =
        Dictionary::from_image(Image::new(bytes)).expect("open prior-clause passive-b2 dict");
    let engine = Arc::new(Engine::with_dictionary(dict));

    struct PriorClausePassiveB2Lm;
    impl SentenceReranker for PriorClausePassiveB2Lm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        let s = s.trim_end_matches('。');
                        match s {
                            "使用を確認" => -10.0,
                            "仕様を確認" => -15.2,
                            "平気" => -10.0,
                            "兵器" => -15.5,
                            _ => -18.0,
                        }
                    })
                    .collect(),
            )
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            Some(
                surfaces
                    .iter()
                    .map(|&s| {
                        let s = s.trim_end_matches('。');
                        match s {
                            "使用を確認" => -10.0,
                            // Induction head compresses cross-sentence drop to -1.6 nats
                            // whenever prior sentence contains `仕様`, while stripped clause
                            // `"今朝は道具の"` drops to -5.2 nats (< -4.2 prior-clause veto).
                            "仕様を確認" if left_context.contains("仕様") => -11.6,
                            "仕様を確認" => -15.2,
                            "平気" => -10.0,
                            "兵器" if left_context.contains("兵器") => -11.5,
                            "兵器" => -15.5,
                            _ => -18.0,
                        }
                    })
                    .collect(),
            )
        }
        fn label(&self) -> &str {
            "prior-clause-passive-b2-mock"
        }
    }

    let lm: Arc<dyn SentenceReranker> = Arc::new(PriorClausePassiveB2Lm);

    let convert_with_ctx = |ctx: &str, typed: &str, learner: Option<&Arc<PersonalLearner>>| {
        let mut s = Session::new(Arc::clone(&engine));
        s.set_lm(Some(Arc::clone(&lm)));
        if let Some(l) = learner {
            s.set_learner(Some(Arc::clone(l)));
            s.set_features(
                SessionFeatures::WORK_CONTEXT
                    | SessionFeatures::LM_RERANK
                    | SessionFeatures::PERSONAL_LEARNING,
            );
        } else {
            s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        }
        s.set_context(1, ctx);
        for ch in typed.chars() {
            s.handle_key(KeyEvent::plain(Key::Char(ch)));
        }
        s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned()
    };

    // 1. Stale prior sentence + new topic clause (`"昨夜は仕様書を整理した。今朝は道具の"`):
    //    must trigger clause-stripped recheck even at -1.6 nats and veto at -5.2 < -4.2 nats.
    assert_eq!(
        convert_with_ctx(
            "昨夜は仕様書を整理した。今朝は道具の",
            "shiyouwokakunin",
            None
        ),
        "使用を確認"
    );

    // 2. Active intra-clause domain repetition (`"今回の仕様書に合わせて"`):
    //    `clause_repeats_override == true` keeps full active-clause B2 budget/threshold (-1.6 >= -7.2).
    assert_eq!(
        convert_with_ctx("今回の仕様書に合わせて", "shiyouwokakunin", None),
        "仕様を確認"
    );

    // 3. Post-newline 1-segment 1-word stale passive B2 (`"昨夜は兵器の歴史を調べた。\n"`):
    //    `has_passive_b2_contender` enters veto loop, strips to `None`, and vetoes -5.5 < -4.2 nats.
    assert_eq!(
        convert_with_ctx("昨夜は兵器の歴史を調べた。\n", "heiki", None),
        "平気"
    );

    // 4. Explicit M4 personal learning on 1-segment 1-word post-newline conversion is preserved.
    let learner = Arc::new(PersonalLearner::new());
    learner
        .record_explicit_choice(None, "へいき", "兵器")
        .expect("record explicit M4 unigram");
    assert_eq!(
        convert_with_ctx("昨夜は歴史を調べた。\n", "heiki", Some(&learner)),
        "兵器"
    );
}

#[test]
fn weak_kana_filler_context_damps_only_single_segment_unanchored_hedges() {
    use super::scoring_ctx::{
        effective_lm_alpha, is_weak_kana_filler_only_context, LM_WEAK_FILLER_SINGLE_SEG_ALPHA,
    };

    assert!(is_weak_kana_filler_only_context("ちょ、なんか"));
    assert!(is_weak_kana_filler_only_context("なんか"));
    assert!(is_weak_kana_filler_only_context("あの、なんか"));
    assert!(is_weak_kana_filler_only_context("えっと、"));

    assert!(!is_weak_kana_filler_only_context("メールの"));
    assert!(!is_weak_kana_filler_only_context("仮面ライダーに"));
    assert!(!is_weak_kana_filler_only_context("ヒーローに"));
    assert!(!is_weak_kana_filler_only_context(
        "さっき送ったんだけど。ちょ、なんか"
    ));
    assert!(!is_weak_kana_filler_only_context("きのうの"));
    assert!(!is_weak_kana_filler_only_context("これに"));
    assert!(!is_weak_kana_filler_only_context("PR123"));
    assert!(!is_weak_kana_filler_only_context("𠮷の"));
    assert!(!is_weak_kana_filler_only_context("ﾃｽﾄ"));
    assert!(!is_weak_kana_filler_only_context(""));
    assert!(!is_weak_kana_filler_only_context("。"));

    assert_eq!(
        effective_lm_alpha(Some("ちょ、なんか"), 1),
        LM_WEAK_FILLER_SINGLE_SEG_ALPHA
    );
    assert_eq!(
        effective_lm_alpha(Some("ちょ、なんか"), 2),
        LM_CTX_RERANK_ALPHA
    );
    assert_eq!(effective_lm_alpha(Some("メールの"), 1), LM_CTX_RERANK_ALPHA);
    assert_eq!(effective_lm_alpha(Some("きのうの"), 1), LM_CTX_RERANK_ALPHA);
    assert_eq!(effective_lm_alpha(None, 1), LM_RERANK_ALPHA);
}

#[test]
fn scoring_context_unifies_dummy_prefix_neutralization_across_bos_and_trailing_ws() {
    use super::scoring_ctx::ScoringContext;

    struct MockDummyPrefixLm;

    impl SentenceReranker for MockDummyPrefixLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(vec![0.0; surfaces.len()])
        }

        fn label(&self) -> &str {
            "mock"
        }

        fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
            if surface.starts_with("体液") {
                Some(1)
            } else if surface.starts_with("退役") {
                Some(0)
            } else {
                Some(2)
            }
        }
    }

    let lm = MockDummyPrefixLm;
    let cands = ["体液だけ", "退役だけ"];

    let bos_ctx = ScoringContext::for_surfaces(None, 2, &cands, &lm);
    assert!(bos_ctx.dummy_prefix_neutralized());
    assert_eq!(bos_ctx.scoring_left_context(), Some("。"));
    assert_eq!(bos_ctx.alpha(), LM_RERANK_ALPHA);

    let ws_ctx = ScoringContext::for_surfaces(Some("このスレッドの、旧SWQoS "), 2, &cands, &lm);
    assert!(ws_ctx.dummy_prefix_neutralized());
    assert_eq!(
        ws_ctx.scoring_left_context(),
        Some("このスレッドの、旧SWQoS")
    );
    assert_eq!(ws_ctx.alpha(), LM_CTX_RERANK_ALPHA);

    let clean_ctx = ScoringContext::for_surfaces(Some("患者の"), 2, &cands, &lm);
    assert!(!clean_ctx.dummy_prefix_neutralized());
    assert_eq!(clean_ctx.scoring_left_context(), Some("患者の"));
}
