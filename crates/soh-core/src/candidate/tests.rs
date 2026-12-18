#![cfg(test)]

use super::*;

fn candidate(surface: &str, source: CandidateSource, cost: i64) -> Candidate {
    Candidate {
        cost,
        ..Candidate::form(surface.to_owned(), source)
    }
}

fn request() -> SegmentRequest<'static> {
    SegmentRequest::new("よみ", "yomi")
}

#[test]
fn dictionary_candidates_come_first_by_cost_then_the_forms_in_order() {
    use CandidateSource::*;
    let candidates = [
        candidate("b", BaseVocabulary, 10),
        candidate("よみ", KanaFallback, 30),
        candidate("a", Composed, 5),
        candidate("ヨミ", KatakanaFallback, UNRANKED_COST),
        candidate("c", BaseVocabulary, 10),
        candidate("yomi", CharacterForm, UNRANKED_COST),
        candidate("d", BaseVocabulary, 90),
    ];
    assert_eq!(
        DictionaryFirstRanker.rank(&request(), &candidates),
        vec![2, 0, 4, 6, 1, 3, 5]
    );
    assert!(DictionaryFirstRanker.rank(&request(), &[]).is_empty());
}

#[test]
fn the_reading_leads_when_leaving_it_unconverted_is_cheapest() {
    use CandidateSource::*;
    // The dictionary gave nothing.
    let candidates = [
        candidate("よみ", KanaFallback, UNRANKED_COST),
        candidate("ヨミ", KatakanaFallback, UNRANKED_COST),
    ];
    assert_eq!(
        DictionaryFirstRanker.rank(&request(), &candidates),
        vec![0, 1]
    );
    // The dictionary gave something worse than the unconverted path.
    let candidates = [
        candidate("読み", BaseVocabulary, 50),
        candidate("ヨミ", KatakanaFallback, UNRANKED_COST),
        candidate("よみ", KanaFallback, 40),
    ];
    assert_eq!(
        DictionaryFirstRanker.rank(&request(), &candidates),
        vec![2, 0, 1]
    );
    // Katakana never leads, whatever its cost.
    let candidates = [
        candidate("読み", BaseVocabulary, 50),
        candidate("ヨミ", KatakanaFallback, 1),
    ];
    assert_eq!(
        DictionaryFirstRanker.rank(&request(), &candidates),
        vec![0, 1]
    );
}

#[test]
fn candidates_split_into_more_segments_than_the_cheapest_come_after_the_whole_ones() {
    use CandidateSource::*;
    let split = |surface: &str, cost: i64, inner_boundaries: u32| Candidate {
        inner_boundaries,
        ..candidate(surface, Composed, cost)
    };
    // The cheapest candidate is whole: split ones go behind every whole
    // one, cheapest first, and stay ahead of the forms.
    let candidates = [
        split("whole-20", 20, 0),
        split("split-25", 25, 1),
        split("whole-10", 10, 0),
        candidate("よみ", KanaFallback, UNRANKED_COST),
        split("split-15", 15, 2),
        split("whole-90", 90, 0),
    ];
    assert_eq!(
        DictionaryFirstRanker.rank(&request(), &candidates),
        vec![2, 0, 5, 4, 1, 3]
    );
    // The cheapest candidate is itself split in two (a segment the user
    // stretched over two): candidates with one boundary are as good as
    // it, only those with more are put back.
    let candidates = [
        split("two-20", 20, 1),
        split("three-12", 12, 2),
        split("two-10", 10, 1),
        split("one-30", 30, 0),
    ];
    assert_eq!(
        DictionaryFirstRanker.rank(&request(), &candidates),
        vec![2, 0, 3, 1]
    );
}

#[test]
fn the_five_script_forms() {
    let forms: Vec<String> = ScriptForm::ALL
        .iter()
        .map(|form| form.apply("かんじ", "kanji"))
        .collect();
    assert_eq!(forms, ["かんじ", "カンジ", "ｶﾝｼﾞ", "ｋａｎｊｉ", "kanji"]);
    let forms: Vec<String> = ScriptForm::ALL
        .iter()
        .map(|form| form.apply("3にん。", "3nin."))
        .collect();
    assert_eq!(forms, ["3にん。", "3ニン。", "3ﾆﾝ｡", "３ｎｉｎ．", "3nin."]);
    assert_eq!(ScriptForm::Hiragana.source(), CandidateSource::KanaFallback);
    assert_eq!(
        ScriptForm::Katakana.source(),
        CandidateSource::KatakanaFallback
    );
    assert_eq!(
        ScriptForm::HalfWidthKatakana.source(),
        CandidateSource::CharacterForm
    );
}

#[test]
fn kana_forms_require_kana_in_the_reading() {
    let forms_of = |reading: &str, spelling: &str| -> Vec<Option<String>> {
        ScriptForm::ALL
            .iter()
            .map(|form| form.for_reading(reading, spelling))
            .collect()
    };
    // Readings with kana have all five forms.
    assert!(forms_of("かんじ", "kanji").iter().all(Option::is_some));
    assert!(forms_of("3にん。", "3nin.").iter().all(Option::is_some));
    assert!(forms_of("ぽすたー", "posuta-").iter().all(Option::is_some));
    assert!(forms_of("ア", "ア").iter().all(Option::is_some));
    // Readings without kana have only full-width and half-width alphanumerics.
    for (reading, spelling, full, half) in [
        ("123", "123", "１２３", "123"),
        ("Mac", "Mac", "Ｍａｃ", "Mac"),
        ("。", ".", "．", "."),
        ("ー", "-", "－", "-"),
        ("〜", "~", "\u{FF5E}", "~"),
    ] {
        assert_eq!(
            forms_of(reading, spelling),
            vec![
                None,
                None,
                None,
                Some(full.to_owned()),
                Some(half.to_owned()),
            ],
            "{reading}"
        );
    }
}

#[test]
fn sentence_path_surface_eq_matches_concatenated_words_without_allocation() {
    let mk_word = |s: &str| Word {
        reading: s.to_owned(),
        surface: s.to_owned(),
        left: 0,
        right: 0,
        cost: 0,
        from_dictionary: true,
    };
    let empty = SentencePath {
        cost: 0,
        words: Vec::new(),
        segments: Vec::new(),
    };
    assert!(empty.surface_eq(""));
    assert!(!empty.surface_eq("a"));

    let path = SentencePath {
        cost: 0,
        words: vec![mk_word("研究"), mk_word("論文"), mk_word("を書く。")],
        segments: vec![0..2, 2..3],
    };
    assert!(path.surface_eq(&path.surface()));
    assert!(path.surface_eq("研究論文を書く。"));
    assert!(!path.surface_eq("研究論分を書く。"));
    assert!(!path.surface_eq("研究論文を書く"));
    assert!(!path.surface_eq("研究論文を書く。。"));
}

#[test]
fn the_default_ranker_asks_for_nothing_beyond_the_segment() {
    assert_eq!(DictionaryFirstRanker.needs(), RankerNeeds::default());
    assert_eq!(RankerNeeds::default().sentence_paths, 0);
    assert!(!RankerNeeds::default().words);
}

#[test]
fn exact_match_emoji_appears_after_common_words_and_before_tail_composed_and_splits() {
    use CandidateSource::*;
    let split = |surface: &str, cost: i64, inner_boundaries: u32| Candidate {
        inner_boundaries,
        ..candidate(surface, Composed, cost)
    };
    let candidates = [
        candidate("寿司", BaseVocabulary, 6_000),
        candidate("鮨", BaseVocabulary, 7_000), // +1000 <= BASE_BEFORE_EMOJI_MARGIN
        candidate("酸し", BaseVocabulary, 10_200), // +4200 > BASE_BEFORE_EMOJI_MARGIN
        split("巣し", 10_600, 0),               // +4600 > COMPOSED_BEFORE_EMOJI_MARGIN
        split("す氏", 9_700, 1),                // split
        candidate("🍣", BaseVocabulary, 33_245),
        candidate("❤\u{FE0F}\u{200D}🔥", BaseVocabulary, 33_745),
        candidate("🔥", BaseVocabulary, 33_245),
        candidate("すし", KanaFallback, UNRANKED_COST),
        candidate("スシ", KatakanaFallback, UNRANKED_COST),
    ];
    let order = DictionaryFirstRanker.rank(&request(), &candidates);
    let surfaces: Vec<&str> = order
        .iter()
        .map(|&i| candidates[i].surface.as_str())
        .collect();
    assert_eq!(
        surfaces,
        [
            "寿司",
            "鮨",
            "🍣",
            "🔥",
            "❤\u{FE0F}\u{200D}🔥",
            "酸し",
            "巣し",
            "す氏",
            "すし",
            "スシ"
        ]
    );

    // Even if an emoji had a lower cost than a non-emoji word, it never takes index 0.
    let low_emoji = [
        candidate("🔥", BaseVocabulary, 100),
        candidate("炎", BaseVocabulary, 200),
    ];
    assert_eq!(
        DictionaryFirstRanker.rank(&request(), &low_emoji),
        vec![1, 0]
    );

    // Exact-match `symbol.tsv` symbols (`cost >= 30_000`, non-emoji) appear
    // right after common words and strictly ahead of emoji (`💶`) and tail paths.
    let euro_candidates = [
        candidate("ユーロ", BaseVocabulary, 5_600),
        candidate("遊路", Composed, 11_000),
        candidate("💶", BaseVocabulary, 33_645),
        candidate("€", BaseVocabulary, 33_245),
        candidate("ゆーろ", KanaFallback, UNRANKED_COST),
    ];
    let euro_order = DictionaryFirstRanker.rank(&request(), &euro_candidates);
    let euro_surfaces: Vec<&str> = euro_order
        .iter()
        .map(|&i| euro_candidates[i].surface.as_str())
        .collect();
    assert_eq!(euro_surfaces, ["ユーロ", "€", "💶", "遊路", "ゆーろ"]);

    // Large context or learning bonuses on `#1` must NOT pull the Tier-0
    // cutoff below the intrinsic static dictionary anchor and promote
    // symbols/emoji to `#2`/`#3` ahead of unboosted common homophones.
    let boosted_candidates = [
        candidate("返信", BaseVocabulary, 5_346),
        candidate("変身", BaseVocabulary, 5_807),
        candidate("へんしん", BaseVocabulary, 7_618),
        candidate("偏心", BaseVocabulary, 7_789),
        candidate("偏芯", BaseVocabulary, 8_600), // +3254 <= BASE_BEFORE_EMOJI_MARGIN (3500)
        candidate("変針", BaseVocabulary, 9_200), // +3854 > BASE_BEFORE_EMOJI_MARGIN (3500)
        candidate("✉️", BaseVocabulary, 33_245),
        candidate("へんしん", KanaFallback, UNRANKED_COST),
    ];
    let bonuses = [4_000, 0, 0, 0, 0, 0, 0, 0];
    let boosted_order =
        DictionaryFirstRanker.rank_with_bonuses(&request(), &boosted_candidates, &bonuses);
    let boosted_surfaces: Vec<&str> = boosted_order
        .iter()
        .map(|&i| boosted_candidates[i].surface.as_str())
        .collect();
    assert_eq!(
        boosted_surfaces,
        [
            "返信",
            "変身",
            "へんしん",
            "偏心",
            "偏芯",
            "✉️",
            "変針",
            "へんしん"
        ]
    );
}
