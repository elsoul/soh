//! Candidate lists (contract section 4.2): what a list contains, how it is
//! ordered, the five script forms, and that the same input always gives the
//! same result.

mod common;

use std::sync::Arc;

use common::{Listed, Typist};
use soh_core::{CandidateSource, Engine, Key, State};

fn texts_of(list: &[Listed]) -> Vec<&str> {
    list.iter().map(|c| c.text.as_str()).collect()
}

/// Positions of the dictionary candidates and of the script forms.
fn split(list: &[Listed]) -> (Vec<usize>, Vec<usize>) {
    (0..list.len()).partition(|&index| !list[index].source.is_script_form())
}

#[test]
fn a_kana_segment_lists_the_dictionary_candidates_then_the_five_forms() {
    let typist = Typist::converted("kanji");
    let list = typist.candidates();
    let texts = texts_of(&list);
    // The entries, cheapest first.
    assert_eq!(&texts[..3], ["漢字", "感じ", "幹事"]);
    // The five forms, in their fixed order, at the end.
    assert_eq!(
        &texts[texts.len() - 5..],
        ["かんじ", "カンジ", "ｶﾝｼﾞ", "ｋａｎｊｉ", "kanji"]
    );
    let (dictionary, forms) = split(&list);
    assert!(dictionary.iter().all(|d| forms.iter().all(|f| d < f)));
    assert_eq!(forms.len(), 5);
    let sources: Vec<CandidateSource> = forms.iter().map(|&index| list[index].source).collect();
    assert_eq!(
        sources,
        [
            CandidateSource::KanaFallback,
            CandidateSource::KatakanaFallback,
            CandidateSource::CharacterForm,
            CandidateSource::CharacterForm,
            CandidateSource::CharacterForm,
        ]
    );
    assert!(list[..3]
        .iter()
        .all(|c| c.source == CandidateSource::BaseVocabulary));
    assert!(list.iter().all(|c| c.reading == "かんじ"));
}

#[test]
fn the_kana_leads_when_the_dictionary_has_nothing() {
    let typist = Typist::converted("henyo");
    let list = typist.candidates();
    assert_eq!(
        texts_of(&list),
        ["へにょ", "ヘニョ", "ﾍﾆｮ", "ｈｅｎｙｏ", "henyo"]
    );
    assert_eq!(list[0].source, CandidateSource::KanaFallback);
}

#[test]
fn an_entry_written_in_kana_keeps_its_place_and_is_not_listed_twice() {
    // する is an entry whose surface is the reading: it leads as an entry,
    // and the hiragana form is not repeated after the entries.
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.key(Key::Right);
    let list = typist.candidates();
    let texts = texts_of(&list);
    assert_eq!(texts[0], "する");
    assert_eq!(list[0].source, CandidateSource::BaseVocabulary);
    assert_eq!(texts.iter().filter(|text| **text == "する").count(), 1);
    assert!(texts.contains(&"刷る"));
    assert_eq!(
        &texts[texts.len() - 4..],
        ["スル", "ｽﾙ", "ｓｕｒｕ", "suru"]
    );
    // ポスター is an entry that is also the katakana form.
    let mut typist = Typist::converted("posuta-");
    let list = typist.candidates();
    assert_eq!(list[0].text, "ポスター");
    assert_eq!(list[0].source, CandidateSource::BaseVocabulary);
    assert_eq!(
        texts_of(&list)[1..],
        ["ぽすたー", "ﾎﾟｽﾀｰ", "ｐｏｓｕｔａ－", "posuta-"]
    );
    // Control+K selects it where it is.
    typist.key(Key::Space);
    assert_eq!(typist.control('k').selected_index, 0);
}

#[test]
fn several_words_joined_are_composed_candidates() {
    let typist = Typist::converted("kyouhaishaniiku");
    let list = typist.candidates();
    assert_eq!(list[0].text, "今日は");
    assert_eq!(list[0].source, CandidateSource::Composed);
    assert!(texts_of(&list).contains(&"京は"));
    // 中野です and, with another split of the same reading, 中のです.
    let mut typist = Typist::converted("watashinonamaehanakanodesu");
    typist.key(Key::End);
    let texts = typist.texts();
    assert_eq!(texts[0], "中野です");
    assert!(texts.iter().any(|text| text == "中のです"), "{texts:?}");
}

#[test]
fn the_alphanumeric_forms_are_the_keys_that_were_typed() {
    // Kunrei and Hepburn spellings of the same reading.
    for (keys, half) in [
        ("sinbun", "sinbun"),
        ("shinbun", "shinbun"),
        ("shinbunn", "shinbunn"),
        ("tuduku", "tuduku"),
        ("tsuduku", "tsuduku"),
        ("zyagaimo", "zyagaimo"),
        ("jagaimo", "jagaimo"),
        ("kitte", "kitte"),
        ("matcha", "matcha"),
        ("xtu", "xtu"),
        ("ltu", "ltu"),
        ("on'na", "on'na"),
    ] {
        let mut typist = Typist::typed(keys);
        let seen = typist.control(':');
        assert_eq!(seen.preedit, half, "{keys}");
        let full = typist.control('l').preedit;
        assert_eq!(
            full.chars().count(),
            half.chars().count(),
            "{keys}: one full-width character per key"
        );
        assert!(full.chars().all(|c| !c.is_ascii()), "{full}");
    }
    // Per segment after a conversion.
    let mut typist = Typist::converted("kyouhaisyaniiku");
    assert_eq!(typist.readings(), "きょうは｜いしゃに｜いく");
    typist.key(Key::Right);
    assert_eq!(typist.control(':').preedit, "今日はisyani行く");
    assert_eq!(typist.control('l').preedit, "今日はｉｓｙａｎｉ行く");
    // Digits and symbols are their keys.
    let mut typist = Typist::typed("3nin.");
    assert_eq!(typist.control(':').preedit, "3nin.");
    assert_eq!(typist.control('l').preedit, "３ｎｉｎ．");
    assert_eq!(typist.control(';').preedit, "3ﾆﾝ｡");
    assert_eq!(typist.control('k').preedit, "3ニン。");
    assert_eq!(typist.control('j').preedit, "3にん。");
}

#[test]
fn where_the_keys_are_not_known_the_kana_is_spelled_in_romaji() {
    // A segment boundary inside one spelling: きょ was typed as `kyo`.
    let mut typist = Typist::converted("kyou");
    typist.shift(Key::Left);
    typist.shift(Key::Left);
    assert_eq!(typist.readings(), "き｜ょう");
    assert_eq!(
        typist
            .control(':')
            .preedit
            .chars()
            .take(2)
            .collect::<String>(),
        "ki"
    );
    typist.key(Key::Right);
    let texts = typist.texts();
    // ょ is spelled from the kana; う keeps its key.
    assert!(texts.iter().any(|text| text == "xyou"), "{texts:?}");

    // A unit cut by a deletion: し was typed `si` and stays so; き lost `kyo`.
    let mut typist = Typist::typed("sikyo");
    typist.key(Key::Backspace);
    assert_eq!(typist.snapshot().preedit, "しき");
    assert_eq!(typist.control(':').preedit, "siki");

    // Moving the caret over whole units keeps their keys.
    let mut typist = Typist::typed("sitigatu");
    typist.key(Key::Home);
    typist.key(Key::End);
    assert_eq!(typist.control(':').preedit, "sitigatu");
    // Text inserted in the middle is spelled with its own keys.
    let mut typist = Typist::typed("siti");
    typist.key(Key::Left);
    typist.type_str("zi");
    assert_eq!(typist.snapshot().preedit, "しじち");
    assert_eq!(typist.control(':').preedit, "siziti");
    // Leaving a conversion and converting again keeps the keys.
    let mut typist = Typist::converted("sinbun");
    typist.key(Key::Escape);
    assert_eq!(typist.control(':').preedit, "sinbun");
}

#[test]
fn segments_without_kana_offer_the_typed_text_and_its_other_width() {
    for (keys, expected) in [
        ("123", vec!["123", "１２３", "百二十三", "一二三"]),
        ("2026", vec!["2026", "２０２６", "二千二十六", "二〇二六"]),
        ("007", vec!["007", "００７", "〇〇七"]),
        ("Mac", vec!["Mac", "Ｍａｃ"]),
        ("README.md", vec!["README.md", "ＲＥＡＤＭＥ．ｍｄ"]),
        ("3.5", vec!["3.5", "３.５", "三.五", "３．５"]),
        (".", vec!["。", "．", "."]),
        (",", vec!["、", "，", ","]),
        ("-", vec!["ー", "－", "-"]),
        ("[", vec!["「", "『", "［", "["]),
        ("!", vec!["！", "!"]),
    ] {
        let typist = Typist::converted(keys);
        assert_eq!(typist.snapshot().segment_count, 1, "{keys}");
        assert_eq!(typist.texts(), expected, "{keys}");
    }
    // The alphanumeric script keys work on them; the kana script keys do not
    // move the selection (contract section 4.2).
    let mut typist = Typist::typed("123");
    assert_eq!(typist.control('l').preedit, "１２３");
    for key in ['j', 'k', ';'] {
        assert_eq!(typist.control(key).preedit, "１２３", "Control+{key}");
    }
    assert_eq!(typist.control(':').preedit, "123");
    for key in ['j', 'k', ';'] {
        assert_eq!(typist.control(key).preedit, "123", "Control+{key}");
    }
    let mut typist = Typist::typed("Mac");
    assert_eq!(typist.control('l').preedit, "Ｍａｃ");
    for key in ['j', 'k', ';'] {
        assert_eq!(typist.control(key).preedit, "Ｍａｃ", "Control+{key}");
    }
    assert_eq!(typist.key(Key::Enter).commit, "Ｍａｃ");
    let mut typist = Typist::converted(".");
    assert_eq!(typist.snapshot().preedit, "。");
    for key in ['j', 'k', ';'] {
        assert_eq!(typist.control(key).preedit, "。", "Control+{key}");
    }
    assert_eq!(typist.control('l').preedit, "．");
    assert_eq!(typist.control(':').preedit, ".");
    for key in ['j', 'k', ';'] {
        assert_eq!(typist.control(key).preedit, ".", "Control+{key}");
    }
}

#[test]
fn a_number_joins_the_counter_after_it() {
    let typist = Typist::converted("3nin");
    assert_eq!(typist.shown(), "3人");
    let list = typist.candidates();
    assert_eq!(list[0].source, CandidateSource::Composed);
    let texts = texts_of(&list);
    for form in ["3にん", "3ニン", "3ﾆﾝ", "３ｎｉｎ", "3nin"] {
        assert!(texts.contains(&form), "{form} in {texts:?}");
    }
    // The conversion with the number in other notations follows what the
    // dictionary gave, ahead of the script forms of the reading.
    let position = |wanted: &str| texts.iter().position(|text| *text == wanted).unwrap();
    assert!(position("3人") < position("３人"));
    assert!(position("３人") < position("三人"));
    assert!(position("三人") < position("3ニン"));
    let forms: Vec<&Listed> = list
        .iter()
        .filter(|c| c.text == "３人" || c.text == "三人")
        .collect();
    assert!(forms
        .iter()
        .all(|c| c.source == CandidateSource::CharacterForm));

    let mut typist = Typist::converted("2026nen11gatu29niti");
    assert_eq!(typist.shown(), "2026年｜11月｜29日");
    let texts = typist.texts();
    for form in ["２０２６年", "二千二十六年", "二〇二六年"] {
        assert!(texts.iter().any(|text| text == form), "{form} in {texts:?}");
    }
    // Selecting one of them changes that segment only.
    let list = typist.snapshot().candidate_list_id;
    let id = typist
        .candidates()
        .iter()
        .find(|c| c.text == "二〇二六年")
        .unwrap()
        .id;
    typist.select(list, id).unwrap();
    assert_eq!(typist.shown(), "二〇二六年｜11月｜29日");
    assert_eq!(typist.key(Key::Enter).commit, "二〇二六年11月29日");
}

#[test]
fn every_list_has_the_reading_and_at_least_one_candidate() {
    for keys in [
        "a",
        "n",
        "k",
        "ky",
        "xyz",
        "kanji",
        "henyohenyo",
        "nihongonyuuryoku",
        "1",
        "-",
        "a-",
        "Mac2",
        "(kanji)",
        "kyou,asita.",
        "ka@sa",
        "qqq",
    ] {
        let mut typist = Typist::converted(keys);
        let count = typist.snapshot().segment_count;
        for segment in 0..count {
            typist.focus(segment);
            let list = typist.candidates();
            assert!(!list.is_empty(), "{keys}");
            let reading = &list[0].reading;
            assert!(
                list.iter().any(|c| &c.text == reading),
                "{keys}: the reading {reading} is always offered"
            );
            assert!(list
                .iter()
                .all(|c| c.source != CandidateSource::EphemeralVocabulary));
        }
    }
    // A character typed as it is can be converted as well.
    let mut typist = Typist::typed("a");
    typist.char('漢');
    typist.char('é');
    let seen = typist.key(Key::Space);
    assert_eq!(seen.state, State::Converting);
    assert_eq!(typist.readings().replace('｜', ""), "あ漢é");
}

#[test]
fn the_same_keys_give_the_same_segments_and_lists_every_time() {
    let observe = |typist: &mut Typist| {
        let count = typist.snapshot().segment_count;
        let mut seen = vec![(typist.shown(), typist.readings(), Vec::new())];
        for segment in 0..count {
            typist.focus(segment);
            seen.push((typist.shown(), typist.readings(), typist.candidates()));
        }
        typist.focus(0);
        typist.shift(Key::Left);
        seen.push((typist.shown(), typist.readings(), typist.candidates()));
        seen
    };
    for keys in [
        "kyouhaishaniiku",
        "watashinonamaehanakanodesu",
        "kousuruhitsuyougaaru",
        "henyogaaruMac123.",
    ] {
        let first = observe(&mut Typist::converted(keys));
        // The same session again, after other work in between.
        let mut typist = Typist::converted("sushi");
        typist.key(Key::Space);
        typist.key(Key::Enter);
        typist.type_str(keys);
        typist.key(Key::Space);
        assert_eq!(observe(&mut typist), first, "{keys}");
        // A different engine instance.
        let mut typist = Typist::with_engine(Arc::new(Engine::new()));
        typist.type_str(keys);
        typist.key(Key::Space);
        assert_eq!(observe(&mut typist), first, "{keys}");
        // And once more on the shared one.
        assert_eq!(observe(&mut Typist::converted(keys)), first, "{keys}");
    }
}

#[test]
fn ids_identify_candidates_independently_of_their_position() {
    let mut typist = Typist::converted("kanji");
    let list = typist.candidates();
    let listing = typist.snapshot().candidate_list_id;
    // Select by id in an order unrelated to the display order.
    for index in [4, 0, list.len() - 1, 2, 2, 1] {
        let seen = typist.select(listing, list[index].id).unwrap();
        assert_eq!(seen.selected_index as usize, index);
        assert_eq!(seen.preedit, list[index].text);
        assert_eq!(typist.candidates(), list, "selecting never reorders");
    }
    // The ids are not the display indices (hosts must not assume so).
    let positions: Vec<u64> = (1..=list.len() as u64).collect();
    let ids: Vec<u64> = list.iter().map(|c| c.id).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, positions, "unique within the list");
}
