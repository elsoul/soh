//! Reconversion (contract section 4.7): converting text that is already in
//! the client, at the user's explicit request.

mod common;

use common::Typist;
use soh_core::limits::MAX_RECONVERT_CHARS;
use soh_core::{InputMode, Key, Modifiers, State};

#[test]
fn committed_text_is_read_back_and_converted_like_a_typed_reading() {
    let mut typist = Typist::new();
    let seen = typist.reconvert("今日は医者に行く").unwrap();
    assert!(seen.handled);
    assert!(seen.reconverting);
    assert_eq!(seen.commit, "");
    assert_eq!(seen.focused_segment, 0);
    assert!(!seen.show_candidates);
    assert_eq!(typist.readings(), "きょうは｜いしゃに｜いく");
    assert_eq!(typist.shown(), "今日は｜医者に｜行く");

    // Everything a conversion can do works, and the flag stays.
    let stepped = typist.key(Key::Space);
    assert!(stepped.reconverting && stepped.show_candidates);
    assert!(typist.shift(Key::Left).reconverting);
    assert_eq!(typist.shown(), "今日｜歯医者に｜行く");
    assert!(typist.key(Key::Right).reconverting);
    let committed = typist.key(Key::Enter);
    assert_eq!(committed.commit, "今日歯医者に行く");
    assert_eq!(committed.state, State::Idle);
    assert!(!committed.reconverting);
}

#[test]
fn the_reading_comes_from_kana_as_it_is_and_from_dictionary_surfaces() {
    for (text, reading, shown) in [
        ("漢字", "かんじ", "漢字"),
        ("かんじ", "かんじ", "漢字"),
        ("カンジ", "かんじ", "漢字"),
        ("ポスターを刷る", "ぽすたーをする", "ポスターを｜する"),
        ("𠮷野家", "よしのや", "𠮷野家"),
        ("3人", "3にん", "3人"),
        ("Mac", "Mac", "Mac"),
        (
            "私の名前は中野です。",
            "わたしのなまえはなかのです。",
            "私の｜名前は｜中野です。",
        ),
        ("ヘニョ", "へにょ", "へにょ"),
    ] {
        let mut typist = Typist::new();
        let seen = typist
            .reconvert(text)
            .unwrap_or_else(|| panic!("{text} has a reading"));
        assert_eq!(typist.readings().replace('｜', ""), reading, "{text}");
        assert_eq!(typist.shown(), shown, "{text}");
        assert_eq!(seen.preedit, shown.replace('｜', ""));
    }
    // The first display is the conversion of the reading, which need not be
    // the original: 感じ reads かんじ, whose first candidate is 漢字. The
    // original is among the candidates.
    let mut typist = Typist::new();
    let seen = typist.reconvert("感じ").unwrap();
    assert_eq!(seen.preedit, "漢字");
    assert!(typist.texts().iter().any(|text| text == "感じ"));
}

#[test]
fn escape_and_backspace_put_the_original_text_back() {
    for (key, modifiers) in [
        (Key::Escape, Modifiers::NONE),
        (Key::Backspace, Modifiers::NONE),
        (Key::Escape, Modifiers::SHIFT),
        (Key::Char('h'), Modifiers::CONTROL),
    ] {
        let mut typist = Typist::new();
        typist.reconvert("今日は医者に行く").unwrap();
        typist.key(Key::Space);
        typist.key(Key::Right);
        typist.shift(Key::Left);
        let seen = typist.key_with(key, modifiers);
        assert!(seen.handled);
        assert_eq!(seen.state, State::Idle, "not back to a kana composition");
        assert_eq!(seen.commit, "今日は医者に行く", "{key:?}");
        assert!(!seen.reconverting);
        // The text is gone from the session.
        assert_eq!(typist.commit().commit, "");
        assert!(!typist.key(Key::Escape).handled);
    }
}

#[test]
fn the_other_ways_out_commit_the_conversion() {
    // The commit call.
    let mut typist = Typist::new();
    typist.reconvert("感じ").unwrap();
    assert_eq!(typist.commit().commit, "漢字");
    // A shortcut.
    typist.reconvert("感じ").unwrap();
    let command = Modifiers {
        command: true,
        ..Modifiers::NONE
    };
    let seen = typist.key_with(Key::Char('s'), command);
    assert!(!seen.handled);
    assert_eq!(seen.commit, "漢字");
    // The next character.
    typist.reconvert("感じ").unwrap();
    let seen = typist.char('k');
    assert_eq!(seen.commit, "漢字");
    assert_eq!(seen.state, State::Composing);
    assert!(!seen.reconverting);
    // Escape now belongs to the new composition, which is discarded.
    assert_eq!(typist.key(Key::Escape).commit, "");
    // A mode switch.
    typist.reconvert("感じ").unwrap();
    assert_eq!(typist.set_mode(InputMode::Direct).commit, "漢字");
    typist.set_mode(InputMode::Hiragana);
    // Cancel discards the conversion and commits nothing: the host decides
    // what to do with the client's text.
    typist.reconvert("感じ").unwrap();
    assert_eq!(typist.cancel().commit, "");
    // Choosing through the last segment.
    let seen = typist.reconvert("感じ").unwrap();
    let id = typist
        .candidates()
        .iter()
        .find(|c| c.text == "幹事")
        .unwrap()
        .id;
    assert_eq!(
        typist.choose(seen.candidate_list_id, id).unwrap().commit,
        "幹事"
    );
}

#[test]
fn script_forms_of_reconverted_text_are_spelled_from_the_reading() {
    let mut typist = Typist::new();
    typist.reconvert("漢字").unwrap();
    assert_eq!(typist.control(':').preedit, "kanji");
    assert_eq!(typist.control('l').preedit, "ｋａｎｊｉ");
    assert_eq!(typist.control(';').preedit, "ｶﾝｼﾞ");
    assert_eq!(typist.control('k').preedit, "カンジ");
    assert_eq!(typist.control('j').preedit, "かんじ");
}

#[test]
fn what_cannot_start_is_unsupported_and_changes_nothing() {
    let mut typist = Typist::new();
    let before = typist.snapshot();
    let over = "あ".repeat(MAX_RECONVERT_CHARS + 1);
    let rejected = [
        "",
        // No entry has these surfaces.
        "鬱",
        "今日は鬱",
        "１２３",
        // Line breaks and control characters.
        "今日\n明日",
        "今日\r",
        "今日\t明日",
        "今日\u{2028}明日",
        "今日\u{0}",
        over.as_str(),
    ];
    for text in rejected {
        assert!(typist.reconvert(text).is_none(), "{text:?}");
        assert_eq!(typist.snapshot(), before, "{text:?}");
    }
    // The limit counts scalar values: exactly 64 is accepted, also outside
    // the BMP.
    let at_limit = "あ".repeat(MAX_RECONVERT_CHARS);
    assert!(typist.reconvert(&at_limit).is_some());
    typist.cancel();
    let wide = "𠮷野家".repeat(MAX_RECONVERT_CHARS / 3);
    assert_eq!(wide.chars().count(), 63);
    assert!(typist.reconvert(&wide).is_some());
    typist.cancel();

    // Not idle.
    typist.type_str("ka");
    let composing = typist.snapshot();
    assert!(typist.reconvert("今日").is_none());
    assert_eq!(typist.snapshot(), composing);
    typist.key(Key::Space);
    let converting = typist.snapshot();
    assert!(typist.reconvert("今日").is_none());
    assert_eq!(typist.snapshot(), converting);
    typist.cancel();
    // Already reconverting.
    typist.reconvert("今日").unwrap();
    assert!(typist.reconvert("明日").is_none());
    typist.cancel();
    // Not in hiragana mode.
    typist.set_mode(InputMode::Direct);
    assert!(typist.reconvert("今日").is_none());
}
