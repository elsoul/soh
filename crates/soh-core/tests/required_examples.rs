//! The required synthetic examples of contract section 4.4, on the built-in
//! dictionary. Passing them says nothing about conversion quality.

mod common;

use common::Typist;
use soh_core::{Key, Modifiers, State};

/// Keys, reading, what is shown right after Space, and surfaces that must
/// be among the candidates of the segment at the given position.
const EXAMPLES: &[(&str, &str, &str, usize, &[&str])] = &[
    (
        "nihongo",
        "にほんご",
        "日本語",
        0,
        &["にほんご", "ニホンゴ"],
    ),
    (
        "kanji",
        "かんじ",
        "漢字",
        0,
        &[
            "感じ",
            "幹事",
            "かんじ",
            "カンジ",
            "ｶﾝｼﾞ",
            "ｋａｎｊｉ",
            "kanji",
        ],
    ),
    (
        "kousuruhitsuyougaaru",
        "こうするひつようがある",
        "こう｜する｜必要が｜ある",
        1,
        &["刷る", "スル"],
    ),
    (
        "posuta-wosuru",
        "ぽすたーをする",
        "ポスターを｜する",
        1,
        &["刷る"],
    ),
    (
        "kyouhaishaniiku",
        "きょうはいしゃにいく",
        "今日は｜医者に｜行く",
        0,
        &["きょうは", "キョウハ"],
    ),
    (
        "watashinonamaehanakanodesu",
        "わたしのなまえはなかのです",
        "私の｜名前は｜中野です",
        0,
        &["わたしの"],
    ),
    ("yoshinoya", "よしのや", "𠮷野家", 0, &["よしのや"]),
    ("sushi", "すし", "寿司", 0, &["🍣", "すし", "スシ"]),
    (
        "henyo",
        "へにょ",
        "へにょ",
        0,
        &["ヘニョ", "ﾍﾆｮ", "ｈｅｎｙｏ", "henyo"],
    ),
    ("3nin", "3にん", "3人", 0, &["3にん"]),
    ("123", "123", "123", 0, &["１２３"]),
    ("Mac", "Mac", "Mac", 0, &["Ｍａｃ"]),
    (".", "。", "。", 0, &["."]),
];

#[test]
fn every_row_of_the_table() {
    for &(keys, reading, shown, segment, included) in EXAMPLES {
        let mut typist = Typist::typed(keys);
        // Before Space the reading is on screen, apart from a trailing `n`
        // that is still waiting.
        let converted = typist.key(Key::Space);
        assert_eq!(converted.state, State::Converting, "{keys}");
        assert_eq!(typist.shown(), shown, "{keys}");
        assert_eq!(typist.readings().replace('｜', ""), reading, "{keys}");
        assert_eq!(converted.focused_segment, 0, "{keys}");
        assert_eq!(converted.selected_index, 0, "{keys}");
        assert!(!converted.show_candidates, "{keys}");

        typist.focus(segment as u32);
        let texts = typist.texts();
        for surface in included {
            assert!(
                texts.iter().any(|text| text == surface),
                "{keys}: segment {segment} must offer {surface}, has {texts:?}"
            );
        }

        // Enter commits exactly what is shown.
        let committed = typist.key(Key::Enter);
        assert_eq!(committed.commit, shown.replace('｜', ""), "{keys}");
        assert_eq!(committed.state, State::Idle);
    }
}

#[test]
fn suru_comes_first_and_the_other_verb_stays_selectable() {
    // The regression pair of the user report: without context する leads,
    // and 刷る is in the same list, never banned.
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.focus(1);
    let texts = typist.texts();
    assert_eq!(texts[0], "する");
    let position = texts.iter().position(|text| text == "刷る").unwrap();
    let list = typist.snapshot().candidate_list_id;
    let id = typist.candidates()[position].id;
    typist.select(list, id).unwrap();
    assert_eq!(typist.shown(), "こう｜刷る｜必要が｜ある");
    assert_eq!(typist.key(Key::Enter).commit, "こう刷る必要がある");

    // Stepping with Space reaches it as well.
    let mut typist = Typist::converted("posuta-wosuru");
    typist.focus(1);
    for _ in 0..position {
        typist.key(Key::Space);
    }
    assert_eq!(typist.shown(), "ポスターを｜刷る");
    assert_eq!(typist.key(Key::Enter).commit, "ポスターを刷る");
}

#[test]
fn the_script_examples() {
    // `kanji`, still composing, then one of the five keys.
    let cases = [
        ('k', Modifiers::CONTROL, "カンジ"),
        ('l', Modifiers::CONTROL, "ｋａｎｊｉ"),
        (';', Modifiers::CONTROL, "ｶﾝｼﾞ"),
        (':', Modifiers::CONTROL, "kanji"),
        ('j', Modifiers::CONTROL, "かんじ"),
    ];
    for (key, modifiers, shown) in cases {
        let mut typist = Typist::typed("kanji");
        let seen = typist.key_with(Key::Char(key), modifiers);
        assert!(seen.handled);
        assert_eq!(seen.state, State::Converting, "Control+{key}");
        assert_eq!(seen.segment_count, 1);
        assert_eq!(seen.preedit, shown, "Control+{key}");
        assert_eq!(typist.key(Key::Enter).commit, shown);
    }
    // `:` is Shift+`;` on a US keyboard: Shift makes no difference.
    let mut typist = Typist::typed("kanji");
    let shifted = Modifiers {
        shift: true,
        ..Modifiers::CONTROL
    };
    assert_eq!(typist.key_with(Key::Char(':'), shifted).preedit, "kanji");

    // In a conversion only the focused segment changes.
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.key(Key::Right);
    let before = typist.segments();
    typist.control('k');
    assert_eq!(typist.shown(), "こう｜スル｜必要が｜ある");
    let after = typist.segments();
    assert_eq!(before.len(), after.len());
    for (index, (old, new)) in before.iter().zip(&after).enumerate() {
        assert_eq!(old.reading, new.reading);
        if index != 1 {
            assert_eq!(old.text, new.text);
        }
    }
}

#[test]
fn the_resize_example() {
    let mut typist = Typist::converted("kyouhaishaniiku");
    assert_eq!(typist.shown(), "今日は｜医者に｜行く");
    let shrunk = typist.shift(Key::Left);
    assert_eq!(shrunk.focused_segment, 0);
    assert_eq!(typist.readings(), "きょう｜はいしゃに｜いく");
    assert_eq!(typist.shown(), "今日｜歯医者に｜行く");
    let grown = typist.shift(Key::Right);
    assert_eq!(grown.focused_segment, 0);
    assert_eq!(typist.readings(), "きょうは｜いしゃに｜いく");
    assert_eq!(typist.shown(), "今日は｜医者に｜行く");
    // Control+I and Control+O are the same operations.
    typist.control('i');
    assert_eq!(typist.shown(), "今日｜歯医者に｜行く");
    typist.control('o');
    assert_eq!(typist.shown(), "今日は｜医者に｜行く");
}

#[test]
fn ranges_are_utf16_code_units_for_surfaces_outside_the_bmp() {
    // 𠮷野家: 3 scalar values, 4 UTF-16 code units, 10 UTF-8 bytes.
    let mut typist = Typist::typed("yoshinoya");
    let seen = typist.key(Key::Space);
    assert_eq!(seen.preedit, "𠮷野家");
    assert_eq!(seen.preedit.chars().count(), 3);
    assert_eq!(seen.preedit.len(), 10);
    assert_eq!(seen.preedit_len_utf16, 4);
    assert_eq!(seen.caret_utf16, 4);
    assert_eq!((seen.focus_start_utf16, seen.focus_len_utf16), (0, 4));

    // A surrogate pair in the first of two segments shifts the second.
    let mut typist = Typist::converted("yoshinoyanoposuta-");
    assert_eq!(typist.shown(), "𠮷野家の｜ポスター");
    let parts = typist.segments();
    assert_eq!((parts[0].start_utf16, parts[0].len_utf16), (0, 5));
    assert_eq!((parts[1].start_utf16, parts[1].len_utf16), (5, 4));
    let moved = typist.key(Key::Right);
    assert_eq!((moved.focus_start_utf16, moved.focus_len_utf16), (5, 4));
    assert_eq!(moved.preedit_len_utf16, 9);

    // 🍣 is one scalar value and two code units.
    let mut typist = Typist::converted("sushi");
    let position = typist.texts().iter().position(|t| t == "🍣").unwrap();
    let mut seen = typist.snapshot();
    for _ in 0..position {
        seen = typist.key(Key::Space);
    }
    assert_eq!(seen.preedit, "🍣");
    assert_eq!(seen.preedit_len_utf16, 2);
    assert_eq!(seen.focus_len_utf16, 2);
    assert_eq!(typist.key(Key::Enter).commit, "🍣");
}
