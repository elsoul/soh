//! The state transitions of contract section 4.1, row by row.

mod common;

use common::Typist;
use soh_core::{Key, Modifiers, State};

/// Keys that are neither characters nor Space.
const OTHER_KEYS: [Key; 12] = [
    Key::Enter,
    Key::Escape,
    Key::Backspace,
    Key::Tab,
    Key::Left,
    Key::Right,
    Key::Up,
    Key::Down,
    Key::DeleteForward,
    Key::Home,
    Key::End,
    Key::Other,
];

/// Every combination that has Option or Command, with and without the rest.
fn option_or_command_modifiers() -> Vec<Modifiers> {
    let mut all = Vec::new();
    for bits in 0u8..32 {
        let modifiers = Modifiers {
            shift: bits & 1 != 0,
            control: bits & 2 != 0,
            option: bits & 4 != 0,
            command: bits & 8 != 0,
            caps_lock: bits & 16 != 0,
        };
        if modifiers.option || modifiers.command {
            all.push(modifiers);
        }
    }
    all
}

/// Key kinds a shortcut can arrive with.
fn shortcut_keys() -> Vec<Key> {
    OTHER_KEYS
        .into_iter()
        .chain([
            Key::Space,
            Key::Char('a'),
            Key::Char('k'),
            Key::Char('1'),
            Key::Char('A'),
            Key::Char(';'),
            Key::Char('\u{1}'),
        ])
        .collect()
}

/// Control events the core does not map to an operation: keys that are not
/// characters, unmapped characters, and mapped letters with Shift.
fn unmapped_control_events() -> Vec<(Key, Modifiers)> {
    let control_shift = Modifiers {
        shift: true,
        ..Modifiers::CONTROL
    };
    let mut events: Vec<(Key, Modifiers)> = OTHER_KEYS
        .into_iter()
        .chain([Key::Space])
        .flat_map(|key| [(key, Modifiers::CONTROL), (key, control_shift)])
        .collect();
    for c in [
        'c', 'g', 'q', 'r', 't', 'u', 'v', 'w', 'x', 'y', 'z', 's', '1', '.', '-', 'あ',
    ] {
        events.push((Key::Char(c), Modifiers::CONTROL));
    }
    for c in "hdbfaepnmiojkl".chars() {
        events.push((Key::Char(c), control_shift));
        events.push((Key::Char(c.to_ascii_uppercase()), control_shift));
    }
    events
}

// ---- Idle ----------------------------------------------------------------------

#[test]
fn idle_characters_that_start_a_composition() {
    for c in [
        'a', 'k', 'q', 'x', 'A', 'Z', '0', '7', ',', '.', '-', '!', '?', '(', ')', '[', ']', '/',
        '~', ':', ';',
    ] {
        let mut typist = Typist::new();
        let seen = typist.char(c);
        assert!(seen.handled, "{c:?}");
        assert_eq!(seen.state, State::Composing, "{c:?}");
        assert!(!seen.preedit.is_empty());
        assert_eq!(seen.caret_utf16, seen.preedit_len_utf16);
        assert!(seen.commit.is_empty());
    }
    // Shift and Caps Lock are not modifiers for this purpose.
    let mut typist = Typist::new();
    let caps = Modifiers {
        caps_lock: true,
        shift: true,
        ..Modifiers::NONE
    };
    assert_eq!(typist.key_with(Key::Char('A'), caps).preedit, "A");
}

#[test]
fn idle_everything_else_is_not_handled_and_changes_nothing() {
    let mut typist = Typist::new();
    let before = typist.snapshot();
    for key in OTHER_KEYS.into_iter().chain([Key::Space]) {
        for modifiers in [Modifiers::NONE, Modifiers::SHIFT] {
            let seen = typist.key_with(key, modifiers);
            assert!(!seen.handled, "{key:?}");
            assert_eq!(seen, before, "{key:?} {modifiers:?}");
        }
    }
    for c in [
        '@', '#', '"', '\'', '+', '=', 'あ', '漢', '１', '🍣', '\u{7f}', '\u{0}', ' ',
    ] {
        let seen = typist.char(c);
        assert!(!seen.handled, "{c:?}");
        assert_eq!(seen, before, "{c:?}");
    }
    // The same holds when the session is idle again after a composition.
    typist.type_str("ka");
    typist.key(Key::Enter);
    let before = typist.snapshot();
    for key in OTHER_KEYS {
        assert_eq!(typist.key(key), before, "{key:?}");
    }
}

#[test]
fn idle_modified_events_and_control_keys_are_not_handled_and_change_nothing() {
    let mut typist = Typist::new();
    let before = typist.snapshot();
    for modifiers in option_or_command_modifiers() {
        for key in shortcut_keys() {
            assert_eq!(
                typist.key_with(key, modifiers),
                before,
                "{key:?} {modifiers:?}"
            );
        }
    }
    for (key, modifiers) in unmapped_control_events() {
        assert_eq!(
            typist.key_with(key, modifiers),
            before,
            "{key:?} {modifiers:?}"
        );
    }
    // The keys of the Control table too: there is nothing to edit.
    for c in "hdbfaepnmiojkl;:HK".chars() {
        let seen = typist.control(c);
        assert!(!seen.handled, "Control+{c}");
        assert_eq!(seen, before, "Control+{c}");
    }
}

// ---- Composing -----------------------------------------------------------------

#[test]
fn composing_characters_are_inserted_at_the_caret() {
    let mut typist = Typist::typed("kai");
    assert_eq!(typist.snapshot().preedit, "かい");
    typist.key(Key::Left);
    let seen = typist.type_str("ki");
    assert_eq!(seen.preedit, "かきい");
    assert_eq!(seen.caret_utf16, 2);
    // A pending spelling is shown right before the caret.
    let seen = typist.char('s');
    assert_eq!(seen.preedit, "かきsい");
    assert_eq!(seen.caret_utf16, 3);
    let seen = typist.char('a');
    assert_eq!(seen.preedit, "かきさい");
    assert_eq!(seen.caret_utf16, 3);
    // A character that does not become kana is inserted as it is.
    let seen = typist.char('@');
    assert_eq!(seen.preedit, "かきさ@い");
    assert_eq!(seen.caret_utf16, 4);
    let seen = typist.char('🍣');
    assert_eq!(seen.preedit, "かきさ@🍣い");
    assert_eq!(seen.caret_utf16, 6);
    assert_eq!(typist.key(Key::Enter).commit, "かきさ@🍣い");
}

#[test]
fn composing_backspace_removes_the_unit_before_the_caret() {
    let mut typist = Typist::typed("kakiku");
    typist.key(Key::Left);
    let seen = typist.key(Key::Backspace);
    assert_eq!((seen.preedit.as_str(), seen.caret_utf16), ("かく", 1));
    let seen = typist.key(Key::Backspace);
    assert_eq!((seen.preedit.as_str(), seen.caret_utf16), ("く", 0));
    // Nothing before the caret: nothing changes.
    let generation = seen.generation;
    let seen = typist.key(Key::Backspace);
    assert!(seen.handled);
    assert_eq!((seen.preedit.as_str(), seen.caret_utf16), ("く", 0));
    assert_eq!(seen.state, State::Composing);
    assert_eq!(seen.generation, generation);
    // Shift makes no difference.
    typist.key(Key::End);
    let seen = typist.shift(Key::Backspace);
    assert_eq!(seen.state, State::Idle);
    assert_eq!(seen.preedit, "");
    assert!(seen.commit.is_empty());
    // Idle again: the next Backspace belongs to the application.
    assert!(!typist.key(Key::Backspace).handled);
}

#[test]
fn composing_delete_forward_removes_the_unit_after_the_caret() {
    let mut typist = Typist::typed("kakiku");
    // Nothing after the caret: nothing changes.
    let before = typist.snapshot();
    let seen = typist.key(Key::DeleteForward);
    assert!(seen.handled);
    assert_eq!(seen.preedit, before.preedit);
    assert_eq!(seen.generation, before.generation);
    typist.key(Key::Home);
    let seen = typist.key(Key::DeleteForward);
    assert_eq!((seen.preedit.as_str(), seen.caret_utf16), ("きく", 0));
    let seen = typist.shift(Key::DeleteForward);
    assert_eq!((seen.preedit.as_str(), seen.caret_utf16), ("く", 0));
    let seen = typist.key(Key::DeleteForward);
    assert_eq!(seen.state, State::Idle);
    assert!(seen.commit.is_empty());
}

#[test]
fn composing_arrows_settle_the_spelling_and_move_the_caret_one_unit() {
    let mut typist = Typist::typed("kyoun");
    assert_eq!(typist.snapshot().preedit, "きょうn");
    assert_eq!(typist.snapshot().caret_utf16, 4);
    // The waiting `n` is settled, then the caret moves over it.
    let seen = typist.key(Key::Left);
    assert_eq!((seen.preedit.as_str(), seen.caret_utf16), ("きょうん", 3));
    assert_eq!(typist.key(Key::Left).caret_utf16, 2);
    // One unit is one scalar value: the caret can stand inside きょ.
    assert_eq!(typist.key(Key::Left).caret_utf16, 1);
    assert_eq!(typist.key(Key::Left).caret_utf16, 0);
    // At the start it does not move.
    let stuck = typist.key(Key::Left);
    assert!(stuck.handled);
    assert_eq!(stuck.caret_utf16, 0);
    assert_eq!(typist.key(Key::Right).caret_utf16, 1);
    // Shift makes no difference while composing.
    assert_eq!(typist.shift(Key::Right).caret_utf16, 2);
    assert_eq!(typist.shift(Key::Left).caret_utf16, 1);
    for _ in 0..3 {
        typist.key(Key::Right);
    }
    let end = typist.key(Key::Right);
    assert_eq!(end.caret_utf16, 4);
    assert_eq!(end.preedit, "きょうん");

    // A dangling lowercase consonant recombines after caret movement, while a
    // settled `ん` never rejoins (contract section 4.3).
    let mut typist = Typist::typed("k");
    typist.key(Key::Left);
    typist.key(Key::Right);
    assert_eq!(typist.char('a').preedit, "か");
    let mut typist = Typist::typed("kan");
    typist.key(Key::Right);
    assert_eq!(typist.char('a').preedit, "かんあ");
    // A character outside the BMP is one unit and two code units.
    let mut typist = Typist::typed("a");
    typist.char('𠮷');
    typist.char('i');
    assert_eq!(typist.key(Key::Left).caret_utf16, 3);
    assert_eq!(typist.key(Key::Left).caret_utf16, 1);
    assert_eq!(typist.key(Key::Right).caret_utf16, 3);
}

#[test]
fn composing_home_and_end_settle_the_spelling_and_jump() {
    let mut typist = Typist::typed("kakin");
    let seen = typist.key(Key::Home);
    assert_eq!((seen.preedit.as_str(), seen.caret_utf16), ("かきん", 0));
    assert_eq!(typist.type_str("sa").preedit, "さかきん");
    let seen = typist.key(Key::End);
    assert_eq!(seen.caret_utf16, 4);
    assert_eq!(typist.shift(Key::Home).caret_utf16, 0);
    assert_eq!(typist.shift(Key::End).caret_utf16, 4);
    assert_eq!(typist.type_str("no").preedit, "さかきんの");
}

#[test]
fn composing_space_converts_and_focuses_the_first_segment() {
    for modifiers in [Modifiers::NONE, Modifiers::SHIFT] {
        let mut typist = Typist::typed("kyouhaishaniiku");
        let seen = typist.key_with(Key::Space, modifiers);
        assert!(seen.handled);
        assert_eq!(seen.state, State::Converting);
        assert_eq!(typist.shown(), "今日は｜医者に｜行く");
        assert_eq!(seen.focused_segment, 0);
        assert_eq!(seen.selected_index, 0);
        assert!(seen.commit.is_empty());
        assert!(!seen.show_candidates);
    }
    // The waiting `n` is settled first, wherever the caret is.
    let mut typist = Typist::typed("kaji");
    typist.key(Key::Left);
    typist.char('n');
    assert_eq!(typist.snapshot().preedit, "かnじ");
    typist.key(Key::Space);
    assert_eq!(typist.readings(), "かんじ");
    assert_eq!(typist.shown(), "漢字");
}

#[test]
fn composing_enter_settles_the_spelling_and_commits_what_is_shown() {
    for (keys, committed) in [
        ("kanji", "かんじ"),
        ("hon", "ほん"),
        ("ny", "んy"),
        ("ky", "ky"),
        ("3nin", "3にん"),
        ("Mac", "Mac"),
        ("a.", "あ。"),
    ] {
        for modifiers in [Modifiers::NONE, Modifiers::SHIFT] {
            let mut typist = Typist::typed(keys);
            let seen = typist.key_with(Key::Enter, modifiers);
            assert!(seen.handled);
            assert_eq!(seen.state, State::Idle, "{keys}");
            assert_eq!(seen.commit, committed, "{keys}");
            assert_eq!(seen.preedit, "");
            // The commit is reported once.
            assert_eq!(typist.snapshot().commit, "");
            assert!(!typist.key(Key::Enter).handled);
        }
    }
    // With the caret in the middle the whole text is committed.
    let mut typist = Typist::typed("kakiku");
    typist.key(Key::Left);
    typist.char('n');
    assert_eq!(typist.key(Key::Enter).commit, "かきんく");
}

#[test]
fn composing_escape_discards_without_committing() {
    for modifiers in [Modifiers::NONE, Modifiers::SHIFT] {
        let mut typist = Typist::typed("kanji");
        let seen = typist.key_with(Key::Escape, modifiers);
        assert!(seen.handled);
        assert_eq!(seen.state, State::Idle);
        assert_eq!(seen.commit, "");
        assert_eq!(seen.preedit, "");
        // Nothing of it comes back.
        assert_eq!(typist.type_str("a").preedit, "あ");
        assert_eq!(typist.commit().commit, "あ");
    }
}

#[test]
fn composing_script_keys_convert_the_whole_reading_as_one_segment() {
    let cases = [
        ('j', "こうするひつようがある"),
        ('k', "コウスルヒツヨウガアル"),
        ('l', "ｋｏｕｓｕｒｕｈｉｔｓｕｙｏｕｇａａｒｕ"),
        (';', "ｺｳｽﾙﾋﾂﾖｳｶﾞｱﾙ"),
        (':', "kousuruhitsuyougaaru"),
    ];
    for (key, shown) in cases {
        let mut typist = Typist::typed("kousuruhitsuyougaaru");
        let seen = typist.control(key);
        assert!(seen.handled);
        assert_eq!(seen.state, State::Converting, "Control+{key}");
        assert_eq!(seen.segment_count, 1);
        assert_eq!(seen.preedit, shown, "Control+{key}");
        assert!(!seen.show_candidates);
        assert_eq!(typist.readings(), "こうするひつようがある");
        // It is a conversion like any other: Escape returns to the kana.
        let back = typist.key(Key::Escape);
        assert_eq!(back.state, State::Composing);
        assert_eq!(back.preedit, "こうするひつようがある");
    }
    // The waiting spelling is settled first.
    let mut typist = Typist::typed("hon");
    assert_eq!(typist.control('k').preedit, "ホン");
    let mut typist = Typist::typed("hon");
    assert_eq!(typist.control(':').preedit, "hon");
}

#[test]
fn composing_other_keys_are_consumed_and_ignored() {
    let mut typist = Typist::typed("kan");
    let before = typist.snapshot();
    let ignored = [
        (Key::Tab, Modifiers::NONE),
        (Key::Tab, Modifiers::SHIFT),
        (Key::Up, Modifiers::NONE),
        (Key::Down, Modifiers::SHIFT),
        (Key::Other, Modifiers::NONE),
        (Key::Char('\u{1b}'), Modifiers::NONE),
        // Up, Down, shrink and extend from the Control table.
        (Key::Char('p'), Modifiers::CONTROL),
        (Key::Char('n'), Modifiers::CONTROL),
        (Key::Char('i'), Modifiers::CONTROL),
        (Key::Char('o'), Modifiers::CONTROL),
    ];
    for (key, modifiers) in ignored {
        let seen = typist.key_with(key, modifiers);
        assert!(seen.handled, "{key:?} {modifiers:?}");
        assert_eq!(seen.state, State::Composing);
        assert_eq!(seen.preedit, before.preedit, "{key:?} {modifiers:?}");
        assert_eq!(seen.caret_utf16, before.caret_utf16);
        assert_eq!(seen.commit, "");
    }
    // The spelling was not settled by any of them.
    assert_eq!(typist.char('a').preedit, "かな");
}

#[test]
fn composing_control_keys_are_the_editing_keys() {
    let mut typist = Typist::typed("kakikuke");
    assert_eq!(typist.control('b').caret_utf16, 3);
    assert_eq!(typist.control('a').caret_utf16, 0);
    assert_eq!(typist.control('f').caret_utf16, 1);
    assert_eq!(typist.control('d').preedit, "かくけ");
    assert_eq!(typist.control('e').caret_utf16, 3);
    assert_eq!(typist.control('h').preedit, "かく");
    // Upper case, as Caps Lock sends it.
    let caps = Modifiers {
        caps_lock: true,
        ..Modifiers::CONTROL
    };
    assert_eq!(typist.key_with(Key::Char('H'), caps).preedit, "か");
    let committed = typist.control('m');
    assert_eq!(committed.state, State::Idle);
    assert_eq!(committed.commit, "か");
    // Control+H that empties the composition returns to idle.
    typist.type_str("a");
    assert_eq!(typist.control('h').state, State::Idle);
}

#[test]
fn composing_modified_events_commit_like_the_commit_call_and_pass_through() {
    let mut events: Vec<(Key, Modifiers)> = unmapped_control_events();
    for modifiers in option_or_command_modifiers() {
        for key in shortcut_keys() {
            events.push((key, modifiers));
        }
    }
    for (key, modifiers) in events {
        let mut typist = Typist::typed("kan");
        let shown = typist.snapshot();
        assert_eq!(shown.preedit, "かn");

        let seen = typist.key_with(key, modifiers);
        assert!(
            !seen.handled,
            "{key:?} {modifiers:?}: the event still goes to the client application"
        );
        assert_eq!(seen.state, State::Idle, "{key:?} {modifiers:?}");
        // Committed as Enter would commit it: the waiting `n` is ん.
        assert_eq!(seen.commit, "かん", "{key:?} {modifiers:?}");
        assert_eq!(seen.preedit, "");
        assert!(seen.generation > shown.generation);

        // Idle now: the same event changes nothing and the commit is not
        // reported a second time.
        let again = typist.key_with(key, modifiers);
        assert!(!again.handled);
        assert_eq!(again.commit, "");
        assert_eq!(again.generation, seen.generation);
        assert_eq!(again, typist.snapshot());

        // Nothing of the old composition comes back with the next keys.
        assert_eq!(typist.type_str("a").preedit, "あ");
        assert_eq!(typist.key(Key::Enter).commit, "あ");
    }
}

// ---- Converting ----------------------------------------------------------------

#[test]
fn converting_space_and_down_step_forward_and_wrap() {
    let mut typist = Typist::converted("kanji");
    let texts = typist.texts();
    let count = texts.len();
    assert!(count >= 8);
    let list = typist.snapshot().candidate_list_id;
    for step in 1..=count * 2 {
        let key = if step % 2 == 0 { Key::Space } else { Key::Down };
        let seen = typist.key(key);
        assert!(seen.handled);
        assert_eq!(seen.state, State::Converting);
        assert_eq!(seen.selected_index as usize, step % count);
        assert_eq!(seen.preedit, texts[step % count]);
        assert!(seen.show_candidates);
        assert_eq!(
            seen.candidate_list_id, list,
            "stepping never rebuilds the list"
        );
    }
    // Shift+Down is Down.
    assert_eq!(typist.shift(Key::Down).selected_index, 1);
    // Control+N is Down.
    assert_eq!(typist.control('n').selected_index, 2);
}

#[test]
fn converting_shift_space_and_up_step_backward_and_wrap() {
    let mut typist = Typist::converted("kanji");
    let texts = typist.texts();
    let count = texts.len();
    let first = typist.shift(Key::Space);
    assert_eq!(
        first.selected_index as usize,
        count - 1,
        "before the first is the last"
    );
    assert!(first.show_candidates);
    assert_eq!(first.preedit, texts[count - 1]);
    assert_eq!(typist.key(Key::Up).selected_index as usize, count - 2);
    assert_eq!(typist.shift(Key::Up).selected_index as usize, count - 3);
    assert_eq!(typist.control('p').selected_index as usize, count - 4);
    assert_eq!(typist.key(Key::Space).selected_index as usize, count - 3);
}

#[test]
fn converting_arrows_move_the_focus_and_hide_the_list() {
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    assert_eq!(typist.shown(), "こう｜する｜必要が｜ある");
    typist.key(Key::Space);
    assert!(typist.snapshot().show_candidates);
    let seen = typist.key(Key::Right);
    assert!(seen.handled);
    assert_eq!(seen.focused_segment, 1);
    assert!(!seen.show_candidates);
    // The first segment now shows its second candidate, 高: one code unit.
    assert_eq!(typist.shown(), "高｜する｜必要が｜ある");
    assert_eq!((seen.focus_start_utf16, seen.focus_len_utf16), (1, 2));
    assert_eq!(typist.key(Key::Right).focused_segment, 2);
    assert_eq!(typist.key(Key::Right).focused_segment, 3);
    // At the end it does not move.
    typist.key(Key::Space);
    let stuck = typist.key(Key::Right);
    assert_eq!(stuck.focused_segment, 3);
    assert!(!stuck.show_candidates);
    assert_eq!(typist.key(Key::Left).focused_segment, 2);
    assert_eq!(typist.control('b').focused_segment, 1);
    assert_eq!(typist.control('f').focused_segment, 2);
    typist.key(Key::Left);
    typist.key(Key::Left);
    assert_eq!(typist.key(Key::Left).focused_segment, 0);
    // The selection made earlier in the first segment is still there.
    assert_eq!(typist.snapshot().selected_index, 1);
}

#[test]
fn converting_home_and_end_move_the_focus_to_the_ends() {
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.key(Key::Space);
    let end = typist.key(Key::End);
    assert_eq!(end.focused_segment, 3);
    assert!(!end.show_candidates);
    assert_eq!(typist.key(Key::Home).focused_segment, 0);
    assert_eq!(typist.shift(Key::End).focused_segment, 3);
    assert_eq!(typist.shift(Key::Home).focused_segment, 0);
    assert_eq!(typist.control('e').focused_segment, 3);
    assert_eq!(typist.control('a').focused_segment, 0);
}

#[test]
fn converting_script_keys_select_a_form_in_the_focused_segment_only() {
    let mut typist = Typist::converted("kyouhaishaniiku");
    typist.key(Key::Right);
    let list = typist.snapshot().candidate_list_id;
    let before = typist.texts();
    for (key, shown) in [
        ('k', "今日は｜イシャニ｜行く"),
        (';', "今日は｜ｲｼｬﾆ｜行く"),
        ('l', "今日は｜ｉｓｈａｎｉ｜行く"),
        (':', "今日は｜ishani｜行く"),
        ('j', "今日は｜いしゃに｜行く"),
    ] {
        let seen = typist.control(key);
        assert!(seen.handled);
        assert_eq!(typist.shown(), shown, "Control+{key}");
        assert_eq!(seen.focused_segment, 1);
        assert_eq!(seen.candidate_list_id, list, "the list is not rebuilt");
        assert_eq!(seen.segment_count, 3);
        assert!(
            !seen.show_candidates,
            "the list is not opened by these keys"
        );
    }
    assert_eq!(typist.texts(), before, "content and order are unchanged");
    // An open list is hidden by them, also when the form was selected
    // already.
    for key in ['k', 'k', ';', 'j'] {
        assert!(typist.key(Key::Space).show_candidates);
        let seen = typist.control(key);
        assert!(!seen.show_candidates, "Control+{key}");
        assert_eq!(seen.candidate_list_id, list);
    }
    typist.control('k');
    assert_eq!(typist.key(Key::Enter).commit, "今日はイシャニ行く");
}

#[test]
fn converting_kana_script_keys_leave_non_kana_selection_unchanged_and_hide_candidates() {
    // Contract sections 4.1 and 4.2 (R20): a segment without kana has no
    // hiragana, katakana or half-width katakana form, so Control+J / K / ;
    // keep the current selection while still lowering SHOW_CANDIDATES.
    for (keys, initial, full, half) in [
        ("123", "123", "１２３", "123"),
        ("Mac", "Mac", "Ｍａｃ", "Mac"),
        (".", "。", "．", "."),
        ("-", "ー", "－", "-"),
    ] {
        // Select the full-width candidate, open the candidate list on it,
        // and verify Control+J / K / ; neither change it nor leave the list open.
        for kana_key in ['j', 'k', ';'] {
            let mut typist = Typist::converted(keys);
            assert_eq!(typist.snapshot().preedit, initial, "{keys}");
            let list = typist.snapshot().candidate_list_id;
            let full_id = typist
                .candidates()
                .iter()
                .find(|c| c.text == full)
                .unwrap()
                .id;
            let opened = typist.select(list, full_id).unwrap();
            assert_eq!(opened.preedit, full, "{keys}");
            assert!(opened.show_candidates, "{keys}");
            let index = opened.selected_index;

            let seen = typist.control(kana_key);
            assert!(seen.handled);
            assert_eq!(seen.preedit, full, "{keys} Control+{kana_key}");
            assert_eq!(seen.selected_index, index, "{keys} Control+{kana_key}");
            assert!(
                !seen.show_candidates,
                "{keys} Control+{kana_key} must lower SHOW_CANDIDATES"
            );
            assert_eq!(seen.candidate_list_id, list);

            // Alphanumeric width keys still work on the same segment.
            assert_eq!(typist.control(':').preedit, half, "{keys}");
            assert_eq!(typist.control('l').preedit, full, "{keys}");
        }

        // Also check when the initial candidate itself (e.g. `。` for `.`,
        // `ー` for `-`) is selected with the candidate list open.
        for kana_key in ['j', 'k', ';'] {
            let mut typist = Typist::converted(keys);
            let list = typist.snapshot().candidate_list_id;
            let first_id = typist.candidates()[0].id;
            let opened = typist.select(list, first_id).unwrap();
            assert_eq!(opened.preedit, initial, "{keys}");
            assert!(opened.show_candidates, "{keys}");

            let seen = typist.control(kana_key);
            assert!(seen.handled);
            assert_eq!(seen.preedit, initial, "{keys} initial Control+{kana_key}");
            assert_eq!(seen.selected_index, 0, "{keys} initial Control+{kana_key}");
            assert!(!seen.show_candidates, "{keys} initial Control+{kana_key}");
        }
    }

    // Minimal reproduction with Space stepping: 123 -> Space -> Space (１２３) -> Control+K.
    let mut typist = Typist::typed("123");
    assert_eq!(typist.key(Key::Space).preedit, "123");
    let full = typist.key(Key::Space);
    assert_eq!(full.preedit, "１２３");
    assert!(full.show_candidates);
    let kept = typist.control('k');
    assert_eq!(kept.preedit, "１２３");
    assert_eq!(kept.selected_index, full.selected_index);
    assert!(!kept.show_candidates);

    // A reading that has kana plus a long vowel mark or digits still supports all five keys.
    let mut typist = Typist::converted("posuta-");
    assert_eq!(typist.control('j').preedit, "ぽすたー");
    assert_eq!(typist.control('k').preedit, "ポスター");
    assert_eq!(typist.control(';').preedit, "ﾎﾟｽﾀｰ");
    assert_eq!(typist.control('l').preedit, "ｐｏｓｕｔａ－");
    assert_eq!(typist.control(':').preedit, "posuta-");

    let mut typist = Typist::converted("3nin");
    assert_eq!(typist.control('j').preedit, "3にん");
    assert_eq!(typist.control('k').preedit, "3ニン");
    assert_eq!(typist.control(';').preedit, "3ﾆﾝ");
    assert_eq!(typist.control('l').preedit, "３ｎｉｎ");
    assert_eq!(typist.control(':').preedit, "3nin");
}

#[test]
fn converting_enter_commits_every_segment() {
    for modifiers in [Modifiers::NONE, Modifiers::SHIFT] {
        let mut typist = Typist::converted("kousuruhitsuyougaaru");
        typist.key(Key::Right);
        typist.key(Key::Space);
        let shown = typist.shown().replace('｜', "");
        let seen = typist.key_with(Key::Enter, modifiers);
        assert!(seen.handled);
        assert_eq!(seen.state, State::Idle);
        assert_eq!(seen.commit, shown);
        assert_eq!(seen.preedit, "");
        assert!(typist.candidates().is_empty());
        assert!(typist.segments().is_empty());
    }
    let mut typist = Typist::converted("kanji");
    assert_eq!(typist.control('m').commit, "漢字");
}

#[test]
fn converting_escape_and_backspace_return_to_the_kana_reading() {
    let leave = [
        (Key::Escape, Modifiers::NONE),
        (Key::Escape, Modifiers::SHIFT),
        (Key::Backspace, Modifiers::NONE),
        (Key::Backspace, Modifiers::SHIFT),
        (Key::Char('h'), Modifiers::CONTROL),
    ];
    for (key, modifiers) in leave {
        let mut typist = Typist::typed("kyouhaishaniiku");
        // Leave the caret in the middle: it must come back at the end.
        typist.key(Key::Home);
        let converting = typist.key(Key::Space);
        typist.key(Key::Right);
        typist.key(Key::Space);
        let seen = typist.key_with(key, modifiers);
        assert!(seen.handled, "{key:?}");
        assert_eq!(seen.state, State::Composing, "{key:?}");
        assert_eq!(
            seen.preedit, "きょうはいしゃにいく",
            "no character is removed"
        );
        assert_eq!(seen.caret_utf16, seen.preedit_len_utf16);
        assert_eq!(seen.commit, "");
        assert!(typist.candidates().is_empty());
        // Typing continues at the end, and a new conversion gets new lists.
        assert_eq!(typist.type_str("yo").preedit, "きょうはいしゃにいくよ");
        let again = typist.key(Key::Space);
        assert!(again.candidate_list_id > converting.candidate_list_id);
    }
}

#[test]
fn converting_a_character_that_starts_a_composition_commits_and_starts_one() {
    for (c, preedit) in [('k', "k"), ('a', "あ"), ('3', "3"), ('.', "。"), ('M', "M")] {
        let mut typist = Typist::converted("kyouhaishaniiku");
        typist.key(Key::Right);
        typist.key(Key::Space);
        let shown = typist.shown().replace('｜', "");
        let seen = typist.char(c);
        assert!(seen.handled, "{c:?}");
        assert_eq!(seen.state, State::Composing, "{c:?}");
        assert_eq!(seen.commit, shown, "one response carries the commit");
        assert_eq!(seen.preedit, preedit, "and the new composition");
        assert_eq!(seen.caret_utf16, seen.preedit_len_utf16);
        assert!(typist.candidates().is_empty());
        // The commit is not repeated.
        assert_eq!(typist.char('a').commit, "");
    }
}

#[test]
fn converting_a_character_that_cannot_start_a_composition_commits_and_passes_through() {
    for c in ['@', '#', '"', '\'', 'あ', '🍣'] {
        let mut typist = Typist::converted("kyouhaishaniiku");
        let seen = typist.char(c);
        assert!(!seen.handled, "{c:?} is inserted by the application");
        assert_eq!(seen.state, State::Idle, "{c:?}");
        assert_eq!(seen.commit, "今日は医者に行く", "{c:?}");
        assert_eq!(seen.preedit, "");
        // Idle now: the character is not handled and nothing is committed.
        let again = typist.char(c);
        assert!(!again.handled);
        assert_eq!(again.commit, "");
    }
}

#[test]
fn converting_other_keys_are_consumed_and_ignored() {
    let mut typist = Typist::converted("kyouhaishaniiku");
    typist.key(Key::Right);
    typist.key(Key::Space);
    let before = typist.snapshot();
    let ignored = [
        (Key::Tab, Modifiers::NONE),
        (Key::Tab, Modifiers::SHIFT),
        (Key::DeleteForward, Modifiers::NONE),
        (Key::DeleteForward, Modifiers::SHIFT),
        (Key::Other, Modifiers::NONE),
        (Key::Char('\u{7f}'), Modifiers::NONE),
        (Key::Char('d'), Modifiers::CONTROL),
    ];
    for (key, modifiers) in ignored {
        let mut seen = typist.key_with(key, modifiers);
        assert!(seen.handled, "{key:?}");
        // Apart from `handled`, the response is the state as it was.
        seen.handled = false;
        assert_eq!(seen, before, "{key:?} {modifiers:?} changes nothing");
    }
}

#[test]
fn converting_modified_events_commit_every_segment_and_pass_through() {
    let mut events: Vec<(Key, Modifiers)> = unmapped_control_events();
    for modifiers in option_or_command_modifiers() {
        for key in shortcut_keys() {
            events.push((key, modifiers));
        }
    }
    for (key, modifiers) in events {
        let mut typist = Typist::converted("kousuruhitsuyougaaru");
        typist.key(Key::Right);
        typist.key(Key::Space);
        let shown = typist.snapshot();
        assert_eq!(shown.preedit, "こう刷る必要がある");

        let seen = typist.key_with(key, modifiers);
        assert!(
            !seen.handled,
            "{key:?} {modifiers:?}: the event still goes to the client application"
        );
        assert_eq!(seen.state, State::Idle, "{key:?} {modifiers:?}");
        assert_eq!(seen.commit, "こう刷る必要がある", "{key:?} {modifiers:?}");
        assert_eq!(seen.preedit, "");
        assert!(seen.generation > shown.generation);

        // The lists are closed and their ids are stale.
        assert!(typist.candidates().is_empty());
        assert!(typist.select(shown.candidate_list_id, 1).is_none());
        let again = typist.key_with(key, modifiers);
        assert!(!again.handled);
        assert_eq!(again.commit, "");
        assert_eq!(again.generation, seen.generation);
    }
}

// ---- Calls that are not keys ----------------------------------------------------

#[test]
fn commit_settles_a_waiting_n_like_enter() {
    for (keys, committed) in [
        ("hon", "ほん"),
        ("kan", "かん"),
        ("ny", "んy"),
        ("k", "k"),
        ("3.", "3。"),
    ] {
        let mut typist = Typist::typed(keys);
        assert_eq!(typist.commit().commit, committed, "{keys}");
        let mut typist = Typist::typed(keys);
        assert_eq!(typist.key(Key::Enter).commit, committed, "{keys}");
    }
    // With the caret after the waiting spelling in the middle of the text.
    let mut typist = Typist::typed("kaki");
    typist.key(Key::Left);
    typist.char('n');
    assert_eq!(typist.commit().commit, "かんき");
    // Idle: nothing to commit.
    let mut typist = Typist::new();
    let seen = typist.commit();
    assert_eq!(seen.commit, "");
    assert_eq!(seen.generation, 0);
}

#[test]
fn commit_while_converting_commits_every_selected_candidate() {
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.key(Key::Right);
    typist.key(Key::Space);
    typist.key(Key::Right);
    typist.control('k');
    let seen = typist.commit();
    assert_eq!(seen.commit, "こう刷るヒツヨウガある");
    assert_eq!(typist.commit().commit, "", "reported once");
}

#[test]
fn cancel_discards_in_every_state() {
    let mut typist = Typist::new();
    assert_eq!(typist.cancel().generation, 0, "nothing to discard");
    typist.type_str("kan");
    let seen = typist.cancel();
    assert_eq!(seen.preedit, "");
    typist.type_str("kyouhaishaniiku");
    typist.key(Key::Space);
    typist.cancel();
    assert!(typist.candidates().is_empty());
    assert!(typist.segments().is_empty());
    assert_eq!(typist.type_str("a").preedit, "あ");
}

#[test]
fn snapshot_shows_the_state_without_changing_it() {
    let mut typist = Typist::new();
    let committing = {
        typist.type_str("kanji");
        typist.key(Key::Space);
        typist.char('k')
    };
    assert_eq!(committing.commit, "漢字");
    for _ in 0..3 {
        let seen = typist.snapshot();
        assert_eq!(seen.preedit, "k");
        assert_eq!(seen.commit, "", "a snapshot never repeats a commit");
        assert_eq!(seen.generation, committing.generation);
    }
    typist.type_str("anji");
    typist.key(Key::Space);
    typist.key(Key::Space);
    let before = typist.snapshot();
    assert!(before.show_candidates);
    assert_eq!(typist.snapshot(), before);
}

#[test]
fn the_generation_grows_with_every_change() {
    let mut typist = Typist::new();
    let mut last = typist.snapshot().generation;
    let mut grows = |seen: common::Seen, what: &str| {
        assert!(seen.generation > last, "{what}");
        last = seen.generation;
    };
    grows(typist.char('k'), "a character");
    grows(typist.char('a'), "a kana");
    grows(typist.key(Key::Left), "the caret");
    grows(typist.key(Key::Right), "the caret");
    grows(typist.type_str("nji"), "more text");
    grows(typist.key(Key::Space), "a conversion");
    grows(typist.key(Key::Space), "a selection");
    grows(typist.control('k'), "a script form");
    grows(typist.key(Key::Escape), "back to composing");
    grows(typist.key(Key::Space), "a second conversion");
    grows(typist.key(Key::Enter), "a commit");
    grows(typist.type_str("a"), "a new composition");
    grows(typist.cancel(), "a cancel");
}
