//! Input modes (contract section 4.6).

mod common;

use common::Typist;
use soh_core::{InputMode, Key, KeyEvent, Modifiers, State};

#[test]
fn a_new_session_is_in_hiragana_mode() {
    let typist = Typist::new();
    let seen = typist.snapshot();
    assert_eq!(seen.input_mode, InputMode::Hiragana);
    assert_eq!(seen.state, State::Idle);
    assert_eq!(typist.session.input_mode(), InputMode::Hiragana);
}

#[test]
fn direct_mode_leaves_every_key_to_the_application() {
    let mut typist = Typist::new();
    let switched = typist.set_mode(InputMode::Direct);
    assert_eq!(switched.commit, "");
    let before = typist.snapshot();
    assert_eq!(before.input_mode, InputMode::Direct);
    let keys = [
        Key::Char('a'),
        Key::Char('A'),
        Key::Char('1'),
        Key::Char('.'),
        Key::Char('@'),
        Key::Char('あ'),
        Key::Space,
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
    let modifiers = [
        Modifiers::NONE,
        Modifiers::SHIFT,
        Modifiers::CONTROL,
        Modifiers {
            command: true,
            ..Modifiers::NONE
        },
    ];
    for key in keys {
        for modifiers in modifiers {
            let seen = typist.event(KeyEvent::with(key, modifiers));
            assert!(!seen.handled, "{key:?} {modifiers:?}");
            assert_eq!(seen, before, "{key:?} {modifiers:?}: nothing changes");
        }
    }
    // Nothing was composed behind the scenes.
    assert_eq!(typist.commit().commit, "");
    assert!(typist.select(1, 1).is_none());
    assert!(typist.reconvert("今日").is_none());
}

#[test]
fn setting_the_current_mode_changes_nothing() {
    let mut typist = Typist::typed("hon");
    let before = typist.snapshot();
    let seen = common::own(typist.session.set_input_mode(InputMode::Hiragana));
    assert!(seen.handled);
    assert_eq!(seen.state, State::Composing);
    assert_eq!(seen.preedit, "ほn");
    assert_eq!(seen.commit, "");
    assert_eq!(seen.generation, before.generation);
    // The waiting spelling was not settled.
    assert_eq!(typist.char('a').preedit, "ほな");

    let mut typist = Typist::converted("kanji");
    typist.key(Key::Space);
    let before = typist.snapshot();
    let mut seen = common::own(typist.session.set_input_mode(InputMode::Hiragana));
    seen.handled = false;
    assert_eq!(seen, before);
}

#[test]
fn switching_commits_the_composition_first() {
    // Composing: as the commit call, a waiting `n` is ん.
    let mut typist = Typist::typed("hon");
    let before = typist.snapshot();
    let seen = typist.set_mode(InputMode::Direct);
    assert_eq!(seen.commit, "ほん");
    assert_eq!(seen.preedit, "");
    assert!(seen.generation > before.generation);
    assert_eq!(typist.snapshot().commit, "", "reported once");

    // Converting: every segment.
    let mut typist = Typist::converted("kousuruhitsuyougaaru");
    typist.key(Key::Right);
    typist.key(Key::Space);
    let seen = typist.set_mode(InputMode::Direct);
    assert_eq!(seen.commit, "こう刷る必要がある");
    assert!(typist.candidates().is_empty());

    // Idle: only the mode changes.
    let mut typist = Typist::new();
    let seen = typist.set_mode(InputMode::Direct);
    assert_eq!(seen.commit, "");
    assert!(seen.generation > 0, "the mode is part of the state");
}

#[test]
fn back_in_hiragana_mode_input_composes_again() {
    let mut typist = Typist::new();
    typist.set_mode(InputMode::Direct);
    assert!(!typist.char('k').handled);
    typist.set_mode(InputMode::Hiragana);
    assert_eq!(typist.type_str("kanji").preedit, "かんじ");
    typist.key(Key::Space);
    assert_eq!(typist.key(Key::Enter).commit, "漢字");
    // The as-typed mode of an uppercase letter does not survive a switch.
    typist.type_str("Mac");
    typist.set_mode(InputMode::Direct);
    typist.set_mode(InputMode::Hiragana);
    assert_eq!(typist.type_str("ka").preedit, "か");
}

#[test]
fn cancel_and_commit_keep_the_mode() {
    let mut typist = Typist::new();
    typist.set_mode(InputMode::Direct);
    assert_eq!(typist.cancel().input_mode, InputMode::Direct);
    assert_eq!(typist.commit().input_mode, InputMode::Direct);
    assert_eq!(
        common::own(typist.session.reset()).input_mode,
        InputMode::Direct
    );
    typist.set_mode(InputMode::Hiragana);
    typist.type_str("ka");
    assert_eq!(typist.cancel().input_mode, InputMode::Hiragana);
}
