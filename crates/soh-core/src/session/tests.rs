#![cfg(test)]

use crate::candidate::ScriptForm;
use crate::key::{Key, KeyEvent, Modifiers};

use super::segment::{classify, Action};
use super::*;

#[test]
fn session_can_move_between_threads() {
    fn assert_send<T: Send>() {}
    assert_send::<Session>();
}

#[test]
fn control_keys_map_to_operations() {
    let control = |c: char| classify(KeyEvent::with(Key::Char(c), Modifiers::CONTROL));
    assert_eq!(control('h'), Action::Backspace);
    assert_eq!(control('H'), Action::Backspace);
    assert_eq!(control('d'), Action::DeleteForward);
    assert_eq!(control('b'), Action::Left { shift: false });
    assert_eq!(control('f'), Action::Right { shift: false });
    assert_eq!(control('a'), Action::Home);
    assert_eq!(control('e'), Action::End);
    assert_eq!(control('p'), Action::Up);
    assert_eq!(control('n'), Action::Down);
    assert_eq!(control('m'), Action::Enter);
    assert_eq!(control('i'), Action::Shrink);
    assert_eq!(control('o'), Action::Extend);
    assert_eq!(control('j'), Action::Script(ScriptForm::Hiragana));
    assert_eq!(control('k'), Action::Script(ScriptForm::Katakana));
    assert_eq!(
        control('l'),
        Action::Script(ScriptForm::FullWidthAlphanumeric)
    );
    assert_eq!(control(';'), Action::Script(ScriptForm::HalfWidthKatakana));
    assert_eq!(
        control(':'),
        Action::Script(ScriptForm::HalfWidthAlphanumeric)
    );
    for c in ['c', 'g', 'q', 'r', 'z', '1', '.', 'あ'] {
        assert_eq!(control(c), Action::Shortcut, "{c:?}");
    }

    // Shift keeps the symbols and turns the letters into shortcuts.
    let shifted = Modifiers {
        shift: true,
        ..Modifiers::CONTROL
    };
    let control_shift = |c: char| classify(KeyEvent::with(Key::Char(c), shifted));
    assert_eq!(
        control_shift(':'),
        Action::Script(ScriptForm::HalfWidthAlphanumeric)
    );
    assert_eq!(
        control_shift(';'),
        Action::Script(ScriptForm::HalfWidthKatakana)
    );
    assert_eq!(control_shift('K'), Action::Shortcut);
    assert_eq!(control_shift('h'), Action::Shortcut);

    // Caps Lock is not a modifier for this purpose; Option and Command
    // always make a shortcut.
    let caps = Modifiers {
        caps_lock: true,
        ..Modifiers::CONTROL
    };
    assert_eq!(
        classify(KeyEvent::with(Key::Char('K'), caps)),
        Action::Script(ScriptForm::Katakana)
    );
    for modifiers in [
        Modifiers {
            option: true,
            ..Modifiers::CONTROL
        },
        Modifiers {
            command: true,
            ..Modifiers::CONTROL
        },
        Modifiers {
            option: true,
            ..Modifiers::NONE
        },
    ] {
        assert_eq!(
            classify(KeyEvent::with(Key::Char('k'), modifiers)),
            Action::Shortcut
        );
    }
    // Control with a key that is not a character.
    assert_eq!(
        classify(KeyEvent::with(Key::Left, Modifiers::CONTROL)),
        Action::Shortcut
    );
    assert_eq!(
        classify(KeyEvent::with(Key::Char(' '), Modifiers::CONTROL)),
        Action::Shortcut
    );
}
