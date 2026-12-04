//! Key events as the core sees them. The numeric encoding used on the C
//! boundary lives in `soh-ffi`; this module has no ABI knowledge.

/// One key press, already classified by the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    /// A character the key produces, with Shift applied.
    Char(char),
    Space,
    Enter,
    Escape,
    Backspace,
    Tab,
    Left,
    Right,
    Up,
    Down,
    DeleteForward,
    Home,
    End,
    /// Any key the host could not classify.
    Other,
}

impl Key {
    /// Folds the two aliases the boundary allows into their canonical key:
    /// U+0020 is Space, and a control character (Unicode category Cc, which
    /// covers U+0000-001F and U+007F-009F) is `Other` because it can never be
    /// part of displayed text.
    pub fn normalized(self) -> Key {
        match self {
            Key::Char(' ') => Key::Space,
            Key::Char(c) if c.is_control() => Key::Other,
            other => other,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Modifiers {
    pub shift: bool,
    pub control: bool,
    pub option: bool,
    pub command: bool,
    pub caps_lock: bool,
}

impl Modifiers {
    pub const NONE: Modifiers = Modifiers {
        shift: false,
        control: false,
        option: false,
        command: false,
        caps_lock: false,
    };

    pub const SHIFT: Modifiers = Modifiers {
        shift: true,
        ..Modifiers::NONE
    };

    pub const CONTROL: Modifiers = Modifiers {
        control: true,
        ..Modifiers::NONE
    };

    /// True for Control, Option or Command. Apart from the Control keys the
    /// session maps to editing operations (contract section 4.1), such
    /// events are never consumed: while idle they pass through untouched,
    /// and during a composition the composition is committed before they
    /// pass through.
    pub fn is_shortcut(self) -> bool {
        self.control || self.option || self.command
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyEvent {
    pub key: Key,
    pub modifiers: Modifiers,
}

impl KeyEvent {
    /// An event without modifiers.
    pub fn plain(key: Key) -> KeyEvent {
        KeyEvent {
            key,
            modifiers: Modifiers::NONE,
        }
    }

    pub fn with(key: Key, modifiers: Modifiers) -> KeyEvent {
        KeyEvent { key, modifiers }
    }
}
