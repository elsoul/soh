/// What one spelling produced: a kana unit (か, きょ, っ), a symbol, or a
/// character that was kept as typed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Atom {
    pub(super) text: String,
    /// The keystrokes that produced `text`. `None` when that is no longer
    /// known: the unit was split by the caret or by a deletion, or the text
    /// did not come from keystrokes.
    pub(super) keys: Option<String>,
    /// True only when this atom is a single lowercase ASCII consonant that
    /// was ejected mid-composition by [`super::Composer::settle_first`] in
    /// non-literal Hiragana mode because it could not combine with the
    /// following romaji keystroke.
    pub(super) stray_romaji: bool,
    /// True only when this atom is a single trailing lowercase ASCII consonant
    /// settled at end-of-composition by [`super::Composer::finish`] immediately
    /// after a standalone single-vowel Hiragana keystroke (`a`/`i`/`u`/`e`/`o`)
    /// in a clause of `>= 3` settled atoms (candidate V-C transposition such as
    /// `...natteimasuak` -> `...なっていますあk` -> `...なっていますか`).
    pub(super) trailing_vc_romaji: bool,
}

impl Atom {
    pub(super) fn typed(text: &str, keys: &str) -> Atom {
        Atom {
            text: text.to_owned(),
            keys: Some(keys.to_owned()),
            stray_romaji: false,
            trailing_vc_romaji: false,
        }
    }

    pub(super) fn literal(c: char) -> Atom {
        let text = String::from(c);
        Atom {
            keys: Some(text.clone()),
            text,
            stray_romaji: false,
            trailing_vc_romaji: false,
        }
    }

    pub(super) fn stray_romaji(c: char) -> Atom {
        let text = String::from(c);
        Atom {
            keys: Some(text.clone()),
            text,
            stray_romaji: true,
            trailing_vc_romaji: false,
        }
    }

    pub(super) fn trailing_vc_romaji(c: char) -> Atom {
        let text = String::from(c);
        Atom {
            keys: Some(text.clone()),
            text,
            stray_romaji: false,
            trailing_vc_romaji: true,
        }
    }

    pub(super) fn untyped(c: char) -> Atom {
        Atom {
            text: String::from(c),
            keys: None,
            stray_romaji: false,
            trailing_vc_romaji: false,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// Takes the last scalar value off `atoms` as an atom of its own. A unit of
/// one scalar value keeps its keystroke record; a longer unit (きょ) is cut,
/// and neither part corresponds to the keystrokes any more.
pub(super) fn take_last_unit(atoms: &mut Vec<Atom>) -> Option<Atom> {
    let last = atoms.last_mut()?;
    let c = last.text.pop()?;
    if last.text.is_empty() {
        let popped = atoms.pop();
        let keys = popped.as_ref().and_then(|atom| atom.keys.clone());
        let stray_romaji = popped.as_ref().is_some_and(|atom| atom.stray_romaji);
        let trailing_vc_romaji = popped.is_some_and(|atom| atom.trailing_vc_romaji);
        Some(Atom {
            text: String::from(c),
            keys,
            stray_romaji,
            trailing_vc_romaji,
        })
    } else {
        last.keys = None;
        last.stray_romaji = false;
        last.trailing_vc_romaji = false;
        Some(Atom::untyped(c))
    }
}

/// Takes the first scalar value off `atoms`, like [`take_last_unit`].
pub(super) fn take_first_unit(atoms: &mut Vec<Atom>) -> Option<Atom> {
    let first = atoms.first_mut()?;
    let c = first.text.chars().next()?;
    first.text.drain(..c.len_utf8());
    if first.text.is_empty() {
        let removed = atoms.remove(0);
        Some(Atom {
            text: String::from(c),
            keys: removed.keys,
            stray_romaji: removed.stray_romaji,
            trailing_vc_romaji: removed.trailing_vc_romaji,
        })
    } else {
        first.keys = None;
        first.stray_romaji = false;
        first.trailing_vc_romaji = false;
        Some(Atom::untyped(c))
    }
}
