//! Safe translation between the C encoding and the core's types.

use soh_core::{CandidateSource, InputMode, Key, KeyEvent, Modifiers, SessionFeatures, State};

use crate::types::*;

/// Decodes a key event. `None` for an unknown kind, or for `SOH_KEY_CHAR`
/// with a value that is not a Unicode scalar value (a surrogate, or above
/// U+10FFFF).
///
/// As the contract states (section 4.1), so that a host quirk cannot cost the
/// user a key:
/// - `codepoint` is ignored for every kind other than `SOH_KEY_CHAR`;
/// - modifier bits that the header does not define are ignored.
pub(crate) fn key_event(raw: SohKeyEvent) -> Option<KeyEvent> {
    let key = match raw.kind {
        SOH_KEY_CHAR => Key::Char(char::from_u32(raw.codepoint)?),
        SOH_KEY_SPACE => Key::Space,
        SOH_KEY_ENTER => Key::Enter,
        SOH_KEY_ESCAPE => Key::Escape,
        SOH_KEY_BACKSPACE => Key::Backspace,
        SOH_KEY_TAB => Key::Tab,
        SOH_KEY_LEFT => Key::Left,
        SOH_KEY_RIGHT => Key::Right,
        SOH_KEY_UP => Key::Up,
        SOH_KEY_DOWN => Key::Down,
        SOH_KEY_DELETE_FORWARD => Key::DeleteForward,
        SOH_KEY_HOME => Key::Home,
        SOH_KEY_END => Key::End,
        SOH_KEY_OTHER => Key::Other,
        _ => return None,
    };
    let has = |bit: u32| raw.modifiers & bit != 0;
    Some(KeyEvent {
        key,
        modifiers: Modifiers {
            shift: has(SOH_MOD_SHIFT),
            control: has(SOH_MOD_CONTROL),
            option: has(SOH_MOD_OPTION),
            command: has(SOH_MOD_COMMAND),
            caps_lock: has(SOH_MOD_CAPS_LOCK),
        },
    })
}

pub(crate) fn state_to_c(state: State) -> u32 {
    match state {
        State::Idle => SOH_STATE_IDLE,
        State::Composing => SOH_STATE_COMPOSING,
        State::Converting => SOH_STATE_CONVERTING,
    }
}

/// Decodes an input mode. `None` for a value the header does not define.
pub(crate) fn input_mode(raw: u32) -> Option<InputMode> {
    match raw {
        SOH_INPUT_MODE_HIRAGANA => Some(InputMode::Hiragana),
        SOH_INPUT_MODE_DIRECT => Some(InputMode::Direct),
        _ => None,
    }
}

pub(crate) fn input_mode_to_c(mode: InputMode) -> u32 {
    match mode {
        InputMode::Hiragana => SOH_INPUT_MODE_HIRAGANA,
        InputMode::Direct => SOH_INPUT_MODE_DIRECT,
    }
}

pub(crate) fn source_to_c(source: CandidateSource) -> u32 {
    match source {
        CandidateSource::BaseVocabulary => SOH_CANDIDATE_SOURCE_BASE_VOCABULARY,
        CandidateSource::Composed => SOH_CANDIDATE_SOURCE_COMPOSED,
        CandidateSource::KanaFallback => SOH_CANDIDATE_SOURCE_KANA_FALLBACK,
        CandidateSource::KatakanaFallback => SOH_CANDIDATE_SOURCE_KATAKANA_FALLBACK,
        CandidateSource::EphemeralVocabulary => SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY,
        CandidateSource::CharacterForm => SOH_CANDIDATE_SOURCE_CHARACTER_FORM,
    }
}

/// Decodes a `SOH_FEATURE_*` bitmask. `None` when any unknown flag bit is set.
pub(crate) fn session_features(raw: u32) -> Option<SessionFeatures> {
    const KNOWN: u32 = SOH_FEATURE_WORK_CONTEXT
        | SOH_FEATURE_SESSION_ADAPTATION
        | SOH_FEATURE_LM_RERANK
        | SOH_FEATURE_PERSONAL_LEARNING;
    if raw & !KNOWN != 0 {
        return None;
    }
    let mut features = SessionFeatures::NONE;
    if raw & SOH_FEATURE_WORK_CONTEXT != 0 {
        features = features.union(SessionFeatures::WORK_CONTEXT);
    }
    if raw & SOH_FEATURE_SESSION_ADAPTATION != 0 {
        features = features.union(SessionFeatures::SESSION_ADAPTATION);
    }
    if raw & SOH_FEATURE_LM_RERANK != 0 {
        features = features.union(SessionFeatures::LM_RERANK);
    }
    if raw & SOH_FEATURE_PERSONAL_LEARNING != 0 {
        features = features.union(SessionFeatures::PERSONAL_LEARNING);
    }
    Some(features)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(kind: u32, codepoint: u32, modifiers: u32) -> SohKeyEvent {
        SohKeyEvent {
            kind,
            codepoint,
            modifiers,
        }
    }

    #[test]
    fn every_defined_kind_decodes() {
        let kinds = [
            (SOH_KEY_SPACE, Key::Space),
            (SOH_KEY_ENTER, Key::Enter),
            (SOH_KEY_ESCAPE, Key::Escape),
            (SOH_KEY_BACKSPACE, Key::Backspace),
            (SOH_KEY_TAB, Key::Tab),
            (SOH_KEY_LEFT, Key::Left),
            (SOH_KEY_RIGHT, Key::Right),
            (SOH_KEY_UP, Key::Up),
            (SOH_KEY_DOWN, Key::Down),
            (SOH_KEY_DELETE_FORWARD, Key::DeleteForward),
            (SOH_KEY_HOME, Key::Home),
            (SOH_KEY_END, Key::End),
            (SOH_KEY_OTHER, Key::Other),
        ];
        for (kind, key) in kinds {
            assert_eq!(key_event(raw(kind, 0, 0)), Some(KeyEvent::plain(key)));
            // A stray codepoint on a non-character key is ignored.
            assert_eq!(key_event(raw(kind, 0x61, 0)), Some(KeyEvent::plain(key)));
        }
        assert_eq!(
            key_event(raw(SOH_KEY_CHAR, 0x1F363, 0)),
            Some(KeyEvent::plain(Key::Char('🍣')))
        );
    }

    #[test]
    fn unknown_kinds_are_rejected() {
        for kind in [0, 14, 15, 254, 256, u32::MAX] {
            assert_eq!(key_event(raw(kind, 0x61, 0)), None, "kind {kind}");
        }
    }

    #[test]
    fn values_that_are_not_scalar_values_are_rejected() {
        for codepoint in [0xD800, 0xDBFF, 0xDC00, 0xDFFF, 0x11_0000, u32::MAX] {
            assert_eq!(key_event(raw(SOH_KEY_CHAR, codepoint, 0)), None);
        }
        for codepoint in [0x0, 0xD7FF, 0xE000, 0x10_FFFF] {
            assert!(key_event(raw(SOH_KEY_CHAR, codepoint, 0)).is_some());
        }
    }

    #[test]
    fn modifier_bits_decode_and_unknown_bits_are_ignored() {
        let all =
            SOH_MOD_SHIFT | SOH_MOD_CONTROL | SOH_MOD_OPTION | SOH_MOD_COMMAND | SOH_MOD_CAPS_LOCK;
        let event = key_event(raw(SOH_KEY_ENTER, 0, all)).unwrap();
        assert_eq!(
            event.modifiers,
            Modifiers {
                shift: true,
                control: true,
                option: true,
                command: true,
                caps_lock: true
            }
        );
        let event = key_event(raw(SOH_KEY_ENTER, 0, SOH_MOD_SHIFT | 0x8000_0020)).unwrap();
        assert_eq!(event.modifiers, Modifiers::SHIFT);
        let event = key_event(raw(SOH_KEY_ENTER, 0, 0)).unwrap();
        assert_eq!(event.modifiers, Modifiers::NONE);
    }

    #[test]
    fn states_and_sources_use_the_header_values() {
        assert_eq!(state_to_c(State::Idle), 0);
        assert_eq!(state_to_c(State::Composing), 1);
        assert_eq!(state_to_c(State::Converting), 2);
        assert_eq!(source_to_c(CandidateSource::BaseVocabulary), 1);
        assert_eq!(source_to_c(CandidateSource::Composed), 2);
        assert_eq!(source_to_c(CandidateSource::KanaFallback), 3);
        assert_eq!(source_to_c(CandidateSource::KatakanaFallback), 4);
        assert_eq!(source_to_c(CandidateSource::EphemeralVocabulary), 5);
        assert_eq!(source_to_c(CandidateSource::CharacterForm), 6);
    }

    #[test]
    fn input_modes_use_the_header_values() {
        assert_eq!(input_mode(1), Some(InputMode::Hiragana));
        assert_eq!(input_mode(2), Some(InputMode::Direct));
        for raw in [0, 3, 255, u32::MAX] {
            assert_eq!(input_mode(raw), None, "mode {raw}");
        }
        assert_eq!(input_mode_to_c(InputMode::Hiragana), 1);
        assert_eq!(input_mode_to_c(InputMode::Direct), 2);
    }

    #[test]
    fn session_features_use_the_header_bits_and_reject_unknown_bits() {
        assert_eq!(session_features(0), Some(SessionFeatures::NONE));
        assert_eq!(
            session_features(SOH_FEATURE_WORK_CONTEXT),
            Some(SessionFeatures::WORK_CONTEXT)
        );
        assert_eq!(
            session_features(SOH_FEATURE_SESSION_ADAPTATION),
            Some(SessionFeatures::SESSION_ADAPTATION)
        );
        assert_eq!(
            session_features(SOH_FEATURE_LM_RERANK),
            Some(SessionFeatures::LM_RERANK)
        );
        assert_eq!(
            session_features(SOH_FEATURE_PERSONAL_LEARNING),
            Some(SessionFeatures::PERSONAL_LEARNING)
        );
        assert_eq!(
            session_features(
                SOH_FEATURE_WORK_CONTEXT
                    | SOH_FEATURE_SESSION_ADAPTATION
                    | SOH_FEATURE_LM_RERANK
                    | SOH_FEATURE_PERSONAL_LEARNING
            ),
            Some(SessionFeatures::ALL)
        );
        for raw in [16, 17, 32, 0x8000_0000, u32::MAX] {
            assert_eq!(session_features(raw), None, "features {raw:#x}");
        }
    }
}
