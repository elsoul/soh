//! C-compatible mirror of `include/soh_core.h`.
//!
//! The header is the source of truth and is owned by the integration lead.
//! Every constant and struct here must match it exactly; the layout checks at
//! the bottom fail the build when the two drift apart.

use core::mem::{align_of, offset_of, size_of};

/// Version 6: controllable on-device persistent personal learning (`SohLearner`,
/// `SohLearnerStats`, `soh_learner_*`, `soh_session_set_learner`,
/// `SOH_FEATURE_PERSONAL_LEARNING`, `SOH_STATUS_STORAGE`).
pub const SOH_ABI_VERSION: u32 = 6;

pub const SOH_STATUS_OK: i32 = 0;
pub const SOH_STATUS_INVALID_ARGUMENT: i32 = 1;
pub const SOH_STATUS_PANIC: i32 = 2;
pub const SOH_STATUS_POISONED: i32 = 3;
pub const SOH_STATUS_ABI_MISMATCH: i32 = 4;
pub const SOH_STATUS_STALE: i32 = 5;
pub const SOH_STATUS_DICTIONARY: i32 = 6;
pub const SOH_STATUS_UNSUPPORTED: i32 = 7;
pub const SOH_STATUS_MODEL: i32 = 8;
pub const SOH_STATUS_STORAGE: i32 = 9;

pub const SOH_STATE_IDLE: u32 = 0;
pub const SOH_STATE_COMPOSING: u32 = 1;
pub const SOH_STATE_CONVERTING: u32 = 2;

pub const SOH_INPUT_MODE_HIRAGANA: u32 = 1;
pub const SOH_INPUT_MODE_DIRECT: u32 = 2;

pub const SOH_KEY_CHAR: u32 = 1;
pub const SOH_KEY_SPACE: u32 = 2;
pub const SOH_KEY_ENTER: u32 = 3;
pub const SOH_KEY_ESCAPE: u32 = 4;
pub const SOH_KEY_BACKSPACE: u32 = 5;
pub const SOH_KEY_TAB: u32 = 6;
pub const SOH_KEY_LEFT: u32 = 7;
pub const SOH_KEY_RIGHT: u32 = 8;
pub const SOH_KEY_UP: u32 = 9;
pub const SOH_KEY_DOWN: u32 = 10;
pub const SOH_KEY_DELETE_FORWARD: u32 = 11;
pub const SOH_KEY_HOME: u32 = 12;
pub const SOH_KEY_END: u32 = 13;
pub const SOH_KEY_OTHER: u32 = 255;

pub const SOH_MOD_SHIFT: u32 = 1;
pub const SOH_MOD_CONTROL: u32 = 2;
pub const SOH_MOD_OPTION: u32 = 4;
pub const SOH_MOD_COMMAND: u32 = 8;
pub const SOH_MOD_CAPS_LOCK: u32 = 16;

pub const SOH_RESPONSE_SHOW_CANDIDATES: u32 = 1;
pub const SOH_RESPONSE_RECONVERTING: u32 = 2;

pub const SOH_CANDIDATE_SOURCE_BASE_VOCABULARY: u32 = 1;
pub const SOH_CANDIDATE_SOURCE_COMPOSED: u32 = 2;
pub const SOH_CANDIDATE_SOURCE_KANA_FALLBACK: u32 = 3;
pub const SOH_CANDIDATE_SOURCE_KATAKANA_FALLBACK: u32 = 4;
/// Candidate derived from work context (emitted only when
/// `SOH_FEATURE_WORK_CONTEXT` is enabled).
pub const SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY: u32 = 5;
pub const SOH_CANDIDATE_SOURCE_CHARACTER_FORM: u32 = 6;

pub const SOH_FEATURE_WORK_CONTEXT: u32 = 1;
pub const SOH_FEATURE_SESSION_ADAPTATION: u32 = 2;
pub const SOH_FEATURE_LM_RERANK: u32 = 4;
pub const SOH_FEATURE_PERSONAL_LEARNING: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SohKeyEvent {
    pub kind: u32,
    pub codepoint: u32,
    pub modifiers: u32,
}

/// Borrowed UTF-8 text owned by the session (or, for the dictionary label,
/// by the engine). Not NUL-terminated.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SohStr {
    pub ptr: *const u8,
    pub len_bytes: usize,
}

impl SohStr {
    pub const EMPTY: SohStr = SohStr {
        ptr: core::ptr::null(),
        len_bytes: 0,
    };

    /// Lends `text` across the boundary. An empty string is passed as
    /// `{NULL, 0}`, which the header allows.
    pub(crate) fn lend(text: &str) -> SohStr {
        if text.is_empty() {
            SohStr::EMPTY
        } else {
            SohStr {
                ptr: text.as_ptr(),
                len_bytes: text.len(),
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SohResponse {
    pub handled: u32,
    pub state: u32,
    pub generation: u64,
    pub commit: SohStr,
    pub preedit: SohStr,
    pub preedit_len_utf16: u32,
    pub caret_utf16: u32,
    pub focus_start_utf16: u32,
    pub focus_len_utf16: u32,
    pub candidate_list_id: u64,
    pub candidate_count: u32,
    pub selected_index: u32,
    pub segment_count: u32,
    pub focused_segment: u32,
    pub input_mode: u32,
    pub flags: u32,
}

impl SohResponse {
    /// What every function writes when it does not return `SOH_STATUS_OK`:
    /// all zeroes, so no borrowed pointers and `handled == 0`.
    pub const ZERO: SohResponse = SohResponse {
        handled: 0,
        state: SOH_STATE_IDLE,
        generation: 0,
        commit: SohStr::EMPTY,
        preedit: SohStr::EMPTY,
        preedit_len_utf16: 0,
        caret_utf16: 0,
        focus_start_utf16: 0,
        focus_len_utf16: 0,
        candidate_list_id: 0,
        candidate_count: 0,
        selected_index: 0,
        segment_count: 0,
        focused_segment: 0,
        input_mode: 0,
        flags: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SohSegment {
    pub text: SohStr,
    pub reading: SohStr,
    pub start_utf16: u32,
    pub len_utf16: u32,
}

impl SohSegment {
    pub const ZERO: SohSegment = SohSegment {
        text: SohStr::EMPTY,
        reading: SohStr::EMPTY,
        start_utf16: 0,
        len_utf16: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SohCandidate {
    pub id: u64,
    pub text: SohStr,
    pub reading: SohStr,
    pub source: u32,
    pub reserved: u32,
}

impl SohCandidate {
    pub const ZERO: SohCandidate = SohCandidate {
        id: 0,
        text: SohStr::EMPTY,
        reading: SohStr::EMPTY,
        source: 0,
        reserved: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SohLearnerStats {
    pub unigram_count: u32,
    pub pair_count: u32,
    pub revision: u64,
}

impl SohLearnerStats {
    pub const ZERO: SohLearnerStats = SohLearnerStats {
        unigram_count: 0,
        pair_count: 0,
        revision: 0,
    };
}

// Layout checks against the `_Static_assert`s in the header (64-bit targets).
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<SohKeyEvent>() == 12);
    assert!(align_of::<SohKeyEvent>() == 4);
    assert!(offset_of!(SohKeyEvent, kind) == 0);
    assert!(offset_of!(SohKeyEvent, codepoint) == 4);
    assert!(offset_of!(SohKeyEvent, modifiers) == 8);

    assert!(size_of::<SohStr>() == 16);
    assert!(align_of::<SohStr>() == 8);
    assert!(offset_of!(SohStr, ptr) == 0);
    assert!(offset_of!(SohStr, len_bytes) == 8);

    assert!(size_of::<SohResponse>() == 96);
    assert!(align_of::<SohResponse>() == 8);
    assert!(offset_of!(SohResponse, handled) == 0);
    assert!(offset_of!(SohResponse, state) == 4);
    assert!(offset_of!(SohResponse, generation) == 8);
    assert!(offset_of!(SohResponse, commit) == 16);
    assert!(offset_of!(SohResponse, preedit) == 32);
    assert!(offset_of!(SohResponse, preedit_len_utf16) == 48);
    assert!(offset_of!(SohResponse, caret_utf16) == 52);
    assert!(offset_of!(SohResponse, focus_start_utf16) == 56);
    assert!(offset_of!(SohResponse, focus_len_utf16) == 60);
    assert!(offset_of!(SohResponse, candidate_list_id) == 64);
    assert!(offset_of!(SohResponse, candidate_count) == 72);
    assert!(offset_of!(SohResponse, selected_index) == 76);
    assert!(offset_of!(SohResponse, segment_count) == 80);
    assert!(offset_of!(SohResponse, focused_segment) == 84);
    assert!(offset_of!(SohResponse, input_mode) == 88);
    assert!(offset_of!(SohResponse, flags) == 92);

    assert!(size_of::<SohSegment>() == 40);
    assert!(align_of::<SohSegment>() == 8);
    assert!(offset_of!(SohSegment, text) == 0);
    assert!(offset_of!(SohSegment, reading) == 16);
    assert!(offset_of!(SohSegment, start_utf16) == 32);
    assert!(offset_of!(SohSegment, len_utf16) == 36);

    assert!(size_of::<SohCandidate>() == 48);
    assert!(align_of::<SohCandidate>() == 8);
    assert!(offset_of!(SohCandidate, id) == 0);
    assert!(offset_of!(SohCandidate, text) == 8);
    assert!(offset_of!(SohCandidate, reading) == 24);
    assert!(offset_of!(SohCandidate, source) == 40);
    assert!(offset_of!(SohCandidate, reserved) == 44);

    assert!(size_of::<SohLearnerStats>() == 16);
    assert!(align_of::<SohLearnerStats>() == 8);
    assert!(offset_of!(SohLearnerStats, unigram_count) == 0);
    assert!(offset_of!(SohLearnerStats, pair_count) == 4);
    assert!(offset_of!(SohLearnerStats, revision) == 8);
};
