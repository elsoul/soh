//! Tests of the C ABI as a C caller would use it: raw pointers, status codes,
//! borrowed text. They live inside the crate so they can use the test-only
//! fault injection in `fault.rs`. All text is synthetic.
#![cfg(test)]

use std::ptr;

use crate::fault::{self, Point};
use crate::*;

/// Copies borrowed text out of the session, as the host must.
fn text(s: SohStr) -> String {
    if s.len_bytes == 0 {
        return String::new();
    }
    assert!(!s.ptr.is_null(), "non-empty text must have a pointer");
    // SAFETY: the tests only read text lent by a live session before the
    // next mutating call on that session.
    let bytes = unsafe { std::slice::from_raw_parts(s.ptr, s.len_bytes) };
    std::str::from_utf8(bytes)
        .expect("text is valid UTF-8")
        .to_owned()
}

fn dangling_str() -> SohStr {
    SohStr {
        ptr: ptr::NonNull::dangling().as_ptr(),
        len_bytes: 0,
    }
}

/// A response filled with values no call produces, to detect a function that
/// forgets to write its output.
fn garbage_response() -> SohResponse {
    SohResponse {
        handled: 77,
        state: 77,
        generation: 77,
        commit: dangling_str(),
        preedit: dangling_str(),
        preedit_len_utf16: 77,
        caret_utf16: 77,
        focus_start_utf16: 77,
        focus_len_utf16: 77,
        candidate_list_id: 77,
        candidate_count: 77,
        selected_index: 77,
        segment_count: 77,
        focused_segment: 77,
        input_mode: 77,
        flags: 77,
    }
}

fn assert_zero_response(response: &SohResponse) {
    assert_eq!(response.handled, 0);
    assert_eq!(response.state, SOH_STATE_IDLE);
    assert_eq!(response.generation, 0);
    assert!(response.commit.ptr.is_null() && response.commit.len_bytes == 0);
    assert!(response.preedit.ptr.is_null() && response.preedit.len_bytes == 0);
    assert_eq!(response.preedit_len_utf16, 0);
    assert_eq!(response.caret_utf16, 0);
    assert_eq!(response.focus_start_utf16, 0);
    assert_eq!(response.focus_len_utf16, 0);
    assert_eq!(response.candidate_list_id, 0);
    assert_eq!(response.candidate_count, 0);
    assert_eq!(response.selected_index, 0);
    assert_eq!(response.segment_count, 0);
    assert_eq!(response.focused_segment, 0);
    assert_eq!(response.input_mode, 0);
    assert_eq!(response.flags, 0);
}

/// Checks the relations that every successful response must satisfy.
fn check(response: &SohResponse) {
    let preedit = text(response.preedit);
    assert_eq!(
        response.preedit_len_utf16 as usize,
        preedit.encode_utf16().count(),
        "preedit_len_utf16 must equal the UTF-16 length of the preedit"
    );
    assert!(response.caret_utf16 <= response.preedit_len_utf16);
    assert!(response.focus_start_utf16 + response.focus_len_utf16 <= response.preedit_len_utf16);
    assert!(
        response.input_mode == SOH_INPUT_MODE_HIRAGANA
            || response.input_mode == SOH_INPUT_MODE_DIRECT
    );
    assert_eq!(
        response.flags & !(SOH_RESPONSE_SHOW_CANDIDATES | SOH_RESPONSE_RECONVERTING),
        0,
        "only defined flags"
    );
    match response.state {
        SOH_STATE_IDLE | SOH_STATE_COMPOSING => {
            assert_eq!(preedit.is_empty(), response.state == SOH_STATE_IDLE);
            assert_eq!(response.candidate_list_id, 0);
            assert_eq!(response.candidate_count, 0);
            assert_eq!(response.selected_index, 0);
            assert_eq!(response.focus_start_utf16, 0);
            assert_eq!(response.focus_len_utf16, 0);
            assert_eq!(response.segment_count, 0);
            assert_eq!(response.focused_segment, 0);
            assert_eq!(response.flags, 0);
        }
        SOH_STATE_CONVERTING => {
            assert!(!preedit.is_empty());
            assert_ne!(response.candidate_list_id, 0);
            assert!(response.candidate_count >= 1);
            assert!(response.selected_index < response.candidate_count);
            assert!(response.segment_count >= 1);
            assert!(response.focused_segment < response.segment_count);
            assert!(response.focus_len_utf16 > 0);
            assert_eq!(response.caret_utf16, response.preedit_len_utf16);
        }
        other => panic!("unknown state {other}"),
    }
    if response.state != SOH_STATE_IDLE {
        assert_eq!(response.input_mode, SOH_INPUT_MODE_HIRAGANA);
    }
}

/// One engine and one session, freed on drop.
struct Host {
    engine: *mut SohEngine,
    session: *mut SohSession,
}

impl Host {
    fn new() -> Host {
        Host::on(new_engine())
    }

    fn on(engine: *mut SohEngine) -> Host {
        let session = new_session(engine);
        Host { engine, session }
    }

    fn key(&self, kind: u32, codepoint: u32, modifiers: u32) -> (i32, SohResponse) {
        send(self.session, kind, codepoint, modifiers)
    }

    /// Sends a key that must succeed.
    fn press(&self, kind: u32) -> SohResponse {
        let (status, response) = self.key(kind, 0, 0);
        assert_eq!(status, SOH_STATUS_OK);
        response
    }

    /// Sends a key with modifiers that must succeed.
    fn press_with(&self, kind: u32, codepoint: u32, modifiers: u32) -> SohResponse {
        let (status, response) = self.key(kind, codepoint, modifiers);
        assert_eq!(status, SOH_STATUS_OK);
        response
    }

    /// Types each character as an unmodified `SOH_KEY_CHAR`.
    fn type_text(&self, keys: &str) -> SohResponse {
        type_text(self.session, keys)
    }

    fn snapshot(&self) -> (i32, SohResponse) {
        snapshot(self.session)
    }

    /// Runs a call that writes a response and checks what it wrote.
    fn call(
        &self,
        call: impl FnOnce(*mut SohSession, *mut SohResponse) -> i32,
    ) -> (i32, SohResponse) {
        let mut out = garbage_response();
        let status = call(self.session, &mut out);
        if status == SOH_STATUS_OK {
            check(&out);
            self.check_segments(&out);
        } else {
            assert_zero_response(&out);
        }
        (status, out)
    }

    fn commit(&self) -> (i32, SohResponse) {
        // SAFETY: live session, writable response.
        self.call(|session, out| unsafe { soh_session_commit(session, out) })
    }

    fn cancel(&self) -> (i32, SohResponse) {
        // SAFETY: live session, writable response.
        self.call(|session, out| unsafe { soh_session_cancel(session, out) })
    }

    fn select(&self, list_id: u64, candidate_id: u64) -> (i32, SohResponse) {
        // SAFETY: live session, writable response.
        self.call(|session, out| unsafe {
            soh_session_select_candidate(session, list_id, candidate_id, out)
        })
    }

    fn choose(&self, list_id: u64, candidate_id: u64) -> (i32, SohResponse) {
        // SAFETY: live session, writable response.
        self.call(|session, out| unsafe {
            soh_session_choose_candidate(session, list_id, candidate_id, out)
        })
    }

    fn set_mode(&self, mode: u32) -> (i32, SohResponse) {
        // SAFETY: live session, writable response.
        self.call(|session, out| unsafe { soh_session_set_input_mode(session, mode, out) })
    }

    fn reconvert(&self, text: &str) -> (i32, SohResponse) {
        self.reconvert_bytes(text.as_bytes())
    }

    fn reconvert_bytes(&self, text: &[u8]) -> (i32, SohResponse) {
        // SAFETY: live session, readable text, writable response.
        self.call(|session, out| unsafe {
            soh_session_reconvert(session, text.as_ptr(), text.len(), out)
        })
    }

    fn set_features(&self, flags: u32) -> i32 {
        // SAFETY: live session.
        unsafe { soh_session_set_features(self.session, flags) }
    }

    fn set_context(&self, scope_id: u64, text: &str) -> i32 {
        self.set_context_bytes(scope_id, text.as_bytes())
    }

    fn set_context_bytes(&self, scope_id: u64, text: &[u8]) -> i32 {
        // SAFETY: live session, readable text bytes.
        unsafe { soh_session_set_context(self.session, scope_id, text.as_ptr(), text.len()) }
    }

    fn clear_context(&self) -> i32 {
        // SAFETY: live session.
        unsafe { soh_session_clear_context(self.session) }
    }

    fn clear_adaptation(&self) -> i32 {
        // SAFETY: live session.
        unsafe { soh_session_clear_adaptation(self.session) }
    }

    fn candidate(&self, index: u32) -> (i32, SohCandidate) {
        candidate(self.session, index)
    }

    fn segment(&self, index: u32) -> (i32, SohSegment) {
        segment(self.session, index)
    }

    /// The list of the focused segment as (id, text, source), in display
    /// order.
    fn list(&self) -> Vec<(u64, String, u32)> {
        let (status, snapshot) = self.snapshot();
        assert_eq!(status, SOH_STATUS_OK);
        (0..snapshot.candidate_count)
            .map(|index| {
                let (status, candidate) = self.candidate(index);
                assert_eq!(status, SOH_STATUS_OK);
                assert_eq!(candidate.reserved, 0);
                (candidate.id, text(candidate.text), candidate.source)
            })
            .collect()
    }

    /// The id of the candidate with this text in the focused segment's list.
    fn id_of(&self, wanted: &str) -> u64 {
        self.list()
            .into_iter()
            .find(|(_, text, _)| text == wanted)
            .map(|(id, _, _)| id)
            .expect("the candidate is in the list")
    }

    /// Every segment as (text, reading), left to right.
    fn segments(&self) -> Vec<(String, String)> {
        let (status, snapshot) = self.snapshot();
        assert_eq!(status, SOH_STATUS_OK);
        (0..snapshot.segment_count)
            .map(|index| {
                let (status, segment) = self.segment(index);
                assert_eq!(status, SOH_STATUS_OK);
                (text(segment.text), text(segment.reading))
            })
            .collect()
    }

    /// The displayed segments joined with the boundary mark of the contract.
    fn shown(&self) -> String {
        let texts: Vec<String> = self.segments().into_iter().map(|(text, _)| text).collect();
        texts.join("｜")
    }

    /// The segment invariants of contract section 5, read through
    /// `soh_session_segment`.
    fn check_segments(&self, response: &SohResponse) {
        let mut next = 0u32;
        let mut joined = String::new();
        for index in 0..response.segment_count {
            let (status, segment) = self.segment(index);
            assert_eq!(status, SOH_STATUS_OK);
            let shown = text(segment.text);
            assert_eq!(segment.start_utf16, next, "no gap and no overlap");
            assert_eq!(segment.len_utf16 as usize, shown.encode_utf16().count());
            assert!(segment.len_utf16 > 0);
            assert!(!text(segment.reading).is_empty());
            if index == response.focused_segment {
                assert_eq!(response.focus_start_utf16, segment.start_utf16);
                assert_eq!(response.focus_len_utf16, segment.len_utf16);
            }
            next += segment.len_utf16;
            joined.push_str(&shown);
        }
        assert_eq!(
            self.segment(response.segment_count).0,
            SOH_STATUS_INVALID_ARGUMENT
        );
        if response.state == SOH_STATE_CONVERTING {
            assert_eq!(next, response.preedit_len_utf16);
            assert_eq!(joined, text(response.preedit));
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: both handles are live and freed exactly once.
        unsafe {
            soh_session_free(self.session);
            soh_engine_free(self.engine);
        }
    }
}

fn new_engine() -> *mut SohEngine {
    let mut engine: *mut SohEngine = ptr::null_mut();
    // SAFETY: `engine` is a writable pointer slot.
    let status = unsafe { soh_engine_new(SOH_ABI_VERSION, &mut engine) };
    assert_eq!(status, SOH_STATUS_OK);
    assert!(!engine.is_null());
    engine
}

fn new_session(engine: *const SohEngine) -> *mut SohSession {
    let mut session: *mut SohSession = ptr::null_mut();
    // SAFETY: live engine, writable pointer slot.
    let status = unsafe { soh_session_new(engine, &mut session) };
    assert_eq!(status, SOH_STATUS_OK);
    assert!(!session.is_null());
    session
}

fn send(session: *mut SohSession, kind: u32, codepoint: u32, modifiers: u32) -> (i32, SohResponse) {
    let event = SohKeyEvent {
        kind,
        codepoint,
        modifiers,
    };
    let mut out = garbage_response();
    // SAFETY: live session, readable event, writable response.
    let status = unsafe { soh_session_handle_key(session, &event, &mut out) };
    if status == SOH_STATUS_OK {
        check(&out);
    } else {
        assert_zero_response(&out);
    }
    (status, out)
}

fn type_text(session: *mut SohSession, keys: &str) -> SohResponse {
    let mut last = SohResponse::ZERO;
    for c in keys.chars() {
        let (status, response) = send(session, SOH_KEY_CHAR, c as u32, 0);
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(response.handled, 1);
        last = response;
    }
    last
}

fn snapshot(session: *const SohSession) -> (i32, SohResponse) {
    let mut out = garbage_response();
    // SAFETY: live session, writable response.
    let status = unsafe { soh_session_snapshot(session, &mut out) };
    if status == SOH_STATUS_OK {
        check(&out);
        assert_eq!(out.handled, 0, "a snapshot is never 'handled'");
        assert_eq!(out.commit.len_bytes, 0, "a snapshot never commits");
    } else {
        assert_zero_response(&out);
    }
    (status, out)
}

fn candidate(session: *const SohSession, index: u32) -> (i32, SohCandidate) {
    let mut out = SohCandidate {
        id: 77,
        text: dangling_str(),
        reading: dangling_str(),
        source: 77,
        reserved: 77,
    };
    // SAFETY: live session, writable candidate.
    let status = unsafe { soh_session_candidate(session, index, &mut out) };
    if status != SOH_STATUS_OK {
        assert_eq!(out.id, 0);
        assert!(out.text.ptr.is_null() && out.text.len_bytes == 0);
        assert!(out.reading.ptr.is_null() && out.reading.len_bytes == 0);
        assert_eq!(out.source, 0);
        assert_eq!(out.reserved, 0);
    }
    (status, out)
}

fn segment(session: *const SohSession, index: u32) -> (i32, SohSegment) {
    let mut out = SohSegment {
        text: dangling_str(),
        reading: dangling_str(),
        start_utf16: 77,
        len_utf16: 77,
    };
    // SAFETY: live session, writable segment.
    let status = unsafe { soh_session_segment(session, index, &mut out) };
    if status != SOH_STATUS_OK {
        assert!(out.text.ptr.is_null() && out.text.len_bytes == 0);
        assert!(out.reading.ptr.is_null() && out.reading.len_bytes == 0);
        assert_eq!(out.start_utf16, 0);
        assert_eq!(out.len_utf16, 0);
    }
    (status, out)
}

fn label_of(engine: *const SohEngine) -> String {
    let mut out = dangling_str();
    // SAFETY: live engine, writable string.
    let status = unsafe { soh_engine_dictionary_label(engine, &mut out) };
    assert_eq!(status, SOH_STATUS_OK);
    text(out)
}

fn engine_from(path: &[u8]) -> (i32, *mut SohEngine) {
    let mut engine: *mut SohEngine = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable path bytes, writable pointer slot.
    let status = unsafe {
        soh_engine_new_with_dictionary(SOH_ABI_VERSION, path.as_ptr(), path.len(), &mut engine)
    };
    if status != SOH_STATUS_OK {
        assert!(engine.is_null(), "no engine unless the call succeeded");
    }
    (status, engine)
}

/// A file in the system's temporary directory that is removed on drop. The
/// name carries the process id and a purpose, so parallel test runs do not
/// collide.
struct TempFile(std::path::PathBuf);

impl TempFile {
    fn new(purpose: &str, content: &[u8]) -> TempFile {
        let name = format!("soh-ffi-test-{}-{purpose}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, content).expect("the temporary directory is writable");
        TempFile(path)
    }

    fn path(&self) -> &[u8] {
        self.0.to_str().expect("a UTF-8 temporary path").as_bytes()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn builtin_image() -> Vec<u8> {
    soh_core::dict::builtin::image().expect("the built-in source compiles")
}

// ---- Version, creation, null arguments -------------------------------------

#[test]
fn abi_version_matches_the_header() {
    assert_eq!(soh_abi_version(), 6);
    assert_eq!(SOH_ABI_VERSION, 6);
}

#[test]
fn engine_new_checks_its_arguments() {
    // SAFETY: a null out pointer is an allowed (rejected) argument.
    assert_eq!(
        unsafe { soh_engine_new(SOH_ABI_VERSION, ptr::null_mut()) },
        SOH_STATUS_INVALID_ARGUMENT
    );
    // Earlier or future ABI versions are not implemented by this core.
    for version in [0, 1, 2, 3, 4, 5, 7, u32::MAX] {
        let mut engine: *mut SohEngine = ptr::NonNull::dangling().as_ptr();
        // SAFETY: `engine` is a writable pointer slot.
        let status = unsafe { soh_engine_new(version, &mut engine) };
        assert_eq!(status, SOH_STATUS_ABI_MISMATCH);
        assert!(engine.is_null(), "no engine on a version mismatch");
    }
}

#[test]
fn session_new_checks_its_arguments() {
    let engine = new_engine();
    // SAFETY: null arguments are allowed (rejected); `session` is writable.
    unsafe {
        assert_eq!(
            soh_session_new(engine, ptr::null_mut()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        let mut session: *mut SohSession = ptr::NonNull::dangling().as_ptr();
        assert_eq!(
            soh_session_new(ptr::null(), &mut session),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert!(session.is_null());
        soh_engine_free(engine);
    }
}

#[test]
fn a_new_session_is_idle_in_hiragana_mode() {
    let host = Host::new();
    let (status, state) = host.snapshot();
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(state.state, SOH_STATE_IDLE);
    assert_eq!(state.input_mode, SOH_INPUT_MODE_HIRAGANA);
    assert_eq!(state.generation, 0);
}

#[test]
fn freeing_null_is_allowed() {
    // SAFETY: null is an allowed argument for both functions.
    unsafe {
        soh_engine_free(ptr::null_mut());
        soh_session_free(ptr::null_mut());
    }
}

#[test]
fn null_pointers_are_invalid_arguments_and_change_nothing() {
    let host = Host::new();
    host.type_text("kanji");
    host.press(SOH_KEY_SPACE);
    let before = host.snapshot().1;
    let list = before.candidate_list_id;
    let event = SohKeyEvent {
        kind: SOH_KEY_CHAR,
        codepoint: 'n' as u32,
        modifiers: 0,
    };
    let none: *mut SohSession = ptr::null_mut();
    let no_out: *mut SohResponse = ptr::null_mut();
    let invalid = SOH_STATUS_INVALID_ARGUMENT;
    // SAFETY: every pointer is either null (allowed, rejected) or valid.
    unsafe {
        // A null session: the output is zeroed.
        let mut out = garbage_response();
        assert_eq!(soh_session_handle_key(none, &event, &mut out), invalid);
        assert_zero_response(&out);
        let mut out = garbage_response();
        assert_eq!(soh_session_commit(none, &mut out), invalid);
        assert_zero_response(&out);
        let mut out = garbage_response();
        assert_eq!(soh_session_cancel(none, &mut out), invalid);
        assert_zero_response(&out);
        let mut out = garbage_response();
        assert_eq!(soh_session_snapshot(none, &mut out), invalid);
        assert_zero_response(&out);
        let mut out = garbage_response();
        assert_eq!(
            soh_session_set_input_mode(none, SOH_INPUT_MODE_DIRECT, &mut out),
            invalid
        );
        assert_zero_response(&out);
        let mut out = garbage_response();
        assert_eq!(
            soh_session_select_candidate(none, list, 1, &mut out),
            invalid
        );
        assert_zero_response(&out);
        let mut out = garbage_response();
        assert_eq!(
            soh_session_choose_candidate(none, list, 1, &mut out),
            invalid
        );
        assert_zero_response(&out);
        let mut out = garbage_response();
        assert_eq!(
            soh_session_reconvert(none, b"a".as_ptr(), 1, &mut out),
            invalid
        );
        assert_zero_response(&out);
        assert_eq!(candidate(none, 0).0, invalid);
        assert_eq!(segment(none, 0).0, invalid);

        // A null event.
        let mut out = garbage_response();
        assert_eq!(
            soh_session_handle_key(host.session, ptr::null(), &mut out),
            invalid
        );
        assert_zero_response(&out);

        // A null output: nothing to write to, nothing happens.
        assert_eq!(
            soh_session_handle_key(host.session, &event, no_out),
            invalid
        );
        assert_eq!(soh_session_commit(host.session, no_out), invalid);
        assert_eq!(soh_session_cancel(host.session, no_out), invalid);
        assert_eq!(soh_session_snapshot(host.session, no_out), invalid);
        assert_eq!(
            soh_session_set_input_mode(host.session, SOH_INPUT_MODE_DIRECT, no_out),
            invalid
        );
        assert_eq!(
            soh_session_select_candidate(host.session, list, 1, no_out),
            invalid
        );
        assert_eq!(
            soh_session_choose_candidate(host.session, list, 1, no_out),
            invalid
        );
        assert_eq!(
            soh_session_reconvert(host.session, b"a".as_ptr(), 1, no_out),
            invalid
        );
        assert_eq!(
            soh_session_candidate(host.session, 0, ptr::null_mut()),
            invalid
        );
        assert_eq!(
            soh_session_segment(host.session, 0, ptr::null_mut()),
            invalid
        );

        // Text that is null although its length is not zero.
        let mut out = garbage_response();
        assert_eq!(
            soh_session_reconvert(host.session, ptr::null(), 3, &mut out),
            invalid
        );
        assert_zero_response(&out);

        // Version 4 session calls with null session or null non-empty text.
        assert_eq!(soh_session_set_features(none, 0), invalid);
        assert_eq!(soh_session_set_context(none, 1, b"a".as_ptr(), 1), invalid);
        assert_eq!(
            soh_session_set_context(host.session, 1, ptr::null(), 3),
            invalid
        );
        assert_eq!(soh_session_clear_context(none), invalid);
        assert_eq!(soh_session_clear_adaptation(none), invalid);
    }
    let after = host.snapshot().1;
    assert_eq!(after.generation, before.generation);
    assert_eq!(after.state, SOH_STATE_CONVERTING);
    assert_eq!(text(after.preedit), "漢字");
}

#[test]
fn unknown_key_kinds_are_invalid_arguments_and_change_nothing() {
    let host = Host::new();
    host.type_text("ka");
    let before = host.snapshot().1;
    for kind in [0, 14, 15, 254, 256, u32::MAX] {
        for modifiers in [0, SOH_MOD_SHIFT, SOH_MOD_CONTROL, SOH_MOD_COMMAND] {
            let (status, _) = host.key(kind, 'a' as u32, modifiers);
            assert_eq!(status, SOH_STATUS_INVALID_ARGUMENT, "kind {kind}");
        }
    }
    let after = host.snapshot().1;
    assert_eq!(after.generation, before.generation);
    assert_eq!(text(after.preedit), "か");
}

#[test]
fn invalid_scalar_values_are_invalid_arguments_and_change_nothing() {
    let host = Host::new();
    host.type_text("ka");
    let before = host.snapshot().1;
    for codepoint in [0xD800, 0xDFFF, 0x11_0000, u32::MAX] {
        // Also with a modifier: an invalid event never commits.
        for modifiers in [0, SOH_MOD_CONTROL, SOH_MOD_OPTION] {
            let (status, _) = host.key(SOH_KEY_CHAR, codepoint, modifiers);
            assert_eq!(status, SOH_STATUS_INVALID_ARGUMENT);
        }
    }
    let after = host.snapshot().1;
    assert_eq!(after.generation, before.generation);
    assert_eq!(after.state, SOH_STATE_COMPOSING);
    // The codepoint of a key that is not a character is ignored, whatever
    // it is.
    let (status, moved) = host.key(SOH_KEY_LEFT, 0xD800, 0);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(moved.caret_utf16, 0);
}

#[test]
fn control_characters_as_char_events_behave_like_other_keys() {
    let host = Host::new();
    // Idle: not handled.
    for codepoint in [0x0, 0x8, 0x9, 0xA, 0xD, 0x1B, 0x7F, 0x9F] {
        let (status, response) = host.key(SOH_KEY_CHAR, codepoint, 0);
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(response.handled, 0);
        assert_eq!(response.state, SOH_STATE_IDLE);
    }
    // Composing: consumed and ignored, never inserted.
    host.type_text("ka");
    for codepoint in [0x0, 0x8, 0x9, 0xA, 0xD, 0x1B, 0x7F, 0x9F] {
        let (status, response) = host.key(SOH_KEY_CHAR, codepoint, 0);
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(response.handled, 1);
        assert_eq!(text(response.preedit), "か");
    }
}

#[test]
fn a_space_char_event_is_the_space_key() {
    let host = Host::new();
    let (_, idle) = host.key(SOH_KEY_CHAR, ' ' as u32, 0);
    assert_eq!(idle.handled, 0);
    host.type_text("kanji");
    let (status, converting) = host.key(SOH_KEY_CHAR, ' ' as u32, 0);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(converting.state, SOH_STATE_CONVERTING);
    assert_eq!(text(converting.preedit), "漢字");
}

#[test]
fn candidate_and_segment_indexes_out_of_range_are_invalid_arguments() {
    let host = Host::new();
    // Not converting: there is no list and no segment.
    assert_eq!(host.candidate(0).0, SOH_STATUS_INVALID_ARGUMENT);
    assert_eq!(host.segment(0).0, SOH_STATUS_INVALID_ARGUMENT);
    host.type_text("kyouhaishaniiku");
    assert_eq!(host.candidate(0).0, SOH_STATUS_INVALID_ARGUMENT);
    assert_eq!(host.segment(0).0, SOH_STATUS_INVALID_ARGUMENT);
    let converting = host.press(SOH_KEY_SPACE);
    assert_eq!(converting.segment_count, 3);
    assert_eq!(
        host.candidate(converting.candidate_count - 1).0,
        SOH_STATUS_OK
    );
    assert_eq!(
        host.candidate(converting.candidate_count).0,
        SOH_STATUS_INVALID_ARGUMENT
    );
    assert_eq!(host.candidate(u32::MAX).0, SOH_STATUS_INVALID_ARGUMENT);
    assert_eq!(host.segment(2).0, SOH_STATUS_OK);
    assert_eq!(host.segment(3).0, SOH_STATUS_INVALID_ARGUMENT);
    assert_eq!(host.segment(u32::MAX).0, SOH_STATUS_INVALID_ARGUMENT);
}

// ---- Dictionary files ---------------------------------------------------------

#[test]
fn the_builtin_engine_names_its_dictionary() {
    let engine = new_engine();
    let label = label_of(engine);
    assert!(label.starts_with("soh-builtin"), "{label}");
    // SAFETY: null arguments are allowed (rejected); `out` is writable.
    unsafe {
        assert_eq!(
            soh_engine_dictionary_label(engine, ptr::null_mut()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        let mut out = dangling_str();
        assert_eq!(
            soh_engine_dictionary_label(ptr::null(), &mut out),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert!(out.ptr.is_null() && out.len_bytes == 0);
    }
    // The label stays valid while sessions come and go.
    let mut out = dangling_str();
    // SAFETY: live engine, writable string.
    assert_eq!(
        unsafe { soh_engine_dictionary_label(engine, &mut out) },
        SOH_STATUS_OK
    );
    let session = new_session(engine);
    type_text(session, "kanji");
    send(session, SOH_KEY_SPACE, 0, 0);
    // SAFETY: the session is live and freed exactly once.
    unsafe { soh_session_free(session) };
    assert_eq!(text(out), label);
    // SAFETY: the engine is live and freed exactly once.
    unsafe { soh_engine_free(engine) };
}

#[test]
fn engine_new_with_dictionary_checks_its_arguments() {
    let file = TempFile::new("arguments", &builtin_image());
    let path = file.path();
    // SAFETY: every pointer is either null (allowed, rejected) or valid.
    unsafe {
        assert_eq!(
            soh_engine_new_with_dictionary(
                SOH_ABI_VERSION,
                path.as_ptr(),
                path.len(),
                ptr::null_mut()
            ),
            SOH_STATUS_INVALID_ARGUMENT
        );
        let mut engine: *mut SohEngine = ptr::NonNull::dangling().as_ptr();
        assert_eq!(
            soh_engine_new_with_dictionary(SOH_ABI_VERSION, ptr::null(), 4, &mut engine),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert!(engine.is_null());
        for version in [0, 2, 3, 4, 5, 7] {
            let mut engine: *mut SohEngine = ptr::NonNull::dangling().as_ptr();
            assert_eq!(
                soh_engine_new_with_dictionary(version, path.as_ptr(), path.len(), &mut engine),
                SOH_STATUS_ABI_MISMATCH
            );
            assert!(engine.is_null());
        }
    }
    // A path that is not UTF-8.
    assert_eq!(
        engine_from(&[0x2F, 0xFF, 0xFE]).0,
        SOH_STATUS_INVALID_ARGUMENT
    );
}

#[test]
fn files_that_are_not_a_readable_dictionary_are_refused() {
    let image = builtin_image();
    // No such file, an empty path, a directory.
    let missing = std::env::temp_dir().join(format!("soh-ffi-test-{}-missing", std::process::id()));
    assert_eq!(
        engine_from(missing.to_str().unwrap().as_bytes()).0,
        SOH_STATUS_DICTIONARY
    );
    assert_eq!(engine_from(b"").0, SOH_STATUS_DICTIONARY);
    // SAFETY: a null path of length zero is an empty path.
    let mut engine: *mut SohEngine = ptr::NonNull::dangling().as_ptr();
    let status =
        unsafe { soh_engine_new_with_dictionary(SOH_ABI_VERSION, ptr::null(), 0, &mut engine) };
    assert_eq!(status, SOH_STATUS_DICTIONARY);
    assert!(engine.is_null());
    assert_eq!(
        engine_from(std::env::temp_dir().to_str().unwrap().as_bytes()).0,
        SOH_STATUS_DICTIONARY
    );
    // A path with a NUL in it cannot be opened.
    assert_eq!(engine_from(b"/tmp/a\0b").0, SOH_STATUS_DICTIONARY);

    let refused = |purpose: &str, content: &[u8]| {
        let file = TempFile::new(purpose, content);
        assert_eq!(
            engine_from(file.path()).0,
            SOH_STATUS_DICTIONARY,
            "{purpose}"
        );
    };
    refused("empty", b"");
    refused("text", b"reading\tsurface\t1\t1\t100\n");
    refused("zeroes", &vec![0u8; 4096]);
    refused("header-only", &image[..256]);
    refused("truncated", &image[..image.len() - 1]);
    let mut longer = image.clone();
    longer.push(0);
    refused("longer", &longer);
    // Another format version: byte 8 is the low byte of the version.
    let mut other_version = image.clone();
    other_version[8] = 3;
    refused("version", &other_version);
    // Format version 1 with a v2 header size (272) is also refused.
    let mut mismatched_v1 = image.clone();
    mismatched_v1[8] = 1;
    refused("version-header-mismatch", &mismatched_v1);
    // One changed byte in the body.
    let mut damaged = image.clone();
    let last = damaged.len() - 1;
    damaged[last] ^= 0x40;
    refused("damaged", &damaged);
    let mut damaged = image.clone();
    damaged[300] ^= 0x01;
    refused("damaged-early", &damaged);
}

#[test]
fn an_engine_from_a_dictionary_file_matches_the_builtin_engine() {
    let file = TempFile::new("builtin", &builtin_image());
    let (status, engine) = engine_from(file.path());
    assert_eq!(status, SOH_STATUS_OK);
    assert!(!engine.is_null());
    let builtin = Host::new();
    assert_eq!(label_of(engine), label_of(builtin.engine));
    // The file is not needed once the engine exists.
    drop(file);
    let from_file = Host::on(engine);

    // Everything a host can observe about a conversion: the segments, and
    // for each of them the whole list with ids and sources.
    let observe = |host: &Host, keys: &str| {
        host.type_text(keys);
        let converting = host.press(SOH_KEY_SPACE);
        let mut seen = vec![(host.segments(), Vec::new())];
        for index in 0..converting.segment_count {
            seen.push((host.segments(), host.list()));
            if index + 1 < converting.segment_count {
                host.press(SOH_KEY_RIGHT);
            }
        }
        // A resize as well.
        host.press(SOH_KEY_HOME);
        host.press_with(SOH_KEY_LEFT, 0, SOH_MOD_SHIFT);
        seen.push((host.segments(), host.list()));
        let committed = host.press(SOH_KEY_ENTER);
        (seen, text(committed.commit))
    };
    for keys in [
        "nihongo",
        "kanji",
        "kousuruhitsuyougaaru",
        "posuta-wosuru",
        "kyouhaishaniiku",
        "watashinonamaehanakanodesu",
        "yoshinoya",
        "sushi",
        "henyo",
        "3nin",
        "123",
        "Mac",
        ".",
        "ashitahaamegafurukamoshirenai",
    ] {
        assert_eq!(observe(&from_file, keys), observe(&builtin, keys), "{keys}");
    }
    // Reconversion uses the surface index of the file.
    let (status, reconverting) = from_file.reconvert("今日は医者に行く");
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(text(reconverting.preedit), "今日は医者に行く");
}

// ---- A conversion through the boundary ---------------------------------------

#[test]
fn a_conversion_end_to_end() {
    let host = Host::new();
    let composing = host.type_text("kyouhaishaniiku");
    assert_eq!(composing.state, SOH_STATE_COMPOSING);
    assert_eq!(text(composing.preedit), "きょうはいしゃにいく");
    assert_eq!(composing.caret_utf16, 10);
    assert_eq!(composing.segment_count, 0);

    // The first Space shows the conversion and no list yet.
    let converting = host.press(SOH_KEY_SPACE);
    assert_eq!(converting.handled, 1);
    assert_eq!(converting.state, SOH_STATE_CONVERTING);
    assert_eq!(host.shown(), "今日は｜医者に｜行く");
    assert_eq!(converting.segment_count, 3);
    assert_eq!(converting.focused_segment, 0);
    assert_eq!(
        (converting.focus_start_utf16, converting.focus_len_utf16),
        (0, 3)
    );
    assert_eq!(converting.selected_index, 0);
    assert_eq!(converting.flags, 0);
    assert_eq!(
        host.segments(),
        [
            ("今日は".to_owned(), "きょうは".to_owned()),
            ("医者に".to_owned(), "いしゃに".to_owned()),
            ("行く".to_owned(), "いく".to_owned()),
        ]
    );
    let (_, first) = host.candidate(0);
    assert_eq!(text(first.text), "今日は");
    assert_eq!(text(first.reading), "きょうは");
    assert_eq!(first.source, SOH_CANDIDATE_SOURCE_COMPOSED);

    // The second Space steps to the next candidate and asks for the list.
    let stepped = host.press(SOH_KEY_SPACE);
    assert_eq!(stepped.selected_index, 1);
    assert_eq!(stepped.flags, SOH_RESPONSE_SHOW_CANDIDATES);
    assert_eq!(stepped.candidate_list_id, converting.candidate_list_id);
    host.press_with(SOH_KEY_SPACE, 0, SOH_MOD_SHIFT);

    // Moving the focus hides the list and shows another one.
    let moved = host.press(SOH_KEY_RIGHT);
    assert_eq!(moved.focused_segment, 1);
    assert_eq!((moved.focus_start_utf16, moved.focus_len_utf16), (3, 3));
    assert_eq!(moved.flags, 0);
    assert_ne!(moved.candidate_list_id, converting.candidate_list_id);
    let (_, second) = host.candidate(0);
    assert_eq!(text(second.reading), "いしゃに");

    // Choosing by id moves on, and on the last segment commits everything.
    let last = host.press(SOH_KEY_END);
    assert_eq!(last.focused_segment, 2);
    let id = host.id_of("行く");
    let (status, committed) = host.choose(last.candidate_list_id, id);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(committed.handled, 1);
    assert_eq!(committed.state, SOH_STATE_IDLE);
    assert_eq!(text(committed.commit), "今日は医者に行く");
    assert_eq!(committed.segment_count, 0);
    assert_eq!(host.candidate(0).0, SOH_STATUS_INVALID_ARGUMENT);
}

#[test]
fn choosing_a_candidate_moves_to_the_next_segment() {
    let host = Host::new();
    host.type_text("kousuruhitsuyougaaru");
    host.press(SOH_KEY_SPACE);
    host.press(SOH_KEY_RIGHT);
    let shown = host.press(SOH_KEY_SPACE);
    assert_eq!(shown.flags, SOH_RESPONSE_SHOW_CANDIDATES);
    let (status, chosen) = host.choose(shown.candidate_list_id, host.id_of("刷る"));
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(chosen.state, SOH_STATE_CONVERTING);
    assert_eq!(chosen.focused_segment, 2);
    assert_eq!(chosen.flags, 0, "the list is hidden after the focus moved");
    assert_eq!(chosen.commit.len_bytes, 0);
    assert_eq!(host.shown(), "こう｜刷る｜必要が｜ある");

    // Selecting only selects.
    let (status, selected) = host.select(chosen.candidate_list_id, host.id_of("ひつようが"));
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(selected.focused_segment, 2);
    assert_eq!(selected.flags, SOH_RESPONSE_SHOW_CANDIDATES);
    assert_eq!(host.shown(), "こう｜刷る｜ひつようが｜ある");
    let committed = host.press(SOH_KEY_ENTER);
    assert_eq!(text(committed.commit), "こう刷るひつようがある");
}

#[test]
fn positions_are_utf16_code_units_for_text_outside_the_bmp() {
    let host = Host::new();
    host.type_text("yoshinoyanoposuta-");
    let converting = host.press(SOH_KEY_SPACE);
    assert_eq!(host.shown(), "𠮷野家の｜ポスター");
    let preedit = text(converting.preedit);
    assert_eq!(preedit.chars().count(), 8);
    assert_eq!(converting.preedit.len_bytes, 25);
    assert_eq!(converting.preedit_len_utf16, 9);
    assert_eq!(converting.caret_utf16, 9);
    assert_eq!(
        (converting.focus_start_utf16, converting.focus_len_utf16),
        (0, 5)
    );
    let (_, first) = host.segment(0);
    assert_eq!((first.start_utf16, first.len_utf16), (0, 5));
    assert_eq!(first.text.len_bytes, 13);
    let (_, second) = host.segment(1);
    assert_eq!((second.start_utf16, second.len_utf16), (5, 4));
    let moved = host.press(SOH_KEY_RIGHT);
    assert_eq!((moved.focus_start_utf16, moved.focus_len_utf16), (5, 4));

    // While composing, the caret counts a character outside the BMP as two.
    host.press(SOH_KEY_ENTER);
    host.type_text("a");
    let (_, composing) = host.key(SOH_KEY_CHAR, 0x20BB7, 0);
    assert_eq!(composing.preedit_len_utf16, 3);
    assert_eq!(composing.caret_utf16, 3);
    let left = host.press(SOH_KEY_LEFT);
    assert_eq!(left.caret_utf16, 1);
    let left = host.press(SOH_KEY_LEFT);
    assert_eq!(left.caret_utf16, 0);
}

// ---- Modifiers ---------------------------------------------------------------

const SHORTCUT_MODIFIERS: [u32; 6] = [
    SOH_MOD_COMMAND,
    SOH_MOD_OPTION,
    SOH_MOD_CONTROL | SOH_MOD_OPTION,
    SOH_MOD_COMMAND | SOH_MOD_SHIFT,
    SOH_MOD_CONTROL | SOH_MOD_COMMAND | SOH_MOD_CAPS_LOCK,
    SOH_MOD_OPTION | SOH_MOD_SHIFT | 0x8000_0000,
];

#[test]
fn shortcut_modifiers_while_idle_are_not_handled_and_change_nothing() {
    let host = Host::new();
    let before = host.snapshot().1;
    for modifiers in SHORTCUT_MODIFIERS {
        for (kind, codepoint) in [
            (SOH_KEY_CHAR, 'a' as u32),
            (SOH_KEY_ENTER, 0),
            (SOH_KEY_SPACE, 0),
        ] {
            let (status, response) = host.key(kind, codepoint, modifiers);
            assert_eq!(status, SOH_STATUS_OK);
            assert_eq!(response.handled, 0);
            assert_eq!(response.generation, before.generation);
            assert_eq!(response.state, SOH_STATE_IDLE);
        }
    }
    // The Control keys the core maps to operations are not handled either.
    for c in "hdbfaepnmiojkl;:cxz".chars() {
        let (status, response) = host.key(SOH_KEY_CHAR, c as u32, SOH_MOD_CONTROL);
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(response.handled, 0, "Control+{c}");
        assert_eq!(response.generation, before.generation);
    }
}

#[test]
fn shortcut_modifiers_while_composing_commit_and_pass_through() {
    for modifiers in SHORTCUT_MODIFIERS {
        let host = Host::new();
        let shown = host.type_text("kan");
        assert_eq!(text(shown.preedit), "かn");
        let (status, response) = host.key(SOH_KEY_CHAR, 'a' as u32, modifiers);
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(
            response.handled, 0,
            "the event still goes to the application"
        );
        assert_eq!(response.state, SOH_STATE_IDLE);
        // Committed as Enter would: the waiting `n` is ん.
        assert_eq!(text(response.commit), "かん");
        assert_eq!(response.preedit.len_bytes, 0);
        assert!(response.generation > shown.generation);
        // Idle now: the same event changes nothing more.
        let (_, again) = host.key(SOH_KEY_CHAR, 'a' as u32, modifiers);
        assert_eq!(again.handled, 0);
        assert_eq!(again.commit.len_bytes, 0);
        assert_eq!(again.generation, response.generation);
    }
    // Control with a key the core does not map, and Control+Shift with one
    // it maps without Shift.
    for (codepoint, modifiers) in [
        ('c' as u32, SOH_MOD_CONTROL),
        ('1' as u32, SOH_MOD_CONTROL),
        ('H' as u32, SOH_MOD_CONTROL | SOH_MOD_SHIFT),
    ] {
        let host = Host::new();
        host.type_text("ka");
        let (_, response) = host.key(SOH_KEY_CHAR, codepoint, modifiers);
        assert_eq!(response.handled, 0);
        assert_eq!(text(response.commit), "か");
        assert_eq!(response.state, SOH_STATE_IDLE);
    }
}

#[test]
fn shortcut_modifiers_while_converting_commit_every_segment_and_pass_through() {
    for modifiers in SHORTCUT_MODIFIERS {
        let host = Host::new();
        host.type_text("kousuruhitsuyougaaru");
        host.press(SOH_KEY_SPACE);
        host.press(SOH_KEY_RIGHT);
        host.press(SOH_KEY_SPACE);
        let shown = host.shown().replace('｜', "");
        let (status, response) = host.key(SOH_KEY_LEFT, 0, modifiers);
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(response.handled, 0);
        assert_eq!(response.state, SOH_STATE_IDLE);
        assert_eq!(text(response.commit), shown);
        assert_eq!(response.candidate_list_id, 0);
        assert_eq!(response.flags, 0);
        assert_eq!(host.candidate(0).0, SOH_STATUS_INVALID_ARGUMENT);
    }
}

#[test]
fn a_shortcut_during_a_composition_matches_the_commit_call() {
    for keys in ["kan", "ky", "k", "kanji", "3.", "Mac"] {
        for convert in [false, true] {
            let by_key = Host::new();
            let by_call = Host::new();
            for host in [&by_key, &by_call] {
                host.type_text(keys);
                if convert {
                    host.press(SOH_KEY_SPACE);
                }
            }
            let (_, key) = by_key.key(SOH_KEY_CHAR, 'v' as u32, SOH_MOD_COMMAND);
            let (status, call) = by_call.commit();
            assert_eq!(status, SOH_STATUS_OK);
            assert_eq!(text(key.commit), text(call.commit), "{keys}");
            assert_eq!(key.state, call.state);
            assert_eq!((key.handled, call.handled), (0, 1));
        }
    }
}

#[test]
fn control_keys_edit_the_composition_instead_of_committing_it() {
    let host = Host::new();
    host.type_text("kanji");
    let control = |c: char| host.press_with(SOH_KEY_CHAR, c as u32, SOH_MOD_CONTROL);
    // Control+H is Backspace: the composition stays.
    let erased = control('h');
    assert_eq!(erased.handled, 1);
    assert_eq!(erased.commit.len_bytes, 0);
    assert_eq!(text(erased.preedit), "かん");
    // Control+A and Control+E move the caret.
    assert_eq!(control('a').caret_utf16, 0);
    assert_eq!(control('f').caret_utf16, 1);
    assert_eq!(control('e').caret_utf16, 2);
    assert_eq!(control('b').caret_utf16, 1);
    // Control+D deletes forward.
    assert_eq!(text(control('d').preedit), "か");
    // Control+K turns the composition into katakana, in one segment.
    host.type_text("nji");
    let katakana = control('k');
    assert_eq!(katakana.state, SOH_STATE_CONVERTING);
    assert_eq!(text(katakana.preedit), "カンジ");
    assert_eq!(katakana.segment_count, 1);
    // Control+: with Shift, as a US keyboard sends it.
    let ascii = host.press_with(SOH_KEY_CHAR, ':' as u32, SOH_MOD_CONTROL | SOH_MOD_SHIFT);
    assert_eq!(text(ascii.preedit), "kanji");
    // Control+M is Enter.
    let committed = control('m');
    assert_eq!(text(committed.commit), "kanji");
    assert_eq!(committed.state, SOH_STATE_IDLE);
}

// ---- Commit, cancel, snapshot --------------------------------------------------

#[test]
fn commit_and_cancel_report_handled_and_snapshot_does_not() {
    let host = Host::new();
    // Idle: nothing to commit, still handled.
    let (status, committed) = host.commit();
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(committed.handled, 1);
    assert_eq!(committed.commit.len_bytes, 0);
    let (status, cancelled) = host.cancel();
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(cancelled.handled, 1);

    // Composing: a waiting `n` is committed as ん, as Enter does.
    host.type_text("hon");
    let (_, committed) = host.commit();
    assert_eq!(committed.handled, 1);
    assert_eq!(committed.state, SOH_STATE_IDLE);
    assert_eq!(text(committed.commit), "ほん");
    assert_eq!(host.snapshot().1.handled, 0);

    // Converting: every segment's selected candidate.
    host.type_text("kyouhaishaniiku");
    host.press(SOH_KEY_SPACE);
    let (_, committed) = host.commit();
    assert_eq!(text(committed.commit), "今日は医者に行く");
    assert_eq!(committed.state, SOH_STATE_IDLE);
    assert_eq!(committed.segment_count, 0);

    // Cancel discards.
    host.type_text("kanji");
    host.press(SOH_KEY_SPACE);
    let (_, cancelled) = host.cancel();
    assert_eq!(cancelled.handled, 1);
    assert_eq!(cancelled.state, SOH_STATE_IDLE);
    assert_eq!(cancelled.commit.len_bytes, 0);
    assert_eq!(cancelled.preedit.len_bytes, 0);
    assert_eq!(host.commit().1.commit.len_bytes, 0);
}

#[test]
fn stale_selections_are_rejected_and_change_nothing() {
    let host = Host::new();
    type Call = fn(&Host, u64, u64) -> (i32, SohResponse);
    let calls: [Call; 2] = [Host::select, Host::choose];
    for call in calls {
        // Not converting.
        assert_eq!(call(&host, 1, 1).0, SOH_STATUS_STALE);
        host.type_text("kyouhaishaniiku");
        assert_eq!(call(&host, 1, 1).0, SOH_STATUS_STALE);
        let converting = host.press(SOH_KEY_SPACE);
        let first_list = converting.candidate_list_id;
        let first_id = host.list()[1].0;
        let before = host.snapshot().1;

        // List 0, a list that does not exist, an id that is not in the list.
        assert_eq!(call(&host, 0, first_id).0, SOH_STATUS_STALE);
        assert_eq!(call(&host, first_list + 100, first_id).0, SOH_STATUS_STALE);
        assert_eq!(call(&host, first_list, 0).0, SOH_STATUS_STALE);
        assert_eq!(call(&host, first_list, u64::MAX).0, SOH_STATUS_STALE);
        // The list of a segment that is not focused.
        let moved = host.press(SOH_KEY_RIGHT);
        assert_eq!(call(&host, first_list, first_id).0, SOH_STATUS_STALE);
        let after = host.snapshot().1;
        assert_eq!(after.generation, moved.generation);
        assert_eq!(after.focused_segment, 1);
        assert_eq!(after.selected_index, 0);
        assert_eq!(text(after.preedit), text(before.preedit));

        // Back on the first segment its list is current again.
        host.press(SOH_KEY_LEFT);
        assert_eq!(host.select(first_list, first_id).0, SOH_STATUS_OK);
        assert_eq!(host.snapshot().1.selected_index, 1);

        // After the conversion ended, its lists are stale for good.
        host.press(SOH_KEY_ENTER);
        assert_eq!(call(&host, first_list, first_id).0, SOH_STATUS_STALE);
        host.type_text("kyouhaishaniiku");
        let again = host.press(SOH_KEY_SPACE);
        assert!(again.candidate_list_id > first_list, "ids are never reused");
        assert_eq!(call(&host, first_list, first_id).0, SOH_STATUS_STALE);
        host.cancel();
    }
}

// ---- Input mode ---------------------------------------------------------------

#[test]
fn input_mode_switching() {
    let host = Host::new();
    // An unknown mode changes nothing.
    host.type_text("hon");
    let before = host.snapshot().1;
    for mode in [0, 3, 77, u32::MAX] {
        assert_eq!(
            host.set_mode(mode).0,
            SOH_STATUS_INVALID_ARGUMENT,
            "mode {mode}"
        );
    }
    assert_eq!(host.snapshot().1.generation, before.generation);

    // The current mode changes nothing either.
    let (status, same) = host.set_mode(SOH_INPUT_MODE_HIRAGANA);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(same.handled, 1);
    assert_eq!(same.state, SOH_STATE_COMPOSING);
    assert_eq!(same.commit.len_bytes, 0);
    assert_eq!(text(same.preedit), "ほn");

    // Switching commits the composition first, as the commit call does.
    let (status, direct) = host.set_mode(SOH_INPUT_MODE_DIRECT);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(direct.handled, 1);
    assert_eq!(direct.state, SOH_STATE_IDLE);
    assert_eq!(direct.input_mode, SOH_INPUT_MODE_DIRECT);
    assert_eq!(text(direct.commit), "ほん");
    assert!(direct.generation > before.generation);

    // In direct mode every key is left to the application.
    for (kind, codepoint, modifiers) in [
        (SOH_KEY_CHAR, 'a' as u32, 0),
        (SOH_KEY_CHAR, '1' as u32, 0),
        (SOH_KEY_SPACE, 0, 0),
        (SOH_KEY_ENTER, 0, 0),
        (SOH_KEY_CHAR, 'k' as u32, SOH_MOD_CONTROL),
    ] {
        let (status, response) = host.key(kind, codepoint, modifiers);
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(response.handled, 0);
        assert_eq!(response.state, SOH_STATE_IDLE);
        assert_eq!(response.input_mode, SOH_INPUT_MODE_DIRECT);
        assert_eq!(response.generation, direct.generation);
    }
    // An invalid event is still an invalid argument.
    assert_eq!(host.key(0, 0, 0).0, SOH_STATUS_INVALID_ARGUMENT);
    // Cancel keeps the mode.
    assert_eq!(host.cancel().1.input_mode, SOH_INPUT_MODE_DIRECT);
    assert_eq!(host.reconvert("今日").0, SOH_STATUS_UNSUPPORTED);

    // Back to hiragana, and a conversion is committed by a mode switch too.
    let (_, hiragana) = host.set_mode(SOH_INPUT_MODE_HIRAGANA);
    assert_eq!(hiragana.input_mode, SOH_INPUT_MODE_HIRAGANA);
    assert_eq!(hiragana.commit.len_bytes, 0);
    host.type_text("kyouhaishaniiku");
    host.press(SOH_KEY_SPACE);
    let (_, direct) = host.set_mode(SOH_INPUT_MODE_DIRECT);
    assert_eq!(text(direct.commit), "今日は医者に行く");
    assert_eq!(direct.state, SOH_STATE_IDLE);
}

// ---- Reconversion --------------------------------------------------------------

#[test]
fn reconversion_through_the_boundary() {
    let host = Host::new();
    let (status, reconverting) = host.reconvert("今日は医者に行く");
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(reconverting.handled, 1);
    assert_eq!(reconverting.state, SOH_STATE_CONVERTING);
    assert_eq!(reconverting.flags, SOH_RESPONSE_RECONVERTING);
    assert_eq!(reconverting.commit.len_bytes, 0);
    assert_eq!(host.shown(), "今日は｜医者に｜行く");
    assert_eq!(host.segments()[0].1, "きょうは");

    // Stepping keeps the flag and adds the list flag.
    let stepped = host.press(SOH_KEY_SPACE);
    assert_eq!(
        stepped.flags,
        SOH_RESPONSE_RECONVERTING | SOH_RESPONSE_SHOW_CANDIDATES
    );
    // Escape puts the original text back.
    let escaped = host.press(SOH_KEY_ESCAPE);
    assert_eq!(escaped.handled, 1);
    assert_eq!(escaped.state, SOH_STATE_IDLE);
    assert_eq!(text(escaped.commit), "今日は医者に行く");
    assert_eq!(escaped.flags, 0);

    // What cannot start changes nothing.
    let idle = host.snapshot().1;
    assert_eq!(host.reconvert("").0, SOH_STATUS_UNSUPPORTED);
    assert_eq!(host.reconvert("鬱").0, SOH_STATUS_UNSUPPORTED);
    assert_eq!(host.reconvert("今日\n明日").0, SOH_STATUS_UNSUPPORTED);
    assert_eq!(host.reconvert(&"あ".repeat(65)).0, SOH_STATUS_UNSUPPORTED);
    assert_eq!(
        host.reconvert_bytes(&[0xE4, 0xBB]).0,
        SOH_STATUS_INVALID_ARGUMENT
    );
    // SAFETY: a null text of length zero is empty text.
    let (status, _) =
        host.call(|session, out| unsafe { soh_session_reconvert(session, ptr::null(), 0, out) });
    assert_eq!(status, SOH_STATUS_UNSUPPORTED);
    assert_eq!(host.snapshot().1.generation, idle.generation);

    // Not idle: unsupported, and the composition is untouched.
    host.type_text("ka");
    assert_eq!(host.reconvert("今日").0, SOH_STATUS_UNSUPPORTED);
    assert_eq!(text(host.snapshot().1.preedit), "か");
    host.press(SOH_KEY_SPACE);
    assert_eq!(host.reconvert("今日").0, SOH_STATUS_UNSUPPORTED);
    assert_eq!(host.snapshot().1.state, SOH_STATE_CONVERTING);
}

// ---- Borrowed text -----------------------------------------------------------

#[test]
fn read_only_calls_do_not_invalidate_borrowed_text() {
    let host = Host::new();
    host.type_text("sushi");
    host.press(SOH_KEY_SPACE);
    // A response that carries both a commit and a new preedit.
    let (status, response) = host.key(SOH_KEY_CHAR, 'k' as u32, 0);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(text(response.commit), "寿司");
    assert_eq!(text(response.preedit), "k");

    // Read-only calls in between.
    for _ in 0..3 {
        let (status, snap) = host.snapshot();
        assert_eq!(status, SOH_STATUS_OK);
        assert_eq!(
            snap.preedit.ptr, response.preedit.ptr,
            "same session buffer"
        );
        assert_eq!(host.candidate(0).0, SOH_STATUS_INVALID_ARGUMENT);
        assert_eq!(host.segment(0).0, SOH_STATUS_INVALID_ARGUMENT);
    }
    // The text lent by the earlier response is still there.
    assert_eq!(text(response.commit), "寿司");
    assert_eq!(text(response.preedit), "k");

    // The same holds for candidate text while a list is shown.
    host.type_text("anji");
    let converting = host.press(SOH_KEY_SPACE);
    let (_, first) = host.candidate(0);
    let (_, last) = host.candidate(converting.candidate_count - 1);
    let (_, part) = host.segment(0);
    for index in 0..converting.candidate_count {
        assert_eq!(host.candidate(index).0, SOH_STATUS_OK);
        assert_eq!(host.segment(0).0, SOH_STATUS_OK);
        assert_eq!(host.snapshot().0, SOH_STATUS_OK);
    }
    assert_eq!(text(first.text), "漢字");
    assert_eq!(text(first.reading), "かんじ");
    assert_eq!(text(last.text), "kanji");
    assert_eq!(text(part.text), "漢字");
    assert_eq!(text(part.reading), "かんじ");
    assert_eq!(text(converting.preedit), "漢字");
}

// ---- Engine and session lifetime -------------------------------------------

#[test]
fn sessions_outlive_the_engine_handle() {
    let engine = new_engine();
    let first = new_session(engine);
    let second = new_session(engine);
    type_text(first, "kan");
    // SAFETY: the engine handle is live and freed exactly once.
    unsafe { soh_engine_free(engine) };

    // Both sessions still convert with the engine's dictionary.
    type_text(first, "ji");
    let (status, converting) = send(first, SOH_KEY_SPACE, 0, 0);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(text(converting.preedit), "漢字");

    type_text(second, "nihongo");
    let (status, converting) = send(second, SOH_KEY_SPACE, 0, 0);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(text(converting.preedit), "日本語");
    let (status, committed) = send(second, SOH_KEY_ENTER, 0, 0);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(text(committed.commit), "日本語");

    // SAFETY: both sessions are live and freed exactly once.
    unsafe {
        soh_session_free(first);
        soh_session_free(second);
    }
}

#[test]
fn two_sessions_do_not_share_state() {
    let engine = new_engine();
    let a = new_session(engine);
    let b = new_session(engine);

    // Interleave keystrokes of two different words.
    for (ka, kb) in "sushi".chars().zip("kanji".chars()) {
        assert_eq!(send(a, SOH_KEY_CHAR, ka as u32, 0).0, SOH_STATUS_OK);
        assert_eq!(send(b, SOH_KEY_CHAR, kb as u32, 0).0, SOH_STATUS_OK);
    }
    assert_eq!(text(snapshot(a).1.preedit), "すし");
    assert_eq!(text(snapshot(b).1.preedit), "かんじ");

    // Convert only `a`: `b` stays composing and has no list.
    let (_, a_converting) = send(a, SOH_KEY_SPACE, 0, 0);
    assert_eq!(a_converting.state, SOH_STATE_CONVERTING);
    let b_state = snapshot(b).1;
    assert_eq!(b_state.state, SOH_STATE_COMPOSING);
    assert_eq!(b_state.candidate_count, 0);
    assert_eq!(candidate(b, 0).0, SOH_STATUS_INVALID_ARGUMENT);

    // A list id of `a` means nothing to `b`, even after `b` converts: `b`
    // has its own counter and its own candidates.
    let (_, b_converting) = send(b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(b_converting.preedit), "漢字");
    assert_eq!(text(snapshot(a).1.preedit), "寿司");
    send(a, SOH_KEY_SPACE, 0, 0);
    assert_eq!(snapshot(a).1.selected_index, 1);
    assert_eq!(snapshot(b).1.selected_index, 0);

    // Committing `a` leaves `b` converting.
    let (_, a_committed) = send(a, SOH_KEY_ENTER, 0, 0);
    assert_eq!(text(a_committed.commit), "鮨");
    assert_eq!(snapshot(a).1.state, SOH_STATE_IDLE);
    let b_state = snapshot(b).1;
    assert_eq!(b_state.state, SOH_STATE_CONVERTING);
    assert_eq!(text(b_state.preedit), "漢字");

    // Freeing `a` does not disturb `b`.
    // SAFETY: `a` is live and freed exactly once.
    unsafe { soh_session_free(a) };
    let (_, b_committed) = send(b, SOH_KEY_ENTER, 0, 0);
    assert_eq!(text(b_committed.commit), "漢字");

    // SAFETY: both handles are live and freed exactly once.
    unsafe {
        soh_session_free(b);
        soh_engine_free(engine);
    }
}

#[test]
fn sessions_of_one_engine_work_on_different_threads() {
    let engine = new_engine();
    // Raw pointers are not `Send`; pass the address, as a C host would share
    // the handle between its own threads.
    let address = engine as usize;
    let workers: Vec<_> = [("kanji", "漢字"), ("nihongo", "日本語"), ("sushi", "寿司")]
        .into_iter()
        .map(|(keys, expected)| {
            std::thread::spawn(move || {
                let session = new_session(address as *const SohEngine);
                for _ in 0..50 {
                    type_text(session, keys);
                    let (_, converting) = send(session, SOH_KEY_SPACE, 0, 0);
                    assert_eq!(text(converting.preedit), expected);
                    let (_, committed) = send(session, SOH_KEY_ENTER, 0, 0);
                    assert_eq!(text(committed.commit), expected);
                }
                // SAFETY: the session is live and freed exactly once.
                unsafe { soh_session_free(session) };
            })
        })
        .collect();
    for worker in workers {
        worker.join().expect("worker finished");
    }
    // SAFETY: the engine is live and freed exactly once.
    unsafe { soh_engine_free(engine) };
}

// ---- Panics and poisoning ---------------------------------------------------

#[test]
fn a_panic_poisons_the_session_until_cancel() {
    let host = Host::new();
    let composing = host.type_text("ka");

    fault::arm(Point::Entry);
    let (status, _) = host.key(SOH_KEY_CHAR, 'n' as u32, 0);
    assert_eq!(status, SOH_STATUS_PANIC);

    // Every call other than cancel now reports the poisoned session.
    assert_eq!(host.key(SOH_KEY_CHAR, 'a' as u32, 0).0, SOH_STATUS_POISONED);
    assert_eq!(host.key(SOH_KEY_ENTER, 0, 0).0, SOH_STATUS_POISONED);
    // Poison is reported before argument validation.
    assert_eq!(host.key(0, 0, 0).0, SOH_STATUS_POISONED);
    let (status, out) = host.commit();
    assert_eq!(status, SOH_STATUS_POISONED);
    assert_zero_response(&out);
    let (status, out) = host.snapshot();
    assert_eq!(status, SOH_STATUS_POISONED);
    assert_zero_response(&out);
    let (status, out) = host.select(1, 1);
    assert_eq!(status, SOH_STATUS_POISONED);
    assert_zero_response(&out);
    assert_eq!(host.choose(1, 1).0, SOH_STATUS_POISONED);
    assert_eq!(host.reconvert("今日").0, SOH_STATUS_POISONED);
    assert_eq!(host.candidate(0).0, SOH_STATUS_POISONED);
    assert_eq!(host.segment(0).0, SOH_STATUS_POISONED);
    // Also before the mode is looked at.
    assert_eq!(host.set_mode(SOH_INPUT_MODE_DIRECT).0, SOH_STATUS_POISONED);
    assert_eq!(host.set_mode(77).0, SOH_STATUS_POISONED);

    // Cancel resets the session to idle.
    let (status, reset) = host.cancel();
    assert_eq!(status, SOH_STATUS_OK);
    check(&reset);
    assert_eq!(reset.handled, 1);
    assert_eq!(reset.state, SOH_STATE_IDLE);
    assert_eq!(reset.commit.len_bytes, 0);
    assert_eq!(reset.preedit.len_bytes, 0);
    assert_eq!(reset.input_mode, SOH_INPUT_MODE_HIRAGANA);
    assert!(
        reset.generation > composing.generation,
        "the generation never decreases"
    );

    // Input continues normally.
    host.type_text("kanji");
    let converting = host.press(SOH_KEY_SPACE);
    assert_eq!(text(converting.preedit), "漢字");
    let committed = host.press(SOH_KEY_ENTER);
    assert_eq!(text(committed.commit), "漢字");
}

#[test]
fn a_panic_after_the_state_changed_is_recovered_by_cancel() {
    let host = Host::new();
    host.type_text("kanji");
    let first = host.press(SOH_KEY_SPACE);
    host.press(SOH_KEY_ESCAPE);

    // The conversion runs, then the call panics on its way out: the session
    // is converting internally but the host never saw that response.
    fault::arm(Point::Exit);
    let (status, _) = host.key(SOH_KEY_SPACE, 0, 0);
    assert_eq!(status, SOH_STATUS_PANIC);
    assert_eq!(host.snapshot().0, SOH_STATUS_POISONED);
    assert_eq!(host.candidate(0).0, SOH_STATUS_POISONED);

    let (status, reset) = host.cancel();
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(reset.state, SOH_STATE_IDLE);
    assert_eq!(reset.candidate_count, 0);
    assert_eq!(reset.preedit.len_bytes, 0);
    assert!(reset.generation > first.generation);
    assert_eq!(host.candidate(0).0, SOH_STATUS_INVALID_ARGUMENT);

    // List ids are still never reused: the list created during the faulted
    // call consumed one.
    host.type_text("kanji");
    let next = host.press(SOH_KEY_SPACE);
    assert!(next.candidate_list_id > first.candidate_list_id + 1);
}

#[test]
fn a_panic_in_a_read_only_call_also_poisons() {
    let host = Host::new();
    host.type_text("ka");
    fault::arm(Point::Entry);
    let (status, out) = host.snapshot();
    assert_eq!(status, SOH_STATUS_PANIC);
    assert_zero_response(&out);
    assert_eq!(host.key(SOH_KEY_ENTER, 0, 0).0, SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);

    host.type_text("kanji");
    host.press(SOH_KEY_SPACE);
    fault::arm(Point::Entry);
    assert_eq!(host.candidate(0).0, SOH_STATUS_PANIC);
    assert_eq!(host.snapshot().0, SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);
    assert_eq!(host.snapshot().1.state, SOH_STATE_IDLE);

    host.type_text("kanji");
    host.press(SOH_KEY_SPACE);
    fault::arm(Point::Entry);
    assert_eq!(host.segment(0).0, SOH_STATUS_PANIC);
    assert_eq!(host.segment(0).0, SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);
}

#[test]
fn a_panic_in_the_version_3_calls_is_caught() {
    let host = Host::new();
    host.type_text("kyouhaishaniiku");
    let converting = host.press(SOH_KEY_SPACE);
    let id = host.list()[0].0;
    fault::arm(Point::Exit);
    let (status, _) = host.choose(converting.candidate_list_id, id);
    assert_eq!(status, SOH_STATUS_PANIC);
    assert_eq!(host.snapshot().0, SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);

    fault::arm(Point::Entry);
    assert_eq!(host.set_mode(SOH_INPUT_MODE_DIRECT).0, SOH_STATUS_PANIC);
    // The cancel that recovers the session keeps the mode it had.
    let (status, reset) = host.cancel();
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(reset.input_mode, SOH_INPUT_MODE_HIRAGANA);

    fault::arm(Point::Exit);
    assert_eq!(host.reconvert("今日").0, SOH_STATUS_PANIC);
    assert_eq!(host.reconvert("今日").0, SOH_STATUS_POISONED);
    let (status, reset) = host.cancel();
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(reset.state, SOH_STATE_IDLE);
    assert_eq!(reset.flags, 0);
    host.type_text("kanji");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "漢字");

    // Engine functions.
    fault::arm(Point::Entry);
    let mut out = dangling_str();
    // SAFETY: live engine, writable string.
    let status = unsafe { soh_engine_dictionary_label(host.engine, &mut out) };
    assert_eq!(status, SOH_STATUS_PANIC);
    assert!(out.ptr.is_null() && out.len_bytes == 0);
    let file = TempFile::new("panic", &builtin_image());
    fault::arm(Point::Entry);
    assert_eq!(engine_from(file.path()).0, SOH_STATUS_PANIC);
    let (status, engine) = engine_from(file.path());
    assert_eq!(status, SOH_STATUS_OK);
    // SAFETY: the engine is live and freed exactly once.
    unsafe { soh_engine_free(engine) };
}

#[test]
fn a_panic_in_commit_select_or_cancel_is_caught() {
    let host = Host::new();
    host.type_text("kanji");
    let converting = host.press(SOH_KEY_SPACE);

    fault::arm(Point::Exit);
    let (status, out) = host.select(converting.candidate_list_id, 1);
    assert_eq!(status, SOH_STATUS_PANIC);
    assert_zero_response(&out);
    assert_eq!(host.commit().0, SOH_STATUS_POISONED);

    // A panic inside cancel itself leaves the session poisoned; the next
    // cancel recovers it.
    fault::arm(Point::Entry);
    let (status, out) = host.cancel();
    assert_eq!(status, SOH_STATUS_PANIC);
    assert_zero_response(&out);
    assert_eq!(host.snapshot().0, SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);

    host.type_text("ka");
    fault::arm(Point::Entry);
    assert_eq!(host.commit().0, SOH_STATUS_PANIC);
    assert_eq!(host.commit().0, SOH_STATUS_POISONED);
    // A healthy cancel that panics also poisons.
    assert_eq!(host.cancel().0, SOH_STATUS_OK);
    fault::arm(Point::Exit);
    assert_eq!(host.cancel().0, SOH_STATUS_PANIC);
    assert_eq!(host.snapshot().0, SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);
    assert_eq!(host.snapshot().1.state, SOH_STATE_IDLE);
}

#[test]
fn poisoning_one_session_does_not_affect_another() {
    let engine = new_engine();
    let a = new_session(engine);
    let b = new_session(engine);
    type_text(a, "ka");
    type_text(b, "sushi");

    fault::arm(Point::Entry);
    assert_eq!(send(a, SOH_KEY_ENTER, 0, 0).0, SOH_STATUS_PANIC);
    assert_eq!(snapshot(a).0, SOH_STATUS_POISONED);

    let (status, converting) = send(b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(text(converting.preedit), "寿司");

    // A new session from the same engine is healthy too.
    let c = new_session(engine);
    assert_eq!(snapshot(c).0, SOH_STATUS_OK);

    // SAFETY: all handles are live and freed exactly once. Freeing a
    // poisoned session is allowed.
    unsafe {
        soh_session_free(a);
        soh_session_free(b);
        soh_session_free(c);
        soh_engine_free(engine);
    }
}

#[test]
fn a_panic_while_creating_an_engine_or_session_is_reported() {
    fault::arm(Point::Entry);
    let mut engine: *mut SohEngine = ptr::NonNull::dangling().as_ptr();
    // SAFETY: `engine` is a writable pointer slot.
    let status = unsafe { soh_engine_new(SOH_ABI_VERSION, &mut engine) };
    assert_eq!(status, SOH_STATUS_PANIC);
    assert!(engine.is_null());

    let engine = new_engine();
    fault::arm(Point::Entry);
    let mut session: *mut SohSession = ptr::NonNull::dangling().as_ptr();
    // SAFETY: live engine, writable pointer slot.
    let status = unsafe { soh_session_new(engine, &mut session) };
    assert_eq!(status, SOH_STATUS_PANIC);
    assert!(session.is_null());

    // The engine is still usable.
    let session = new_session(engine);
    assert_eq!(text(type_text(session, "ka").preedit), "か");
    // SAFETY: both handles are live and freed exactly once.
    unsafe {
        soh_session_free(session);
        soh_engine_free(engine);
    }
}

#[test]
fn the_version_call_survives_an_injected_panic() {
    fault::arm(Point::Entry);
    assert_eq!(soh_abi_version(), SOH_ABI_VERSION);
}

// ---- ABI version 4: features, work context, ephemeral vocabulary, adaptation ----

#[test]
fn v4_feature_flags_validate_bits_and_keep_default_stateless_baseline() {
    let host = Host::new();
    // Unknown feature bits are rejected without modifying state.
    for unknown in [16u32, 17, 32, 0x8000_0000, u32::MAX] {
        assert_eq!(host.set_features(unknown), SOH_STATUS_INVALID_ARGUMENT);
    }
    // Setting context while features == 0 does not affect baseline conversion.
    assert_eq!(
        host.set_context(1, "ポスターを印刷所で刷る作業、ソフラボ"),
        SOH_STATUS_OK
    );
    host.type_text("posuta-wosuru");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "ポスターをする");
    host.cancel();

    // Valid feature combinations succeed.
    assert_eq!(host.set_features(SOH_FEATURE_WORK_CONTEXT), SOH_STATUS_OK);
    assert_eq!(
        host.set_features(SOH_FEATURE_SESSION_ADAPTATION),
        SOH_STATUS_OK
    );
    assert_eq!(host.set_features(SOH_FEATURE_LM_RERANK), SOH_STATUS_OK);
    assert_eq!(
        host.set_features(SOH_FEATURE_PERSONAL_LEARNING),
        SOH_STATUS_OK
    );
    assert_eq!(
        host.set_features(
            SOH_FEATURE_WORK_CONTEXT
                | SOH_FEATURE_SESSION_ADAPTATION
                | SOH_FEATURE_LM_RERANK
                | SOH_FEATURE_PERSONAL_LEARNING
        ),
        SOH_STATUS_OK
    );
    assert_eq!(host.set_features(0), SOH_STATUS_OK);
}

#[test]
fn v4_work_context_ephemeral_vocabulary_scope_and_truncation() {
    let host = Host::new();
    assert_eq!(host.set_features(SOH_FEATURE_WORK_CONTEXT), SOH_STATUS_OK);

    // Invalid UTF-8 is rejected and does not clear prior valid context.
    assert_eq!(
        host.set_context(1, "ポスターを印刷所で刷る作業、新しいIMEのソウを開発"),
        SOH_STATUS_OK
    );
    assert_eq!(
        host.set_context_bytes(1, &[0xFF, 0xFE]),
        SOH_STATUS_INVALID_ARGUMENT
    );

    // Context promotes 刷る and emits ソウ as EphemeralVocabulary (source == 5)
    // on the built-in dictionary.
    host.type_text("posuta-wosuru");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "ポスターを刷る");
    host.cancel();

    host.type_text("sou");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "ソウ");
    let list = host.list();
    assert_eq!(list[0].1, "ソウ");
    assert_eq!(list[0].2, SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY);
    host.cancel();

    // NULL text pointer with length 0 clears context cleanly.
    // SAFETY: live session; null pointer with 0 bytes is explicitly allowed.
    assert_eq!(
        unsafe { soh_session_set_context(host.session, 1, ptr::null(), 0) },
        SOH_STATUS_OK
    );
    host.type_text("posuta-wosuru");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "ポスターをする");
    host.cancel();

    // Changing scope_id replaces the prior scope.
    assert_eq!(host.set_context(10, "ポスターを刷る"), SOH_STATUS_OK);
    assert_eq!(host.set_context(20, "今日は天気がいい"), SOH_STATUS_OK);
    host.type_text("posuta-wosuru");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "ポスターをする");
    host.cancel();

    // Overlong UTF-8 context truncates to trailing suffix without error.
    let overlong = format!("ポスターを刷る。{}ソフラボ", "あ".repeat(2000));
    assert_eq!(host.set_context(20, &overlong), SOH_STATUS_OK);
    host.type_text("posuta-wosuru");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "ポスターをする");
    host.cancel();

    host.type_text("sofurabo");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "ソフラボ");
    assert_eq!(host.list()[0].2, SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY);
    host.cancel();

    // clear_context drops context.
    assert_eq!(host.clear_context(), SOH_STATUS_OK);
    host.type_text("sofurabo");
    host.press(SOH_KEY_SPACE);
    assert!(host
        .list()
        .iter()
        .all(|(_, _, src)| *src != SOH_CANDIDATE_SOURCE_EPHEMERAL_VOCABULARY));
}

#[test]
fn v4_session_adaptation_and_open_conversion_freeze() {
    let host = Host::new();
    assert_eq!(
        host.set_features(SOH_FEATURE_SESSION_ADAPTATION),
        SOH_STATUS_OK
    );

    // Forced commit does NOT adapt.
    host.type_text("kanji");
    host.press(SOH_KEY_SPACE);
    host.press(SOH_KEY_SPACE); // 感じ
    assert_eq!(text(host.commit().1.commit), "感じ");
    host.type_text("kanji");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "漢字");
    host.cancel();

    // Explicit choose_candidate on last segment DOES adapt.
    host.type_text("kanji");
    let conv = host.press(SOH_KEY_SPACE);
    let kanji_id = host.id_of("幹事");
    let (status, chosen) = host.choose(conv.candidate_list_id, kanji_id);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(text(chosen.commit), "幹事");

    host.type_text("kanji");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "幹事");
    host.cancel();

    // Open-conversion freeze: changing features/context/adaptation mid-conversion
    // never mutates the open conversion or its unvisited lazy segments.
    assert_eq!(host.set_features(0), SOH_STATUS_OK);
    host.type_text("posuta-wosuru");
    let open = host.press(SOH_KEY_SPACE);
    assert_eq!(text(open.preedit), "ポスターをする");
    let before = host.snapshot().1;

    assert_eq!(
        host.set_features(SOH_FEATURE_WORK_CONTEXT | SOH_FEATURE_SESSION_ADAPTATION),
        SOH_STATUS_OK
    );
    assert_eq!(host.set_context(1, "ポスターを刷る"), SOH_STATUS_OK);
    assert_eq!(host.clear_adaptation(), SOH_STATUS_OK);
    let after = host.snapshot().1;
    assert_eq!(after.generation, before.generation);
    assert_eq!(after.candidate_list_id, before.candidate_list_id);
    assert_eq!(text(after.preedit), "ポスターをする");

    // Moving to segment 1 (previously unvisited) still shows frozen baseline "する".
    host.press(SOH_KEY_RIGHT);
    assert_eq!(host.list()[0].1, "する");
    host.cancel();

    // Clear adaptation took effect for the next conversion ("kanji" back to 漢字).
    assert_eq!(host.clear_context(), SOH_STATUS_OK);
    host.type_text("kanji");
    assert_eq!(text(host.press(SOH_KEY_SPACE).preedit), "漢字");
}

#[test]
fn v4_calls_enforce_null_then_poison_then_arguments_and_catch_panics() {
    let host = Host::new();

    // Inject panic on each v4 call, verify poisoning & validation order.
    fault::arm(Point::Entry);
    assert_eq!(
        host.set_features(SOH_FEATURE_WORK_CONTEXT),
        SOH_STATUS_PANIC
    );

    // Poisoned session: null pointers still return INVALID_ARGUMENT first!
    // SAFETY: null pointer with non-zero len is explicitly allowed (rejected).
    unsafe {
        assert_eq!(
            soh_session_set_context(host.session, 1, ptr::null(), 4),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_session_set_features(ptr::null_mut(), 0xFFFF_FFFF),
            SOH_STATUS_INVALID_ARGUMENT
        );
    }
    // Non-null poisoned session returns POISONED BEFORE validating bad args!
    assert_eq!(host.set_features(0xFFFF_FFFF), SOH_STATUS_POISONED);
    assert_eq!(
        host.set_context_bytes(1, &[0xFF, 0xFE]),
        SOH_STATUS_POISONED
    );
    assert_eq!(host.clear_context(), SOH_STATUS_POISONED);
    assert_eq!(host.clear_adaptation(), SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);

    // Panic in set_context (Exit), clear_context (Entry), clear_adaptation (Exit).
    fault::arm(Point::Exit);
    assert_eq!(host.set_context(1, "テスト"), SOH_STATUS_PANIC);
    assert_eq!(host.clear_context(), SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);

    fault::arm(Point::Entry);
    assert_eq!(host.clear_context(), SOH_STATUS_PANIC);
    assert_eq!(host.clear_adaptation(), SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);

    fault::arm(Point::Exit);
    assert_eq!(host.clear_adaptation(), SOH_STATUS_PANIC);
    assert_eq!(host.snapshot().0, SOH_STATUS_POISONED);
    assert_eq!(host.cancel().0, SOH_STATUS_OK);
}

// ---- ABI version 5: local small language model reranker ---------------------

#[test]
fn v5_lm_open_checks_validation_order_corrupt_files_and_panics() {
    let valid_bytes = soh_lm::tiny_synthetic_sohlm("synthetic-lm+aabbccddeeff");
    let valid_file = TempFile::new("soh-v5-valid.sohlm", &valid_bytes);
    let corrupt_file = TempFile::new("soh-v5-corrupt.sohlm", b"SOHLM\0\0\0corrupt");
    let valid_path = valid_file.path();

    // 1. out_lm == NULL -> INVALID_ARGUMENT even with wrong ABI / bad path.
    // SAFETY: null out pointer is explicitly tested per contract section 6.
    unsafe {
        assert_eq!(
            soh_lm_open(0, ptr::null(), 4, ptr::null_mut()),
            SOH_STATUS_INVALID_ARGUMENT
        );
    }

    // 2. path == NULL with non-zero length -> INVALID_ARGUMENT BEFORE ABI check,
    // and *out_lm is zeroed.
    let mut lm: *mut SohLm = ptr::NonNull::dangling().as_ptr();
    // SAFETY: out_lm is writable; null path with nonzero len is tested.
    let status = unsafe { soh_lm_open(0, ptr::null(), 4, &mut lm) };
    assert_eq!(status, SOH_STATUS_INVALID_ARGUMENT);
    assert!(lm.is_null());

    // 3. Wrong ABI version -> ABI_MISMATCH BEFORE UTF-8 check, and *out_lm zeroed.
    let bad_utf8 = [0xFFu8, 0xFE];
    lm = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable path bytes, writable out_lm.
    let status = unsafe {
        soh_lm_open(
            SOH_ABI_VERSION - 1,
            bad_utf8.as_ptr(),
            bad_utf8.len(),
            &mut lm,
        )
    };
    assert_eq!(status, SOH_STATUS_ABI_MISMATCH);
    assert!(lm.is_null());

    // 4. Invalid UTF-8 with valid ABI -> INVALID_ARGUMENT.
    lm = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable path bytes, writable out_lm.
    let status =
        unsafe { soh_lm_open(SOH_ABI_VERSION, bad_utf8.as_ptr(), bad_utf8.len(), &mut lm) };
    assert_eq!(status, SOH_STATUS_INVALID_ARGUMENT);
    assert!(lm.is_null());

    // 5. Empty path (NULL + len 0), nonexistent path, corrupt file -> SOH_STATUS_MODEL.
    lm = ptr::NonNull::dangling().as_ptr();
    // SAFETY: null path with length 0 is allowed by contract section 5.
    let status = unsafe { soh_lm_open(SOH_ABI_VERSION, ptr::null(), 0, &mut lm) };
    assert_eq!(status, SOH_STATUS_MODEL);
    assert!(lm.is_null());

    let missing = b"/nonexistent/soh/model-999999.sohlm";
    lm = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable bytes, writable out_lm.
    let status = unsafe { soh_lm_open(SOH_ABI_VERSION, missing.as_ptr(), missing.len(), &mut lm) };
    assert_eq!(status, SOH_STATUS_MODEL);
    assert!(lm.is_null());

    let corrupt_path = corrupt_file.path();
    lm = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable bytes, writable out_lm.
    let status = unsafe {
        soh_lm_open(
            SOH_ABI_VERSION,
            corrupt_path.as_ptr(),
            corrupt_path.len(),
            &mut lm,
        )
    };
    assert_eq!(status, SOH_STATUS_MODEL);
    assert!(lm.is_null());

    // 6. Panic during soh_lm_open -> SOH_STATUS_PANIC and *out_lm zeroed.
    fault::arm(Point::Entry);
    lm = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable bytes, writable out_lm.
    let status = unsafe {
        soh_lm_open(
            SOH_ABI_VERSION,
            valid_path.as_ptr(),
            valid_path.len(),
            &mut lm,
        )
    };
    assert_eq!(status, SOH_STATUS_PANIC);
    assert!(lm.is_null());

    // 7. Valid synthetic model opens cleanly and reports its ASCII label.
    let status = unsafe {
        soh_lm_open(
            SOH_ABI_VERSION,
            valid_path.as_ptr(),
            valid_path.len(),
            &mut lm,
        )
    };
    assert_eq!(status, SOH_STATUS_OK);
    assert!(!lm.is_null());

    // Label null checks and panic check.
    let mut lbl = dangling_str();
    // SAFETY: out is writable; null lm tested.
    assert_eq!(
        unsafe { soh_lm_label(ptr::null(), &mut lbl) },
        SOH_STATUS_INVALID_ARGUMENT
    );
    assert!(lbl.ptr.is_null() && lbl.len_bytes == 0);
    // SAFETY: null out tested.
    assert_eq!(
        unsafe { soh_lm_label(lm, ptr::null_mut()) },
        SOH_STATUS_INVALID_ARGUMENT
    );

    fault::arm(Point::Entry);
    lbl = dangling_str();
    // SAFETY: live lm, writable out.
    assert_eq!(unsafe { soh_lm_label(lm, &mut lbl) }, SOH_STATUS_PANIC);
    assert!(lbl.ptr.is_null() && lbl.len_bytes == 0);

    // SAFETY: live lm, writable out.
    assert_eq!(unsafe { soh_lm_label(lm, &mut lbl) }, SOH_STATUS_OK);
    assert_eq!(text(lbl), "synthetic-lm+aabbccddeeff");

    // Freeing NULL is allowed; freeing live lm succeeds.
    // SAFETY: null is allowed; `lm` is freed once.
    unsafe {
        soh_lm_free(ptr::null_mut());
        soh_lm_free(lm);
    }
}

#[test]
fn v5_session_set_lm_outlives_free_respects_freeze_and_handles_poison_and_panics() {
    let valid_bytes = soh_lm::tiny_synthetic_sohlm("synthetic-lm+feedfacecafe");
    let valid_file = TempFile::new("soh-v5-session.sohlm", &valid_bytes);
    let path = valid_file.path();

    let mut lm: *mut SohLm = ptr::null_mut();
    // SAFETY: readable path, writable out_lm.
    assert_eq!(
        unsafe { soh_lm_open(SOH_ABI_VERSION, path.as_ptr(), path.len(), &mut lm) },
        SOH_STATUS_OK
    );
    assert!(!lm.is_null());

    let host = Host::new();

    // Null session check.
    // SAFETY: null session tested.
    assert_eq!(
        unsafe { soh_session_set_lm(ptr::null_mut(), lm) },
        SOH_STATUS_INVALID_ARGUMENT
    );

    // Attach LM while idle, then free the host's LM handle immediately:
    // the session must keep its Arc alive and convert cleanly with LM_RERANK.
    // SAFETY: live session and live lm.
    assert_eq!(
        unsafe { soh_session_set_lm(host.session, lm) },
        SOH_STATUS_OK
    );
    // SAFETY: lm is freed once; session owns its own Arc clone.
    unsafe { soh_lm_free(lm) };
    drop(valid_file);

    assert_eq!(host.set_features(SOH_FEATURE_LM_RERANK), SOH_STATUS_OK);
    host.type_text("kanji");
    let conv = host.press(SOH_KEY_SPACE);
    assert_eq!(conv.state, SOH_STATE_CONVERTING);
    let open_list_id = conv.candidate_list_id;
    let open_preedit = text(conv.preedit);
    let open_list = host.list();

    // Detaching LM (NULL) and toggling LM_RERANK while CONVERTING must NOT
    // alter the open conversion's preedit, list_id, or candidate order.
    // SAFETY: live session; NULL detaches LM.
    assert_eq!(
        unsafe { soh_session_set_lm(host.session, ptr::null()) },
        SOH_STATUS_OK
    );
    assert_eq!(host.set_features(0), SOH_STATUS_OK);
    let snap = host.snapshot().1;
    assert_eq!(snap.candidate_list_id, open_list_id);
    assert_eq!(text(snap.preedit), open_preedit);
    assert_eq!(host.list(), open_list);
    host.cancel();

    // Panic in soh_session_set_lm poisons the session; subsequent calls return
    // SOH_STATUS_POISONED until cancel.
    fault::arm(Point::Entry);
    // SAFETY: live session; NULL detaches LM.
    assert_eq!(
        unsafe { soh_session_set_lm(host.session, ptr::null()) },
        SOH_STATUS_PANIC
    );
    // SAFETY: live poisoned session.
    assert_eq!(
        unsafe { soh_session_set_lm(host.session, ptr::null()) },
        SOH_STATUS_POISONED
    );
    assert_eq!(host.cancel().0, SOH_STATUS_OK);
    // SAFETY: recovered session.
    assert_eq!(
        unsafe { soh_session_set_lm(host.session, ptr::null()) },
        SOH_STATUS_OK
    );
}

// ---- ABI version 6: controllable on-device personal learning (M4) -----------

fn learner_stats(learner: *const SohLearner) -> (i32, SohLearnerStats) {
    let mut out = SohLearnerStats {
        unigram_count: 77,
        pair_count: 77,
        revision: 77,
    };
    // SAFETY: live learner or null tested; out is writable.
    let status = unsafe { soh_learner_stats(learner, &mut out) };
    if status != SOH_STATUS_OK {
        assert_eq!(out.unigram_count, 0);
        assert_eq!(out.pair_count, 0);
        assert_eq!(out.revision, 0);
    }
    (status, out)
}

#[test]
fn v6_learner_lifecycle_validation_order_permissions_and_panics() {
    // 1. soh_learner_new validation order: out_learner NULL -> ABI mismatch -> panic -> OK.
    // SAFETY: null out tested.
    assert_eq!(
        unsafe { soh_learner_new(0, ptr::null_mut()) },
        SOH_STATUS_INVALID_ARGUMENT
    );
    for bad_ver in [0u32, 1, 5, 7, u32::MAX] {
        let mut ptr_out: *mut SohLearner = ptr::NonNull::dangling().as_ptr();
        // SAFETY: writable out pointer.
        let status = unsafe { soh_learner_new(bad_ver, &mut ptr_out) };
        assert_eq!(status, SOH_STATUS_ABI_MISMATCH);
        assert!(ptr_out.is_null());
    }
    fault::arm(Point::Entry);
    let mut learner: *mut SohLearner = ptr::NonNull::dangling().as_ptr();
    // SAFETY: writable out pointer.
    assert_eq!(
        unsafe { soh_learner_new(SOH_ABI_VERSION, &mut learner) },
        SOH_STATUS_PANIC
    );
    assert!(learner.is_null());

    // SAFETY: writable out pointer.
    assert_eq!(
        unsafe { soh_learner_new(SOH_ABI_VERSION, &mut learner) },
        SOH_STATUS_OK
    );
    assert!(!learner.is_null());

    // Initial stats are zero.
    let (status, stats) = learner_stats(learner);
    assert_eq!(status, SOH_STATUS_OK);
    assert_eq!(stats.unigram_count, 0);
    assert_eq!(stats.pair_count, 0);
    assert_eq!(stats.revision, 0);

    // 2. soh_learner_open_file validation order:
    // out_learner NULL -> path NULL+len>0 -> ABI -> UTF-8 -> missing/corrupt -> panic.
    // SAFETY: null out tested.
    assert_eq!(
        unsafe { soh_learner_open_file(0, ptr::null(), 4, ptr::null_mut()) },
        SOH_STATUS_INVALID_ARGUMENT
    );
    let mut opened: *mut SohLearner = ptr::NonNull::dangling().as_ptr();
    // SAFETY: null path with nonzero len tested before ABI.
    assert_eq!(
        unsafe { soh_learner_open_file(0, ptr::null(), 4, &mut opened) },
        SOH_STATUS_INVALID_ARGUMENT
    );
    assert!(opened.is_null());

    let bad_utf8 = [0xFFu8, 0xFE];
    opened = ptr::NonNull::dangling().as_ptr();
    // SAFETY: ABI checked before UTF-8.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION - 1,
                bad_utf8.as_ptr(),
                bad_utf8.len(),
                &mut opened,
            )
        },
        SOH_STATUS_ABI_MISMATCH
    );
    assert!(opened.is_null());

    opened = ptr::NonNull::dangling().as_ptr();
    // SAFETY: invalid UTF-8 with valid ABI -> INVALID_ARGUMENT.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                bad_utf8.as_ptr(),
                bad_utf8.len(),
                &mut opened,
            )
        },
        SOH_STATUS_INVALID_ARGUMENT
    );
    assert!(opened.is_null());

    // Empty path (NULL + len 0), missing path, directory, corrupt file -> SOH_STATUS_STORAGE.
    opened = ptr::NonNull::dangling().as_ptr();
    // SAFETY: null path + len 0 is allowed empty path.
    assert_eq!(
        unsafe { soh_learner_open_file(SOH_ABI_VERSION, ptr::null(), 0, &mut opened) },
        SOH_STATUS_STORAGE
    );
    assert!(opened.is_null());

    let dir_path = std::env::temp_dir();
    let dir_bytes = dir_path.to_str().unwrap().as_bytes();
    opened = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                dir_bytes.as_ptr(),
                dir_bytes.len(),
                &mut opened,
            )
        },
        SOH_STATUS_STORAGE
    );
    assert!(opened.is_null());

    let corrupt = TempFile::new("soh-v6-corrupt.sohlearn", b"SOHLRN\0\0bad-payload");
    let corrupt_path = corrupt.path();
    opened = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                corrupt_path.as_ptr(),
                corrupt_path.len(),
                &mut opened,
            )
        },
        SOH_STATUS_STORAGE
    );
    assert!(opened.is_null());

    // 3. Atomic save into a newly created nested directory: parent is 0700 and file is 0600.
    let base_dir =
        std::env::temp_dir().join(format!("soh-ffi-v6-learner-dir-{}", std::process::id()));
    let nested_dir = base_dir.join("nested");
    let save_path = nested_dir.join("personal.sohlearn");
    let _ = std::fs::remove_dir_all(&base_dir);
    let save_bytes = save_path.to_str().unwrap().as_bytes();

    // Save validation & error cases.
    // SAFETY: null/invalid args tested.
    unsafe {
        assert_eq!(
            soh_learner_save_file(ptr::null(), save_bytes.as_ptr(), save_bytes.len()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_learner_save_file(learner, ptr::null(), 4),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_learner_save_file(learner, bad_utf8.as_ptr(), bad_utf8.len()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_learner_save_file(learner, ptr::null(), 0),
            SOH_STATUS_STORAGE
        );
        assert_eq!(
            soh_learner_save_file(learner, dir_bytes.as_ptr(), dir_bytes.len()),
            SOH_STATUS_STORAGE
        );
    }

    fault::arm(Point::Entry);
    // SAFETY: live learner, readable path.
    assert_eq!(
        unsafe { soh_learner_save_file(learner, save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_PANIC
    );

    // SAFETY: live learner, readable path.
    assert_eq!(
        unsafe { soh_learner_save_file(learner, save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_OK
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(&nested_dir).unwrap().permissions().mode() & 0o777;
        let file_mode = std::fs::metadata(&save_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "created parent directory must be 0700");
        assert_eq!(file_mode, 0o600, "saved .sohlearn file must be 0600");
    }

    // Tampering with 1 byte of the saved file is rejected with SOH_STATUS_STORAGE.
    let mut tampered = std::fs::read(&save_path).unwrap();
    let last_idx = tampered.len() - 1;
    tampered[last_idx] ^= 0x01;
    let tampered_file = TempFile::new("soh-v6-tampered.sohlearn", &tampered);
    let tampered_path = tampered_file.path();
    opened = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                tampered_path.as_ptr(),
                tampered_path.len(),
                &mut opened,
            )
        },
        SOH_STATUS_STORAGE
    );
    assert!(opened.is_null());

    // Open panic -> SOH_STATUS_PANIC, then real open succeeds.
    fault::arm(Point::Entry);
    opened = ptr::NonNull::dangling().as_ptr();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                save_bytes.as_ptr(),
                save_bytes.len(),
                &mut opened,
            )
        },
        SOH_STATUS_PANIC
    );
    assert!(opened.is_null());

    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                save_bytes.as_ptr(),
                save_bytes.len(),
                &mut opened,
            )
        },
        SOH_STATUS_OK
    );
    assert!(!opened.is_null());

    // 4. Delete file: present -> OK, already absent -> OK, directory/empty -> STORAGE,
    // invalid args -> INVALID_ARGUMENT, panic -> PANIC.
    // SAFETY: invalid args and paths tested.
    unsafe {
        assert_eq!(
            soh_learner_delete_file(ptr::null(), 4),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_learner_delete_file(bad_utf8.as_ptr(), bad_utf8.len()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(soh_learner_delete_file(ptr::null(), 0), SOH_STATUS_STORAGE);
        assert_eq!(
            soh_learner_delete_file(dir_bytes.as_ptr(), dir_bytes.len()),
            SOH_STATUS_STORAGE
        );
    }
    fault::arm(Point::Entry);
    // SAFETY: readable path.
    assert_eq!(
        unsafe { soh_learner_delete_file(save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_PANIC
    );
    // SAFETY: readable path.
    assert_eq!(
        unsafe { soh_learner_delete_file(save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_OK
    );
    assert!(!save_path.exists());
    // Deleting again when already absent succeeds cleanly.
    // SAFETY: readable path.
    assert_eq!(
        unsafe { soh_learner_delete_file(save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_OK
    );

    // 5. Control calls null checks, zeroing on error, and panic handling.
    let mut removed: u32 = 99;
    // SAFETY: null/invalid args tested.
    unsafe {
        assert_eq!(
            soh_learner_forget_last(learner, ptr::null_mut()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_learner_forget_last(ptr::null_mut(), &mut removed),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(removed, 0);

        removed = 99;
        assert_eq!(
            soh_learner_forget_reading(learner, b"a".as_ptr(), 1, ptr::null_mut()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_learner_forget_reading(ptr::null_mut(), b"a".as_ptr(), 1, &mut removed),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(removed, 0);

        removed = 99;
        assert_eq!(
            soh_learner_forget_reading(learner, ptr::null(), 2, &mut removed),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(removed, 0);

        removed = 99;
        assert_eq!(
            soh_learner_forget_reading(learner, bad_utf8.as_ptr(), bad_utf8.len(), &mut removed),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(removed, 0);

        // Empty reading (NULL + len 0) succeeds with 0 removed.
        removed = 99;
        assert_eq!(
            soh_learner_forget_reading(learner, ptr::null(), 0, &mut removed),
            SOH_STATUS_OK
        );
        assert_eq!(removed, 0);

        assert_eq!(
            soh_learner_clear(ptr::null_mut()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(
            soh_learner_stats(learner, ptr::null_mut()),
            SOH_STATUS_INVALID_ARGUMENT
        );
        assert_eq!(learner_stats(ptr::null()).0, SOH_STATUS_INVALID_ARGUMENT);
    }

    // Panic in control/stats calls.
    fault::arm(Point::Entry);
    removed = 99;
    // SAFETY: live learner, writable out.
    assert_eq!(
        unsafe { soh_learner_forget_last(learner, &mut removed) },
        SOH_STATUS_PANIC
    );
    assert_eq!(removed, 0);

    fault::arm(Point::Entry);
    removed = 99;
    let r_bytes = "かんじ".as_bytes();
    // SAFETY: live learner, readable bytes, writable out.
    assert_eq!(
        unsafe {
            soh_learner_forget_reading(learner, r_bytes.as_ptr(), r_bytes.len(), &mut removed)
        },
        SOH_STATUS_PANIC
    );
    assert_eq!(removed, 0);

    fault::arm(Point::Entry);
    // SAFETY: live learner.
    assert_eq!(unsafe { soh_learner_clear(learner) }, SOH_STATUS_PANIC);

    fault::arm(Point::Entry);
    assert_eq!(learner_stats(learner).0, SOH_STATUS_PANIC);

    // Freeing NULL is allowed; freeing live handles succeeds.
    // SAFETY: handles are live and freed once.
    unsafe {
        soh_learner_free(ptr::null_mut());
        soh_learner_free(opened);
        soh_learner_free(learner);
    }
    let _ = std::fs::remove_dir_all(&base_dir);
}

#[test]
fn v6_learner_session_sharing_controls_hygiene_and_freeze() {
    let engine = new_engine();
    let sess_a = new_session(engine);
    let sess_b = new_session(engine);

    let mut learner: *mut SohLearner = ptr::null_mut();
    // SAFETY: writable out pointer.
    assert_eq!(
        unsafe { soh_learner_new(SOH_ABI_VERSION, &mut learner) },
        SOH_STATUS_OK
    );

    // Null session check.
    // SAFETY: null session tested.
    assert_eq!(
        unsafe { soh_session_set_learner(ptr::null_mut(), learner) },
        SOH_STATUS_INVALID_ARGUMENT
    );

    // Attach shared learner to both sessions, enable PERSONAL_LEARNING.
    // SAFETY: live sessions and learner.
    unsafe {
        assert_eq!(soh_session_set_learner(sess_a, learner), SOH_STATUS_OK);
        assert_eq!(soh_session_set_learner(sess_b, learner), SOH_STATUS_OK);
        assert_eq!(
            soh_session_set_features(sess_a, SOH_FEATURE_PERSONAL_LEARNING),
            SOH_STATUS_OK
        );
        assert_eq!(
            soh_session_set_features(sess_b, SOH_FEATURE_PERSONAL_LEARNING),
            SOH_STATUS_OK
        );
    }

    // Signal hygiene: forced commit, Escape, Ctrl+K, and flag-OFF must record nothing.
    type_text(sess_a, "kanji");
    send(sess_a, SOH_KEY_SPACE, 0, 0);
    send(sess_a, SOH_KEY_SPACE, 0, 0); // 感じ
    let mut out = garbage_response();
    // SAFETY: live session, writable response.
    assert_eq!(
        unsafe { soh_session_commit(sess_a, &mut out) },
        SOH_STATUS_OK
    );
    assert_eq!(text(out.commit), "感じ");
    assert_eq!(learner_stats(learner).1.unigram_count, 0);

    type_text(sess_a, "kanji");
    send(sess_a, SOH_KEY_SPACE, 0, 0);
    send(sess_a, SOH_KEY_SPACE, 0, 0); // 感じ
    send(sess_a, SOH_KEY_ESCAPE, 0, 0);
    // SAFETY: live session, writable response.
    assert_eq!(
        unsafe { soh_session_cancel(sess_a, &mut out) },
        SOH_STATUS_OK
    );
    assert_eq!(learner_stats(learner).1.unigram_count, 0);

    type_text(sess_a, "kanji");
    send(sess_a, SOH_KEY_CHAR, 'k' as u32, SOH_MOD_CONTROL); // カンジ (script form)
    send(sess_a, SOH_KEY_ENTER, 0, 0);
    assert_eq!(learner_stats(learner).1.unigram_count, 0);

    // Explicit choice on 2nd segment + Enter in Session A records ONLY a pair
    // (zero unigram pollution) and is immediately visible in Session B!
    type_text(sess_a, "posuta-wosuru");
    send(sess_a, SOH_KEY_SPACE, 0, 0); // ポスターを｜する
    send(sess_a, SOH_KEY_RIGHT, 0, 0); // focus する
    send(sess_a, SOH_KEY_SPACE, 0, 0); // 刷る
    let (_, committed) = send(sess_a, SOH_KEY_ENTER, 0, 0);
    assert_eq!(text(committed.commit), "ポスターを刷る");

    let (_, st) = learner_stats(learner);
    assert_eq!(st.unigram_count, 0);
    assert_eq!(st.pair_count, 1);
    assert_eq!(st.revision, 1);

    // Unrelated context ("こうする必要がある") is completely uncontaminated.
    type_text(sess_b, "kousuruhitsuyougaaru");
    let (_, conv_unrelated) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_unrelated.preedit), "こうする必要がある");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );

    // Session B sees the shared learned choice immediately.
    type_text(sess_b, "posuta-wosuru");
    let (_, conv_b) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_b.preedit), "ポスターを刷る");
    let open_list_id = conv_b.candidate_list_id;

    // Open-conversion freeze: mutating learner (forget_last / clear / detach) while
    // Session B is CONVERTING must NOT alter Session B's open preedit or unvisited segment!
    let mut removed = 99u32;
    // SAFETY: live learner, writable out.
    assert_eq!(
        unsafe { soh_learner_forget_last(learner, &mut removed) },
        SOH_STATUS_OK
    );
    assert_eq!(removed, 1);
    assert_eq!(learner_stats(learner).1.unigram_count, 0);
    assert_eq!(learner_stats(learner).1.pair_count, 0);

    let (_, snap_b) = snapshot(sess_b);
    assert_eq!(snap_b.candidate_list_id, open_list_id);
    assert_eq!(text(snap_b.preedit), "ポスターを刷る");
    send(sess_b, SOH_KEY_RIGHT, 0, 0);
    let (_, cand0) = candidate(sess_b, 0);
    assert_eq!(text(cand0.text), "刷る");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );

    // Next conversion in Session B reflects forget_last (back to baseline ポスターをする).
    type_text(sess_b, "posuta-wosuru");
    let (_, conv_after) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_after.preedit), "ポスターをする");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );

    // Session outlives soh_learner_free: learn standalone 幹事 in Session A
    // (unigram_count=1, pair_count=0), free host handle, Session B still sees 幹事.
    type_text(sess_a, "kanji");
    send(sess_a, SOH_KEY_SPACE, 0, 0);
    send(sess_a, SOH_KEY_DOWN, 0, 0); // 感じ
    send(sess_a, SOH_KEY_DOWN, 0, 0); // 幹事
    send(sess_a, SOH_KEY_ENTER, 0, 0);
    let (_, st_uni) = learner_stats(learner);
    assert_eq!(st_uni.unigram_count, 1);
    assert_eq!(st_uni.pair_count, 0);
    // SAFETY: learner freed once; sessions own Arc clones.
    unsafe { soh_learner_free(learner) };

    type_text(sess_b, "kanji");
    let (_, conv_k) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_k.preedit), "幹事");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );

    // Panic in soh_session_set_learner poisons the session until cancel.
    fault::arm(Point::Entry);
    // SAFETY: live session, NULL detaches.
    assert_eq!(
        unsafe { soh_session_set_learner(sess_b, ptr::null_mut()) },
        SOH_STATUS_PANIC
    );
    // SAFETY: poisoned session.
    assert_eq!(
        unsafe { soh_session_set_learner(sess_b, ptr::null_mut()) },
        SOH_STATUS_POISONED
    );
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );
    // SAFETY: recovered session, NULL detaches.
    assert_eq!(
        unsafe { soh_session_set_learner(sess_b, ptr::null_mut()) },
        SOH_STATUS_OK
    );

    // SAFETY: all handles freed once.
    unsafe {
        soh_session_free(sess_a);
        soh_session_free(sess_b);
        soh_engine_free(engine);
    }
}

#[test]
fn v6_learner_end_to_end_with_system_dictionary_and_lm() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
    let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
    if !dict_path.is_file() || !lm_path.is_file() {
        // Optional local artifacts not built in minimal CI checkouts.
        return;
    }

    let dict_bytes = dict_path.to_str().unwrap().as_bytes();
    let lm_bytes = lm_path.to_str().unwrap().as_bytes();
    let (status, engine) = engine_from(dict_bytes);
    assert_eq!(status, SOH_STATUS_OK);

    let mut lm: *mut SohLm = ptr::null_mut();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe { soh_lm_open(SOH_ABI_VERSION, lm_bytes.as_ptr(), lm_bytes.len(), &mut lm) },
        SOH_STATUS_OK
    );
    assert!(!lm.is_null());

    let all_features = SOH_FEATURE_WORK_CONTEXT
        | SOH_FEATURE_SESSION_ADAPTATION
        | SOH_FEATURE_LM_RERANK
        | SOH_FEATURE_PERSONAL_LEARNING;
    assert_eq!(all_features, 15);

    let make_session = |learner: *mut SohLearner, features: u32| -> *mut SohSession {
        let s = new_session(engine);
        // SAFETY: live handles.
        unsafe {
            assert_eq!(soh_session_set_lm(s, lm), SOH_STATUS_OK);
            assert_eq!(soh_session_set_learner(s, learner), SOH_STATUS_OK);
            assert_eq!(soh_session_set_features(s, features), SOH_STATUS_OK);
        }
        s
    };

    let mut learner_a: *mut SohLearner = ptr::null_mut();
    // SAFETY: writable out.
    assert_eq!(
        unsafe { soh_learner_new(SOH_ABI_VERSION, &mut learner_a) },
        SOH_STATUS_OK
    );

    let sess_a = make_session(learner_a, all_features);

    // Baseline check: みらいこうせき starts at 未来｜功績 (or similar non-鉱石),
    // and こうせきをのこす starts at 功績を残す.
    type_text(sess_a, "kousekiwonokosu");
    let (_, base_nokosu) = send(sess_a, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(base_nokosu.preedit), "功績を残す");
    let mut out = garbage_response();
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_a, &mut out) },
        SOH_STATUS_OK
    );

    // 1. Non-learning signals with ALL features enabled: forced commit, Escape, Ctrl+K, flag OFF.
    type_text(sess_a, "mirai");
    send(sess_a, SOH_KEY_SPACE, 0, 0);
    send(sess_a, SOH_KEY_CHAR, 'k' as u32, SOH_MOD_CONTROL); // ミライ
    send(sess_a, SOH_KEY_ENTER, 0, 0);
    assert_eq!(learner_stats(learner_a).1.unigram_count, 0);
    // Start a fresh paragraph before the stateless baseline check so the
    // recent-committed B3-Ctx fallback does not condition on "ミライ".
    send(sess_a, SOH_KEY_ENTER, 0, 0);

    type_text(sess_a, "miraikouseki");
    let (_, conv0) = send(sess_a, SOH_KEY_SPACE, 0, 0);
    let baseline_mirai = text(conv0.preedit);
    assert_eq!(baseline_mirai, "未来功績");
    assert_eq!(conv0.segment_count, 2);
    // Focus segment 1 (こうせき) and pick 鉱石, then Escape -> must NOT learn.
    send(sess_a, SOH_KEY_RIGHT, 0, 0);
    let seg1_snap = snapshot(sess_a).1;
    let kouseki_id = (0..seg1_snap.candidate_count)
        .find_map(|i| {
            let (_, c) = candidate(sess_a, i);
            (text(c.text) == "鉱石").then_some(c.id)
        })
        .expect("鉱石 must be in こうせき candidates");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe {
            soh_session_select_candidate(sess_a, seg1_snap.candidate_list_id, kouseki_id, &mut out)
        },
        SOH_STATUS_OK
    );
    assert_eq!(text(out.preedit), "未来鉱石");
    send(sess_a, SOH_KEY_ESCAPE, 0, 0);
    assert_eq!(
        unsafe { soh_session_cancel(sess_a, &mut out) },
        SOH_STATUS_OK
    );
    let (_, st_esc) = learner_stats(learner_a);
    assert_eq!((st_esc.unigram_count, st_esc.pair_count), (0, 0));

    // Forced commit after selecting 鉱石 -> must NOT learn.
    type_text(sess_a, "miraikouseki");
    send(sess_a, SOH_KEY_SPACE, 0, 0);
    send(sess_a, SOH_KEY_RIGHT, 0, 0);
    let seg1_snap = snapshot(sess_a).1;
    let kouseki_id = (0..seg1_snap.candidate_count)
        .find_map(|i| {
            let (_, c) = candidate(sess_a, i);
            (text(c.text) == "鉱石").then_some(c.id)
        })
        .expect("鉱石 must be in こうせき candidates");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe {
            soh_session_select_candidate(sess_a, seg1_snap.candidate_list_id, kouseki_id, &mut out)
        },
        SOH_STATUS_OK
    );
    assert_eq!(
        unsafe { soh_session_commit(sess_a, &mut out) },
        SOH_STATUS_OK
    );
    assert_eq!(text(out.commit), "未来鉱石");
    let (_, st_forced) = learner_stats(learner_a);
    assert_eq!((st_forced.unigram_count, st_forced.pair_count), (0, 0));

    // PERSONAL_LEARNING off -> explicit Enter must NOT learn.
    // SAFETY: live session.
    assert_eq!(
        unsafe { soh_session_set_features(sess_a, all_features & !SOH_FEATURE_PERSONAL_LEARNING) },
        SOH_STATUS_OK
    );
    type_text(sess_a, "miraikouseki");
    send(sess_a, SOH_KEY_SPACE, 0, 0);
    send(sess_a, SOH_KEY_RIGHT, 0, 0);
    let seg1_snap = snapshot(sess_a).1;
    let kouseki_id = (0..seg1_snap.candidate_count)
        .find_map(|i| {
            let (_, c) = candidate(sess_a, i);
            (text(c.text) == "鉱石").then_some(c.id)
        })
        .expect("鉱石 must be in こうせき candidates");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe {
            soh_session_select_candidate(sess_a, seg1_snap.candidate_list_id, kouseki_id, &mut out)
        },
        SOH_STATUS_OK
    );
    let (_, committed) = send(sess_a, SOH_KEY_ENTER, 0, 0);
    assert_eq!(text(committed.commit), "未来鉱石");
    let (_, st_off) = learner_stats(learner_a);
    assert_eq!((st_off.unigram_count, st_off.pair_count), (0, 0));

    // 2. Re-enable PERSONAL_LEARNING, explicitly choose 未来｜鉱石 and commit normally.
    // SAFETY: live session.
    assert_eq!(
        unsafe { soh_session_set_features(sess_a, all_features) },
        SOH_STATUS_OK
    );
    type_text(sess_a, "miraikouseki");
    send(sess_a, SOH_KEY_SPACE, 0, 0);
    send(sess_a, SOH_KEY_RIGHT, 0, 0);
    let seg1_snap = snapshot(sess_a).1;
    let kouseki_id = (0..seg1_snap.candidate_count)
        .find_map(|i| {
            let (_, c) = candidate(sess_a, i);
            (text(c.text) == "鉱石").then_some(c.id)
        })
        .expect("鉱石 must be in こうせき candidates");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe {
            soh_session_choose_candidate(sess_a, seg1_snap.candidate_list_id, kouseki_id, &mut out)
        },
        SOH_STATUS_OK
    );
    assert_eq!(text(out.commit), "未来鉱石");
    let (_, st) = learner_stats(learner_a);
    // 2nd-segment selection writes ONLY a pair (zero unigram pollution!).
    assert_eq!(st.unigram_count, 0);
    assert_eq!(st.pair_count, 1);

    // 3. Save with 0600 permissions, reload into a brand-new SohLearner + brand-new Session B!
    let save_path =
        std::env::temp_dir().join(format!("soh-ffi-v6-e2e-{}.sohlearn", std::process::id()));
    let _ = std::fs::remove_file(&save_path);
    let save_bytes = save_path.to_str().unwrap().as_bytes();
    // SAFETY: live learner, readable path.
    assert_eq!(
        unsafe { soh_learner_save_file(learner_a, save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_OK
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&save_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "persisted .sohlearn must have 0600 mode");
    }

    let mut learner_b: *mut SohLearner = ptr::null_mut();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                save_bytes.as_ptr(),
                save_bytes.len(),
                &mut learner_b,
            )
        },
        SOH_STATUS_OK
    );
    assert!(!learner_b.is_null());

    // Brand-new Session B (no session adaptation, fresh LM + loaded learner_b):
    let sess_b = make_session(learner_b, all_features);

    // (a) みらいこうせき -> 未来｜鉱石 is #1!
    type_text(sess_b, "miraikouseki");
    let (_, conv_b) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_b.preedit), "未来鉱石");
    assert_eq!(conv_b.segment_count, 2);
    assert_eq!(text(segment(sess_b, 0).1.text), "未来");
    assert_eq!(text(segment(sess_b, 1).1.text), "鉱石");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );

    // (b) Same loaded store on unrelated contexts (こうせきをのこす, おおきなこうせき,
    // and standalone こうせき) -> ZERO contamination both with ALL=15 and without LM (8)!
    type_text(sess_b, "kousekiwonokosu");
    let (_, conv_nokosu) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_nokosu.preedit), "功績を残す");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );

    let sess_b_no_lm = make_session(learner_b, SOH_FEATURE_PERSONAL_LEARNING);
    type_text(sess_b_no_lm, "miraikouseki");
    let (_, conv_no_lm_mirai) = send(sess_b_no_lm, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_no_lm_mirai.preedit), "未来鉱石");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b_no_lm, &mut out) },
        SOH_STATUS_OK
    );
    type_text(sess_b_no_lm, "kousekiwonokosu");
    let (_, conv_no_lm_nokosu) = send(sess_b_no_lm, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_no_lm_nokosu.preedit), "功績を残す");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b_no_lm, &mut out) },
        SOH_STATUS_OK
    );
    type_text(sess_b_no_lm, "ookinakouseki");
    let (_, conv_no_lm_ookina) = send(sess_b_no_lm, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_no_lm_ookina.preedit), "大きな功績");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b_no_lm, &mut out) },
        SOH_STATUS_OK
    );
    type_text(sess_b, "ookinakouseki");
    let (_, conv_ookina) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_ookina.preedit), "大きな功績");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );
    // Standalone こうせき is also completely uncontaminated (stays 功績, not 鉱石).
    type_text(sess_b_no_lm, "kouseki");
    let (_, conv_bare) = send(sess_b_no_lm, SOH_KEY_SPACE, 0, 0);
    assert_ne!(text(conv_bare.preedit), "鉱石");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b_no_lm, &mut out) },
        SOH_STATUS_OK
    );
    // SAFETY: live session freed once.
    unsafe { soh_session_free(sess_b_no_lm) };

    // (c) forget_last immediately reverts Session B back to baseline 未来｜功績!
    let mut removed = 0u32;
    // SAFETY: live learner, writable out.
    assert_eq!(
        unsafe { soh_learner_forget_last(learner_b, &mut removed) },
        SOH_STATUS_OK
    );
    assert_eq!(removed, 1);
    type_text(sess_b, "miraikouseki");
    let (_, conv_reverted) = send(sess_b, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_reverted.preedit), baseline_mirai);
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_b, &mut out) },
        SOH_STATUS_OK
    );

    // (d) Reload from disk -> verify forget_reading("こうせき") removes the 1 pair
    // and reverts to baseline!
    let mut learner_c: *mut SohLearner = ptr::null_mut();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                save_bytes.as_ptr(),
                save_bytes.len(),
                &mut learner_c,
            )
        },
        SOH_STATUS_OK
    );
    let sess_c = make_session(learner_c, all_features);
    let kouseki_reading = "こうせき".as_bytes();
    removed = 0;
    // SAFETY: live learner, readable bytes, writable out.
    assert_eq!(
        unsafe {
            soh_learner_forget_reading(
                learner_c,
                kouseki_reading.as_ptr(),
                kouseki_reading.len(),
                &mut removed,
            )
        },
        SOH_STATUS_OK
    );
    assert_eq!(removed, 1); // 1 pair, 0 unigrams
    type_text(sess_c, "miraikouseki");
    let (_, conv_c) = send(sess_c, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_c.preedit), baseline_mirai);
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_c, &mut out) },
        SOH_STATUS_OK
    );

    // (e) Reload from disk -> verify 1-step overwrite recovery (choosing 功績 once)
    // and clear both revert to baseline!
    let mut learner_d: *mut SohLearner = ptr::null_mut();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                save_bytes.as_ptr(),
                save_bytes.len(),
                &mut learner_d,
            )
        },
        SOH_STATUS_OK
    );
    let sess_d = make_session(learner_d, all_features);
    type_text(sess_d, "miraikouseki");
    send(sess_d, SOH_KEY_SPACE, 0, 0);
    send(sess_d, SOH_KEY_RIGHT, 0, 0);
    let seg1_d = snapshot(sess_d).1;
    let achievement_id = (0..seg1_d.candidate_count)
        .find_map(|i| {
            let (_, c) = candidate(sess_d, i);
            (text(c.text) == "功績").then_some(c.id)
        })
        .expect("功績 must remain selectable in こうせき candidates");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe {
            soh_session_choose_candidate(sess_d, seg1_d.candidate_list_id, achievement_id, &mut out)
        },
        SOH_STATUS_OK
    );
    assert_eq!(text(out.commit), baseline_mirai);
    type_text(sess_d, "miraikouseki");
    let (_, conv_recovered) = send(sess_d, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_recovered.preedit), baseline_mirai);
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_d, &mut out) },
        SOH_STATUS_OK
    );

    // SAFETY: live learner.
    assert_eq!(unsafe { soh_learner_clear(learner_d) }, SOH_STATUS_OK);
    assert_eq!(learner_stats(learner_d).1.unigram_count, 0);
    assert_eq!(learner_stats(learner_d).1.pair_count, 0);
    type_text(sess_d, "miraikouseki");
    let (_, conv_d) = send(sess_d, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(conv_d.preedit), baseline_mirai);
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_d, &mut out) },
        SOH_STATUS_OK
    );

    // (f) Standalone single-segment persistent unigram learning + 1-step overwrite
    // recovery WITH B3 LM ON (and SESSION_ADAPTATION OFF to isolate personal learning!):
    let lm_and_personal = SOH_FEATURE_LM_RERANK | SOH_FEATURE_PERSONAL_LEARNING;
    let mut learner_u: *mut SohLearner = ptr::null_mut();
    // SAFETY: writable out.
    assert_eq!(
        unsafe { soh_learner_new(SOH_ABI_VERSION, &mut learner_u) },
        SOH_STATUS_OK
    );
    let sess_u1 = make_session(learner_u, lm_and_personal);
    // Choose 鉱石 for standalone こうせき (unigram_count=1, pair_count=0).
    type_text(sess_u1, "kouseki");
    let (_, u_conv0) = send(sess_u1, SOH_KEY_SPACE, 0, 0);
    let u_kouseki_id = (0..u_conv0.candidate_count)
        .find_map(|i| {
            let (_, c) = candidate(sess_u1, i);
            (text(c.text) == "鉱石").then_some(c.id)
        })
        .expect("鉱石 must be in standalone こうせき candidates");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe {
            soh_session_choose_candidate(sess_u1, u_conv0.candidate_list_id, u_kouseki_id, &mut out)
        },
        SOH_STATUS_OK
    );
    assert_eq!(text(out.commit), "鉱石");
    let (_, st_u) = learner_stats(learner_u);
    assert_eq!(st_u.unigram_count, 1);
    assert_eq!(st_u.pair_count, 0);

    // Save & reload into brand-new learner_u2 + brand-new Session sess_u2 with B3 LM ON:
    // 鉱石 MUST rank #1!
    // SAFETY: live learner, readable path.
    assert_eq!(
        unsafe { soh_learner_save_file(learner_u, save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_OK
    );
    let mut learner_u2: *mut SohLearner = ptr::null_mut();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                save_bytes.as_ptr(),
                save_bytes.len(),
                &mut learner_u2,
            )
        },
        SOH_STATUS_OK
    );
    let sess_u2 = make_session(learner_u2, lm_and_personal);
    type_text(sess_u2, "kouseki");
    let (_, u_reloaded) = send(sess_u2, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(u_reloaded.preedit), "鉱石");

    // 1-step overwrite recovery: explicitly select 航跡 (a lower-frequency homophone!)
    // once in sess_u2 -> save -> reload into sess_u3 -> 航跡 MUST rank #1 even with B3 LM ON!
    let wake_id = (0..u_reloaded.candidate_count)
        .find_map(|i| {
            let (_, c) = candidate(sess_u2, i);
            (text(c.text) == "航跡").then_some(c.id)
        })
        .expect("航跡 must be in standalone こうせき candidates");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe {
            soh_session_choose_candidate(sess_u2, u_reloaded.candidate_list_id, wake_id, &mut out)
        },
        SOH_STATUS_OK
    );
    assert_eq!(text(out.commit), "航跡");
    // SAFETY: live learner, readable path.
    assert_eq!(
        unsafe { soh_learner_save_file(learner_u2, save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_OK
    );
    let mut learner_u3: *mut SohLearner = ptr::null_mut();
    // SAFETY: readable path, writable out.
    assert_eq!(
        unsafe {
            soh_learner_open_file(
                SOH_ABI_VERSION,
                save_bytes.as_ptr(),
                save_bytes.len(),
                &mut learner_u3,
            )
        },
        SOH_STATUS_OK
    );
    let sess_u3 = make_session(learner_u3, lm_and_personal);
    type_text(sess_u3, "kouseki");
    let (_, u_overwritten) = send(sess_u3, SOH_KEY_SPACE, 0, 0);
    assert_eq!(text(u_overwritten.preedit), "航跡");
    // SAFETY: live session, writable out.
    assert_eq!(
        unsafe { soh_session_cancel(sess_u3, &mut out) },
        SOH_STATUS_OK
    );

    // Clean up saved file through soh_learner_delete_file.
    // SAFETY: readable path.
    assert_eq!(
        unsafe { soh_learner_delete_file(save_bytes.as_ptr(), save_bytes.len()) },
        SOH_STATUS_OK
    );
    assert!(!save_path.exists());

    // SAFETY: free all handles once.
    unsafe {
        soh_session_free(sess_a);
        soh_session_free(sess_b);
        soh_session_free(sess_c);
        soh_session_free(sess_d);
        soh_session_free(sess_u1);
        soh_session_free(sess_u2);
        soh_session_free(sess_u3);
        soh_learner_free(learner_a);
        soh_learner_free(learner_b);
        soh_learner_free(learner_c);
        soh_learner_free(learner_d);
        soh_learner_free(learner_u);
        soh_learner_free(learner_u2);
        soh_learner_free(learner_u3);
        soh_lm_free(lm);
        soh_engine_free(engine);
    }
}
