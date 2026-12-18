//! Session snapshot, candidate/segment queries and selection, feature flags,
//! and surrounding-context/adaptation C entry points.

use crate::{
    borrowed_bytes, call_mut, call_mut_status, call_ref, candidate_to_c, decode, response_to_c,
    segment_to_c, SohCandidate, SohResponse, SohSegment, SohSession, SOH_STATUS_INVALID_ARGUMENT,
    SOH_STATUS_STALE,
};

/// Writes the current state to `*out` without changing it. Does not
/// invalidate borrowed pointers.
///
/// # Safety
/// `session` must be null or a live session with no mutating call in
/// progress. `out` must be null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_snapshot(
    session: *const SohSession,
    out: *mut SohResponse,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, response) = if session.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohResponse::ZERO)
    } else {
        // SAFETY: `session` is non-null and, per the contract, a live
        // session. Only shared access is taken, so earlier borrows of its
        // text stay valid.
        let handle = unsafe { &*session };
        call_ref(handle, SohResponse::ZERO, |session| {
            Ok(response_to_c(session.snapshot()))
        })
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}

/// Selects a candidate of the focused segment by id. `SOH_STATUS_STALE` when
/// the list is not the focused segment's or the id is not in it; nothing
/// changes then.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `out` must be null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_select_candidate(
    session: *mut SohSession,
    list_id: u64,
    candidate_id: u64,
    out: *mut SohResponse,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, response) = if session.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohResponse::ZERO)
    } else {
        // SAFETY: `session` is non-null and, per the contract, a live
        // session that no other call is using, so the access is exclusive.
        let handle = unsafe { &mut *session };
        call_mut(handle, |session| {
            session
                .select_candidate(list_id, candidate_id)
                .map(response_to_c)
                .map_err(|_| SOH_STATUS_STALE)
        })
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}

/// Selects a candidate of the focused segment by id and moves on: the focus
/// goes to the next segment, or the whole composition is committed when the
/// focused segment is the last one. `SOH_STATUS_STALE` as for
/// `soh_session_select_candidate`.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `out` must be null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_choose_candidate(
    session: *mut SohSession,
    list_id: u64,
    candidate_id: u64,
    out: *mut SohResponse,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, response) = if session.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohResponse::ZERO)
    } else {
        // SAFETY: `session` is non-null and, per the contract, a live
        // session that no other call is using, so the access is exclusive.
        let handle = unsafe { &mut *session };
        call_mut(handle, |session| {
            session
                .choose_candidate(list_id, candidate_id)
                .map(response_to_c)
                .map_err(|_| SOH_STATUS_STALE)
        })
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}

/// Reads the candidate at a display index of the focused segment's list. Does not
/// invalidate borrowed pointers.
///
/// # Safety
/// `session` must be null or a live session with no mutating call in
/// progress. `out` must be null or valid for writing a `SohCandidate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_candidate(
    session: *const SohSession,
    index: u32,
    out: *mut SohCandidate,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, candidate) = if session.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohCandidate::ZERO)
    } else {
        // SAFETY: `session` is non-null and, per the contract, a live
        // session. Only shared access is taken, so earlier borrows of its
        // text stay valid.
        let handle = unsafe { &*session };
        call_ref(handle, SohCandidate::ZERO, |session| {
            usize::try_from(index)
                .ok()
                .and_then(|index| session.candidate(index))
                .map(candidate_to_c)
                .ok_or(SOH_STATUS_INVALID_ARGUMENT)
        })
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohCandidate`.
    unsafe { out.write(candidate) };
    status
}

/// Reads the segment at an index, left to right. Does not invalidate
/// borrowed pointers.
///
/// # Safety
/// `session` must be null or a live session with no mutating call in
/// progress. `out` must be null or valid for writing a `SohSegment`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_segment(
    session: *const SohSession,
    index: u32,
    out: *mut SohSegment,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, segment) = if session.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohSegment::ZERO)
    } else {
        // SAFETY: `session` is non-null and, per the contract, a live
        // session. Only shared access is taken, so earlier borrows of its
        // text stay valid.
        let handle = unsafe { &*session };
        call_ref(handle, SohSegment::ZERO, |session| {
            usize::try_from(index)
                .ok()
                .and_then(|index| session.segment(index))
                .map(segment_to_c)
                .ok_or(SOH_STATUS_INVALID_ARGUMENT)
        })
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohSegment`.
    unsafe { out.write(segment) };
    status
}

/// Enables or disables optional session features (bitwise OR of
/// `SOH_FEATURE_*`). Returns `SOH_STATUS_INVALID_ARGUMENT` on unknown flag
/// bits. Never changes an open candidate list while converting.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_set_features(
    session: *mut SohSession,
    feature_flags: u32,
) -> i32 {
    if session.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: `session` is non-null and, per the contract, a live session
    // that no other call is using, so the access is exclusive.
    let handle = unsafe { &mut *session };
    call_mut_status(handle, |session| {
        let features =
            decode::session_features(feature_flags).ok_or(SOH_STATUS_INVALID_ARGUMENT)?;
        session.set_features(features);
        Ok(())
    })
}

/// Supplies a UTF-8 snapshot of surrounding/work text for `scope_id`. Kept
/// strictly in session memory. Empty text clears context; overlong text is
/// truncated to a bounded trailing suffix on UTF-8 scalar boundaries. Never
/// changes an open candidate list while converting.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `text` must be null or valid for reading `text_len_bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_set_context(
    session: *mut SohSession,
    scope_id: u64,
    text: *const u8,
    text_len_bytes: usize,
) -> i32 {
    if session.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: per this function's contract, `text` is null or valid for
    // reading `text_len_bytes` bytes; the slice is used only in this call.
    let Some(bytes) = (unsafe { borrowed_bytes(text, text_len_bytes) }) else {
        return SOH_STATUS_INVALID_ARGUMENT;
    };
    // SAFETY: `session` is non-null and, per the contract, a live session
    // that no other call is using, so the access is exclusive.
    let handle = unsafe { &mut *session };
    call_mut_status(handle, |session| {
        let text = core::str::from_utf8(bytes).map_err(|_| SOH_STATUS_INVALID_ARGUMENT)?;
        session.set_context(scope_id, text);
        Ok(())
    })
}

/// Clears any work context stored in the session. Never changes an open
/// candidate list while converting.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_clear_context(session: *mut SohSession) -> i32 {
    if session.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: `session` is non-null and, per the contract, a live session
    // that no other call is using, so the access is exclusive.
    let handle = unsafe { &mut *session };
    call_mut_status(handle, |session| {
        session.clear_context();
        Ok(())
    })
}

/// Clears any explicit-selection adaptation stored in the session. Never
/// changes an open candidate list while converting.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_clear_adaptation(session: *mut SohSession) -> i32 {
    if session.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: `session` is non-null and, per the contract, a live session
    // that no other call is using, so the access is exclusive.
    let handle = unsafe { &mut *session };
    call_mut_status(handle, |session| {
        session.clear_adaptation();
        Ok(())
    })
}
