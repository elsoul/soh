//! Session lifecycle, key handling, composition commit/cancel, input-mode,
//! and reconversion C entry points.

use std::cell::Cell;
use std::sync::Arc;

use soh_core::Session;

use crate::{
    borrowed_bytes, call_mut, decode, guarded, response_to_c, SohEngine, SohKeyEvent, SohResponse,
    SohSession, SOH_STATUS_INVALID_ARGUMENT, SOH_STATUS_OK, SOH_STATUS_PANIC,
    SOH_STATUS_UNSUPPORTED,
};

/// Creates an input session in `SOH_STATE_IDLE` and
/// `SOH_INPUT_MODE_HIRAGANA`.
///
/// # Safety
/// `engine` must be null or a live engine.
/// `out_session` must be null or valid for writing one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_new(
    engine: *const SohEngine,
    out_session: *mut *mut SohSession,
) -> i32 {
    if out_session.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, session) = if engine.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, core::ptr::null_mut())
    } else {
        // SAFETY: `engine` is non-null and, per the contract, points to a
        // live `SohEngine`. Only shared access is taken; the engine is
        // immutable.
        let engine = unsafe { &*engine };
        match guarded(|| {
            Box::into_raw(Box::new(SohSession {
                session: Session::new(Arc::clone(&engine.engine)),
                poisoned: Cell::new(false),
            }))
        }) {
            Some(session) => (SOH_STATUS_OK, session),
            None => (SOH_STATUS_PANIC, core::ptr::null_mut()),
        }
    };
    // SAFETY: `out_session` is non-null and, per the contract, valid for
    // writing one pointer.
    unsafe { out_session.write(session) };
    status
}

/// Destroys the session and everything borrowed from it. Null is allowed.
/// Does not commit anything.
///
/// # Safety
/// `session` must be null or a pointer returned by `soh_session_new` that
/// has not been freed. Every `SohStr` obtained from it becomes invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_free(session: *mut SohSession) {
    if session.is_null() {
        return;
    }
    // SAFETY: per the contract, `session` came from `Box::into_raw` in
    // `soh_session_new` and is freed exactly once.
    let _ = guarded(|| drop(unsafe { Box::from_raw(session) }));
}

/// Feeds one key event and writes the resulting state to `*out`.
///
/// The host applies commit, preedit and candidates from every `SOH_STATUS_OK`
/// response, also when `handled == 0`: an event the core does not define
/// with Control, Option or Command commits the composition and is then
/// passed through, and so is a character that cannot start a composition
/// while converting.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `event` must be null or point to a readable `SohKeyEvent`. `out` must be
/// null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_handle_key(
    session: *mut SohSession,
    event: *const SohKeyEvent,
    out: *mut SohResponse,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, response) = if session.is_null() || event.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohResponse::ZERO)
    } else {
        // SAFETY: `event` is non-null and, per the contract, points to a
        // readable `SohKeyEvent`. The struct is three `u32`s, so every bit
        // pattern is a valid value; it is copied and not kept.
        let event = unsafe { event.read() };
        // SAFETY: `session` is non-null and, per the contract, a live
        // session that no other call is using, so the access is exclusive.
        let handle = unsafe { &mut *session };
        call_mut(handle, |session| {
            let event = decode::key_event(event).ok_or(SOH_STATUS_INVALID_ARGUMENT)?;
            Ok(response_to_c(session.handle_key(event)))
        })
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}

/// Commits the composition and goes to `SOH_STATE_IDLE`. While composing, a
/// trailing `n` is committed as ん, as Enter does.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `out` must be null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_commit(
    session: *mut SohSession,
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
        call_mut(handle, |session| Ok(response_to_c(session.commit())))
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}

/// Discards the composition without committing and goes to `SOH_STATE_IDLE`.
/// Accepted on a poisoned session, which it resets. The input mode is kept.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `out` must be null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_cancel(
    session: *mut SohSession,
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
        let was_poisoned = handle.poisoned.get();
        let session = &mut handle.session;
        match guarded(|| {
            response_to_c(if was_poisoned {
                // The fault may have left the state half-updated: rebuild it
                // without trusting any invariant.
                session.reset()
            } else {
                session.cancel()
            })
        }) {
            Some(response) => {
                handle.poisoned.set(false);
                (SOH_STATUS_OK, response)
            }
            None => {
                handle.poisoned.set(true);
                (SOH_STATUS_PANIC, SohResponse::ZERO)
            }
        }
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}

/// Switches the input mode. A composition in progress is committed first and
/// returned in `out->commit`. `SOH_STATUS_INVALID_ARGUMENT` for an unknown
/// mode.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `out` must be null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_set_input_mode(
    session: *mut SohSession,
    mode: u32,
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
            let mode = decode::input_mode(mode).ok_or(SOH_STATUS_INVALID_ARGUMENT)?;
            Ok(response_to_c(session.set_input_mode(mode)))
        })
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}

/// Starts converting text that is already in the client.
/// `SOH_STATUS_INVALID_ARGUMENT` for a null pointer with a non-zero length
/// or text that is not UTF-8; `SOH_STATUS_UNSUPPORTED`, changing nothing,
/// when the conversion cannot start.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `text` must be null or valid for reading `text_len_bytes` bytes. `out`
/// must be null or valid for writing a `SohResponse`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_reconvert(
    session: *mut SohSession,
    text: *const u8,
    text_len_bytes: usize,
    out: *mut SohResponse,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: per this function's contract, `text` is null or valid for
    // reading `text_len_bytes` bytes; the slice is used only in this call.
    let text = unsafe { borrowed_bytes(text, text_len_bytes) };
    let (status, response) = match (session.is_null(), text) {
        (true, _) | (_, None) => (SOH_STATUS_INVALID_ARGUMENT, SohResponse::ZERO),
        (false, Some(text)) => {
            // SAFETY: `session` is non-null and, per the contract, a live
            // session that no other call is using, so the access is
            // exclusive.
            let handle = unsafe { &mut *session };
            call_mut(handle, |session| {
                let text = core::str::from_utf8(text).map_err(|_| SOH_STATUS_INVALID_ARGUMENT)?;
                session
                    .reconvert(text)
                    .map(response_to_c)
                    .map_err(|_| SOH_STATUS_UNSUPPORTED)
            })
        }
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohResponse`.
    unsafe { out.write(response) };
    status
}
