//! C ABI of the Soh core: the implementation of `include/soh_core.h`.
//!
//! This crate is the only place in the workspace that uses `unsafe`, and it
//! uses it only to cross the boundary: reading the caller's structs and
//! strings, writing results, and turning the opaque handles back into Rust
//! values. All input handling lives in `soh-core`, which forbids `unsafe`.
//! It is also the only place that reads a file for the engine: the
//! dictionary given to `soh_engine_new_with_dictionary`, read into memory
//! once, read-only.
//!
//! Rules implemented here (see `docs/architecture/core-boundary.md`):
//! - Every function runs inside `catch_unwind`. A caught panic returns
//!   `SOH_STATUS_PANIC` and poisons the session until `soh_session_cancel`.
//! - Null pointers are checked first, then the poisoned flag, then the
//!   content of the arguments.
//! - `SohStr` values point into memory owned by the session. They stay valid
//!   until the next call on that session other than `soh_session_snapshot`,
//!   `soh_session_candidate` and `soh_session_segment`, which only read. The
//!   dictionary label points into the engine.
//! - A session holds its own reference to the engine, so the host may free
//!   the engine first.
//! - When a function does not return `SOH_STATUS_OK`, a non-null `out` is
//!   filled with zeroes (`handled == 0`, empty strings, null handles), so it
//!   never carries stale pointers.
//! - Nothing is logged and no text leaves session memory. That includes
//!   panic messages: the first engine creation installs a panic hook that
//!   prints nothing (see `silence_panic_output`). The hook is process-wide;
//!   it and its `Once` are the only global state in the workspace.
#![deny(unsafe_op_in_unsafe_fn)]

// `catch_unwind` only works when panics unwind. The workspace profiles set
// `panic = "unwind"`; refuse to build a library that would abort instead.
#[cfg(panic = "abort")]
compile_error!("soh-ffi must be built with panic = \"unwind\" (see the workspace Cargo.toml)");

mod decode;
mod engine_api;
mod learner_api;
mod learner_io;
mod lm_api;
mod session_api;
mod session_query_api;
pub mod types;

#[cfg(test)]
mod fault;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use soh_core::{CandidateView, Engine, PersonalLearner, Response, SegmentView, Session};

pub use engine_api::*;
pub use learner_api::*;
pub use lm_api::*;
pub use session_api::*;
pub use session_query_api::*;
pub use types::*;

/// Opaque engine handle: one reference to the shared, immutable engine.
pub struct SohEngine {
    pub(crate) engine: Arc<Engine>,
}

/// Opaque language model handle: one reference to the shared, immutable local
/// small language model reranker.
pub struct SohLm {
    pub(crate) lm: Arc<soh_lm::SohLm>,
}

/// Opaque personal learning store handle: one reference to the shared,
/// thread-safe controllable on-device personal learner.
pub struct SohLearner {
    pub(crate) learner: Arc<PersonalLearner>,
}

/// Opaque session handle.
pub struct SohSession {
    pub(crate) session: Session,
    /// Set when a panic was caught during a call on this session. A `Cell`
    /// because the read-only functions take `const SohSession *` and must
    /// still be able to record a fault.
    pub(crate) poisoned: Cell<bool>,
}

/// Stops the Rust runtime from printing anything when a panic happens.
///
/// `catch_unwind` keeps a panic from crossing the boundary, but the process's
/// panic hook still runs first, and the default hook writes the panic message
/// to standard error. Some messages quote the data being handled (a
/// string-slicing panic includes part of the string), so text of a
/// composition could reach the input method process's stderr. The contract
/// forbids that (section 7), so the hook is replaced once by one that writes
/// nothing: no message, no payload, no location.
///
/// Side effect: the hook belongs to the whole process, so from the first engine creation on, every Rust panic sharing this copy of the standard library is silent, not only panics inside Soh.
///
/// Not compiled into this crate's unit tests (`cfg(test)`): they need the
/// default hook to show why a test failed. `tests/panic_output.rs` checks the
/// product configuration.
#[cfg(not(test))]
pub(crate) fn silence_panic_output() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    // `set_hook` itself panics on a thread that is already panicking. Leave
    // the hook alone in that case; the next engine creation installs it.
    if std::thread::panicking() {
        return;
    }
    INSTALL.call_once(|| std::panic::set_hook(Box::new(|_| {})));
}

/// Runs `body` so that no panic can unwind into the caller. `None` means a
/// panic was caught.
pub(crate) fn guarded<T>(body: impl FnOnce() -> T) -> Option<T> {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(test)]
        fault::fire(fault::Point::Entry);
        let value = body();
        #[cfg(test)]
        fault::fire(fault::Point::Exit);
        value
    }));
    match outcome {
        Ok(value) => Some(value),
        Err(payload) => {
            // Dropping a panic payload can itself panic, which would abort
            // inside an `extern "C"` function. Leak it instead.
            std::mem::forget(payload);
            None
        }
    }
}

pub(crate) fn response_to_c(response: Response<'_>) -> SohResponse {
    let mut flags = 0;
    if response.show_candidates {
        flags |= SOH_RESPONSE_SHOW_CANDIDATES;
    }
    if response.reconverting {
        flags |= SOH_RESPONSE_RECONVERTING;
    }
    SohResponse {
        handled: u32::from(response.handled),
        state: decode::state_to_c(response.state),
        generation: response.generation,
        commit: SohStr::lend(response.commit),
        preedit: SohStr::lend(response.preedit),
        preedit_len_utf16: response.preedit_len_utf16,
        caret_utf16: response.caret_utf16,
        focus_start_utf16: response.focus_start_utf16,
        focus_len_utf16: response.focus_len_utf16,
        candidate_list_id: response.candidate_list_id,
        candidate_count: response.candidate_count,
        selected_index: response.selected_index,
        segment_count: response.segment_count,
        focused_segment: response.focused_segment,
        input_mode: decode::input_mode_to_c(response.input_mode),
        flags,
    }
}

pub(crate) fn candidate_to_c(candidate: CandidateView<'_>) -> SohCandidate {
    SohCandidate {
        id: candidate.id,
        text: SohStr::lend(candidate.text),
        reading: SohStr::lend(candidate.reading),
        source: decode::source_to_c(candidate.source),
        reserved: 0,
    }
}

pub(crate) fn segment_to_c(segment: SegmentView<'_>) -> SohSegment {
    SohSegment {
        text: SohStr::lend(segment.text),
        reading: SohStr::lend(segment.reading),
        start_utf16: segment.start_utf16,
        len_utf16: segment.len_utf16,
    }
}

/// Views text the caller passed as a pointer and a length. `None` when the
/// pointer is null although the length is not zero.
///
/// # Safety
/// When `len_bytes` is not zero, `ptr` must be null or valid for reading
/// `len_bytes` bytes for the lifetime `'a`.
pub(crate) unsafe fn borrowed_bytes<'a>(ptr: *const u8, len_bytes: usize) -> Option<&'a [u8]> {
    if len_bytes == 0 {
        Some(&[])
    } else if ptr.is_null() {
        None
    } else {
        // SAFETY: `ptr` is non-null and, per this function's contract, valid
        // for reading `len_bytes` bytes.
        Some(unsafe { core::slice::from_raw_parts(ptr, len_bytes) })
    }
}

/// Runs a mutating session call. Rejects a poisoned session, and poisons the
/// session when the call panics.
pub(crate) fn call_mut(
    handle: &mut SohSession,
    body: impl FnOnce(&mut Session) -> Result<SohResponse, i32>,
) -> (i32, SohResponse) {
    if handle.poisoned.get() {
        return (SOH_STATUS_POISONED, SohResponse::ZERO);
    }
    let session = &mut handle.session;
    match guarded(|| body(session)) {
        Some(Ok(response)) => (SOH_STATUS_OK, response),
        Some(Err(status)) => (status, SohResponse::ZERO),
        None => {
            handle.poisoned.set(true);
            (SOH_STATUS_PANIC, SohResponse::ZERO)
        }
    }
}

/// Runs a mutating session call that writes no output struct. Rejects a
/// poisoned session, and poisons the session when the call panics.
pub(crate) fn call_mut_status(
    handle: &mut SohSession,
    body: impl FnOnce(&mut Session) -> Result<(), i32>,
) -> i32 {
    if handle.poisoned.get() {
        return SOH_STATUS_POISONED;
    }
    let session = &mut handle.session;
    match guarded(|| body(session)) {
        Some(Ok(())) => SOH_STATUS_OK,
        Some(Err(status)) => status,
        None => {
            handle.poisoned.set(true);
            SOH_STATUS_PANIC
        }
    }
}

/// Runs a read-only session call with the same poison rules as [`call_mut`].
pub(crate) fn call_ref<T>(
    handle: &SohSession,
    zero: T,
    body: impl FnOnce(&Session) -> Result<T, i32>,
) -> (i32, T) {
    if handle.poisoned.get() {
        return (SOH_STATUS_POISONED, zero);
    }
    match guarded(|| body(&handle.session)) {
        Some(Ok(value)) => (SOH_STATUS_OK, value),
        Some(Err(status)) => (status, zero),
        None => {
            handle.poisoned.set(true);
            (SOH_STATUS_PANIC, zero)
        }
    }
}
