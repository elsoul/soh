//! On-device language model handle lifecycle and session attachment C entry points.

use std::sync::Arc;

use soh_core::SentenceReranker;

#[cfg(not(test))]
use crate::silence_panic_output;
use crate::{
    borrowed_bytes, call_mut_status, guarded, SohLm, SohSession, SohStr, SOH_ABI_VERSION,
    SOH_STATUS_ABI_MISMATCH, SOH_STATUS_INVALID_ARGUMENT, SOH_STATUS_MODEL, SOH_STATUS_OK,
    SOH_STATUS_PANIC,
};

/// Opens a compiled local small language model file (`.sohlm`) read-only.
///
/// Validation order (contract section 6): `out_lm` null -> `path` null with
/// non-zero length -> `abi_version` -> UTF-8 path -> file open & format /
/// checksum check (`SOH_STATUS_MODEL`). Writes `NULL` to `*out_lm` on every
/// non-`OK` status.
///
/// # Safety
/// `path` must be null or valid for reading `path_len_bytes` bytes.
/// `out_lm` must be null or valid for writing one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_lm_open(
    abi_version: u32,
    path: *const u8,
    path_len_bytes: usize,
    out_lm: *mut *mut SohLm,
) -> i32 {
    if out_lm.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: per this function's contract, `path` is null or valid for
    // reading `path_len_bytes` bytes; the slice is used only in this call.
    let path = unsafe { borrowed_bytes(path, path_len_bytes) };
    let (status, lm) = match path {
        None => (SOH_STATUS_INVALID_ARGUMENT, core::ptr::null_mut()),
        Some(_) if abi_version != SOH_ABI_VERSION => {
            (SOH_STATUS_ABI_MISMATCH, core::ptr::null_mut())
        }
        Some(path) => match core::str::from_utf8(path) {
            Err(_) => (SOH_STATUS_INVALID_ARGUMENT, core::ptr::null_mut()),
            Ok(path) => match guarded(|| {
                // Install the silent panic hook if the host opens the LM
                // before creating its first engine.
                #[cfg(not(test))]
                silence_panic_output();
                if path.is_empty() {
                    return None;
                }
                soh_lm::SohLm::open(path)
                    .ok()
                    .map(|lm| Box::into_raw(Box::new(SohLm { lm: Arc::new(lm) })))
            }) {
                Some(Some(lm)) => (SOH_STATUS_OK, lm),
                Some(None) => (SOH_STATUS_MODEL, core::ptr::null_mut()),
                None => (SOH_STATUS_PANIC, core::ptr::null_mut()),
            },
        },
    };
    // SAFETY: `out_lm` is non-null and, per this function's contract, valid
    // for writing one pointer.
    unsafe { out_lm.write(lm) };
    status
}

/// Writes the short ASCII label identifying the loaded language model to
/// `*out`. Owned by `lm` and valid until `soh_lm_free`.
///
/// # Safety
/// `lm` must be null or a live `SohLm`. `out` must be null or valid for
/// writing a `SohStr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_lm_label(lm: *const SohLm, out: *mut SohStr) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, label) = if lm.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohStr::EMPTY)
    } else {
        // SAFETY: `lm` is non-null and, per the contract, points to a live
        // immutable `SohLm`. Only shared access is taken.
        let lm = unsafe { &*lm };
        match guarded(|| SohStr::lend(lm.lm.label())) {
            Some(label) => (SOH_STATUS_OK, label),
            None => (SOH_STATUS_PANIC, SohStr::EMPTY),
        }
    };
    // SAFETY: `out` is non-null and, per this function's contract, valid for
    // writing a `SohStr`.
    unsafe { out.write(label) };
    status
}

/// Releases the host's reference to `lm`. Null is allowed. Sessions that have
/// `lm` attached keep what they need alive.
///
/// # Safety
/// `lm` must be null or a pointer returned by `soh_lm_open` that has not been
/// freed, and no other thread may be using it in a call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_lm_free(lm: *mut SohLm) {
    if lm.is_null() {
        return;
    }
    // SAFETY: per the contract, `lm` came from `Box::into_raw` in
    // `soh_lm_open` and is freed exactly once.
    let _ = guarded(|| drop(unsafe { Box::from_raw(lm) }));
}

/// Attaches an immutable language model `lm` to `session`, or detaches any
/// attached model when `lm` is NULL. Used only on subsequent conversions when
/// `SOH_FEATURE_LM_RERANK` is enabled. Never changes an open candidate list
/// while converting.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `lm` must be null or a live `SohLm`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_set_lm(session: *mut SohSession, lm: *const SohLm) -> i32 {
    if session.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: `session` is non-null and, per the contract, a live session
    // that no other call is using, so the access is exclusive.
    let handle = unsafe { &mut *session };
    call_mut_status(handle, |session| {
        if lm.is_null() {
            session.set_lm(None);
        } else {
            // SAFETY: `lm` is non-null and, per the contract, points to a live
            // immutable `SohLm`. Cloning the `Arc` keeps the model alive even
            // if the host calls `soh_lm_free` afterwards.
            let cloned = Arc::clone(&unsafe { &*lm }.lm);
            let model: Arc<dyn SentenceReranker> = cloned;
            session.set_lm(Some(model));
        }
        Ok(())
    })
}
