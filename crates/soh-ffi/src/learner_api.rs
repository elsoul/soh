//! Controllable on-device personal learning store C entry points (`soh_learner_*`,
//! `soh_session_set_learner`).

use std::sync::Arc;

use soh_core::PersonalLearner;

use crate::learner_io::{read_learner, save_learner_atomic};
#[cfg(not(test))]
use crate::silence_panic_output;
use crate::{
    borrowed_bytes, call_mut_status, guarded, SohLearner, SohLearnerStats, SohSession,
    SOH_ABI_VERSION, SOH_STATUS_ABI_MISMATCH, SOH_STATUS_INVALID_ARGUMENT, SOH_STATUS_OK,
    SOH_STATUS_PANIC, SOH_STATUS_POISONED, SOH_STATUS_STORAGE,
};

/// Creates an empty in-memory personal learning store. Performs no file I/O.
///
/// # Safety
/// `out_learner` must be null or valid for writing one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_new(
    abi_version: u32,
    out_learner: *mut *mut SohLearner,
) -> i32 {
    if out_learner.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, learner) = if abi_version != SOH_ABI_VERSION {
        (SOH_STATUS_ABI_MISMATCH, core::ptr::null_mut())
    } else {
        match guarded(|| {
            #[cfg(not(test))]
            silence_panic_output();
            Box::into_raw(Box::new(SohLearner {
                learner: Arc::new(PersonalLearner::new()),
            }))
        }) {
            Some(ptr) => (SOH_STATUS_OK, ptr),
            None => (SOH_STATUS_PANIC, core::ptr::null_mut()),
        }
    };
    // SAFETY: `out_learner` is non-null and, per this function's contract,
    // valid for writing one pointer.
    unsafe { out_learner.write(learner) };
    status
}

/// Opens and validates a `.sohlearn` personal learning file read-only.
///
/// Validation order (contract section 6): `out_learner` null -> `path` null
/// with non-zero length -> `abi_version` -> UTF-8 path -> file open & format /
/// checksum validation (`SOH_STATUS_STORAGE`).
///
/// # Safety
/// `path` must be null or valid for reading `path_len_bytes` bytes.
/// `out_learner` must be null or valid for writing one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_open_file(
    abi_version: u32,
    path: *const u8,
    path_len_bytes: usize,
    out_learner: *mut *mut SohLearner,
) -> i32 {
    if out_learner.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: per this function's contract, `path` is null or valid for
    // reading `path_len_bytes` bytes; the slice is used only in this call.
    let path = unsafe { borrowed_bytes(path, path_len_bytes) };
    let (status, learner) = match path {
        None => (SOH_STATUS_INVALID_ARGUMENT, core::ptr::null_mut()),
        Some(_) if abi_version != SOH_ABI_VERSION => {
            (SOH_STATUS_ABI_MISMATCH, core::ptr::null_mut())
        }
        Some(path) => match core::str::from_utf8(path) {
            Err(_) => (SOH_STATUS_INVALID_ARGUMENT, core::ptr::null_mut()),
            Ok(path) => match guarded(|| {
                #[cfg(not(test))]
                silence_panic_output();
                read_learner(path).map(|learner| {
                    Box::into_raw(Box::new(SohLearner {
                        learner: Arc::new(learner),
                    }))
                })
            }) {
                Some(Some(ptr)) => (SOH_STATUS_OK, ptr),
                Some(None) => (SOH_STATUS_STORAGE, core::ptr::null_mut()),
                None => (SOH_STATUS_PANIC, core::ptr::null_mut()),
            },
        },
    };
    // SAFETY: `out_learner` is non-null and, per this function's contract,
    // valid for writing one pointer.
    unsafe { out_learner.write(learner) };
    status
}

/// Atomically saves `learner` to `path` (`0700` parent directories, `0600`
/// target file on Unix).
///
/// # Safety
/// `learner` must be null or a live `SohLearner`.
/// `path` must be null or valid for reading `path_len_bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_save_file(
    learner: *const SohLearner,
    path: *const u8,
    path_len_bytes: usize,
) -> i32 {
    if learner.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: per this function's contract, `path` is null or valid for
    // reading `path_len_bytes` bytes; the slice is used only in this call.
    let Some(bytes) = (unsafe { borrowed_bytes(path, path_len_bytes) }) else {
        return SOH_STATUS_INVALID_ARGUMENT;
    };
    let Ok(path) = core::str::from_utf8(bytes) else {
        return SOH_STATUS_INVALID_ARGUMENT;
    };
    // SAFETY: `learner` is non-null and, per the contract, points to a live
    // thread-safe `SohLearner`.
    let handle = unsafe { &*learner };
    match guarded(|| save_learner_atomic(&handle.learner, path)) {
        Some(Ok(())) => SOH_STATUS_OK,
        Some(Err(status)) => status,
        None => SOH_STATUS_PANIC,
    }
}

/// Deletes a personal learning file at `path`. Returns `SOH_STATUS_OK` when
/// the file does not exist, or `SOH_STATUS_STORAGE` on I/O errors.
///
/// # Safety
/// `path` must be null or valid for reading `path_len_bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_delete_file(path: *const u8, path_len_bytes: usize) -> i32 {
    // SAFETY: per this function's contract, `path` is null or valid for
    // reading `path_len_bytes` bytes; the slice is used only in this call.
    let Some(bytes) = (unsafe { borrowed_bytes(path, path_len_bytes) }) else {
        return SOH_STATUS_INVALID_ARGUMENT;
    };
    let Ok(path) = core::str::from_utf8(bytes) else {
        return SOH_STATUS_INVALID_ARGUMENT;
    };
    match guarded(|| {
        #[cfg(not(test))]
        silence_panic_output();
        if path.is_empty() || path.contains('\0') {
            return Err(SOH_STATUS_STORAGE);
        }
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(_) => Err(SOH_STATUS_STORAGE),
        }
    }) {
        Some(Ok(())) => SOH_STATUS_OK,
        Some(Err(status)) => status,
        None => SOH_STATUS_PANIC,
    }
}

/// Releases the host's reference to `learner`. Null is allowed. Sessions that
/// have `learner` attached keep what they need alive.
///
/// # Safety
/// `learner` must be null or a pointer returned by `soh_learner_new` or
/// `soh_learner_open_file` that has not been freed, and no other thread may
/// be using this handle in a call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_free(learner: *mut SohLearner) {
    if learner.is_null() {
        return;
    }
    // SAFETY: per the contract, `learner` came from `Box::into_raw` and is
    // freed exactly once.
    let _ = guarded(|| drop(unsafe { Box::from_raw(learner) }));
}

/// Attaches a shared `SohLearner` to `session`, or detaches when `learner` is
/// NULL. Never changes an open candidate list while converting.
///
/// # Safety
/// `session` must be null or a live session with no other call in progress.
/// `learner` must be null or a live `SohLearner`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_session_set_learner(
    session: *mut SohSession,
    learner: *mut SohLearner,
) -> i32 {
    if session.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: `session` is non-null and, per the contract, a live session
    // that no other call is using, so the access is exclusive.
    let handle = unsafe { &mut *session };
    call_mut_status(handle, |session| {
        if learner.is_null() {
            session.set_learner(None);
        } else {
            // SAFETY: `learner` is non-null and, per the contract, points to a
            // live thread-safe `SohLearner`. Cloning the `Arc` keeps it alive
            // even after `soh_learner_free`.
            let cloned = Arc::clone(&unsafe { &*learner }.learner);
            session.set_learner(Some(cloned));
        }
        Ok(())
    })
}

/// Undoes the most recently recorded learning event in `learner`. Writes `1`
/// to `*out_removed` if an entry was reverted, `0` otherwise.
///
/// # Safety
/// `learner` must be null or a live `SohLearner`.
/// `out_removed` must be null or valid for writing a `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_forget_last(
    learner: *mut SohLearner,
    out_removed: *mut u32,
) -> i32 {
    if out_removed.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, removed) = if learner.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, 0u32)
    } else {
        // SAFETY: `learner` is non-null and, per the contract, points to a live
        // thread-safe `SohLearner`.
        let handle = unsafe { &*learner };
        match guarded(|| handle.learner.forget_last()) {
            Some(Ok(reverted)) => (SOH_STATUS_OK, u32::from(reverted)),
            Some(Err(_)) => (SOH_STATUS_POISONED, 0),
            None => (SOH_STATUS_PANIC, 0),
        }
    };
    // SAFETY: `out_removed` is non-null and, per the contract, valid for
    // writing a `u32`.
    unsafe { out_removed.write(removed) };
    status
}

/// Removes all learned unigram and context-pair entries matching `reading`,
/// writing the number of removed entries to `*out_removed`.
///
/// # Safety
/// `learner` must be null or a live `SohLearner`.
/// `reading` must be null or valid for reading `reading_len_bytes` bytes.
/// `out_removed` must be null or valid for writing a `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_forget_reading(
    learner: *mut SohLearner,
    reading: *const u8,
    reading_len_bytes: usize,
    out_removed: *mut u32,
) -> i32 {
    if out_removed.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: per this function's contract, `reading` is null or valid for
    // reading `reading_len_bytes` bytes; the slice is used only in this call.
    let reading = unsafe { borrowed_bytes(reading, reading_len_bytes) };
    let (status, removed) = match (learner.is_null(), reading) {
        (true, _) | (_, None) => (SOH_STATUS_INVALID_ARGUMENT, 0u32),
        (false, Some(bytes)) => match core::str::from_utf8(bytes) {
            Err(_) => (SOH_STATUS_INVALID_ARGUMENT, 0u32),
            Ok(reading) => {
                // SAFETY: `learner` is non-null and, per the contract, points
                // to a live thread-safe `SohLearner`.
                let handle = unsafe { &*learner };
                match guarded(|| handle.learner.forget_reading(reading)) {
                    Some(Ok(count)) => (SOH_STATUS_OK, count),
                    Some(Err(_)) => (SOH_STATUS_POISONED, 0),
                    None => (SOH_STATUS_PANIC, 0),
                }
            }
        },
    };
    // SAFETY: `out_removed` is non-null and, per the contract, valid for
    // writing a `u32`.
    unsafe { out_removed.write(removed) };
    status
}

/// Clears every learned entry and undo event in `learner`.
///
/// # Safety
/// `learner` must be null or a live `SohLearner`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_clear(learner: *mut SohLearner) -> i32 {
    if learner.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: `learner` is non-null and, per the contract, points to a live
    // thread-safe `SohLearner`.
    let handle = unsafe { &*learner };
    match guarded(|| handle.learner.clear()) {
        Some(Ok(())) => SOH_STATUS_OK,
        Some(Err(_)) => SOH_STATUS_POISONED,
        None => SOH_STATUS_PANIC,
    }
}

/// Writes non-text counts and mutation revision of `learner` to `*out`.
///
/// # Safety
/// `learner` must be null or a live `SohLearner`.
/// `out` must be null or valid for writing a `SohLearnerStats`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_learner_stats(
    learner: *const SohLearner,
    out: *mut SohLearnerStats,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, stats) = if learner.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohLearnerStats::ZERO)
    } else {
        // SAFETY: `learner` is non-null and, per the contract, points to a live
        // thread-safe `SohLearner`.
        let handle = unsafe { &*learner };
        match guarded(|| handle.learner.stats()) {
            Some(Ok(s)) => (
                SOH_STATUS_OK,
                SohLearnerStats {
                    unigram_count: s.unigram_count,
                    pair_count: s.pair_count,
                    revision: s.revision,
                },
            ),
            Some(Err(_)) => (SOH_STATUS_POISONED, SohLearnerStats::ZERO),
            None => (SOH_STATUS_PANIC, SohLearnerStats::ZERO),
        }
    };
    // SAFETY: `out` is non-null and, per the contract, valid for writing a
    // `SohLearnerStats`.
    unsafe { out.write(stats) };
    status
}
