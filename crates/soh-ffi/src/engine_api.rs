//! Engine lifecycle and ABI version C entry points (`soh_abi_version`, `soh_engine_*`).

use std::sync::Arc;

use soh_core::{Dictionary, Engine};

#[cfg(not(test))]
use crate::silence_panic_output;
use crate::{borrowed_bytes, guarded, SohEngine, SohStr};
use crate::{
    SOH_ABI_VERSION, SOH_STATUS_ABI_MISMATCH, SOH_STATUS_DICTIONARY, SOH_STATUS_INVALID_ARGUMENT,
    SOH_STATUS_OK, SOH_STATUS_PANIC,
};

/// Maps (or falls back to reading) a compiled dictionary read-only and opens it.
/// `None` when the path cannot be opened read-only, is not a regular file, or
/// does not hold a dictionary this core reads.
///
/// The header is read and checked first on the stack, so a file of another kind
/// is refused without mapping or allocating the rest of it. Regular files on
/// 64-bit macOS, Linux, and Windows are mapped `PROT_READ` / `PAGE_READONLY`
/// (`0` bytes of process Dirty RAM); nothing is allocated per entry.
fn read_dictionary(path: &str) -> Option<Dictionary> {
    soh_lm::open_dictionary_readonly(path).map(|(dict, _)| dict)
}

/// Returns `SOH_ABI_VERSION` of the linked core. Never fails.
#[unsafe(no_mangle)]
pub extern "C" fn soh_abi_version() -> u32 {
    guarded(|| SOH_ABI_VERSION).unwrap_or(SOH_ABI_VERSION)
}

/// Wraps a new engine in a handle. The first call also makes Rust panics
/// silent for the whole process; see `silence_panic_output`.
fn engine_handle(build: impl FnOnce() -> Option<Engine>) -> (i32, *mut SohEngine) {
    match guarded(|| {
        // Before any session can exist, and so before any text can be part
        // of a panic message.
        #[cfg(not(test))]
        silence_panic_output();
        build().map(|engine| {
            Box::into_raw(Box::new(SohEngine {
                engine: Arc::new(engine),
            }))
        })
    }) {
        Some(Some(engine)) => (SOH_STATUS_OK, engine),
        Some(None) => (SOH_STATUS_DICTIONARY, core::ptr::null_mut()),
        None => (SOH_STATUS_PANIC, core::ptr::null_mut()),
    }
}

/// Creates an engine on the built-in synthetic dictionary. No file or
/// network I/O: the dictionary source is compiled into the library.
///
/// # Safety
/// `out_engine` must be null or valid for writing one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_engine_new(abi_version: u32, out_engine: *mut *mut SohEngine) -> i32 {
    if out_engine.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, engine) = if abi_version != SOH_ABI_VERSION {
        (SOH_STATUS_ABI_MISMATCH, core::ptr::null_mut())
    } else {
        engine_handle(|| Some(Engine::new()))
    };
    // SAFETY: `out_engine` is non-null and, per this function's contract,
    // valid for writing one pointer.
    unsafe { out_engine.write(engine) };
    status
}

/// Creates an engine from a compiled dictionary file. The only function that
/// touches the file system: it opens that one file read-only, reads it into
/// memory, and writes nowhere.
///
/// `SOH_STATUS_INVALID_ARGUMENT` for a null pointer or a path that is not
/// UTF-8; `SOH_STATUS_DICTIONARY` when the file cannot be opened or is not a
/// dictionary of the format version this core reads.
///
/// # Safety
/// `path` must be null or valid for reading `path_len_bytes` bytes.
/// `out_engine` must be null or valid for writing one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_engine_new_with_dictionary(
    abi_version: u32,
    path: *const u8,
    path_len_bytes: usize,
    out_engine: *mut *mut SohEngine,
) -> i32 {
    if out_engine.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: per this function's contract, `path` is null or valid for
    // reading `path_len_bytes` bytes; the slice is used only in this call.
    let path = unsafe { borrowed_bytes(path, path_len_bytes) };
    let (status, engine) = match path {
        None => (SOH_STATUS_INVALID_ARGUMENT, core::ptr::null_mut()),
        Some(_) if abi_version != SOH_ABI_VERSION => {
            (SOH_STATUS_ABI_MISMATCH, core::ptr::null_mut())
        }
        Some(path) => match core::str::from_utf8(path) {
            Err(_) => (SOH_STATUS_INVALID_ARGUMENT, core::ptr::null_mut()),
            Ok(path) => engine_handle(|| read_dictionary(path).map(Engine::with_dictionary)),
        },
    };
    // SAFETY: `out_engine` is non-null and, per this function's contract,
    // valid for writing one pointer.
    unsafe { out_engine.write(engine) };
    status
}

/// Writes the short name of the engine's dictionary to `*out`. The text is
/// owned by the engine and stays valid until `soh_engine_free`.
///
/// # Safety
/// `engine` must be null or a live engine. `out` must be null or valid for
/// writing a `SohStr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_engine_dictionary_label(
    engine: *const SohEngine,
    out: *mut SohStr,
) -> i32 {
    if out.is_null() {
        return SOH_STATUS_INVALID_ARGUMENT;
    }
    let (status, label) = if engine.is_null() {
        (SOH_STATUS_INVALID_ARGUMENT, SohStr::EMPTY)
    } else {
        // SAFETY: `engine` is non-null and, per the contract, points to a
        // live `SohEngine`. Only shared access is taken.
        let engine = unsafe { &*engine };
        match guarded(|| SohStr::lend(engine.engine.dictionary_label())) {
            Some(label) => (SOH_STATUS_OK, label),
            None => (SOH_STATUS_PANIC, SohStr::EMPTY),
        }
    };
    // SAFETY: `out` is non-null and, per this function's contract, valid for
    // writing a `SohStr`.
    unsafe { out.write(label) };
    status
}

/// Releases the host's reference to the engine. Null is allowed. Sessions
/// created from the engine stay valid.
///
/// # Safety
/// `engine` must be null or a pointer returned by `soh_engine_new` or
/// `soh_engine_new_with_dictionary` that has not been freed, and no other
/// thread may be using it in a call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn soh_engine_free(engine: *mut SohEngine) {
    if engine.is_null() {
        return;
    }
    // SAFETY: per the contract, `engine` came from `Box::into_raw` in
    // `engine_handle` and is freed exactly once.
    let _ = guarded(|| drop(unsafe { Box::from_raw(engine) }));
}
