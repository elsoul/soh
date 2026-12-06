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
pub mod types;

#[cfg(test)]
mod fault;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use soh_core::dict::HEADER_BYTES;
use soh_core::learner::{HEADER_BYTES as LEARNER_HEADER_BYTES, MAX_LEARNER_FILE_BYTES};
use soh_core::{
    CandidateView, Dictionary, Engine, Image, LearnerError, PersonalLearner, Response, SegmentView,
    SentenceReranker, Session,
};

pub use types::*;

/// Opaque engine handle: one reference to the shared, immutable engine.
pub struct SohEngine {
    engine: Arc<Engine>,
}

/// Opaque language model handle: one reference to the shared, immutable local
/// small language model reranker.
pub struct SohLm {
    lm: Arc<soh_lm::SohLm>,
}

/// Opaque personal learning store handle: one reference to the shared,
/// thread-safe controllable on-device personal learner.
pub struct SohLearner {
    learner: Arc<PersonalLearner>,
}

/// Opaque session handle.
pub struct SohSession {
    session: Session,
    /// Set when a panic was caught during a call on this session. A `Cell`
    /// because the read-only functions take `const SohSession *` and must
    /// still be able to record a fault.
    poisoned: Cell<bool>,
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
fn silence_panic_output() {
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
fn guarded<T>(body: impl FnOnce() -> T) -> Option<T> {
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

fn response_to_c(response: Response<'_>) -> SohResponse {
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

fn candidate_to_c(candidate: CandidateView<'_>) -> SohCandidate {
    SohCandidate {
        id: candidate.id,
        text: SohStr::lend(candidate.text),
        reading: SohStr::lend(candidate.reading),
        source: decode::source_to_c(candidate.source),
        reserved: 0,
    }
}

fn segment_to_c(segment: SegmentView<'_>) -> SohSegment {
    SohSegment {
        text: SohStr::lend(segment.text),
        reading: SohStr::lend(segment.reading),
        start_utf16: segment.start_utf16,
        len_utf16: segment.len_utf16,
    }
}

/// Largest dictionary file read: 2 GiB. A larger file is refused before
/// anything is read.
const MAX_DICTIONARY_BYTES: u64 = 1 << 31;

/// Reads a compiled dictionary into memory and opens it. `None` when the
/// path cannot be opened read-only, is not a regular file, or does not hold
/// a dictionary this core reads.
///
/// The header is read and checked first, so a file of another kind is
/// refused without reading the rest of it. The content is read in one
/// allocation of the file's size; nothing is allocated per entry.
fn read_dictionary(path: &str) -> Option<Dictionary> {
    use std::io::Read;

    let mut file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    let size = metadata.len();
    if !metadata.is_file() || size < HEADER_BYTES as u64 || size > MAX_DICTIONARY_BYTES {
        return None;
    }
    let mut bytes: Vec<u8> = Vec::new();
    bytes.try_reserve_exact(usize::try_from(size).ok()?).ok()?;
    (&mut file)
        .take(HEADER_BYTES as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    if Dictionary::check_header(&bytes).ok()? != size {
        return None;
    }
    // One byte more than expected, so a file that grew is noticed by the
    // size check when the image is opened.
    (&mut file)
        .take(size - HEADER_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    Dictionary::from_image(Image::new(bytes)).ok()
}

/// Reads and validates a compiled `.sohlearn` personal learning file into
/// memory. Returns `None` on empty path, missing/non-regular file, oversized
/// file, I/O error, or format/checksum failure.
fn read_learner(path: &str) -> Option<PersonalLearner> {
    use std::io::Read;

    if path.is_empty() {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    let size = metadata.len();
    if !metadata.is_file()
        || size < LEARNER_HEADER_BYTES as u64
        || size > MAX_LEARNER_FILE_BYTES as u64
    {
        return None;
    }
    let mut bytes: Vec<u8> = Vec::new();
    bytes.try_reserve_exact(usize::try_from(size).ok()?).ok()?;
    (&mut file)
        .take(LEARNER_HEADER_BYTES as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    if PersonalLearner::check_header(&bytes).ok()? != size {
        return None;
    }
    (&mut file)
        .take(size - LEARNER_HEADER_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    PersonalLearner::from_bytes(&bytes).ok()
}

/// Atomically writes `learner` to `path` (creating missing parent directories
/// with `0700` and writing a unique sibling temporary file with `0600` +
/// `sync_all` before atomic `rename`).
fn save_learner_atomic(learner: &PersonalLearner, path: &str) -> Result<(), i32> {
    use std::io::Write;
    use std::path::Path;

    if path.is_empty() || path.ends_with(['/', '\\']) || path.contains('\0') {
        return Err(SOH_STATUS_STORAGE);
    }
    let target = Path::new(path);
    if target.is_dir() {
        return Err(SOH_STATUS_STORAGE);
    }
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(SOH_STATUS_STORAGE)?;
    let bytes = learner.to_bytes().map_err(|err| match err {
        LearnerError::LockPoisoned => SOH_STATUS_POISONED,
        _ => SOH_STATUS_STORAGE,
    })?;

    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            if !p.exists() {
                let mut builder = std::fs::DirBuilder::new();
                builder.recursive(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    builder.mode(0o700);
                }
                builder.create(p).map_err(|_| SOH_STATUS_STORAGE)?;
            }
            p
        }
        _ => Path::new("."),
    };

    let pid = std::process::id();
    let tag = (&bytes as *const Vec<u8>) as usize;
    let mut tmp_path = None;
    let mut tmp_file = None;
    for attempt in 0..64u32 {
        let candidate = parent.join(format!(".{file_name}.tmp.{pid}.{tag:x}.{attempt}"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                tmp_path = Some(candidate);
                tmp_file = Some(file);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return Err(SOH_STATUS_STORAGE),
        }
    }
    let (tmp_path, mut file) = match (tmp_path, tmp_file) {
        (Some(p), Some(f)) => (p, f),
        _ => return Err(SOH_STATUS_STORAGE),
    };

    let write_res: std::io::Result<()> = (|| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SOH_STATUS_STORAGE);
    }
    if std::fs::rename(&tmp_path, target).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SOH_STATUS_STORAGE);
    }
    #[cfg(unix)]
    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Views text the caller passed as a pointer and a length. `None` when the
/// pointer is null although the length is not zero.
///
/// # Safety
/// When `len_bytes` is not zero, `ptr` must be null or valid for reading
/// `len_bytes` bytes for the lifetime `'a`.
unsafe fn borrowed_bytes<'a>(ptr: *const u8, len_bytes: usize) -> Option<&'a [u8]> {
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
fn call_mut(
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
fn call_mut_status(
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
fn call_ref<T>(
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
