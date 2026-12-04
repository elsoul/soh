//! Product-configuration check that a panic prints nothing (contract
//! section 7: no text leaves session memory).
//!
//! This is a plain program (`harness = false` in Cargo.toml), not a libtest
//! binary, for two reasons: it links `soh-ffi` the way the static library is
//! built (without `cfg(test)`, so the silent panic hook is compiled in), and
//! that hook would also hide libtest's own failure messages. It reports with
//! `println!` and its exit code instead of assertions.
//!
//! It runs two child processes of itself and reads their stderr:
//! - control: no engine is created. Caught panics print their message, and
//!   the text the message quotes, through the default hook. This proves that
//!   the check would see a leak.
//! - after-engine: `soh_engine_new` is called first. The same panics must
//!   leave stderr completely empty.
//!
//! What this does not check: a panic raised inside a `soh_*` function. The
//! product library has no way to trigger one (the fault injection exists
//! only under `cfg(test)`), so the panics here are raised by this program.
//! They go through the same process-wide hook that a panic inside the
//! library would go through. All text is synthetic.

use std::process::{Command, ExitCode, Output, Stdio};
use std::ptr;

use soh_ffi::{
    soh_engine_free, soh_engine_new, soh_session_free, soh_session_handle_key, soh_session_new,
    SohEngine, SohKeyEvent, SohResponse, SohSession, SOH_ABI_VERSION, SOH_KEY_CHAR, SOH_KEY_SPACE,
    SOH_STATE_CONVERTING, SOH_STATUS_OK,
};

/// Set for the child processes; names what the child does.
const ROLE_VARIABLE: &str = "SOH_PANIC_OUTPUT_ROLE";
const ROLE_CONTROL: &str = "control";
const ROLE_AFTER_ENGINE: &str = "after-engine";

/// Synthetic text that the panics carry. It must never appear on stderr once
/// an engine exists.
const MARKER: &str = "SOH-SYNTHETIC-MARKER";

/// Printed on stdout by a child that got through every panic.
const CHILD_DONE: &str = "child: every panic was raised and caught";

/// The number of panics a child raises.
const EXPECTED_PANICS: usize = 4;

fn main() -> ExitCode {
    match std::env::var(ROLE_VARIABLE).ok().as_deref() {
        None => parent(),
        Some(ROLE_CONTROL) => child(false),
        Some(ROLE_AFTER_ENGINE) => child(true),
        Some(_) => {
            println!("child: unknown role");
            ExitCode::from(2)
        }
    }
}

// ---- Child -------------------------------------------------------------------

fn child(create_engine: bool) -> ExitCode {
    if create_engine {
        if let Err(step) = use_the_library() {
            println!("child: the library call failed at step {step}");
            return ExitCode::from(3);
        }
    }
    let caught = raise_and_catch_panics();
    if caught != EXPECTED_PANICS {
        println!("child: {caught} of {EXPECTED_PANICS} panics were raised and caught");
        return ExitCode::from(4);
    }
    println!("{CHILD_DONE}");
    ExitCode::SUCCESS
}

/// Creates two engines (the hook is installed once) and runs one conversion,
/// so the process has used the library the way a host does.
fn use_the_library() -> Result<(), u8> {
    let mut first: *mut SohEngine = ptr::null_mut();
    let mut second: *mut SohEngine = ptr::null_mut();
    let mut session: *mut SohSession = ptr::null_mut();
    // SAFETY: the out pointers are valid for writes; each handle is checked
    // before use and freed exactly once below.
    unsafe {
        if soh_engine_new(SOH_ABI_VERSION, &mut first) != SOH_STATUS_OK || first.is_null() {
            return Err(1);
        }
        if soh_engine_new(SOH_ABI_VERSION, &mut second) != SOH_STATUS_OK || second.is_null() {
            return Err(2);
        }
        if soh_session_new(first, &mut session) != SOH_STATUS_OK || session.is_null() {
            return Err(3);
        }
    }

    let mut response = SohResponse::ZERO;
    let keys = "kanji"
        .chars()
        .map(|c| (SOH_KEY_CHAR, c as u32))
        .chain([(SOH_KEY_SPACE, 0)]);
    for (kind, codepoint) in keys {
        let event = SohKeyEvent {
            kind,
            codepoint,
            modifiers: 0,
        };
        // SAFETY: live session, readable event, writable response.
        if unsafe { soh_session_handle_key(session, &event, &mut response) } != SOH_STATUS_OK {
            return Err(4);
        }
    }
    let converting = response.state == SOH_STATE_CONVERTING;

    // SAFETY: the three handles are live and freed exactly once.
    unsafe {
        soh_session_free(session);
        soh_engine_free(first);
        soh_engine_free(second);
    }
    if converting {
        Ok(())
    } else {
        Err(5)
    }
}

fn panic_with(text: &str) {
    panic!("{text}");
}

fn panic_with_payload(text: String) {
    std::panic::panic_any(text);
}

/// Raises panics whose message or payload contains [`MARKER`], and catches
/// each one. Returns how many were raised and caught.
fn raise_and_catch_panics() -> usize {
    let text = format!("かんじ{MARKER}");
    let mut caught = 0;

    // 1. Slicing inside a multi-byte character. The standard library's
    //    message for this quotes the string: the case that motivated the hook.
    let index = std::hint::black_box(1usize);
    if std::panic::catch_unwind(|| text[index..].len()).is_err() {
        caught += 1;
    }
    // 2. A message that is the text itself.
    if std::panic::catch_unwind(|| panic_with(&text)).is_err() {
        caught += 1;
    }
    // 3. A payload that is an owned string.
    if std::panic::catch_unwind(|| panic_with_payload(text.clone())).is_err() {
        caught += 1;
    }
    // 4. A panic on another thread: the hook is per process, not per thread.
    let moved = text.clone();
    if std::thread::spawn(move || panic_with(&moved))
        .join()
        .is_err()
    {
        caught += 1;
    }
    caught
}

// ---- Parent ------------------------------------------------------------------

fn run_child(role: &str) -> Result<Output, String> {
    let program = std::env::current_exe().map_err(|error| format!("current_exe: {error}"))?;
    Command::new(program)
        .env(ROLE_VARIABLE, role)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("could not start the {role} child: {error}"))
}

fn finished(output: &Output) -> bool {
    output.status.success() && String::from_utf8_lossy(&output.stdout).contains(CHILD_DONE)
}

fn parent() -> ExitCode {
    let mut failures: Vec<String> = Vec::new();

    match run_child(ROLE_CONTROL) {
        Ok(output) => {
            let leaked = String::from_utf8_lossy(&output.stderr).contains(MARKER);
            println!(
                "panic_output: control (no engine): {} bytes on stderr, marker present: {leaked}",
                output.stderr.len()
            );
            if !finished(&output) {
                failures.push(format!(
                    "the control child did not finish (exit code {:?})",
                    output.status.code()
                ));
            }
            if !leaked {
                failures.push(
                    "control: the default hook printed no panic text, so this check cannot see a leak"
                        .to_owned(),
                );
            }
        }
        Err(error) => failures.push(error),
    }

    match run_child(ROLE_AFTER_ENGINE) {
        Ok(output) => {
            println!(
                "panic_output: after soh_engine_new: {} bytes on stderr",
                output.stderr.len()
            );
            if !finished(&output) {
                failures.push(format!(
                    "the after-engine child did not finish (exit code {:?})",
                    output.status.code()
                ));
            }
            if !output.stderr.is_empty() {
                failures.push(format!(
                    "after soh_engine_new a panic wrote {} bytes to stderr; it must write nothing",
                    output.stderr.len()
                ));
            }
        }
        Err(error) => failures.push(error),
    }

    if failures.is_empty() {
        println!("panic_output: ok");
        ExitCode::SUCCESS
    } else {
        for failure in &failures {
            println!("panic_output: FAILED: {failure}");
        }
        ExitCode::FAILURE
    }
}
