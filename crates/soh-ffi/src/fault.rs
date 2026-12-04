//! Test-only fault injection. This module is compiled only for `cargo test`
//! (`#[cfg(test)]`), so the product static library contains neither the hook
//! nor any symbol for it.

use std::cell::Cell;

/// Where inside a guarded call the injected panic happens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Point {
    /// Before the call does anything.
    Entry,
    /// After the call's work is done, so the session has already changed.
    Exit,
}

thread_local! {
    // Per thread: the test harness runs each test on its own thread.
    static ARMED: Cell<Option<Point>> = const { Cell::new(None) };
}

/// Makes the next guarded call on this thread panic at `point`.
pub(crate) fn arm(point: Point) {
    ARMED.with(|armed| armed.set(Some(point)));
}

pub(crate) fn fire(point: Point) {
    let hit = ARMED.with(|armed| {
        if armed.get() == Some(point) {
            armed.set(None);
            true
        } else {
            false
        }
    });
    if hit {
        panic!("injected test fault");
    }
}
