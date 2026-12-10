//! Lightweight, zero-dependency persistent worker pool for parallel quantized
//! matrix projections and `lm_head` sweeps on Apple Silicon (`VECLIB_MAXIMUM_THREADS=1`
//! + `QOS_CLASS_USER_INTERACTIVE` P-core scheduling) and non-macOS `--no-cblas` builds.
//!
//! Design invariants:
//! - Zero external crate dependencies (`std` only).
//! - Created once in [`crate::SohLm::from_bytes`] for real-sized models
//!   (`n_embd >= 256`); scoring itself never spawns threads.
//! - Workers sleep on a `Condvar` when idle (`0%` idle CPU, zero spin-lock
//!   contention under heavy host load).
//! - Every worker owns its own reusable [`WorkerScratch`] tile buffers on its
//!   thread stack (zero cross-thread buffer sharing or per-call allocation).
//! - [`LmPool::execute`] uses a stack-bound [`JoinGuard`] so all workers finish
//!   before the closure borrows can return or unwind, and [`Drop`] cleanly
//!   joins every worker thread when [`crate::SohLm`] is freed.

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut core::ffi::c_void;
    fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
}

/// Elevates the current thread to interactive priority once per thread:
/// - On macOS, requests `QOS_CLASS_USER_INTERACTIVE` (`0x21`) so Apple Silicon
///   schedules LM workers on Performance (P) cores instead of Efficiency (E) cores.
/// - On Windows, requests `THREAD_PRIORITY_ABOVE_NORMAL` (`1`) so hybrid x86/ARM
///   schedulers keep interactive IME scoring off EcoQoS / background throttling.
#[inline]
fn ensure_interactive_thread_qos() {
    #[cfg(target_os = "macos")]
    {
        thread_local! {
            static PINNED: Cell<bool> = const { Cell::new(false) };
        }
        PINNED.with(|p| {
            if !p.get() {
                // SAFETY: `pthread_set_qos_class_self_np` is a standard Darwin
                // `libSystem` thread-local call (available since macOS 10.10)
                // taking `QOS_CLASS_USER_INTERACTIVE = 0x21` and priority `0`.
                unsafe {
                    let _ = pthread_set_qos_class_self_np(0x21, 0);
                }
                p.set(true);
            }
        });
    }
    #[cfg(target_os = "windows")]
    {
        thread_local! {
            static PINNED: Cell<bool> = const { Cell::new(false) };
        }
        PINNED.with(|p| {
            if !p.get() {
                // SAFETY: `GetCurrentThread` returns a pseudo-handle to the
                // calling thread, and `SetThreadPriority(..., 1)`
                // (`THREAD_PRIORITY_ABOVE_NORMAL`) is safe on any Win32 thread.
                unsafe {
                    let _ = SetThreadPriority(GetCurrentThread(), 1);
                }
                p.set(true);
            }
        });
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = Cell::new(false);
    }
}

/// Maximum cached capacity per per-worker tile scratch vector.
const MAX_WORKER_TILE_FLOATS: usize = 1024 * 1024 + 65_536;

/// Reusable per-thread tile buffers owned privately by each worker thread (and
/// by the caller thread for task 0). Never holds user text.
#[derive(Default)]
pub(crate) struct WorkerScratch {
    pub w_tile: Vec<f32>,
    pub y_tile: Vec<f32>,
}

impl WorkerScratch {
    pub(crate) fn shrink_if_oversized(&mut self) {
        if self.w_tile.capacity() > MAX_WORKER_TILE_FLOATS {
            self.w_tile.clear();
            self.w_tile.shrink_to(MAX_WORKER_TILE_FLOATS);
        }
        if self.y_tile.capacity() > MAX_WORKER_TILE_FLOATS {
            self.y_tile.clear();
            self.y_tile.shrink_to(MAX_WORKER_TILE_FLOATS);
        }
    }
}

#[derive(Clone, Copy)]
struct RawJob {
    data: *const (),
    call: unsafe fn(*const (), usize, &mut WorkerScratch),
}

// SAFETY: `RawJob` is only constructed from `&F` where `F: Fn(usize, &mut WorkerScratch) + Sync`
// and is strictly scoped by `JoinGuard` inside `LmPool::execute` so no worker
// can dereference `data` after `execute` returns or unwinds.
unsafe impl Send for RawJob {}

struct PoolState {
    generation: u64,
    active_workers: usize,
    done_count: usize,
    panicked: bool,
    shutdown: bool,
    job: Option<RawJob>,
}

struct SharedPool {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_unpoisoned<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match cv.wait(g) {
        Ok(next) => next,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Persistent bounded thread pool owned by one [`crate::SohLm`] instance.
pub(crate) struct LmPool {
    shared: Arc<SharedPool>,
    workers: Vec<JoinHandle<()>>,
}

impl LmPool {
    /// Creates a pool with `total_threads` total participants (`1` caller +
    /// `total_threads.saturating_sub(1)` persistent background workers).
    /// Passing `0` or `1` spawns zero background threads.
    pub(crate) fn new(total_threads: usize) -> LmPool {
        let shared = Arc::new(SharedPool {
            state: Mutex::new(PoolState {
                generation: 0,
                active_workers: 0,
                done_count: 0,
                panicked: false,
                shutdown: false,
                job: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let bg_count = total_threads.saturating_sub(1);
        let mut workers = Vec::with_capacity(bg_count);
        for worker_idx in 0..bg_count {
            let shared_clone = Arc::clone(&shared);
            let builder = thread::Builder::new().name(format!("soh-lm-{worker_idx}"));
            match builder.spawn(move || worker_loop(worker_idx, shared_clone)) {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        LmPool { shared, workers }
    }

    /// Creates a single-threaded no-op pool (zero background threads).
    #[cfg(test)]
    pub(crate) fn single_threaded() -> LmPool {
        LmPool::new(1)
    }

    /// Total number of execution threads (`1` caller + background workers).
    #[inline]
    pub(crate) fn total_threads(&self) -> usize {
        1 + self.workers.len()
    }

    /// Executes `f(task_idx, scratch)` for every `task_idx in 0..total_tasks`,
    /// running task `0` (and any overflow tasks) on the calling thread and
    /// tasks `1..` in parallel across the persistent worker threads.
    pub(crate) fn execute<F>(
        &mut self,
        total_tasks: usize,
        caller_scratch: &mut WorkerScratch,
        f: F,
    ) where
        F: Fn(usize, &mut WorkerScratch) + Sync,
    {
        if total_tasks == 0 {
            return;
        }
        ensure_interactive_thread_qos();
        if total_tasks == 1 || self.workers.is_empty() {
            for task_idx in 0..total_tasks {
                f(task_idx, caller_scratch);
            }
            return;
        }

        unsafe fn invoke<F>(data: *const (), task_idx: usize, scratch: &mut WorkerScratch)
        where
            F: Fn(usize, &mut WorkerScratch) + Sync,
        {
            // SAFETY: `data` points to `f: F` on the caller's stack in
            // `LmPool::execute`, kept alive until `JoinGuard` observes every
            // worker's completion.
            let func = unsafe { &*data.cast::<F>() };
            func(task_idx, scratch);
        }

        let active_workers = (total_tasks - 1).min(self.workers.len());
        {
            let mut st = lock_unpoisoned(&self.shared.state);
            st.job = Some(RawJob {
                data: (&f as *const F).cast::<()>(),
                call: invoke::<F>,
            });
            st.active_workers = active_workers;
            st.done_count = 0;
            st.panicked = false;
            st.generation = st.generation.wrapping_add(1);
            self.shared.work_cv.notify_all();
        }

        // Stack-bound guard ensures workers always finish before `&f` leaves
        // scope, even if `f(0, ...)` unwinds.
        let guard = JoinGuard {
            shared: &self.shared,
            active_workers,
            finished: false,
        };

        f(0, caller_scratch);
        for extra_task in (active_workers + 1)..total_tasks {
            f(extra_task, caller_scratch);
        }

        let worker_panicked = guard.finish();
        if worker_panicked {
            panic!("soh-lm worker thread panicked");
        }
    }
}

struct JoinGuard<'a> {
    shared: &'a SharedPool,
    active_workers: usize,
    finished: bool,
}

impl JoinGuard<'_> {
    fn wait_and_clear(&mut self) -> bool {
        if self.finished {
            return false;
        }
        let mut st = lock_unpoisoned(&self.shared.state);
        while st.done_count < self.active_workers {
            st = wait_unpoisoned(&self.shared.done_cv, st);
        }
        let panicked = st.panicked;
        st.job = None;
        st.active_workers = 0;
        self.finished = true;
        panicked
    }

    fn finish(mut self) -> bool {
        self.wait_and_clear()
    }
}

impl Drop for JoinGuard<'_> {
    fn drop(&mut self) {
        let _ = self.wait_and_clear();
    }
}

impl Drop for LmPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let mut st = lock_unpoisoned(&self.shared.state);
            st.shutdown = true;
            st.job = None;
            st.active_workers = 0;
            self.shared.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(worker_idx: usize, shared: Arc<SharedPool>) {
    ensure_interactive_thread_qos();
    let mut local_scratch = WorkerScratch::default();
    let mut seen_gen = 0u64;
    loop {
        let (job, active_workers) = {
            let mut st = lock_unpoisoned(&shared.state);
            while !st.shutdown && st.generation == seen_gen {
                st = wait_unpoisoned(&shared.work_cv, st);
            }
            if st.shutdown {
                break;
            }
            seen_gen = st.generation;
            (st.job, st.active_workers)
        };

        if worker_idx < active_workers {
            let mut did_panic = false;
            if let Some(job) = job {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: `JoinGuard` in `LmPool::execute` waits until
                    // `done_count == active_workers` before returning or
                    // unwinding, so `job.data` is valid throughout this call.
                    unsafe {
                        (job.call)(job.data, worker_idx + 1, &mut local_scratch);
                    }
                }));
                if res.is_err() {
                    did_panic = true;
                }
                local_scratch.shrink_if_oversized();
            }
            let mut st = lock_unpoisoned(&shared.state);
            if did_panic {
                st.panicked = true;
            }
            st.done_count += 1;
            if st.done_count == st.active_workers {
                shared.done_cv.notify_one();
            }
        }
    }
}

/// Selects the bounded worker count for a model of width `n_embd`.
///
/// - For small synthetic test models (`n_embd < 256`), always returns `1`.
/// - On optional `--features cblas` (`OpenBLAS`), returns `1` because OpenBLAS
///   manages its own worker pool.
/// - Respects optional `SOH_LM_THREADS` (`1..=8`) when explicitly set.
/// - In unoptimized debug builds (`cfg!(debug_assertions)`), defaults to `1` so
///   concurrent `cargo test` harnesses do not oversubscribe cores.
/// - On macOS (`Accelerate`), activates `(cpus / 3).clamp(2, 4)` P-core workers
///   when `VECLIB_MAXIMUM_THREADS=1` is set (as `Soh.app` / `SohDev.app` set at
///   startup), falling back to `1` otherwise so `Accelerate`'s internal thread
///   pool is never nested `N × M`.
/// - On non-macOS `--no-cblas` release targets, uses `cpus` on 2..=4 logical-CPU
///   hosts (4-core desktops / 4-vCPU VMs) and `(cpus / 2).clamp(4, 6)` on >4-CPU
///   SMT systems.
pub(crate) fn recommended_threads(n_embd: usize) -> usize {
    if n_embd < 256 {
        return 1;
    }
    #[cfg(all(not(target_os = "macos"), feature = "cblas"))]
    {
        1
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "cblas")))]
    {
        if let Ok(raw) = std::env::var("SOH_LM_THREADS") {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                return parsed.clamp(1, 8);
            }
        }
        if cfg!(debug_assertions) {
            return 1;
        }
        #[cfg(target_os = "macos")]
        {
            let veclib_single = std::env::var("VECLIB_MAXIMUM_THREADS")
                .ok()
                .is_some_and(|v| v.trim() == "1");
            if !veclib_single {
                return 1;
            }
            let cpus = thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1);
            if cpus < 4 {
                1
            } else {
                (cpus / 3).clamp(2, 4)
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let cpus = thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1);
            if cpus < 2 {
                1
            } else if cpus <= 4 {
                cpus
            } else {
                (cpus / 2).clamp(4, 6)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn pool_runs_parallel_tasks_reuses_workers_and_joins_cleanly() {
        let mut pool = LmPool::new(4);
        assert_eq!(pool.total_threads(), 4);
        let mut caller_scratch = WorkerScratch::default();

        for round in 0..8usize {
            let sum = AtomicUsize::new(0);
            pool.execute(4, &mut caller_scratch, |tid, scratch| {
                if scratch.w_tile.len() < 16 {
                    scratch.w_tile.resize(16, 0.0);
                }
                scratch.w_tile[0] = (tid + round) as f32;
                sum.fetch_add(tid + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 1 + 2 + 3 + 4);
        }

        // More tasks than threads still completes every task safely.
        let total = AtomicUsize::new(0);
        pool.execute(7, &mut caller_scratch, |tid, _scratch| {
            total.fetch_add(tid + 1, Ordering::Relaxed);
        });
        assert_eq!(total.load(Ordering::Relaxed), 28);
    }

    #[test]
    fn single_threaded_pool_spawns_no_workers_and_runs_synchronously() {
        let mut pool = LmPool::single_threaded();
        assert_eq!(pool.total_threads(), 1);
        let mut caller_scratch = WorkerScratch::default();
        let sum = AtomicUsize::new(0);
        pool.execute(3, &mut caller_scratch, |tid, _| {
            sum.fetch_add(tid + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn pool_propagates_worker_panic_without_dangling_references() {
        let mut pool = LmPool::new(3);
        let mut caller_scratch = WorkerScratch::default();
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.execute(3, &mut caller_scratch, |tid, _| {
                if tid == 2 {
                    panic!("deliberate test panic");
                }
            });
        }));
        assert!(res.is_err());

        // Pool remains usable and shuts down cleanly after a caught worker panic.
        let ok = AtomicUsize::new(0);
        pool.execute(3, &mut caller_scratch, |_, _| {
            ok.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ok.load(Ordering::Relaxed), 3);
    }
}
