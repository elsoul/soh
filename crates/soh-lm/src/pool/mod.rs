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

mod qos;
#[cfg(test)]
mod tests;
mod worker;

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use qos::ensure_interactive_thread_qos;
pub(crate) use qos::recommended_threads;
#[cfg(not(target_os = "macos"))]
use worker::CALLER_SPIN_ITERS;
use worker::{
    lock_unpoisoned, wait_unpoisoned, worker_loop, CallerPark, RawJob, SharedPool, WorkerPark,
};

/// Maximum cached capacity per per-worker tile scratch vector (~8.25 MiB so
/// `d = 1024, n_inner = 3584` stripes never reallocate across conversions).
const MAX_WORKER_TILE_FLOATS: usize = 2 * 1024 * 1024 + 65_536;

/// Reusable per-thread tile buffers owned privately by each worker thread (and
/// by the caller thread for task 0). Never holds user text.
#[derive(Default)]
pub(crate) struct WorkerScratch {
    pub w_tile: Vec<f32>,
    pub y_tile: Vec<f32>,
    pub row_max: Vec<f32>,
    pub row_sum_exp: Vec<f32>,
    pub target_hits: Vec<(usize, f32)>,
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
        if self.row_max.capacity() > 4096 {
            self.row_max.clear();
            self.row_max.shrink_to(4096);
        }
        if self.row_sum_exp.capacity() > 4096 {
            self.row_sum_exp.clear();
            self.row_sum_exp.shrink_to(4096);
        }
        if self.target_hits.capacity() > 4096 {
            self.target_hits.clear();
            self.target_hits.shrink_to(4096);
        }
    }
}

/// Stack-scoped guard keeping persistent LM workers hot in bounded userspace
/// spin between consecutive layer projections of a single forward pass, then
/// immediately returning them to `Condvar` sleep (`0%` idle CPU) on drop.
pub(crate) struct BatchSpinGuard {
    shared: Option<Arc<SharedPool>>,
}

impl Drop for BatchSpinGuard {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared.batch_depth.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Persistent bounded thread pool owned by one [`crate::SohLm`] instance.
pub(crate) struct LmPool {
    shared: Arc<SharedPool>,
    workers: Vec<JoinHandle<()>>,
    next_gen: u64,
}

impl LmPool {
    /// Creates a pool with `total_threads` total participants (`1` caller +
    /// `total_threads.saturating_sub(1)` persistent background workers).
    /// Passing `0` or `1` spawns zero background threads.
    pub(crate) fn new(total_threads: usize) -> LmPool {
        let bg_count = total_threads.saturating_sub(1).min(255);
        let shared = Arc::new(SharedPool {
            gen_and_active: AtomicU64::new(0),
            atomic_done: AtomicUsize::new(0),
            atomic_panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            batch_depth: AtomicUsize::new(0),
            job_slot: UnsafeCell::new(None),
            worker_parks: (0..bg_count).map(|_| WorkerPark::new()).collect(),
            caller_park: CallerPark {
                waiting: AtomicBool::new(false),
                mutex: Mutex::new(()),
                cv: Condvar::new(),
            },
        });

        let mut workers = Vec::with_capacity(bg_count);
        for worker_idx in 0..bg_count {
            let shared_clone = Arc::clone(&shared);
            let builder = thread::Builder::new().name(format!("soh-lm-{worker_idx}"));
            match builder.spawn(move || worker_loop(worker_idx, shared_clone)) {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        LmPool {
            shared,
            workers,
            next_gen: 0,
        }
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

    /// Enters a stack-scoped forward-pass batch: wakes parked workers once up
    /// front so they overlap thread wakeup with trie/embedding setup, keeps
    /// intra-pass projections lock-free, and parks workers immediately on drop.
    #[inline]
    pub(crate) fn enter_batch(&self) -> BatchSpinGuard {
        ensure_interactive_thread_qos();
        if self.workers.is_empty() {
            return BatchSpinGuard { shared: None };
        }
        let _prev = self.shared.batch_depth.fetch_add(1, Ordering::SeqCst);
        #[cfg(not(target_os = "macos"))]
        if _prev == 0 {
            for wp in &self.shared.worker_parks {
                if wp.parked.load(Ordering::SeqCst) {
                    let _g = lock_unpoisoned(&wp.mutex);
                    wp.cv.notify_one();
                }
            }
        }
        BatchSpinGuard {
            shared: Some(Arc::clone(&self.shared)),
        }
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
        self.next_gen = self.next_gen.wrapping_add(1) & 0x00FF_FFFF_FFFF_FFFF;
        if self.next_gen == 0 {
            self.next_gen = 1;
        }

        // SAFETY: `&mut self` guarantees exclusive writer access, and any prior
        // `JoinGuard` has already observed all prior active workers complete.
        unsafe {
            *self.shared.job_slot.get() = Some(RawJob {
                data: (&f as *const F).cast::<()>(),
                call: invoke::<F>,
            });
        }
        self.shared.atomic_done.store(0, Ordering::Relaxed);
        self.shared.atomic_panicked.store(false, Ordering::Relaxed);
        let packed = (self.next_gen << 8) | (active_workers as u64);
        self.shared.gen_and_active.store(packed, Ordering::SeqCst);

        for wp in &self.shared.worker_parks[..active_workers] {
            if wp.parked.load(Ordering::SeqCst) {
                let _g = lock_unpoisoned(&wp.mutex);
                wp.cv.notify_one();
            }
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
        #[cfg(not(target_os = "macos"))]
        for _ in 0..CALLER_SPIN_ITERS {
            if self.shared.atomic_done.load(Ordering::Acquire) >= self.active_workers {
                break;
            }
            core::hint::spin_loop();
        }
        if self.shared.atomic_done.load(Ordering::Acquire) < self.active_workers {
            let mut g = lock_unpoisoned(&self.shared.caller_park.mutex);
            self.shared
                .caller_park
                .waiting
                .store(true, Ordering::SeqCst);
            while self.shared.atomic_done.load(Ordering::SeqCst) < self.active_workers {
                g = wait_unpoisoned(&self.shared.caller_park.cv, g);
            }
            self.shared
                .caller_park
                .waiting
                .store(false, Ordering::Relaxed);
        }
        let panicked = self.shared.atomic_panicked.load(Ordering::Acquire);
        // SAFETY: All `active_workers` in `0..self.active_workers` have reached
        // `atomic_done`, so zero workers are reading `job_slot`.
        unsafe {
            *self.shared.job_slot.get() = None;
        }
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
        self.shared.batch_depth.store(0, Ordering::SeqCst);
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for wp in &self.shared.worker_parks {
            let _g = lock_unpoisoned(&wp.mutex);
            wp.cv.notify_one();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}
