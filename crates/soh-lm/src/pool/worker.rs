//! Shared synchronization state and persistent background worker loop for [`super::LmPool`].

use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use super::qos::ensure_interactive_thread_qos;
use super::WorkerScratch;

#[derive(Clone, Copy)]
pub(super) struct RawJob {
    pub(super) data: *const (),
    pub(super) call: unsafe fn(*const (), usize, &mut WorkerScratch),
}

// SAFETY: `RawJob` is only constructed from `&F` where `F: Fn(usize, &mut WorkerScratch) + Sync`
// and is strictly scoped by `JoinGuard` inside `LmPool::execute` so no worker
// can dereference `data` after `execute` returns or unwinds.
unsafe impl Send for RawJob {}

/// Zero busy-spin on macOS XNU so `QOS_CLASS_USER_INTERACTIVE` worker threads
/// never trigger XNU CPU-budget demotion onto Efficiency (E) cores; bounded
/// ~0.5 ms intra-batch micro-spin (`131,072` PAUSE iters) on non-macOS OSes so
/// workers stay on-CPU across single-threaded RoPE/attention gaps under heavy
/// host runqueue contention, returning immediately to `Condvar` sleep (`0%`
/// idle CPU) when `BatchSpinGuard` drops.
#[cfg(not(target_os = "macos"))]
const WORKER_BATCH_SPIN_ITERS: usize = 131_072;

#[cfg(not(target_os = "macos"))]
pub(super) const CALLER_SPIN_ITERS: usize = 131_072;

#[repr(align(64))]
pub(super) struct WorkerPark {
    pub(super) parked: AtomicBool,
    pub(super) mutex: Mutex<()>,
    pub(super) cv: Condvar,
}

impl WorkerPark {
    pub(super) fn new() -> Self {
        Self {
            parked: AtomicBool::new(false),
            mutex: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

#[repr(align(64))]
pub(super) struct CallerPark {
    pub(super) waiting: AtomicBool,
    pub(super) mutex: Mutex<()>,
    pub(super) cv: Condvar,
}

pub(super) struct SharedPool {
    /// Packed `(generation << 8) | (active_workers & 0xFF)` so every worker
    /// observes `(generation, active_workers)` atomically in a single 64-bit load.
    pub(super) gen_and_active: AtomicU64,
    pub(super) atomic_done: AtomicUsize,
    pub(super) atomic_panicked: AtomicBool,
    pub(super) shutdown: AtomicBool,
    pub(super) batch_depth: AtomicUsize,
    pub(super) job_slot: UnsafeCell<Option<RawJob>>,
    pub(super) worker_parks: Vec<WorkerPark>,
    pub(super) caller_park: CallerPark,
}

// SAFETY: Every field except `job_slot` is `Sync`. `job_slot` is written solely
// by the exclusive `&mut LmPool` owner (`execute` / `Drop`) while zero active
// workers are reading it (`JoinGuard` waits until all `active_workers` in
// `0..active_workers` complete and increment `atomic_done` before returning;
// workers with `worker_idx >= active_workers` inspect the packed `gen_and_active`
// word and never touch `job_slot`). Publication uses `Ordering::SeqCst`.
unsafe impl Sync for SharedPool {}

pub(super) fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(super) fn wait_unpoisoned<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match cv.wait(g) {
        Ok(next) => next,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(super) fn worker_loop(worker_idx: usize, shared: Arc<SharedPool>) {
    ensure_interactive_thread_qos();
    let mut local_scratch = WorkerScratch::default();
    let mut seen_gen = 0u64;
    loop {
        #[cfg(not(target_os = "macos"))]
        let mut spun = 0usize;
        let (cur_gen, active_workers) = loop {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let ga = shared.gen_and_active.load(Ordering::SeqCst);
            let g = ga >> 8;
            if g != seen_gen {
                break (g, (ga & 0xFF) as usize);
            }
            #[cfg(not(target_os = "macos"))]
            if shared.batch_depth.load(Ordering::Relaxed) > 0 && spun < WORKER_BATCH_SPIN_ITERS {
                core::hint::spin_loop();
                spun += 1;
                continue;
            }
            #[cfg(target_os = "macos")]
            let spun_out_in_batch = true;
            #[cfg(not(target_os = "macos"))]
            let spun_out_in_batch = spun >= WORKER_BATCH_SPIN_ITERS;
            let wp = &shared.worker_parks[worker_idx];
            let mut guard = lock_unpoisoned(&wp.mutex);
            wp.parked.store(true, Ordering::SeqCst);
            loop {
                if shared.shutdown.load(Ordering::SeqCst) {
                    wp.parked.store(false, Ordering::Relaxed);
                    return;
                }
                let ga_now = shared.gen_and_active.load(Ordering::SeqCst);
                if (ga_now >> 8) != seen_gen {
                    wp.parked.store(false, Ordering::Relaxed);
                    break;
                }
                if !spun_out_in_batch && shared.batch_depth.load(Ordering::SeqCst) > 0 {
                    wp.parked.store(false, Ordering::Relaxed);
                    break;
                }
                guard = wait_unpoisoned(&wp.cv, guard);
            }
            #[cfg(not(target_os = "macos"))]
            {
                spun = 0;
            }
        };

        seen_gen = cur_gen;
        if worker_idx < active_workers {
            // SAFETY: `worker_idx < active_workers` for generation `cur_gen`,
            // so `JoinGuard` cannot finish or mutate `job_slot` until this
            // worker increments `atomic_done` below.
            let job = unsafe { *shared.job_slot.get() };
            let mut did_panic = false;
            if let Some(job) = job {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: `JoinGuard` in `LmPool::execute` waits until
                    // `atomic_done == active_workers` before returning or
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
            if did_panic {
                shared.atomic_panicked.store(true, Ordering::Release);
            }
            let done = shared.atomic_done.fetch_add(1, Ordering::SeqCst) + 1;
            if done == active_workers && shared.caller_park.waiting.load(Ordering::SeqCst) {
                let _g = lock_unpoisoned(&shared.caller_park.mutex);
                shared.caller_park.cv.notify_one();
            }
        }
    }
}
