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

use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    static mach_task_self_: u32;
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    fn task_policy_set(task: u32, flavor: u32, policy_info: *const i32, count: u32) -> i32;
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *const core::ffi::c_void,
        newlen: usize,
    ) -> i32;
}

/// Clears Darwin process-level background throttling (`PRIO_DARWIN_PROCESS = 4`)
/// and requests `TASK_FOREGROUND_APPLICATION = 1` (`TASK_CATEGORY_POLICY = 1`)
/// once per process so `QOS_CLASS_USER_INTERACTIVE` worker threads are never
/// clamped to Efficiency (E) cores when hosted in `LSUIElement` / XPC / CLI tasks.
#[cfg(target_os = "macos")]
fn ensure_macos_foreground_task_policy() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        const PRIO_DARWIN_PROCESS: i32 = 4;
        const TASK_CATEGORY_POLICY: u32 = 1;
        const TASK_FOREGROUND_APPLICATION: i32 = 1;
        let role: i32 = TASK_FOREGROUND_APPLICATION;
        // SAFETY: `setpriority(PRIO_DARWIN_PROCESS, 0, 0)` clears `PRIO_DARWIN_BG`
        // on the current process, and `task_policy_set` passes a 1-`integer_t`
        // (`sizeof == 4`) `task_category_policy_data_t` for `mach_task_self_`.
        unsafe {
            let _ = setpriority(PRIO_DARWIN_PROCESS, 0, 0);
            let _ = task_policy_set(mach_task_self_, TASK_CATEGORY_POLICY, &role, 1);
        }
    });
}

/// Queries Apple Silicon Performance-core (`perflevel0`) count once via Darwin
/// `sysctlbyname("hw.perflevel0.physicalcpu")`. Returns `None` on Intel Macs.
#[cfg(target_os = "macos")]
fn macos_perf_core_count() -> Option<usize> {
    use std::sync::OnceLock;
    static P_CORES: OnceLock<Option<usize>> = OnceLock::new();
    *P_CORES.get_or_init(|| {
        let mut count: i32 = 0;
        let mut size = core::mem::size_of::<i32>();
        // SAFETY: `"hw.perflevel0.physicalcpu\0"` is NUL-terminated, `count` and
        // `size` are valid stack pointers matching `sizeof(i32)`, and `newp` is null.
        let rc = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&mut count as *mut i32).cast::<core::ffi::c_void>(),
                &mut size,
                core::ptr::null(),
                0,
            )
        };
        if rc == 0 && count >= 2 {
            Some(count as usize)
        } else {
            None
        }
    })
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
                ensure_macos_foreground_task_policy();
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

#[derive(Clone, Copy)]
struct RawJob {
    data: *const (),
    call: unsafe fn(*const (), usize, &mut WorkerScratch),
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
const CALLER_SPIN_ITERS: usize = 131_072;

#[repr(align(64))]
struct WorkerPark {
    parked: AtomicBool,
    mutex: Mutex<()>,
    cv: Condvar,
}

impl WorkerPark {
    fn new() -> Self {
        Self {
            parked: AtomicBool::new(false),
            mutex: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

#[repr(align(64))]
struct CallerPark {
    waiting: AtomicBool,
    mutex: Mutex<()>,
    cv: Condvar,
}

struct SharedPool {
    /// Packed `(generation << 8) | (active_workers & 0xFF)` so every worker
    /// observes `(generation, active_workers)` atomically in a single 64-bit load.
    gen_and_active: AtomicU64,
    atomic_done: AtomicUsize,
    atomic_panicked: AtomicBool,
    shutdown: AtomicBool,
    batch_depth: AtomicUsize,
    job_slot: UnsafeCell<Option<RawJob>>,
    worker_parks: Vec<WorkerPark>,
    caller_park: CallerPark,
}

// SAFETY: Every field except `job_slot` is `Sync`. `job_slot` is written solely
// by the exclusive `&mut LmPool` owner (`execute` / `Drop`) while zero active
// workers are reading it (`JoinGuard` waits until all `active_workers` in
// `0..active_workers` complete and increment `atomic_done` before returning;
// workers with `worker_idx >= active_workers` inspect the packed `gen_and_active`
// word and never touch `job_slot`). Publication uses `Ordering::SeqCst`.
unsafe impl Sync for SharedPool {}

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

fn worker_loop(worker_idx: usize, shared: Arc<SharedPool>) {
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

/// Selects the bounded worker count for a model of width `n_embd`.
///
/// - For small synthetic test models (`n_embd < 256`), always returns `1`.
/// - On optional `--features cblas` (`OpenBLAS`), returns `1` because OpenBLAS
///   manages its own worker pool.
/// - Respects optional `SOH_LM_THREADS` (`1..=8`) when explicitly set.
/// - In unoptimized debug builds (`cfg!(debug_assertions)`), defaults to `1` so
///   concurrent `cargo test` harnesses do not oversubscribe cores.
/// - On macOS (`Accelerate` AMX), keeps compact `n_embd < 512` (`d = 384`,
///   `Soh-LM v1`) on a single hot P-core (`1` thread), pairs `1` caller + `1`
///   companion P-core worker (`2` threads when `p_cores >= 4`) for
///   `512 <= n_embd < 768` (`d = 512`, `49,152`-vocab `Soh-LM v2/v4/v5`, avoiding
///   4-way intra-cluster AMX contention and multi-worker `Condvar` straggler
///   tails under workstation load while `< 8M`-MAC projections stay on the hot
///   caller AMX unit), and `p_cores.clamp(2, 6)` for wide `n_embd >= 768` models
///   when `VECLIB_MAXIMUM_THREADS=1` is set (falling back to `1` otherwise so
///   `Accelerate`'s internal thread pool is never nested `N × M`).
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
            if n_embd < 512 {
                return 1;
            }
            let veclib_single = std::env::var("VECLIB_MAXIMUM_THREADS")
                .ok()
                .is_some_and(|v| v.trim() == "1");
            if !veclib_single {
                return 1;
            }
            if let Some(p_cores) = macos_perf_core_count() {
                return if n_embd < 768 {
                    if p_cores >= 4 {
                        2
                    } else {
                        1
                    }
                } else {
                    p_cores.clamp(2, 6)
                };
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

    #[test]
    fn batch_spin_guard_dispatches_varying_stripes_and_parks_on_drop() {
        let mut pool = LmPool::new(6);
        let mut caller_scratch = WorkerScratch::default();
        {
            let _batch = pool.enter_batch();
            for tasks in [6usize, 2, 5, 3, 8, 4, 6] {
                let acc = AtomicUsize::new(0);
                pool.execute(tasks, &mut caller_scratch, |tid, _| {
                    acc.fetch_add(tid + 1, Ordering::Relaxed);
                });
                assert_eq!(acc.load(Ordering::Relaxed), tasks * (tasks + 1) / 2);
            }
        }
        assert_eq!(pool.shared.batch_depth.load(Ordering::SeqCst), 0);

        // After BatchSpinGuard drops, standalone execute wakes parked workers cleanly.
        let acc = AtomicUsize::new(0);
        pool.execute(6, &mut caller_scratch, |tid, _| {
            acc.fetch_add(tid + 1, Ordering::Relaxed);
        });
        assert_eq!(acc.load(Ordering::Relaxed), 21);
    }
}
