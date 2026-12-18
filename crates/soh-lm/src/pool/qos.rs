//! OS thread-QoS elevation, Apple Silicon Performance-core detection, and
//! worker thread count recommendation.

use std::cell::Cell;
#[cfg(not(all(not(target_os = "macos"), feature = "cblas")))]
use std::thread;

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
pub(super) fn ensure_interactive_thread_qos() {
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
