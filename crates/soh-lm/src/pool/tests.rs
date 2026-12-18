#![cfg(test)]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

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
