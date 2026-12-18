//! Multi-threaded SwiGLU, RMSNorm, split-half RoPE, and residual-add kernels.

use super::linear_q8::SyncMutPtr;
use super::parallel_attn::dot_f32_4way;
use super::*;

/// Parallelized in-place SwiGLU (`gate = silu(gate) * up`) partitioned on
/// 512-element boundaries matching [`swiglu_inplace_fast`]'s internal chunking
/// so outputs are bit-for-bit identical to single-threaded execution.
pub(crate) fn swiglu_inplace_parallel(
    gate: &mut [f32],
    up: &[f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    let total = gate.len();
    assert_eq!(total, up.len());
    let threads = pool.total_threads();
    let min_swiglu_elems = if cfg!(all(target_os = "macos", not(test))) {
        131_072
    } else {
        16_384
    };
    if threads <= 1 || total < min_swiglu_elems {
        swiglu_inplace_fast(gate, up);
        return;
    }

    let blocks = total.div_ceil(512);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let b0 = (tid * blocks) / threads;
        let b1 = ((tid + 1) * blocks) / threads;
        let s = (b0 * 512).min(total);
        let e = (b1 * 512).min(total);
        if s < e {
            ranges.push((s, e));
        }
    }

    let gate_ptr = SyncMutPtr(gate.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (s, e) = ranges[tid];
        // SAFETY: `ranges` partitions `0..total` into strictly disjoint
        // 512-float (2 KiB, 32-cache-line) aligned intervals `[s, e)`.
        let g_slice = unsafe { std::slice::from_raw_parts_mut(gate_ptr.ptr().add(s), e - s) };
        swiglu_inplace_fast(g_slice, &up[s..e]);
    });
}

#[inline(always)]
fn rms_norm_rows_slice(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let inv_cols = 1.0f32 / (cols as f32);
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let sq_sum = dot_f32_4way(row, row);
        let inv_rms = 1.0f32 / (sq_sum * inv_cols + eps).sqrt();
        #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
        if use_avx2 {
            // SAFETY: Runtime check verified `avx2`; `row`, `weight`, `dst` have length >= `cols`.
            unsafe {
                avx2::rms_norm_scale_row_avx2(row, inv_rms, weight, dst);
            }
            continue;
        }
        for c in 0..cols {
            dst[c] = row[c] * inv_rms * weight[c];
        }
    }
}

/// Parallelized row-wise RMSNorm producing bit-for-bit identical rows to
/// single-threaded RMSNorm.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_parallel(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    assert!(x.len() >= rows * cols);
    assert!(out.len() >= rows * cols);
    assert!(weight.len() >= cols);

    let threads = pool.total_threads();
    if threads <= 1 || rows < 96 || rows.saturating_mul(cols) < 98_304 {
        rms_norm_rows_slice(
            &x[..rows * cols],
            rows,
            cols,
            weight,
            eps,
            &mut out[..rows * cols],
        );
        return;
    }

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let r0 = (tid * rows) / threads;
        let r1 = ((tid + 1) * rows) / threads;
        if r0 < r1 {
            ranges.push((r0, r1));
        }
    }

    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (r0, r1) = ranges[tid];
        let n_rows = r1 - r0;
        // SAFETY: `ranges` partitions `0..rows` into strictly disjoint row
        // intervals `[r0, r1)` and `out.len() >= rows * cols`.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(r0 * cols), n_rows * cols) };
        rms_norm_rows_slice(&x[r0 * cols..r1 * cols], n_rows, cols, weight, eps, dst);
    });
}

fn apply_rope_split_half_slice(
    tensor: &mut [f32],
    node_pos: &[usize],
    n_heads: usize,
    head_dim: usize,
    cos_table: &[f32],
    sin_table: &[f32],
) {
    let half = head_dim / 2;
    let row_dim = n_heads * head_dim;
    for (u, &pos) in node_pos.iter().enumerate() {
        let cos = &cos_table[pos * half..(pos + 1) * half];
        let sin = &sin_table[pos * half..(pos + 1) * half];
        let u_base = u * row_dim;
        for h in 0..n_heads {
            let h_base = u_base + h * head_dim;
            let head = &mut tensor[h_base..h_base + head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                let c = cos[i];
                let s = sin[i];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

/// Parallelized split-half RoPE rotation across nodes `node_pos` (`0.0` ULP drift).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rope_split_half_parallel(
    tensor: &mut [f32],
    node_pos: &[usize],
    n_heads: usize,
    head_dim: usize,
    cos_table: &[f32],
    sin_table: &[f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    let rows = node_pos.len();
    let row_dim = n_heads * head_dim;
    if rows == 0 || row_dim == 0 {
        return;
    }
    assert!(tensor.len() >= rows * row_dim);

    let threads = pool.total_threads();
    if threads <= 1 || rows < 96 || rows.saturating_mul(row_dim) < 98_304 {
        apply_rope_split_half_slice(
            &mut tensor[..rows * row_dim],
            node_pos,
            n_heads,
            head_dim,
            cos_table,
            sin_table,
        );
        return;
    }

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let r0 = (tid * rows) / threads;
        let r1 = ((tid + 1) * rows) / threads;
        if r0 < r1 {
            ranges.push((r0, r1));
        }
    }

    let ptr = SyncMutPtr(tensor.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (r0, r1) = ranges[tid];
        // SAFETY: `ranges` partitions `0..rows` into strictly disjoint node
        // intervals `[r0, r1)` and `tensor.len() >= rows * row_dim`.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(ptr.ptr().add(r0 * row_dim), (r1 - r0) * row_dim)
        };
        apply_rope_split_half_slice(
            slice,
            &node_pos[r0..r1],
            n_heads,
            head_dim,
            cos_table,
            sin_table,
        );
    });
}

#[inline(always)]
fn add_inplace_slice(dst: &mut [f32], src: &[f32]) {
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check verified `avx2`.
            unsafe {
                avx2::add_inplace_f32_avx2(dst, src);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Parallelized residual addition `dst[i] += src[i]` (`0.0` ULP drift).
pub(crate) fn add_inplace_parallel(
    dst: &mut [f32],
    src: &[f32],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
) {
    let total = dst.len();
    assert_eq!(total, src.len());
    let threads = pool.total_threads();
    if threads <= 1 || total < 98_304 {
        add_inplace_slice(dst, src);
        return;
    }

    let blocks = total.div_ceil(64);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    for tid in 0..threads {
        let b0 = (tid * blocks) / threads;
        let b1 = ((tid + 1) * blocks) / threads;
        let s = (b0 * 64).min(total);
        let e = (b1 * 64).min(total);
        if s < e {
            ranges.push((s, e));
        }
    }

    let dst_ptr = SyncMutPtr(dst.as_mut_ptr());
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, _ws| {
        let (s, e) = ranges[tid];
        // SAFETY: `ranges` partitions `0..total` into strictly disjoint 64-float
        // (256-byte, 4-cache-line) aligned intervals `[s, e)`.
        let d_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr.ptr().add(s), e - s) };
        add_inplace_slice(d_slice, &src[s..e]);
    });
}
