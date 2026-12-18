//! Multi-target parallel column-striped quantized linear projection dispatcher (`linear_quant_group`).

use super::linear_block::{linear_block_quant_cols_inplace, BlockQuantKind};
use super::linear_q8::{linear_q8_cols_inplace, SyncMutPtr};
use super::*;

/// Evaluates one or more linear projections sharing the same input `x[m, k]`
/// (for example `[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]`).
///
/// When `pool` has multiple threads and every target shares width `k` with
/// sufficient work (`>= PARALLEL_LINEAR_MIN_OPS`), partitions the combined
/// output columns into 16-column (64-byte cache-line) aligned stripes across
/// all workers in a single pool dispatch (`Q8_0`, `Q6_0`, `Q4_0`, and `Q5_0`).
pub(crate) fn linear_quant_group(
    buf: &[u8],
    x: &[f32],
    m: usize,
    targets: &mut [LinearTarget<'_>],
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
    deadline: Option<Instant>,
) -> bool {
    if targets.is_empty() || m == 0 {
        return true;
    }

    let threads = pool.total_threads();
    let k = targets[0].weight.cols();
    let mut total_n = 0usize;
    let mut all_same_k = true;
    for t in targets.iter() {
        let n = t.weight.rows();
        assert!(x.len() >= m * t.weight.cols());
        assert!(t.out.len() >= m * n);
        if let Some(b) = t.bias {
            assert_eq!(b.len(), n);
        }
        total_n = total_n.saturating_add(n);
        if t.weight.cols() != k {
            all_same_k = false;
        }
    }

    let total_ops = m.saturating_mul(total_n).saturating_mul(k);
    if threads <= 1 || !all_same_k || total_n < 64 || total_ops < PARALLEL_LINEAR_MIN_OPS {
        for t in targets.iter_mut() {
            if !linear_quant(
                buf,
                x,
                m,
                t.weight,
                t.bias,
                t.out,
                &mut caller_scratch.w_tile,
                &mut caller_scratch.y_tile,
                deadline,
            ) {
                return false;
            }
        }
        return true;
    }

    if let Some(dl) = deadline {
        if Instant::now() >= dl {
            return false;
        }
    }

    struct TargetDesc<'a> {
        weight: &'a QuantMatrixRef,
        bias: Option<&'a [f32]>,
        out_ptr: SyncMutPtr,
        n: usize,
        offset: usize,
    }
    let mut descs: Vec<TargetDesc<'_>> = Vec::with_capacity(targets.len());
    let mut running_offset = 0usize;
    for t in targets.iter_mut() {
        let n = t.weight.rows();
        descs.push(TargetDesc {
            weight: t.weight,
            bias: t.bias,
            out_ptr: SyncMutPtr(t.out.as_mut_ptr()),
            n,
            offset: running_offset,
        });
        running_offset += n;
    }

    // Partition `0..total_n` into up to `threads` contiguous ranges aligned to
    // 16 columns (64 bytes = 1 cache line) so sibling workers never share a
    // cache line on any row of any output matrix.
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    let blocks = total_n.div_ceil(16);
    for tid in 0..threads {
        let b0 = (tid * blocks) / threads;
        let b1 = ((tid + 1) * blocks) / threads;
        let g0 = (b0 * 16).min(total_n);
        let g1 = (b1 * 16).min(total_n);
        if g0 < g1 {
            ranges.push((g0, g1));
        }
    }

    let timed_out = AtomicBool::new(false);
    let task_count = ranges.len();
    pool.execute(task_count, caller_scratch, |tid, scratch| {
        if let Some(dl) = deadline {
            if timed_out.load(Ordering::Relaxed) || Instant::now() >= dl {
                timed_out.store(true, Ordering::Relaxed);
                return;
            }
        }
        let (g0, g1) = ranges[tid];
        for desc in &descs {
            let t_start = desc.offset;
            let t_end = desc.offset + desc.n;
            let ov_start = g0.max(t_start);
            let ov_end = g1.min(t_end);
            if ov_start >= ov_end {
                continue;
            }
            let col_start = ov_start - t_start;
            let col_end = ov_end - t_start;
            let bias_slice = desc.bias.map(|b| &b[col_start..col_end]);
            // SAFETY: `ranges` partitions `0..total_n` into strictly disjoint
            // intervals, so `(desc, col_start..col_end)` is exclusively owned
            // by worker `tid`, and `desc.out_ptr` is valid for `m * desc.n`.
            unsafe {
                match desc.weight {
                    QuantMatrixRef::Q8(q8) => {
                        let raw = q8.row_bytes(buf, col_start, col_end);
                        let scales = &q8.scales[col_start..col_end];
                        linear_q8_cols_inplace(
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            scales,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                    QuantMatrixRef::Q6(q6) => {
                        let raw = q6.row_bytes(buf, col_start, col_end);
                        linear_block_quant_cols_inplace(
                            BlockQuantKind::Q6,
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                    QuantMatrixRef::Q4(q4) => {
                        let raw = q4.row_bytes(buf, col_start, col_end);
                        linear_block_quant_cols_inplace(
                            BlockQuantKind::Q4,
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                    QuantMatrixRef::Q5(q5) => {
                        let raw = q5.row_bytes(buf, col_start, col_end);
                        linear_block_quant_cols_inplace(
                            BlockQuantKind::Q5,
                            m,
                            col_start,
                            col_end,
                            desc.n,
                            k,
                            x,
                            raw,
                            bias_slice,
                            &mut scratch.w_tile,
                            desc.out_ptr.0,
                        );
                    }
                }
            }
        }
    });

    !timed_out.load(Ordering::Relaxed)
}
