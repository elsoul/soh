//! Multi-threaded causal prefix-tree Grouped-Query Attention (GQA) kernel.

use super::linear_q8::SyncMutPtr;
use super::*;

#[inline(always)]
pub(super) fn dot_f32_4way(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vgetq_lane_f32, vld1q_f32, vmulq_f32};
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: NEON is architectural on `aarch64` and `i + 16 <= n` / `i + 4 <= n`
        // stays strictly within both slices. Using `vmulq_f32` + `vaddq_f32`
        // preserves exact 0-ULP IEEE-754 parity with 4-way scalar accumulation.
        unsafe {
            let mut acc = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                let p0 = vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                let p1 = vmulq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                let p2 = vmulq_f32(vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                let p3 = vmulq_f32(vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
                acc = vaddq_f32(acc, p0);
                acc = vaddq_f32(acc, p1);
                acc = vaddq_f32(acc, p2);
                acc = vaddq_f32(acc, p3);
                i += 16;
            }
            while i + 4 <= n {
                acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))));
                i += 4;
            }
            let mut total = (vgetq_lane_f32::<0>(acc) + vgetq_lane_f32::<1>(acc))
                + (vgetq_lane_f32::<2>(acc) + vgetq_lane_f32::<3>(acc));
            while i < n {
                total += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            return total;
        }
    }
    #[allow(unreachable_code)]
    {
        let (ac, ar) = a.as_chunks::<4>();
        let (bc, br) = b.as_chunks::<4>();
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for (x, y) in ac.iter().zip(bc.iter()) {
            s0 += x[0] * y[0];
            s1 += x[1] * y[1];
            s2 += x[2] * y[2];
            s3 += x[3] * y[3];
        }
        let mut total = (s0 + s1) + (s2 + s3);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            total += x * y;
        }
        total
    }
}

#[inline(always)]
fn axpy_f32_4way(dst: &mut [f32], src: &[f32], w: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::{vaddq_f32, vld1q_f32, vmulq_n_f32, vst1q_f32};
        let n = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        // SAFETY: NEON is architectural on `aarch64` and indices stay `< n`.
        unsafe {
            let mut i = 0usize;
            while i + 16 <= n {
                let d0 = vaddq_f32(vld1q_f32(dp.add(i)), vmulq_n_f32(vld1q_f32(sp.add(i)), w));
                let d1 = vaddq_f32(
                    vld1q_f32(dp.add(i + 4)),
                    vmulq_n_f32(vld1q_f32(sp.add(i + 4)), w),
                );
                let d2 = vaddq_f32(
                    vld1q_f32(dp.add(i + 8)),
                    vmulq_n_f32(vld1q_f32(sp.add(i + 8)), w),
                );
                let d3 = vaddq_f32(
                    vld1q_f32(dp.add(i + 12)),
                    vmulq_n_f32(vld1q_f32(sp.add(i + 12)), w),
                );
                vst1q_f32(dp.add(i), d0);
                vst1q_f32(dp.add(i + 4), d1);
                vst1q_f32(dp.add(i + 8), d2);
                vst1q_f32(dp.add(i + 12), d3);
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(
                    dp.add(i),
                    vaddq_f32(vld1q_f32(dp.add(i)), vmulq_n_f32(vld1q_f32(sp.add(i)), w)),
                );
                i += 4;
            }
            while i < n {
                *dp.add(i) += w * *sp.add(i);
                i += 1;
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let (dc, dr) = dst.as_chunks_mut::<4>();
        let (sc, sr) = src.as_chunks::<4>();
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            d[0] += w * s[0];
            d[1] += w * s[1];
            d[2] += w * s[2];
            d[3] += w * s[3];
        }
        for (d, &s) in dr.iter_mut().zip(sr.iter()) {
            *d += w * s;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_attention_gqa_node_slice(
    q_slice: &[f32],
    k: &[f32],
    v: &[f32],
    anc_flat: &[usize],
    anc_slice: &[(usize, usize)],
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    scores: &mut [f32],
    out_slice: &mut [f32],
) {
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv_head * head_dim;
    let group_size = n_head / n_kv_head;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for (local_u, &(a_start, a_end)) in anc_slice.iter().enumerate() {
        let chain = &anc_flat[a_start..a_end];
        let len = chain.len();
        for h in 0..n_head {
            let kv_h = h / group_size;
            let q_base = local_u * q_dim + h * head_dim;
            let q_vec = &q_slice[q_base..q_base + head_dim];
            let kv_off = kv_h * head_dim;

            let mut max_sc = f32::NEG_INFINITY;
            for (s, &anc) in chain.iter().enumerate() {
                let k_base = anc * kv_dim + kv_off;
                let k_vec = &k[k_base..k_base + head_dim];
                let sc = dot_f32_4way(q_vec, k_vec) * scale;
                scores[s] = sc;
                if sc > max_sc {
                    max_sc = sc;
                }
            }

            let mut sum_exp = 0.0f32;
            for sc in &mut scores[..len] {
                let e = fast_exp_neg(*sc - max_sc);
                *sc = e;
                sum_exp += e;
            }
            let inv_sum = 1.0f32 / sum_exp;

            let out_base = local_u * q_dim + h * head_dim;
            let dst = &mut out_slice[out_base..out_base + head_dim];
            dst.fill(0.0);
            for (&anc, &prob_unnorm) in chain.iter().zip(scores[..len].iter()) {
                let w = prob_unnorm * inv_sum;
                let v_base = anc * kv_dim + kv_off;
                let v_vec = &v[v_base..v_base + head_dim];
                axpy_f32_4way(dst, v_vec, w);
            }
        }
    }
}

/// Evaluates grouped-query tree causal attention across `anc_ranges` (`delta`
/// nodes), dispatching work-balanced disjoint node intervals across `pool`
/// when `delta * n_head` is large enough while preserving exact bit-identical
/// per-node outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_attention_tree_gqa_parallel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    anc_flat: &[usize],
    anc_ranges: &[(usize, usize)],
    max_active_len: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    pool: &mut LmPool,
    caller_scratch: &mut WorkerScratch,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let delta = anc_ranges.len();
    if delta == 0 || n_head == 0 || head_dim == 0 {
        return;
    }
    let q_dim = n_head * head_dim;
    assert!(q.len() >= delta * q_dim);
    assert!(out.len() >= delta * q_dim);
    assert!(scores.len() >= max_active_len);

    let threads = pool.total_threads();
    let total_chain_len: usize = anc_ranges.iter().map(|&(s, e)| e - s).sum();
    if threads <= 1 || delta < 48 || total_chain_len.saturating_mul(n_head) < 16_384 {
        causal_attention_gqa_node_slice(
            &q[..delta * q_dim],
            k,
            v,
            anc_flat,
            anc_ranges,
            n_head,
            n_kv_head,
            head_dim,
            scores,
            &mut out[..delta * q_dim],
        );
        return;
    }

    // Partition `0..delta` into up to `threads` contiguous node intervals
    // balanced by cumulative ancestor-chain length.
    let mut node_ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
    let target_per_worker = total_chain_len.div_ceil(threads).max(1);
    let mut u_start = 0usize;
    let mut acc = 0usize;
    for (u, &(s, e)) in anc_ranges.iter().enumerate() {
        acc += e - s;
        let rem_nodes = delta - (u + 1);
        let rem_slots = threads.saturating_sub(node_ranges.len() + 1);
        if (acc >= target_per_worker && rem_slots > 0 && rem_nodes >= rem_slots) || rem_nodes == 0 {
            node_ranges.push((u_start, u + 1));
            u_start = u + 1;
            acc = 0;
        }
    }
    if u_start < delta {
        if let Some(last) = node_ranges.last_mut() {
            last.1 = delta;
        } else {
            node_ranges.push((u_start, delta));
        }
    }

    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let task_count = node_ranges.len();
    pool.execute(task_count, caller_scratch, |tid, ws| {
        let (u0, u1) = node_ranges[tid];
        if ws.y_tile.len() < max_active_len {
            ws.y_tile.resize(max_active_len, 0.0);
        }
        // SAFETY: `node_ranges` partitions `0..delta` into strictly disjoint
        // intervals `[u0, u1)` with `u1 <= delta` and `out.len() >= delta * q_dim`,
        // so `[u0 * q_dim .. u1 * q_dim)` is exclusively owned by worker `tid`.
        let dst_slice = unsafe {
            std::slice::from_raw_parts_mut(out_ptr.ptr().add(u0 * q_dim), (u1 - u0) * q_dim)
        };
        causal_attention_gqa_node_slice(
            &q[u0 * q_dim..u1 * q_dim],
            k,
            v,
            anc_flat,
            &anc_ranges[u0..u1],
            n_head,
            n_kv_head,
            head_dim,
            &mut ws.y_tile[..max_active_len],
            dst_slice,
        );
    });
}
