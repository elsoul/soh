//! Low-level scalar/vector kernels, quantized token embedding lookup, RMSNorm,
//! RoPE table generation, GELU, and single-threaded reference operators.

use crate::format::QuantMatrixRef;
#[cfg(test)]
use crate::gemm::swiglu_inplace_fast;
use crate::gemm::{fast_exp_neg, unpack_q4_0_to_f32, unpack_q5_0_to_f32, unpack_q6_0_to_f32};

pub(super) const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2 / pi)

#[inline]
pub(super) fn embed_row(buf: &[u8], mat: &QuantMatrixRef, tok_id: usize, dst: &mut [f32]) {
    match mat {
        QuantMatrixRef::Q8(w) => {
            let scale = w.scales[tok_id];
            let raw = w.row_bytes(buf, tok_id, tok_id + 1);
            for (d, &b) in dst.iter_mut().zip(raw.iter()) {
                *d = f32::from(b as i8) * scale;
            }
        }
        QuantMatrixRef::Q6(w) => {
            let raw = w.row_bytes(buf, tok_id, tok_id + 1);
            unpack_q6_0_to_f32(raw, dst, 1, w.cols);
        }
        QuantMatrixRef::Q4(w) => {
            let raw = w.row_bytes(buf, tok_id, tok_id + 1);
            unpack_q4_0_to_f32(raw, dst, 1, w.cols);
        }
        QuantMatrixRef::Q5(w) => {
            let raw = w.row_bytes(buf, tok_id, tok_id + 1);
            unpack_q5_0_to_f32(raw, dst, 1, w.cols);
        }
    }
}

#[inline(always)]
pub(super) fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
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

#[inline(always)]
pub(super) fn axpy_f32_unrolled(dst: &mut [f32], src: &[f32], w: f32) {
    debug_assert_eq!(dst.len(), src.len());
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

#[inline(always)]
pub(super) fn sum_sq_f32_unrolled(row: &[f32]) -> f32 {
    let (chunks, rem) = row.as_chunks::<4>();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for ch in chunks {
        s0 += ch[0] * ch[0];
        s1 += ch[1] * ch[1];
        s2 += ch[2] * ch[2];
        s3 += ch[3] * ch[3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for &v in rem {
        total += v * v;
    }
    total
}

#[cfg(test)]
#[inline]
pub(super) fn rms_norm(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let inv_cols = 1.0f32 / (cols as f32);
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let sq_sum = sum_sq_f32_unrolled(row);
        let inv_rms = 1.0f32 / (sq_sum * inv_cols + eps).sqrt();
        for c in 0..cols {
            dst[c] = row[c] * inv_rms * weight[c];
        }
    }
}

#[inline]
pub(super) fn rms_norm_indexed(
    x: &[f32],
    rows: &[usize],
    cols: usize,
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let inv_cols = 1.0f32 / (cols as f32);
    for (dst_idx, &src_row) in rows.iter().enumerate() {
        let row = &x[src_row * cols..(src_row + 1) * cols];
        let dst = &mut out[dst_idx * cols..(dst_idx + 1) * cols];
        let sq_sum = sum_sq_f32_unrolled(row);
        let inv_rms = 1.0f32 / (sq_sum * inv_cols + eps).sqrt();
        for c in 0..cols {
            dst[c] = row[c] * inv_rms * weight[c];
        }
    }
}

/// Fills RoPE cosine and sine tables `[max_pos, head_dim / 2]` matching
/// HuggingFace Llama's split-half convention (`freq_i = 1 / theta^(2*i / d)`).
pub(super) fn fill_rope_tables(
    max_pos: usize,
    head_dim: usize,
    rope_theta: f32,
    cos_table: &mut [f32],
    sin_table: &mut [f32],
) {
    let half = head_dim / 2;
    let inv_dim = 2.0f64 / (head_dim as f64);
    let theta = f64::from(rope_theta);
    for i in 0..half {
        let freq = 1.0f64 / theta.powf((i as f64) * inv_dim);
        for pos in 0..max_pos {
            let angle = (pos as f64) * freq;
            cos_table[pos * half + i] = angle.cos() as f32;
            sin_table[pos * half + i] = angle.sin() as f32;
        }
    }
}

/// Applies HuggingFace Llama split-half RoPE in-place to `tensor` of shape
/// `[u_count, n_heads * head_dim]`.
#[cfg(test)]
pub(super) fn apply_rope_split_half(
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

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn causal_attention_tree_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    anc_flat: &[usize],
    anc_ranges: &[(usize, usize)],
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv_head * head_dim;
    let group_size = n_head / n_kv_head;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for (u, &(a_start, a_end)) in anc_ranges.iter().enumerate() {
        let chain = &anc_flat[a_start..a_end];
        let len = chain.len();
        for h in 0..n_head {
            let kv_h = h / group_size;
            let q_base = u * q_dim + h * head_dim;
            let q_vec = &q[q_base..q_base + head_dim];
            let kv_off = kv_h * head_dim;

            let mut max_sc = f32::NEG_INFINITY;
            for (s, &anc) in chain.iter().enumerate() {
                let k_base = anc * kv_dim + kv_off;
                let k_vec = &k[k_base..k_base + head_dim];
                let sc = dot_f32_unrolled(q_vec, k_vec) * scale;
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

            let out_base = u * q_dim + h * head_dim;
            let dst = &mut out[out_base..out_base + head_dim];
            dst.fill(0.0);
            for (&anc, &prob_unnorm) in chain.iter().zip(scores[..len].iter()) {
                let w = prob_unnorm * inv_sum;
                let v_base = anc * kv_dim + kv_off;
                let v_vec = &v[v_base..v_base + head_dim];
                axpy_f32_unrolled(dst, v_vec, w);
            }
        }
    }
}

#[cfg(test)]
#[inline]
pub(super) fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    swiglu_inplace_fast(gate, up);
}

#[inline]
pub(super) fn gelu_new_inplace(vals: &mut [f32]) {
    for v in vals.iter_mut() {
        let x = *v;
        let z = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
        let e = fast_exp_neg(-2.0 * z.abs());
        let t = ((1.0 - e) / (1.0 + e)).copysign(z);
        *v = 0.5 * x * (1.0 + t);
    }
}

#[inline]
pub(super) fn add_inplace(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}
