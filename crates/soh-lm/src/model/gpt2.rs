//! Causal prefix-tree forward pass for GPT-2 (`.sohlm` v1) models.

use std::time::Instant;

use crate::format::{f16_to_f32, f32_at, u16_at, Gpt2Weights};
use crate::gemm::{fast_exp_neg, linear_quant_group, LinearTarget};

use super::ops::{add_inplace, axpy_f32_unrolled, dot_f32_unrolled, embed_row, gelu_new_inplace};
use super::ScratchBuffers;

const LAYER_NORM_EPS: f32 = 1e-5;

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_gpt2(
    buf: &[u8],
    weights: &Gpt2Weights,
    node_token: &[u32],
    node_pos: &[usize],
    anc_flat: &[usize],
    anc_ranges: &[(usize, usize)],
    lm_nodes: &[usize],
    max_active_len: usize,
    c: usize,
    n_head: usize,
    head_dim: usize,
    i_dim: usize,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
) -> bool {
    let u_count = node_token.len();
    let lm_u_count = lm_nodes.len();

    let wpe_rows = decode_wpe_prefix(buf, weights, max_active_len, c);

    // 1. Token + position embeddings for unique prefix-tree nodes.
    scratch.x.resize(u_count * c, 0.0);
    for u in 0..u_count {
        let tok_id = node_token[u] as usize;
        let pos = node_pos[u];
        let wpe_row = &wpe_rows[pos * c..(pos + 1) * c];
        let dst = &mut scratch.x[u * c..(u + 1) * c];
        embed_row(buf, &weights.wte, tok_id, dst);
        for col in 0..c {
            dst[col] += wpe_row[col];
        }
    }

    // Reuse scratch buffers across conversions (zero `mmap`/`munmap` churn).
    scratch.norm_buf.resize(u_count * c, 0.0);
    scratch.qkv.resize(u_count * 3 * c, 0.0);
    scratch.attn_out.resize(u_count * c, 0.0);
    scratch.mlp_mid.resize(u_count * i_dim, 0.0);
    scratch.proj_out.resize(u_count * c, 0.0);
    scratch.attn_scores.resize(max_active_len, 0.0);

    let x = &mut scratch.x[..u_count * c];
    let norm_buf = &mut scratch.norm_buf[..u_count * c];
    let qkv = &mut scratch.qkv[..u_count * 3 * c];
    let attn_out = &mut scratch.attn_out[..u_count * c];
    let mlp_mid = &mut scratch.mlp_mid[..u_count * i_dim];
    let proj_out = &mut scratch.proj_out[..u_count * c];
    let attn_scores = &mut scratch.attn_scores[..max_active_len];
    let worker_scratch = &mut scratch.worker_scratch;
    let pool = &mut scratch.pool;

    // 2. Transformer layers over unique prefix-tree nodes.
    for layer in &weights.layers {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return false;
            }
        }

        layer_norm(
            x,
            u_count,
            c,
            &layer.ln_1_weight,
            &layer.ln_1_bias,
            norm_buf,
        );
        if !linear_quant_group(
            buf,
            norm_buf,
            u_count,
            &mut [LinearTarget {
                weight: &layer.c_attn_weight,
                bias: Some(&layer.c_attn_bias),
                out: qkv,
            }],
            pool,
            worker_scratch,
            deadline,
        ) {
            return false;
        }

        causal_attention_tree(
            qkv,
            anc_flat,
            anc_ranges,
            c,
            n_head,
            head_dim,
            attn_scores,
            attn_out,
        );

        if !linear_quant_group(
            buf,
            attn_out,
            u_count,
            &mut [LinearTarget {
                weight: &layer.c_proj_weight,
                bias: Some(&layer.c_proj_bias),
                out: proj_out,
            }],
            pool,
            worker_scratch,
            deadline,
        ) {
            return false;
        }
        add_inplace(x, proj_out);

        layer_norm(
            x,
            u_count,
            c,
            &layer.ln_2_weight,
            &layer.ln_2_bias,
            norm_buf,
        );
        if !linear_quant_group(
            buf,
            norm_buf,
            u_count,
            &mut [LinearTarget {
                weight: &layer.c_fc_weight,
                bias: Some(&layer.c_fc_bias),
                out: mlp_mid,
            }],
            pool,
            worker_scratch,
            deadline,
        ) {
            return false;
        }
        gelu_new_inplace(mlp_mid);

        if !linear_quant_group(
            buf,
            mlp_mid,
            u_count,
            &mut [LinearTarget {
                weight: &layer.mlp_proj_weight,
                bias: Some(&layer.mlp_proj_bias),
                out: proj_out,
            }],
            pool,
            worker_scratch,
            deadline,
        ) {
            return false;
        }
        add_inplace(x, proj_out);
    }

    // 3. Final LayerNorm on only the `lm_u_count` scored prefix-tree nodes.
    let lm_norm = &mut norm_buf[..lm_u_count * c];
    layer_norm_indexed(
        x,
        lm_nodes,
        c,
        &weights.ln_f_weight,
        &weights.ln_f_bias,
        lm_norm,
    );
    true
}

fn decode_wpe_prefix(buf: &[u8], weights: &Gpt2Weights, rows: usize, cols: usize) -> Vec<f32> {
    let count = rows * cols;
    let mut out = Vec::with_capacity(count);
    let base = weights.wpe_offset;
    if weights.wpe_f16 {
        for idx in 0..count {
            let bits = u16_at(buf, base + idx * 2).unwrap_or(0);
            out.push(f16_to_f32(bits));
        }
    } else {
        for idx in 0..count {
            out.push(f32_at(buf, base + idx * 4).unwrap_or(0.0));
        }
    }
    out
}

fn layer_norm(x: &[f32], rows: usize, cols: usize, weight: &[f32], bias: &[f32], out: &mut [f32]) {
    let inv_cols = 1.0f32 / (cols as f32);
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let mut sum = 0.0f32;
        for &v in row {
            sum += v;
        }
        let mean = sum * inv_cols;
        let mut var_sum = 0.0f32;
        for &v in row {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0f32 / (var_sum * inv_cols + LAYER_NORM_EPS).sqrt();
        for c in 0..cols {
            dst[c] = (row[c] - mean) * inv_std * weight[c] + bias[c];
        }
    }
}

fn layer_norm_indexed(
    x: &[f32],
    rows: &[usize],
    cols: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    let inv_cols = 1.0f32 / (cols as f32);
    for (dst_idx, &src_row) in rows.iter().enumerate() {
        let row = &x[src_row * cols..(src_row + 1) * cols];
        let dst = &mut out[dst_idx * cols..(dst_idx + 1) * cols];
        let mut sum = 0.0f32;
        for &v in row {
            sum += v;
        }
        let mean = sum * inv_cols;
        let mut var_sum = 0.0f32;
        for &v in row {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0f32 / (var_sum * inv_cols + LAYER_NORM_EPS).sqrt();
        for c in 0..cols {
            dst[c] = (row[c] - mean) * inv_std * weight[c] + bias[c];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_attention_tree(
    qkv: &[f32],
    anc_flat: &[usize],
    anc_ranges: &[(usize, usize)],
    c: usize,
    n_head: usize,
    head_dim: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let stride = 3 * c;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for (u, &(a_start, a_end)) in anc_ranges.iter().enumerate() {
        let chain = &anc_flat[a_start..a_end];
        let len = chain.len();
        for h in 0..n_head {
            let h_off = h * head_dim;
            let k_off = c + h_off;
            let v_off = 2 * c + h_off;

            let q_base = u * stride + h_off;
            let q = &qkv[q_base..q_base + head_dim];

            let mut max_sc = f32::NEG_INFINITY;
            for (s, &anc) in chain.iter().enumerate() {
                let k_base = anc * stride + k_off;
                let k = &qkv[k_base..k_base + head_dim];
                let sc = dot_f32_unrolled(q, k) * scale;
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

            let out_base = u * c + h_off;
            let dst = &mut out[out_base..out_base + head_dim];
            dst.fill(0.0);
            for (&anc, &prob_unnorm) in chain.iter().zip(scores[..len].iter()) {
                let w = prob_unnorm * inv_sum;
                let v_base = anc * stride + v_off;
                let v = &qkv[v_base..v_base + head_dim];
                axpy_f32_unrolled(dst, v, w);
            }
        }
    }
}
