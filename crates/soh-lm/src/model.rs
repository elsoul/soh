//! Batched Q8_0 GPT-2 forward pass with exact causal prefix-tree batching and
//! online tiled `lm_head` log-sum-exp scoring.
//!
//! Computes exact `sum_{t=0..L-2} log P(x_{t+1} | x_0..x_t)` (`add_eos = false`)
//! for a shortlist of candidate sequences without materializing the full
//! `[U, vocab_size]` logit matrix.
//!
//! Prefix-tree batching: candidates sharing any causal prefix `seq[0..=t]`
//! (always true at `t = 0` BOS, and frequently across shared leading segments
//! in IME N-best shortlists) are merged into a single tree node across all
//! transformer layers and `lm_head`. Because attention is strictly causal,
//! each node attends only to its ancestors, producing mathematically identical
//! activations while cutting FLOPs by 1.5–2.5x on realistic Japanese sentences.

use std::collections::HashMap;
use std::time::Instant;

use crate::format::{f16_to_f32, f32_at, u16_at, Header, ModelWeights};
use crate::gemm::{
    fast_exp_neg, linear_q8_0, lm_head_tile_lse_row, sgemm_nt, tile_rows_for_lm_head,
    unpack_i8_to_f32,
};

const LAYER_NORM_EPS: f32 = 1e-5;
const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2 / pi)

/// Maximum cached capacity per dynamic activation/tile scratch vector (~6 MiB
/// combined) so repeated calls avoid `mmap`/`munmap` page faults without letting
/// an unusual long input permanently bloat resident memory.
const MAX_CACHED_TILE_FLOATS: usize = 1024 * 1024 + 65_536;
const MAX_CACHED_ACT_FLOATS: usize = 512 * 1024;

/// Reusable numerical scratch buffers for [`score_sequences`]. Never stores user
/// text; holds only transient `f32`/`f64` layer activations and dequantized tiles.
#[derive(Default)]
pub(crate) struct ScratchBuffers {
    x: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_mid: Vec<f32>,
    proj_out: Vec<f32>,
    attn_scores: Vec<f32>,
    w_tile: Vec<f32>,
    y_tile: Vec<f32>,
}

impl ScratchBuffers {
    fn shrink_if_oversized(&mut self) {
        fn cap(v: &mut Vec<f32>, limit: usize) {
            if v.capacity() > limit {
                v.clear();
                v.shrink_to(limit);
            }
        }
        cap(&mut self.x, MAX_CACHED_ACT_FLOATS);
        cap(&mut self.norm_buf, MAX_CACHED_ACT_FLOATS);
        cap(&mut self.qkv, MAX_CACHED_ACT_FLOATS);
        cap(&mut self.attn_out, MAX_CACHED_ACT_FLOATS);
        cap(&mut self.mlp_mid, MAX_CACHED_ACT_FLOATS);
        cap(&mut self.proj_out, MAX_CACHED_ACT_FLOATS);
        cap(&mut self.w_tile, MAX_CACHED_TILE_FLOATS);
        cap(&mut self.y_tile, MAX_CACHED_TILE_FLOATS);
    }
}

/// Per-call prefix-tree and `lm_head` node counts (used to verify shared-prefix
/// `lm_head` skip in tests; contains zero user text).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScoreStats {
    pub total_nodes: usize,
    pub lm_head_nodes: usize,
}

/// Evaluates batched sequence log-likelihoods (`add_eos = false`), summing
/// token log-probabilities for prediction positions `t >= score_from_pos`.
///
/// Passing `score_from_pos = 0` computes full exact `sum_{t=0..L-2} log P(x_{t+1} | x_0..x_t)`.
/// Passing `score_from_pos = lcp_len.saturating_sub(1)` skips Final LayerNorm
/// and the `vocab_size`-wide `lm_head` on every shared prefix node while keeping
/// full causal attention across all `u_count` prefix-tree nodes and exact
/// pairwise score deltas `scores[i] - scores[j]`.
///
/// Returns `None` immediately if `deadline` elapses between layers or
/// `lm_head` tiles, or if any sequence exceeds `header.n_positions`.
pub(crate) fn score_sequences(
    buf: &[u8],
    header: &Header,
    weights: &ModelWeights,
    sequences: &[Vec<u32>],
    score_from_pos: usize,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
) -> Option<Vec<f32>> {
    score_sequences_with_stats(
        buf,
        header,
        weights,
        sequences,
        score_from_pos,
        deadline,
        scratch,
    )
    .map(|(scores, _stats)| scores)
}

pub(crate) fn score_sequences_with_stats(
    buf: &[u8],
    header: &Header,
    weights: &ModelWeights,
    sequences: &[Vec<u32>],
    score_from_pos: usize,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
) -> Option<(Vec<f32>, ScoreStats)> {
    if sequences.is_empty() {
        return Some((Vec::new(), ScoreStats::default()));
    }
    if let Some(dl) = deadline {
        if Instant::now() >= dl {
            return None;
        }
    }

    let c = header.n_embd as usize;
    let n_head = header.n_head as usize;
    let head_dim = c / n_head;
    let i_dim = header.n_inner as usize;
    let n_pos = header.n_positions as usize;
    let vocab_size = header.vocab_size as usize;

    // Build exact causal prefix tree over all active input positions `0..L_b-1`
    // (the final token is only a prediction target when `add_eos = false`).
    let mut prefix_to_node: HashMap<&[u32], usize> = HashMap::new();
    let mut node_token: Vec<u32> = Vec::new();
    let mut node_pos: Vec<usize> = Vec::new();
    let mut ancestors: Vec<Vec<usize>> = Vec::new();
    let mut targets: Vec<(usize, usize, u32)> = Vec::new();
    let mut max_active_len = 0usize;

    for (b, seq) in sequences.iter().enumerate() {
        if seq.len() > n_pos {
            return None;
        }
        let active_len = seq.len().saturating_sub(1);
        if active_len > max_active_len {
            max_active_len = active_len;
        }
        let mut prev_node = 0usize;
        for t in 0..active_len {
            let tok = seq[t];
            let target = seq[t + 1];
            if (tok as usize) >= vocab_size || (target as usize) >= vocab_size {
                return None;
            }
            let prefix = &seq[..=t];
            let u = match prefix_to_node.get(prefix) {
                Some(&existing) => existing,
                None => {
                    let idx = node_token.len();
                    node_token.push(tok);
                    node_pos.push(t);
                    let mut chain = if t == 0 {
                        Vec::with_capacity(1)
                    } else {
                        let mut c_anc = Vec::with_capacity(ancestors[prev_node].len() + 1);
                        c_anc.extend_from_slice(&ancestors[prev_node]);
                        c_anc
                    };
                    chain.push(idx);
                    ancestors.push(chain);
                    prefix_to_node.insert(prefix, idx);
                    idx
                }
            };
            prev_node = u;
            if t >= score_from_pos {
                targets.push((b, u, target));
            }
        }
    }

    let u_count = node_token.len();
    if u_count == 0 || targets.is_empty() {
        return Some((
            vec![0.0; sequences.len()],
            ScoreStats {
                total_nodes: u_count,
                lm_head_nodes: 0,
            },
        ));
    }

    // Compact the subset of prefix-tree nodes that actually predict a scored
    // target (`t >= score_from_pos`) into dense indices `0..lm_u_count` so
    // Final LayerNorm and tiled `lm_head` skip all shared prefix nodes.
    let mut node_to_lm = vec![usize::MAX; u_count];
    let mut lm_nodes: Vec<usize> = Vec::new();
    for &mut (_b, ref mut u, _tid) in &mut targets {
        let orig_u = *u;
        let dense = if node_to_lm[orig_u] == usize::MAX {
            let idx = lm_nodes.len();
            node_to_lm[orig_u] = idx;
            lm_nodes.push(orig_u);
            idx
        } else {
            node_to_lm[orig_u]
        };
        *u = dense;
    }
    let lm_u_count = lm_nodes.len();

    // Decode only the needed position embedding rows `0..max_active_len`.
    let wpe_rows = decode_wpe_prefix(buf, weights, max_active_len, c);

    // 1. Token + position embeddings for unique prefix-tree nodes.
    scratch.x.resize(u_count * c, 0.0);
    for u in 0..u_count {
        let tok_id = node_token[u] as usize;
        let pos = node_pos[u];
        let wte_scale = weights.wte.scales[tok_id];
        let wte_raw = weights.wte.row_bytes(buf, tok_id, tok_id + 1);
        let wpe_row = &wpe_rows[pos * c..(pos + 1) * c];
        let dst = &mut scratch.x[u * c..(u + 1) * c];
        for col in 0..c {
            dst[col] = f32::from(wte_raw[col] as i8) * wte_scale + wpe_row[col];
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
    let w_tile = &mut scratch.w_tile;
    let y_tile = &mut scratch.y_tile;

    // 2. Transformer layers over unique prefix-tree nodes.
    for layer in &weights.layers {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return None;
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
        if !linear_q8_0(
            buf,
            norm_buf,
            u_count,
            &layer.c_attn_weight,
            &layer.c_attn_bias,
            qkv,
            w_tile,
            y_tile,
            deadline,
        ) {
            return None;
        }

        causal_attention_tree(qkv, &ancestors, c, n_head, head_dim, attn_scores, attn_out);

        if !linear_q8_0(
            buf,
            attn_out,
            u_count,
            &layer.c_proj_weight,
            &layer.c_proj_bias,
            proj_out,
            w_tile,
            y_tile,
            deadline,
        ) {
            return None;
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
        if !linear_q8_0(
            buf,
            norm_buf,
            u_count,
            &layer.c_fc_weight,
            &layer.c_fc_bias,
            mlp_mid,
            w_tile,
            y_tile,
            deadline,
        ) {
            return None;
        }
        gelu_new_inplace(mlp_mid);

        if !linear_q8_0(
            buf,
            mlp_mid,
            u_count,
            &layer.mlp_proj_weight,
            &layer.mlp_proj_bias,
            proj_out,
            w_tile,
            y_tile,
            deadline,
        ) {
            return None;
        }
        add_inplace(x, proj_out);
    }

    // 3. Final LayerNorm on only the `lm_u_count` scored prefix-tree nodes,
    // written densely into `norm_buf[..lm_u_count * c]`.
    let lm_norm = &mut norm_buf[..lm_u_count * c];
    layer_norm_indexed(
        x,
        &lm_nodes,
        c,
        &weights.ln_f_weight,
        &weights.ln_f_bias,
        lm_norm,
    );

    // 4. Tiled `lm_head` (tied `wte` Q8_0) with online log-sum-exp over only
    // the `lm_u_count` scored nodes.
    let tile_n = tile_rows_for_lm_head(c).min(vocab_size);
    if w_tile.len() < tile_n * c {
        w_tile.resize(tile_n * c, 0.0);
    }
    if y_tile.len() < lm_u_count * tile_n {
        y_tile.resize(lm_u_count * tile_n, 0.0);
    }

    let mut row_max = vec![f32::NEG_INFINITY; lm_u_count];
    let mut row_sum_exp = vec![0.0f32; lm_u_count];
    let mut target_logits = vec![0.0f32; targets.len()];

    let mut tile_start = 0usize;
    while tile_start < vocab_size {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return None;
            }
        }
        let tile_end = (tile_start + tile_n).min(vocab_size);
        let tn = tile_end - tile_start;
        let raw = weights.wte.row_bytes(buf, tile_start, tile_end);
        unpack_i8_to_f32(raw, &mut w_tile[..tn * c]);
        sgemm_nt(
            lm_u_count,
            tn,
            c,
            lm_norm,
            &w_tile[..tn * c],
            &mut y_tile[..lm_u_count * tn],
        );

        let scales = &weights.wte.scales[tile_start..tile_end];
        // Capture scaled target logits before `lm_head_tile_lse_row` overwrites
        // `y_tile` in-place with shifted exponentials.
        for (slot_idx, &(_b, lm_u, target_id)) in targets.iter().enumerate() {
            let tid = target_id as usize;
            if tid >= tile_start && tid < tile_end {
                let local = tid - tile_start;
                target_logits[slot_idx] = y_tile[lm_u * tn + local] * scales[local];
            }
        }
        for lm_u in 0..lm_u_count {
            let row = &mut y_tile[lm_u * tn..(lm_u + 1) * tn];
            if !lm_head_tile_lse_row(row, scales, &mut row_max[lm_u], &mut row_sum_exp[lm_u]) {
                return None;
            }
        }

        tile_start = tile_end;
    }

    scratch.shrink_if_oversized();

    let mut lse = vec![0.0f64; lm_u_count];
    for lm_u in 0..lm_u_count {
        lse[lm_u] = f64::from(row_max[lm_u]) + f64::from(row_sum_exp[lm_u]).ln();
    }

    let mut sums = vec![0.0f64; sequences.len()];
    for (slot_idx, &(b, lm_u, _tid)) in targets.iter().enumerate() {
        sums[b] += f64::from(target_logits[slot_idx]) - lse[lm_u];
    }

    let scores: Vec<f32> = sums.into_iter().map(|s| s as f32).collect();
    if scores.iter().all(|s| s.is_finite()) {
        Some((
            scores,
            ScoreStats {
                total_nodes: u_count,
                lm_head_nodes: lm_u_count,
            },
        ))
    } else {
        None
    }
}

fn decode_wpe_prefix(buf: &[u8], weights: &ModelWeights, rows: usize, cols: usize) -> Vec<f32> {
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

fn causal_attention_tree(
    qkv: &[f32],
    ancestors: &[Vec<usize>],
    c: usize,
    n_head: usize,
    head_dim: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let stride = 3 * c;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for (u, chain) in ancestors.iter().enumerate() {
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
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[d] * k[d];
                }
                let sc = dot * scale;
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
                for d in 0..head_dim {
                    dst[d] += w * v[d];
                }
            }
        }
    }
}

#[inline]
fn gelu_new_inplace(vals: &mut [f32]) {
    for v in vals.iter_mut() {
        let x = *v;
        let z = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
        let e = fast_exp_neg(-2.0 * z.abs());
        let t = ((1.0 - e) / (1.0 + e)).copysign(z);
        *v = 0.5 * x * (1.0 + t);
    }
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_neg_and_gelu_match_libm_accurately() {
        for i in 0..=2000 {
            let x = -(i as f32) * 0.04;
            let exact = x.exp();
            let approx = fast_exp_neg(x);
            if exact > 1e-35 {
                let rel = (exact - approx).abs() / exact;
                assert!(rel < 5e-6, "x={x}: exact={exact} approx={approx} rel={rel}");
            }
        }
        let mut vals = [-5.0f32, -1.5, -0.2, 0.0, 0.2, 1.5, 5.0];
        let expected: Vec<f32> = vals
            .iter()
            .map(|&x| 0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh()))
            .collect();
        gelu_new_inplace(&mut vals);
        for (got, exp) in vals.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-5, "got={got} exp={exp}");
        }
    }
}
