//! Batched quantized (Q8_0 / Q6_0) GPT-2 & Llama forward pass with exact
//! causal prefix-tree batching and online tiled `lm_head` log-sum-exp scoring.
//!
//! Computes exact `score_scale * sum_{t=score_from_pos..L-2} log P(x_{t+1} | x_0..x_t)`
//! (`add_eos = false`) for a shortlist of candidate sequences without
//! materializing the full `[U, vocab_size]` logit matrix.
//!
//! Prefix-tree batching: candidates sharing any causal prefix `seq[0..=t]`
//! (always true at `t = 0` BOS, and frequently across shared leading segments
//! in IME N-best shortlists) are merged into a single tree node across all
//! transformer layers and `lm_head`. Because attention is strictly causal,
//! each node attends only to its ancestors, producing mathematically identical
//! activations while cutting FLOPs by 1.5–2.5x on realistic Japanese sentences.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::format::{
    f16_to_f32, f32_at, u16_at, Gpt2Weights, Header, LlamaWeights, ModelWeights, QuantMatrixRef,
};
use crate::gemm::{
    fast_exp_neg, linear_quant_group, lm_head_tile_lse_row, lm_head_tile_lse_row_unscaled,
    sgemm_nt, sgemm_nt_q8, swiglu_inplace_fast, tile_rows_for_lm_head, unpack_q6_0_to_f32,
    LinearTarget,
};
use crate::pool::{LmPool, WorkerScratch};

const LAYER_NORM_EPS: f32 = 1e-5;
const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2 / pi)

/// Minimum `lm_u_count * vocab_size` elements before parallelizing `lm_head`
/// across worker threads (avoids wake overhead on tiny synthetic vocabularies).
const PARALLEL_LM_HEAD_MIN_ELEMS: usize = 65_536;

/// Maximum cached capacity per dynamic activation scratch vector (~6 MiB
/// combined) so repeated calls avoid `mmap`/`munmap` page faults without letting
/// an unusual long input permanently bloat resident memory.
const MAX_CACHED_ACT_FLOATS: usize = 512 * 1024;

/// Reusable numerical scratch buffers and optional persistent worker pool for
/// [`score_sequences`]. Never stores user text; holds only transient
/// `f32`/`f64` layer activations and dequantized tiles.
pub(crate) struct ScratchBuffers {
    x: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_mid: Vec<f32>,
    mlp_up: Vec<f32>,
    proj_out: Vec<f32>,
    attn_scores: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    worker_scratch: WorkerScratch,
    pool: LmPool,
}

impl Default for ScratchBuffers {
    fn default() -> ScratchBuffers {
        ScratchBuffers::with_threads(1)
    }
}

impl ScratchBuffers {
    pub(crate) fn with_threads(total_threads: usize) -> ScratchBuffers {
        ScratchBuffers {
            x: Vec::new(),
            norm_buf: Vec::new(),
            qkv: Vec::new(),
            attn_out: Vec::new(),
            mlp_mid: Vec::new(),
            mlp_up: Vec::new(),
            proj_out: Vec::new(),
            attn_scores: Vec::new(),
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            worker_scratch: WorkerScratch::default(),
            pool: LmPool::new(total_threads),
        }
    }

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
        cap(&mut self.mlp_up, MAX_CACHED_ACT_FLOATS);
        cap(&mut self.proj_out, MAX_CACHED_ACT_FLOATS);
        self.worker_scratch.shrink_if_oversized();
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
    // (the final token is only a prediction target when `add_eos = false`)
    // using a flat sibling-linked trie and flat ancestor buffer (zero HashMap,
    // zero per-node Vec heap allocations, dropped at function exit so zero user
    // token IDs ever persist across conversions).
    let est_nodes: usize = sequences
        .iter()
        .map(|s| s.len().saturating_sub(1))
        .sum::<usize>()
        .max(1);
    let mut node_token: Vec<u32> = Vec::with_capacity(est_nodes);
    let mut node_pos: Vec<usize> = Vec::with_capacity(est_nodes);
    let mut first_child: Vec<u32> = Vec::with_capacity(est_nodes);
    let mut next_sibling: Vec<u32> = Vec::with_capacity(est_nodes);
    let mut root_first: u32 = u32::MAX;
    let mut anc_flat: Vec<usize> = Vec::with_capacity(est_nodes.saturating_mul(8));
    let mut anc_ranges: Vec<(usize, usize)> = Vec::with_capacity(est_nodes);
    let mut targets: Vec<(usize, usize, u32)> = Vec::with_capacity(est_nodes);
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
            let mut cur = if t == 0 {
                root_first
            } else {
                first_child[prev_node]
            };
            let mut found = None;
            while cur != u32::MAX {
                let idx = cur as usize;
                if node_token[idx] == tok {
                    found = Some(idx);
                    break;
                }
                cur = next_sibling[idx];
            }
            let u = match found {
                Some(existing) => existing,
                None => {
                    let idx = node_token.len();
                    let idx_u32 = u32::try_from(idx).ok()?;
                    node_token.push(tok);
                    node_pos.push(t);
                    first_child.push(u32::MAX);
                    if t == 0 {
                        next_sibling.push(root_first);
                        root_first = idx_u32;
                        let start = anc_flat.len();
                        anc_flat.push(idx);
                        anc_ranges.push((start, anc_flat.len()));
                    } else {
                        next_sibling.push(first_child[prev_node]);
                        first_child[prev_node] = idx_u32;
                        let (p_start, p_end) = anc_ranges[prev_node];
                        let start = anc_flat.len();
                        anc_flat.extend_from_within(p_start..p_end);
                        anc_flat.push(idx);
                        anc_ranges.push((start, anc_flat.len()));
                    }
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

    // 1–3. Architecture-specific embedding, transformer layers, and final norm
    // (written densely into `scratch.norm_buf[..lm_u_count * c]`).
    let lm_head_weight: &QuantMatrixRef = match weights {
        ModelWeights::Gpt2(w) => {
            if !forward_gpt2(
                buf,
                w,
                &node_token,
                &node_pos,
                &anc_flat,
                &anc_ranges,
                &lm_nodes,
                max_active_len,
                c,
                n_head,
                head_dim,
                i_dim,
                deadline,
                scratch,
            ) {
                return None;
            }
            &w.wte
        }
        ModelWeights::Llama(w) => {
            if !forward_llama(
                buf,
                header,
                w,
                &node_token,
                &node_pos,
                &anc_flat,
                &anc_ranges,
                &lm_nodes,
                max_active_len,
                c,
                n_head,
                usize::from(header.n_kv_head),
                head_dim,
                i_dim,
                deadline,
                scratch,
            ) {
                return None;
            }
            w.lm_head.as_ref().unwrap_or(&w.embed_tokens)
        }
    };

    let lm_norm = &scratch.norm_buf[..lm_u_count * c];

    // 4. Tiled `lm_head` (Q8_0 or Q6_0) with online log-sum-exp over only the
    // `lm_u_count` scored nodes. Parallelizes across vocabulary shards in a
    // single pool dispatch when multiple threads are available.
    let tile_n = tile_rows_for_lm_head(c).min(vocab_size);
    let mut row_max = vec![f32::NEG_INFINITY; lm_u_count];
    let mut row_sum_exp = vec![0.0f32; lm_u_count];
    let mut target_logits = vec![0.0f32; targets.len()];

    let threads = scratch.pool.total_threads();
    if threads <= 1
        || vocab_size < 64
        || lm_u_count.saturating_mul(vocab_size) < PARALLEL_LM_HEAD_MIN_ELEMS
    {
        let mut target_hits = Vec::new();
        if !sweep_lm_head_shard(
            buf,
            lm_head_weight,
            lm_norm,
            lm_u_count,
            c,
            0,
            vocab_size,
            tile_n,
            &targets,
            deadline,
            None,
            &mut scratch.worker_scratch,
            &mut row_max,
            &mut row_sum_exp,
            &mut target_hits,
        ) {
            return None;
        }
        for (slot_idx, val) in target_hits {
            target_logits[slot_idx] = val;
        }
    } else {
        struct ShardOut {
            row_max: Vec<f32>,
            row_sum_exp: Vec<f32>,
            target_hits: Vec<(usize, f32)>,
            ok: bool,
        }

        let blocks = vocab_size.div_ceil(4);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
        for tid in 0..threads {
            let b0 = (tid * blocks) / threads;
            let b1 = ((tid + 1) * blocks) / threads;
            let v0 = (b0 * 4).min(vocab_size);
            let v1 = (b1 * 4).min(vocab_size);
            if v0 < v1 {
                ranges.push((v0, v1));
            }
        }

        let task_count = ranges.len();
        let shard_slots: Vec<Mutex<Option<ShardOut>>> =
            (0..task_count).map(|_| Mutex::new(None)).collect();
        let aborted = AtomicBool::new(false);

        scratch
            .pool
            .execute(task_count, &mut scratch.worker_scratch, |tid, ws| {
                let (v0, v1) = ranges[tid];
                let mut local_max = vec![f32::NEG_INFINITY; lm_u_count];
                let mut local_sum = vec![0.0f32; lm_u_count];
                let mut local_hits = Vec::new();
                let ok = sweep_lm_head_shard(
                    buf,
                    lm_head_weight,
                    lm_norm,
                    lm_u_count,
                    c,
                    v0,
                    v1,
                    tile_n,
                    &targets,
                    deadline,
                    Some(&aborted),
                    ws,
                    &mut local_max,
                    &mut local_sum,
                    &mut local_hits,
                );
                if !ok {
                    aborted.store(true, Ordering::Relaxed);
                }
                if let Ok(mut slot) = shard_slots[tid].lock() {
                    *slot = Some(ShardOut {
                        row_max: local_max,
                        row_sum_exp: local_sum,
                        target_hits: local_hits,
                        ok,
                    });
                }
            });

        if aborted.load(Ordering::Relaxed) {
            return None;
        }
        for slot in &shard_slots {
            let Ok(mut guard) = slot.lock() else {
                return None;
            };
            let shard = guard.take()?;
            if !shard.ok {
                return None;
            }
            for (slot_idx, val) in shard.target_hits {
                target_logits[slot_idx] = val;
            }
            for lm_u in 0..lm_u_count {
                let m_s = shard.row_max[lm_u];
                let s_s = shard.row_sum_exp[lm_u];
                if !m_s.is_finite() {
                    continue;
                }
                let old_max = row_max[lm_u];
                let new_max = old_max.max(m_s);
                let carry = if old_max.is_finite() {
                    row_sum_exp[lm_u] * fast_exp_neg(old_max - new_max)
                } else {
                    0.0f32
                };
                row_max[lm_u] = new_max;
                row_sum_exp[lm_u] = carry + s_s * fast_exp_neg(m_s - new_max);
            }
        }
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

    let score_scale = f64::from(header.score_scale);
    let scores: Vec<f32> = sums.into_iter().map(|s| (s * score_scale) as f32).collect();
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

/// Sweeps vocabulary rows `vocab_start..vocab_end` in L2-hot tiles of `tile_n`
/// rows, accumulating online log-sum-exp into `(row_max, row_sum_exp)` and
/// recording target logits for any target inside `vocab_start..vocab_end`.
#[allow(clippy::too_many_arguments)]
fn sweep_lm_head_shard(
    buf: &[u8],
    lm_head_weight: &QuantMatrixRef,
    lm_norm: &[f32],
    lm_u_count: usize,
    c: usize,
    vocab_start: usize,
    vocab_end: usize,
    tile_n: usize,
    targets: &[(usize, usize, u32)],
    deadline: Option<Instant>,
    aborted: Option<&AtomicBool>,
    ws: &mut WorkerScratch,
    row_max: &mut [f32],
    row_sum_exp: &mut [f32],
    target_hits: &mut Vec<(usize, f32)>,
) -> bool {
    let w_tile = &mut ws.w_tile;
    let y_tile = &mut ws.y_tile;
    let span = vocab_end - vocab_start;
    let max_tn = tile_n.min(span);
    if w_tile.len() < max_tn * c {
        w_tile.resize(max_tn * c, 0.0);
    }
    if y_tile.len() < lm_u_count * max_tn {
        y_tile.resize(lm_u_count * max_tn, 0.0);
    }

    let mut tile_start = vocab_start;
    while tile_start < vocab_end {
        if let Some(flag) = aborted {
            if flag.load(Ordering::Relaxed) {
                return false;
            }
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return false;
            }
        }
        let tile_end = (tile_start + tile_n).min(vocab_end);
        let tn = tile_end - tile_start;
        match lm_head_weight {
            QuantMatrixRef::Q8(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                sgemm_nt_q8(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    w_tile,
                    &mut y_tile[..lm_u_count * tn],
                );

                let scales = &w.scales[tile_start..tile_end];
                // Capture scaled target logits before `lm_head_tile_lse_row`
                // overwrites `y_tile` in-place with shifted exponentials.
                for (slot_idx, &(_b, lm_u, target_id)) in targets.iter().enumerate() {
                    let tid = target_id as usize;
                    if tid >= tile_start && tid < tile_end {
                        let local = tid - tile_start;
                        target_hits.push((slot_idx, y_tile[lm_u * tn + local] * scales[local]));
                    }
                }
                for lm_u in 0..lm_u_count {
                    let row = &mut y_tile[lm_u * tn..(lm_u + 1) * tn];
                    if !lm_head_tile_lse_row(
                        row,
                        scales,
                        &mut row_max[lm_u],
                        &mut row_sum_exp[lm_u],
                    ) {
                        return false;
                    }
                }
            }
            QuantMatrixRef::Q6(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                unpack_q6_0_to_f32(raw, &mut w_tile[..tn * c], tn, c);
                sgemm_nt(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    &w_tile[..tn * c],
                    &mut y_tile[..lm_u_count * tn],
                );

                // Q6_0 unpacking already applied per-block scales.
                for (slot_idx, &(_b, lm_u, target_id)) in targets.iter().enumerate() {
                    let tid = target_id as usize;
                    if tid >= tile_start && tid < tile_end {
                        let local = tid - tile_start;
                        target_hits.push((slot_idx, y_tile[lm_u * tn + local]));
                    }
                }
                for lm_u in 0..lm_u_count {
                    let row = &mut y_tile[lm_u * tn..(lm_u + 1) * tn];
                    if !lm_head_tile_lse_row_unscaled(
                        row,
                        &mut row_max[lm_u],
                        &mut row_sum_exp[lm_u],
                    ) {
                        return false;
                    }
                }
            }
        }
        tile_start = tile_end;
    }
    true
}

#[inline]
fn embed_row(buf: &[u8], mat: &QuantMatrixRef, tok_id: usize, dst: &mut [f32]) {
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
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_gpt2(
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

#[allow(clippy::too_many_arguments)]
fn forward_llama(
    buf: &[u8],
    header: &Header,
    weights: &LlamaWeights,
    node_token: &[u32],
    node_pos: &[usize],
    anc_flat: &[usize],
    anc_ranges: &[(usize, usize)],
    lm_nodes: &[usize],
    max_active_len: usize,
    c: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    i_dim: usize,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
) -> bool {
    let u_count = node_token.len();
    let lm_u_count = lm_nodes.len();
    let kv_dim = n_kv_head * head_dim;
    let half = head_dim / 2;
    let eps = header.rms_norm_eps;

    // 1. Token embeddings for unique prefix-tree nodes.
    scratch.x.resize(u_count * c, 0.0);
    for (u, &tok) in node_token.iter().enumerate() {
        let tok_id = tok as usize;
        let dst = &mut scratch.x[u * c..(u + 1) * c];
        embed_row(buf, &weights.embed_tokens, tok_id, dst);
    }

    // Precompute RoPE cos/sin table for positions `0..max_active_len`.
    scratch.rope_cos.resize(max_active_len * half, 0.0);
    scratch.rope_sin.resize(max_active_len * half, 0.0);
    fill_rope_tables(
        max_active_len,
        head_dim,
        header.rope_theta,
        &mut scratch.rope_cos[..max_active_len * half],
        &mut scratch.rope_sin[..max_active_len * half],
    );

    // Reuse scratch buffers across conversions.
    scratch.norm_buf.resize(u_count * c, 0.0);
    scratch.qkv.resize(u_count * (c + 2 * kv_dim), 0.0);
    scratch.attn_out.resize(u_count * c, 0.0);
    scratch.mlp_mid.resize(u_count * i_dim, 0.0);
    scratch.mlp_up.resize(u_count * i_dim, 0.0);
    scratch.proj_out.resize(u_count * c, 0.0);
    scratch.attn_scores.resize(max_active_len, 0.0);

    let x = &mut scratch.x[..u_count * c];
    let norm_buf = &mut scratch.norm_buf[..u_count * c];
    let (q, kv_rest) = scratch.qkv[..u_count * (c + 2 * kv_dim)].split_at_mut(u_count * c);
    let (k, v) = kv_rest.split_at_mut(u_count * kv_dim);
    let attn_out = &mut scratch.attn_out[..u_count * c];
    let mlp_mid = &mut scratch.mlp_mid[..u_count * i_dim];
    let mlp_up = &mut scratch.mlp_up[..u_count * i_dim];
    let proj_out = &mut scratch.proj_out[..u_count * c];
    let attn_scores = &mut scratch.attn_scores[..max_active_len];
    let rope_cos = &scratch.rope_cos[..max_active_len * half];
    let rope_sin = &scratch.rope_sin[..max_active_len * half];
    let worker_scratch = &mut scratch.worker_scratch;
    let pool = &mut scratch.pool;

    // 2. Llama transformer layers over unique prefix-tree nodes.
    for layer in &weights.layers {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return false;
            }
        }

        rms_norm(x, u_count, c, &layer.input_layernorm_weight, eps, norm_buf);

        if !linear_quant_group(
            buf,
            norm_buf,
            u_count,
            &mut [
                LinearTarget {
                    weight: &layer.q_proj,
                    bias: None,
                    out: q,
                },
                LinearTarget {
                    weight: &layer.k_proj,
                    bias: None,
                    out: k,
                },
                LinearTarget {
                    weight: &layer.v_proj,
                    bias: None,
                    out: v,
                },
            ],
            pool,
            worker_scratch,
            deadline,
        ) {
            return false;
        }

        apply_rope_split_half(q, node_pos, n_head, head_dim, rope_cos, rope_sin);
        apply_rope_split_half(k, node_pos, n_kv_head, head_dim, rope_cos, rope_sin);

        causal_attention_tree_gqa(
            q,
            k,
            v,
            anc_flat,
            anc_ranges,
            n_head,
            n_kv_head,
            head_dim,
            attn_scores,
            attn_out,
        );

        if !linear_quant_group(
            buf,
            attn_out,
            u_count,
            &mut [LinearTarget {
                weight: &layer.o_proj,
                bias: None,
                out: proj_out,
            }],
            pool,
            worker_scratch,
            deadline,
        ) {
            return false;
        }
        add_inplace(x, proj_out);

        rms_norm(
            x,
            u_count,
            c,
            &layer.post_attention_layernorm_weight,
            eps,
            norm_buf,
        );
        if !linear_quant_group(
            buf,
            norm_buf,
            u_count,
            &mut [
                LinearTarget {
                    weight: &layer.gate_proj,
                    bias: None,
                    out: mlp_mid,
                },
                LinearTarget {
                    weight: &layer.up_proj,
                    bias: None,
                    out: mlp_up,
                },
            ],
            pool,
            worker_scratch,
            deadline,
        ) {
            return false;
        }
        swiglu_inplace(mlp_mid, mlp_up);

        if !linear_quant_group(
            buf,
            mlp_mid,
            u_count,
            &mut [LinearTarget {
                weight: &layer.down_proj,
                bias: None,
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

    // 3. Final RMSNorm on only the `lm_u_count` scored prefix-tree nodes.
    let lm_norm = &mut norm_buf[..lm_u_count * c];
    rms_norm_indexed(x, lm_nodes, c, &weights.norm_weight, eps, lm_norm);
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

#[inline(always)]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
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
fn axpy_f32_unrolled(dst: &mut [f32], src: &[f32], w: f32) {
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
fn sum_sq_f32_unrolled(row: &[f32]) -> f32 {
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

#[inline]
fn rms_norm(x: &[f32], rows: usize, cols: usize, weight: &[f32], eps: f32, out: &mut [f32]) {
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
fn rms_norm_indexed(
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
fn fill_rope_tables(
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
fn apply_rope_split_half(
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

#[allow(clippy::too_many_arguments)]
fn causal_attention_tree_gqa(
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

#[inline]
fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    swiglu_inplace_fast(gate, up);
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

    #[test]
    fn rms_norm_rope_and_swiglu_match_reference_formulas() {
        // RMSNorm
        let x = [1.0f32, -2.0, 3.0, -4.0];
        let w = [0.5f32, 1.0, 1.5, 2.0];
        let mut out = [0.0f32; 4];
        rms_norm(&x, 1, 4, &w, 1e-5, &mut out);
        let inv_rms = 1.0f32 / ((1.0f32 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-5).sqrt();
        for i in 0..4 {
            assert!((out[i] - x[i] * inv_rms * w[i]).abs() < 1e-6);
        }

        // RoPE split-half: pos 0 is identity; pos 1 rotates (i, i+half) by angle freq_i
        let head_dim = 4;
        let mut cos = vec![0.0f32; 2 * 2];
        let mut sin = vec![0.0f32; 2 * 2];
        fill_rope_tables(2, head_dim, 10_000.0, &mut cos, &mut sin);
        let orig = [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        let mut rot = orig;
        apply_rope_split_half(&mut rot, &[0, 1], 1, head_dim, &cos, &sin);
        for d in 0..4 {
            assert!((rot[d] - orig[d]).abs() < 1e-6, "pos 0 must be identity");
        }
        // pos 1, i=0 -> freq = 1.0, angle = 1.0 rad
        let c0 = 1.0f32.cos();
        let s0 = 1.0f32.sin();
        assert!((rot[4] - (1.0 * c0 - 3.0 * s0)).abs() < 1e-6);
        assert!((rot[6] - (3.0 * c0 + 1.0 * s0)).abs() < 1e-6);
        // pos 1, i=1 -> freq = 1/100 = 0.01, angle = 0.01 rad
        let c1 = 0.01f32.cos();
        let s1 = 0.01f32.sin();
        assert!((rot[5] - (2.0 * c1 - 4.0 * s1)).abs() < 1e-6);
        assert!((rot[7] - (4.0 * c1 + 2.0 * s1)).abs() < 1e-6);

        // SwiGLU across negative, zero, and positive values including large magnitudes
        let mut gate = [-100.0f32, -5.0, -1.0, 0.0, 1.0, 5.0, 100.0];
        let up = [2.0f32, -1.5, 0.5, 3.0, -2.0, 1.0, 0.25];
        let expected: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let s = if g >= 0.0 {
                    g / (1.0 + (-g).exp())
                } else {
                    let e = g.exp();
                    (g * e) / (1.0 + e)
                };
                s * u
            })
            .collect();
        swiglu_inplace(&mut gate, &up);
        for (got, exp) in gate.iter().zip(expected.iter()) {
            assert!(
                (got - exp).abs() < 1e-5,
                "swiglu mismatch: got={got} exp={exp}"
            );
        }
    }

    #[test]
    fn parallel_lm_head_and_forward_match_single_threaded_scores() {
        use crate::format::{
            encode_sohlm_v2, parse_file, LlamaLayerSpec, LlamaModelSpec, FLAG_UNTIED_LM_HEAD,
            PIECE_TYPE_CONTROL, PIECE_TYPE_NORMAL, PIECE_TYPE_UNKNOWN, QUANT_Q8_0,
        };

        // Construct a synthetic Q8_0 Llama model with vocab=4096 so
        // `lm_u_count * vocab_size >= PARALLEL_LM_HEAD_MIN_ELEMS` (65_536) and
        // `linear_quant_group` exercises the 4-thread pool on both macOS and Linux.
        let vocab = 4096usize;
        let c = 64usize;
        let i_dim = 128usize;
        let mut pieces: Vec<(String, u8, f32)> = Vec::with_capacity(vocab);
        pieces.push(("<unk>".to_owned(), PIECE_TYPE_UNKNOWN, 0.0));
        pieces.push(("<s>".to_owned(), PIECE_TYPE_CONTROL, 0.0));
        for idx in 2..vocab {
            pieces.push((format!("t{idx}"), PIECE_TYPE_NORMAL, -(idx as f32) * 0.001));
        }

        let make_mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|j| (((j * (seed * 13 + 7) + seed) % 31) as f32 - 15.0) * 0.015)
                .collect()
        };
        let layer = LlamaLayerSpec {
            input_layernorm_weight: vec![1.0; c],
            q_proj: make_mat(c, c, 1),
            k_proj: make_mat(c, c, 2),
            v_proj: make_mat(c, c, 3),
            o_proj: make_mat(c, c, 4),
            post_attention_layernorm_weight: vec![1.0; c],
            gate_proj: make_mat(i_dim, c, 5),
            up_proj: make_mat(i_dim, c, 6),
            down_proj: make_mat(c, i_dim, 7),
        };
        let spec = LlamaModelSpec {
            label: "par-test-llama",
            vocab_size: vocab as u32,
            n_positions: 64,
            n_embd: c as u32,
            n_layer: 1,
            n_head: 4,
            n_kv_head: 4,
            n_inner: i_dim as u32,
            quant_kind: QUANT_Q8_0,
            flags: FLAG_UNTIED_LM_HEAD,
            bos_id: 1,
            unk_id: 0,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            score_scale: 1.15,
            pieces,
            charsmap: Vec::new(),
            embed_tokens: make_mat(vocab, c, 8),
            layers: vec![layer],
            norm_weight: vec![1.0; c],
            lm_head: Some(make_mat(vocab, c, 9)),
        };
        let bytes = encode_sohlm_v2(&spec).unwrap();
        let parsed = parse_file(&bytes).unwrap();

        // 4 distinct sequences -> >= 20 unique scored nodes (`20 * 4096 = 81_920 >= 65_536`).
        let sequences: Vec<Vec<u32>> = vec![
            vec![1, 10, 20, 30, 40, 50, 60, 70],
            vec![1, 10, 21, 31, 41, 51, 61, 71],
            vec![1, 10, 22, 32, 42, 52, 62, 72],
            vec![1, 10, 23, 33, 43, 53, 63, 73],
        ];

        let mut single = ScratchBuffers::with_threads(1);
        let mut parallel = ScratchBuffers::with_threads(4);
        let s1 = score_sequences(
            &bytes,
            &parsed.header,
            &parsed.weights,
            &sequences,
            0,
            None,
            &mut single,
        )
        .expect("single-threaded score");
        let s4 = score_sequences(
            &bytes,
            &parsed.header,
            &parsed.weights,
            &sequences,
            0,
            None,
            &mut parallel,
        )
        .expect("parallel score");

        assert_eq!(s1.len(), s4.len());
        for (idx, (&a, &b)) in s1.iter().zip(s4.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "seq {idx}: single={a} parallel={b}");
        }
    }
}
