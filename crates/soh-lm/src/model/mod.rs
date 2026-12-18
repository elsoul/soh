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

mod gpt2;
mod kv_cache;
mod llama;
mod lm_head;
mod ops;
mod tree_build;
mod tree_score;

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, AtomicU32};
use std::time::Instant;

use crate::format::{Header, ModelWeights, QuantMatrixRef};
use crate::pool::{LmPool, WorkerScratch};

use gpt2::forward_gpt2;
pub(crate) use kv_cache::PrefixKvCache;
use llama::forward_llama;
use tree_build::{build_prefix_tree, TreeBuildOutcome};
use tree_score::{prepare_llama_final_norm, score_lm_head_and_gather, LmHeadInputs};

/// Maximum cached capacity per dynamic activation scratch vector (~6 MiB
/// combined) so repeated calls avoid `mmap`/`munmap` page faults without letting
/// an unusual long input permanently bloat resident memory.
const MAX_CACHED_ACT_FLOATS: usize = 512 * 1024;

/// Reusable numerical scratch buffers and optional persistent worker pool for
/// [`score_sequences`]. Never stores user text; holds only transient
/// `f32`/`f64` layer activations and dequantized tiles.
pub(crate) struct ScratchBuffers {
    pub(super) x: Vec<f32>,
    pub(super) norm_buf: Vec<f32>,
    pub(super) qkv: Vec<f32>,
    pub(super) attn_out: Vec<f32>,
    pub(super) mlp_mid: Vec<f32>,
    pub(super) mlp_up: Vec<f32>,
    pub(super) proj_out: Vec<f32>,
    pub(super) attn_scores: Vec<f32>,
    pub(super) rope_cos: Vec<f32>,
    pub(super) rope_sin: Vec<f32>,
    pub(super) lm_shard_max_bits: Vec<AtomicU32>,
    pub(super) lm_shard_sum_bits: Vec<AtomicU32>,
    pub(super) lm_shard_ok: Vec<AtomicBool>,
    pub(super) lm_target_bits: Vec<AtomicU32>,
    pub(crate) kv_cache: PrefixKvCache,
    pub(super) worker_scratch: WorkerScratch,
    pub(super) pool: LmPool,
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
            lm_shard_max_bits: Vec::new(),
            lm_shard_sum_bits: Vec::new(),
            lm_shard_ok: Vec::new(),
            lm_target_bits: Vec::new(),
            kv_cache: PrefixKvCache::default(),
            worker_scratch: WorkerScratch::default(),
            pool: LmPool::new(total_threads),
        }
    }

    pub(crate) fn clear_kv_cache(&mut self) {
        self.kv_cache.clear_and_zeroize();
    }

    pub(super) fn shrink_if_oversized(&mut self) {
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
/// `lm_head` skip and intra-conversion KV-cache reuse in tests; contains zero user text).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScoreStats {
    pub total_nodes: usize,
    pub lm_head_nodes: usize,
    pub cached_prefix_nodes: usize,
    pub cached_lse_nodes: usize,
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
    score_sequences_cached(
        buf,
        header,
        weights,
        sequences,
        score_from_pos,
        deadline,
        scratch,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_sequences_cached(
    buf: &[u8],
    header: &Header,
    weights: &ModelWeights,
    sequences: &[Vec<u32>],
    score_from_pos: usize,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
    allow_kv_cache: bool,
) -> Option<Vec<f32>> {
    score_sequences_with_stats_cached(
        buf,
        header,
        weights,
        sequences,
        score_from_pos,
        deadline,
        scratch,
        allow_kv_cache,
    )
    .map(|(scores, _stats)| scores)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn score_sequences_with_stats(
    buf: &[u8],
    header: &Header,
    weights: &ModelWeights,
    sequences: &[Vec<u32>],
    score_from_pos: usize,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
) -> Option<(Vec<f32>, ScoreStats)> {
    score_sequences_with_stats_cached(
        buf,
        header,
        weights,
        sequences,
        score_from_pos,
        deadline,
        scratch,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_sequences_with_stats_cached(
    buf: &[u8],
    header: &Header,
    weights: &ModelWeights,
    sequences: &[Vec<u32>],
    score_from_pos: usize,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
    allow_kv_cache: bool,
) -> Option<(Vec<f32>, ScoreStats)> {
    if sequences.is_empty() {
        return Some((Vec::new(), ScoreStats::default()));
    }
    if let Some(dl) = deadline {
        if Instant::now() >= dl {
            return None;
        }
    }

    let mut tree = match build_prefix_tree(header, sequences, score_from_pos)? {
        TreeBuildOutcome::NoTargets { total_nodes } => {
            return Some((
                vec![0.0; sequences.len()],
                ScoreStats {
                    total_nodes,
                    lm_head_nodes: 0,
                    cached_prefix_nodes: 0,
                    cached_lse_nodes: 0,
                },
            ));
        }
        TreeBuildOutcome::Active(tree) => tree,
    };

    // Wake persistent P-core workers once up front so thread wakeup overlaps
    // KV-cache/embedding setup and all intra-pass projections stay lock-free;
    // drops automatically on return so workers sleep at 0% idle CPU.
    let _batch_guard = scratch.pool.enter_batch();

    let hit_cids =
        tree.resolve_kv_cache_hits(header, weights, allow_kv_cache, &mut scratch.kv_cache);
    let lm_nodes = tree.compact_scored_nodes();

    let c = header.n_embd as usize;
    let n_head = header.n_head as usize;
    let head_dim = c / n_head;
    let i_dim = header.n_inner as usize;
    let u_count = tree.node_token.len();
    let lm_u_count = lm_nodes.len();

    // 1–3. Architecture-specific embedding, transformer layers, and final norm.
    let mut local_cid: Vec<u32> = Vec::new();
    let mut lm_u_to_unswept: Vec<usize> = Vec::new();
    let mut unswept_count = lm_u_count;
    let mut cached_lse_nodes = 0usize;
    let lm_head_weight: &QuantMatrixRef = match weights {
        ModelWeights::Gpt2(w) => {
            if !forward_gpt2(
                buf,
                w,
                &tree.node_token,
                &tree.node_pos,
                &tree.anc_flat,
                &tree.anc_ranges,
                &lm_nodes,
                tree.max_active_len,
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
            local_cid = forward_llama(
                buf,
                header,
                w,
                &tree.node_token,
                &tree.node_pos,
                &tree.node_parent,
                &tree.anc_flat,
                &tree.anc_ranges,
                &hit_cids,
                tree.max_active_len,
                c,
                n_head,
                usize::from(header.n_kv_head),
                head_dim,
                i_dim,
                allow_kv_cache,
                deadline,
                scratch,
            )?;

            (unswept_count, cached_lse_nodes) = prepare_llama_final_norm(
                header,
                w,
                &lm_nodes,
                &local_cid,
                u_count,
                allow_kv_cache,
                &mut lm_u_to_unswept,
                scratch,
            );
            w.lm_head.as_ref().unwrap_or(&w.embed_tokens)
        }
    };

    score_lm_head_and_gather(
        buf,
        header,
        lm_head_weight,
        LmHeadInputs {
            targets: &tree.targets,
            lm_nodes: &lm_nodes,
            local_cid: &local_cid,
            lm_u_to_unswept: &lm_u_to_unswept,
            u_count,
            unswept_count,
            cached_prefix_nodes: hit_cids.len(),
            cached_lse_nodes,
            num_sequences: sequences.len(),
            allow_kv_cache,
        },
        deadline,
        scratch,
    )
}
