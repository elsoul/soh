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

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use crate::format::{
    f16_to_f32, f32_at, u16_at, Gpt2Weights, Header, LlamaWeights, ModelWeights, QuantMatrixRef,
};
#[cfg(test)]
use crate::gemm::swiglu_inplace_fast;
use crate::gemm::{
    add_inplace_parallel, apply_rope_split_half_parallel, causal_attention_tree_gqa_parallel,
    fast_exp_neg, linear_quant_group, lm_head_tile_lse_row, lm_head_tile_lse_row_unscaled,
    rms_norm_parallel, sgemm_nt_q4, sgemm_nt_q5, sgemm_nt_q6, sgemm_nt_q8, swiglu_inplace_parallel,
    tile_rows_for_lm_head, unpack_q4_0_to_f32, unpack_q5_0_to_f32, unpack_q6_0_to_f32,
    LinearTarget,
};
use crate::pool::{LmPool, WorkerScratch};

const LAYER_NORM_EPS: f32 = 1e-5;
const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2 / pi)

/// Minimum `lm_u_count * vocab_size` elements before parallelizing `lm_head`
/// across worker threads (avoids wake overhead on tiny synthetic vocabularies).
const PARALLEL_LM_HEAD_MIN_ELEMS: usize = 32_768;

/// Maximum cached capacity per dynamic activation scratch vector (~6 MiB
/// combined) so repeated calls avoid `mmap`/`munmap` page faults without letting
/// an unusual long input permanently bloat resident memory.
const MAX_CACHED_ACT_FLOATS: usize = 512 * 1024;

/// Warm pre-allocated prefix-trie node capacity (~13.0 MiB at `d = 512, L = 12`)
/// kept hot across conversions so everyday phrases incur zero page-fault churn,
/// while long multi-clause paragraphs grow dynamically in-place up to
/// [`MAX_CONV_CACHE_NODES`] and shrink back to warm capacity on scope exit.
const WARM_CONV_CACHE_NODES: usize = 256;

/// Maximum prefix-tree nodes cached across LM passes within a single
/// conversion scope (`Pass 1 -> Pass 2 -> Pass 3 -> Stage 5/7 vetoes -> stray recovery`).
/// Zeroized and cleared unconditionally when the conversion scope ends.
const MAX_CONV_CACHE_NODES: usize = 1536;

/// Ephemeral intra-conversion Llama prefix-trie `(K_l, V_l, x_final, x_norm, lse)` cache.
///
/// Stored in **node-major layout** (`[cap_nodes, n_layer, kv_dim]`) so dynamic
/// capacity growth (`256 -> 512 -> 1024 -> 1536`) preserves all existing node
/// offsets in-place without transposition, and everyday conversions fault only
/// the touched prefix pages instead of all `1,536` slots.
///
/// Active strictly while an outer [`soh_core::SentenceReranker::begin_conversion_scope`]
/// RAII guard is live; zeroized (`fill(0)` / `fill(0.0)` / `fill(false)`) and
/// cleared immediately on scope exit so zero user token IDs, hidden states,
/// KV vectors, or log-partition scalars persist across conversions.
pub(crate) struct PrefixKvCache {
    owner_scope_id: u64,
    tokens: Vec<u32>,
    first_child: Vec<u32>,
    next_sibling: Vec<u32>,
    root_first: u32,
    count: usize,
    dirty: usize,
    cap_nodes: usize,
    n_layer: usize,
    c: usize,
    kv_dim: usize,
    /// Flat node-major `[cap_nodes, n_layer, kv_dim]` post-RoPE keys.
    k: Vec<f32>,
    /// Flat node-major `[cap_nodes, n_layer, kv_dim]` values.
    v: Vec<f32>,
    /// Flat `[cap_nodes, c]` post-layer-N hidden states (pre-Final-RMSNorm).
    x_final: Vec<f32>,
    /// Flat `[cap_nodes, c]` post-Final-RMSNorm states (for `has_lse` nodes).
    x_norm: Vec<f32>,
    /// Cached `log(sum_v exp(logit_v))` per node (`valid iff has_lse[cid]`).
    lse: Vec<f64>,
    has_lse: Vec<bool>,
}

impl Default for PrefixKvCache {
    fn default() -> Self {
        Self {
            owner_scope_id: 0,
            tokens: Vec::new(),
            first_child: Vec::new(),
            next_sibling: Vec::new(),
            root_first: u32::MAX,
            count: 0,
            dirty: 0,
            cap_nodes: 0,
            n_layer: 0,
            c: 0,
            kv_dim: 0,
            k: Vec::new(),
            v: Vec::new(),
            x_final: Vec::new(),
            x_norm: Vec::new(),
            lse: Vec::new(),
            has_lse: Vec::new(),
        }
    }
}

impl PrefixKvCache {
    fn prepare(&mut self, n_layer: usize, c: usize, kv_dim: usize) {
        let node_kv_stride = n_layer * kv_dim;
        let warm_kv = WARM_CONV_CACHE_NODES * node_kv_stride;
        let warm_x = WARM_CONV_CACHE_NODES * c;
        if self.n_layer != n_layer
            || self.c != c
            || self.kv_dim != kv_dim
            || self.cap_nodes < WARM_CONV_CACHE_NODES
            || self.k.len() < warm_kv
            || self.x_final.len() < warm_x
        {
            self.tokens.clear();
            self.first_child.clear();
            self.next_sibling.clear();
            self.root_first = u32::MAX;
            self.count = 0;
            self.dirty = 0;
            self.cap_nodes = WARM_CONV_CACHE_NODES;
            self.n_layer = n_layer;
            self.c = c;
            self.kv_dim = kv_dim;
            self.k.clear();
            self.k.resize(warm_kv, 0.0);
            self.v.clear();
            self.v.resize(warm_kv, 0.0);
            self.x_final.clear();
            self.x_final.resize(warm_x, 0.0);
            self.x_norm.clear();
            self.x_norm.resize(warm_x, 0.0);
            self.lse.clear();
            self.lse.resize(WARM_CONV_CACHE_NODES, 0.0);
            self.has_lse.clear();
            self.has_lse.resize(WARM_CONV_CACHE_NODES, false);
        }
    }

    fn ensure_node_capacity(&mut self, needed_nodes: usize) {
        let target = needed_nodes.min(MAX_CONV_CACHE_NODES);
        if target <= self.cap_nodes {
            return;
        }
        let mut new_cap = self.cap_nodes.max(WARM_CONV_CACHE_NODES);
        while new_cap < target {
            new_cap = (new_cap * 2).min(MAX_CONV_CACHE_NODES);
        }
        let kv_len = new_cap * self.n_layer * self.kv_dim;
        let x_len = new_cap * self.c;
        self.k.resize(kv_len, 0.0);
        self.v.resize(kv_len, 0.0);
        self.x_final.resize(x_len, 0.0);
        self.x_norm.resize(x_len, 0.0);
        self.lse.resize(new_cap, 0.0);
        self.has_lse.resize(new_cap, false);
        self.cap_nodes = new_cap;
    }

    #[inline]
    fn find_child(&self, parent_cid: u32, tok: u32) -> Option<u32> {
        if self.count == 0 {
            return None;
        }
        let mut cur = if parent_cid == u32::MAX {
            self.root_first
        } else {
            let p = parent_cid as usize;
            if p >= self.count {
                return None;
            }
            self.first_child[p]
        };
        while cur != u32::MAX {
            let idx = cur as usize;
            if self.tokens[idx] == tok {
                return Some(cur);
            }
            cur = self.next_sibling[idx];
        }
        None
    }

    #[inline]
    fn mark_dirty(&mut self, end_slot: usize) {
        if end_slot > self.dirty {
            self.dirty = end_slot.min(self.cap_nodes);
        }
    }

    #[inline]
    fn insert_committed_node(&mut self, parent_cid: u32, tok: u32) -> usize {
        let cid = self.count;
        debug_assert!(cid < self.cap_nodes && cid < MAX_CONV_CACHE_NODES);
        debug_assert_eq!(self.tokens.len(), cid);
        let cid_u32 = cid as u32;
        self.tokens.push(tok);
        self.first_child.push(u32::MAX);
        if parent_cid == u32::MAX {
            self.next_sibling.push(self.root_first);
            self.root_first = cid_u32;
        } else {
            let p = parent_cid as usize;
            debug_assert!(p < cid);
            self.next_sibling.push(self.first_child[p]);
            self.first_child[p] = cid_u32;
        }
        self.has_lse[cid] = false;
        self.lse[cid] = 0.0;
        self.count = cid + 1;
        self.mark_dirty(self.count);
        cid
    }

    #[inline]
    pub(crate) fn owner_scope_id(&self) -> u64 {
        self.owner_scope_id
    }

    #[inline]
    pub(crate) fn set_owner_scope_id(&mut self, scope_id: u64) {
        self.owner_scope_id = scope_id;
    }

    #[inline]
    fn node_kv_stride(&self) -> usize {
        self.n_layer * self.kv_dim
    }

    pub(crate) fn clear_and_zeroize(&mut self) {
        self.owner_scope_id = 0;
        let used = self.dirty.max(self.count).min(self.cap_nodes);
        self.tokens.fill(0);
        self.tokens.clear();
        self.first_child.fill(0);
        self.first_child.clear();
        self.next_sibling.fill(0);
        self.next_sibling.clear();
        self.root_first = u32::MAX;
        if used > 0 {
            let kv_used = used * self.node_kv_stride();
            if kv_used <= self.k.len() {
                self.k[..kv_used].fill(0.0);
            }
            if kv_used <= self.v.len() {
                self.v[..kv_used].fill(0.0);
            }
            let x_used = used * self.c;
            if x_used <= self.x_final.len() {
                self.x_final[..x_used].fill(0.0);
            }
            if x_used <= self.x_norm.len() {
                self.x_norm[..x_used].fill(0.0);
            }
            if used <= self.lse.len() {
                self.lse[..used].fill(0.0);
            }
            if used <= self.has_lse.len() {
                self.has_lse[..used].fill(false);
            }
        }
        if self.cap_nodes > WARM_CONV_CACHE_NODES {
            let warm_kv = WARM_CONV_CACHE_NODES * self.node_kv_stride();
            let warm_x = WARM_CONV_CACHE_NODES * self.c;
            self.k.truncate(warm_kv);
            self.k.shrink_to_fit();
            self.v.truncate(warm_kv);
            self.v.shrink_to_fit();
            self.x_final.truncate(warm_x);
            self.x_final.shrink_to_fit();
            self.x_norm.truncate(warm_x);
            self.x_norm.shrink_to_fit();
            self.lse.truncate(WARM_CONV_CACHE_NODES);
            self.lse.shrink_to_fit();
            self.has_lse.truncate(WARM_CONV_CACHE_NODES);
            self.has_lse.shrink_to_fit();
            self.cap_nodes = WARM_CONV_CACHE_NODES;
        }
        self.count = 0;
        self.dirty = 0;
    }

    #[cfg(test)]
    pub(crate) fn cached_token_count(&self) -> usize {
        self.count
    }

    #[cfg(test)]
    pub(crate) fn allocated_node_capacity(&self) -> usize {
        self.cap_nodes
    }

    #[cfg(test)]
    pub(crate) fn is_preallocated(&self) -> bool {
        !self.k.is_empty() && !self.v.is_empty() && !self.x_final.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn has_nonzero_kv(&self) -> bool {
        self.owner_scope_id != 0
            || self.count != 0
            || self.dirty != 0
            || self.root_first != u32::MAX
            || !self.tokens.is_empty()
            || !self.first_child.is_empty()
            || !self.next_sibling.is_empty()
            || self.k.iter().any(|&x| x != 0.0)
            || self.v.iter().any(|&x| x != 0.0)
            || self.x_final.iter().any(|&x| x != 0.0)
            || self.x_norm.iter().any(|&x| x != 0.0)
            || self.lse.iter().any(|&x| x != 0.0)
            || self.has_lse.iter().any(|&b| b)
    }
}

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
    lm_shard_max_bits: Vec<AtomicU32>,
    lm_shard_sum_bits: Vec<AtomicU32>,
    lm_shard_ok: Vec<AtomicBool>,
    lm_target_bits: Vec<AtomicU32>,
    pub(crate) kv_cache: PrefixKvCache,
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
    let mut node_parent: Vec<u32> = Vec::with_capacity(est_nodes);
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
                        node_parent.push(u32::MAX);
                        next_sibling.push(root_first);
                        root_first = idx_u32;
                        let start = anc_flat.len();
                        anc_flat.push(idx);
                        anc_ranges.push((start, anc_flat.len()));
                    } else {
                        node_parent.push(prev_node as u32);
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
                cached_prefix_nodes: 0,
                cached_lse_nodes: 0,
            },
        ));
    }

    // Wake persistent P-core workers once up front so thread wakeup overlaps
    // KV-cache/embedding setup and all intra-pass projections stay lock-free;
    // drops automatically on return so workers sleep at 0% idle CPU.
    let _batch_guard = scratch.pool.enter_batch();

    // Match local prefix-tree nodes against the intra-conversion Llama trie
    // cache (`0..hit_count`) and stably partition hits before misses so every
    // cached branch across Pass 1 -> Pass 2 -> Stage 5/7 vetoes is reused even
    // when candidates diverge at word 0.
    let mut hit_cids: Vec<usize> = Vec::new();
    if allow_kv_cache {
        if let ModelWeights::Llama(w) = weights {
            let kv_dim = usize::from(header.n_kv_head) * head_dim;
            scratch.kv_cache.prepare(w.layers.len(), c, kv_dim);
            if scratch.kv_cache.count > 0 {
                let mut local_hit_cid = vec![u32::MAX; u_count];
                for u in 0..u_count {
                    let p = node_parent[u];
                    if p == u32::MAX {
                        if let Some(cid) = scratch.kv_cache.find_child(u32::MAX, node_token[u]) {
                            local_hit_cid[u] = cid;
                        }
                    } else {
                        let p_cid = local_hit_cid[p as usize];
                        if p_cid != u32::MAX {
                            if let Some(cid) = scratch.kv_cache.find_child(p_cid, node_token[u]) {
                                local_hit_cid[u] = cid;
                            }
                        }
                    }
                }

                let mut new_to_old = Vec::with_capacity(u_count);
                let mut old_to_new = vec![0usize; u_count];
                for (old_u, &cid) in local_hit_cid.iter().enumerate() {
                    if cid != u32::MAX {
                        let new_u = new_to_old.len();
                        old_to_new[old_u] = new_u;
                        new_to_old.push(old_u);
                        hit_cids.push(cid as usize);
                    }
                }
                let hit_count = hit_cids.len();
                if hit_count > 0 {
                    let mut needs_reorder = false;
                    for (old_u, &cid) in local_hit_cid.iter().enumerate() {
                        if cid == u32::MAX {
                            if old_u < hit_count {
                                needs_reorder = true;
                            }
                            let new_u = new_to_old.len();
                            old_to_new[old_u] = new_u;
                            new_to_old.push(old_u);
                        }
                    }
                    if needs_reorder {
                        let mut re_tok = Vec::with_capacity(u_count);
                        let mut re_pos = Vec::with_capacity(u_count);
                        let mut re_par = Vec::with_capacity(u_count);
                        let mut re_anc_flat = Vec::with_capacity(anc_flat.len());
                        let mut re_anc_ranges = Vec::with_capacity(u_count);
                        for &old_u in &new_to_old {
                            re_tok.push(node_token[old_u]);
                            re_pos.push(node_pos[old_u]);
                            let p = node_parent[old_u];
                            re_par.push(if p == u32::MAX {
                                u32::MAX
                            } else {
                                old_to_new[p as usize] as u32
                            });
                            let (s, e) = anc_ranges[old_u];
                            let start = re_anc_flat.len();
                            for &old_anc in &anc_flat[s..e] {
                                re_anc_flat.push(old_to_new[old_anc]);
                            }
                            re_anc_ranges.push((start, re_anc_flat.len()));
                        }
                        for &mut (_b, ref mut u, _tid) in &mut targets {
                            *u = old_to_new[*u];
                        }
                        node_token = re_tok;
                        node_pos = re_pos;
                        node_parent = re_par;
                        anc_flat = re_anc_flat;
                        anc_ranges = re_anc_ranges;
                    }
                }
            }
        }
    }
    let cached_prefix_nodes = hit_cids.len();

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
            local_cid = forward_llama(
                buf,
                header,
                w,
                &node_token,
                &node_pos,
                &node_parent,
                &anc_flat,
                &anc_ranges,
                &hit_cids,
                max_active_len,
                c,
                n_head,
                usize::from(header.n_kv_head),
                head_dim,
                i_dim,
                allow_kv_cache,
                deadline,
                scratch,
            )?;

            if allow_kv_cache {
                lm_u_to_unswept.reserve_exact(lm_u_count);
                let mut unswept_local_nodes = Vec::with_capacity(lm_u_count);
                for &u in &lm_nodes {
                    let cid = local_cid[u];
                    if cid != u32::MAX && scratch.kv_cache.has_lse[cid as usize] {
                        lm_u_to_unswept.push(usize::MAX);
                        cached_lse_nodes += 1;
                    } else {
                        let r = unswept_local_nodes.len();
                        lm_u_to_unswept.push(r);
                        unswept_local_nodes.push(u);
                    }
                }
                unswept_count = unswept_local_nodes.len();
                if scratch.norm_buf.len() < unswept_count * c {
                    scratch.norm_buf.resize(unswept_count * c, 0.0);
                }
                if unswept_count > 0 {
                    rms_norm_indexed(
                        &scratch.x[..u_count * c],
                        &unswept_local_nodes,
                        c,
                        &w.norm_weight,
                        header.rms_norm_eps,
                        &mut scratch.norm_buf[..unswept_count * c],
                    );
                }
            } else {
                if scratch.norm_buf.len() < lm_u_count * c {
                    scratch.norm_buf.resize(lm_u_count * c, 0.0);
                }
                rms_norm_indexed(
                    &scratch.x[..u_count * c],
                    &lm_nodes,
                    c,
                    &w.norm_weight,
                    header.rms_norm_eps,
                    &mut scratch.norm_buf[..lm_u_count * c],
                );
            }
            w.lm_head.as_ref().unwrap_or(&w.embed_tokens)
        }
    };

    // 4. Deduplicate `(lm_u, target_id)` tree edges across all candidates so
    //    shared prefix/middle branches compute single-row cached dot products
    //    and `lm_head` tile target extraction once per unique edge (zero HashMap,
    //    exact `0.0`-ULP parity with per-sequence evaluation).
    let max_unique_est = lm_u_count.saturating_add(sequences.len());
    let mut unique_edges: Vec<(usize, u32)> = Vec::with_capacity(max_unique_est);
    let mut first_edge_of_lm_u = vec![u32::MAX; lm_u_count];
    let mut next_edge: Vec<u32> = Vec::with_capacity(max_unique_est);
    let mut occ_edges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    for &(b, lm_u, tid) in &targets {
        let mut cur = first_edge_of_lm_u[lm_u];
        let mut found = None;
        while cur != u32::MAX {
            let idx = cur as usize;
            if unique_edges[idx].1 == tid {
                found = Some(idx);
                break;
            }
            cur = next_edge[idx];
        }
        let edge_idx = match found {
            Some(idx) => idx,
            None => {
                let idx = unique_edges.len();
                unique_edges.push((lm_u, tid));
                next_edge.push(first_edge_of_lm_u[lm_u]);
                first_edge_of_lm_u[lm_u] = idx as u32;
                idx
            }
        };
        occ_edges.push((b, edge_idx));
    }

    // Tiled `lm_head` (`Q8_0` / `Q6_0` / `Q5_0` / `Q4_0`) with online log-sum-exp
    // over only the `unswept_count` uncached scored nodes, plus direct single-row
    // dot products once per unique `(lm_u, tid)` edge whose parent already has
    // `(x_norm, lse)` cached.
    let mut edge_logits = vec![0.0f32; unique_edges.len()];
    let mut unswept_edges: Vec<(usize, usize, usize)> = Vec::with_capacity(unique_edges.len());
    if cached_lse_nodes > 0 {
        if scratch.worker_scratch.w_tile.len() < c {
            scratch.worker_scratch.w_tile.resize(c, 0.0);
        }
        let q6_tmp = &mut scratch.worker_scratch.w_tile[..c];
        for (edge_idx, &(lm_u, tid)) in unique_edges.iter().enumerate() {
            let r = lm_u_to_unswept[lm_u];
            if r == usize::MAX {
                let cid = local_cid[lm_nodes[lm_u]] as usize;
                let x_norm_row = &scratch.kv_cache.x_norm[cid * c..(cid + 1) * c];
                edge_logits[edge_idx] =
                    dot_quant_row(buf, lm_head_weight, tid as usize, x_norm_row, q6_tmp);
            } else {
                unswept_edges.push((edge_idx, r, tid as usize));
            }
        }
    } else if unswept_count > 0 {
        for (edge_idx, &(lm_u, tid)) in unique_edges.iter().enumerate() {
            unswept_edges.push((edge_idx, lm_u, tid as usize));
        }
    }

    let mut row_max = vec![f32::NEG_INFINITY; unswept_count];
    let mut row_sum_exp = vec![0.0f32; unswept_count];
    if unswept_count > 0 {
        let lm_norm = &scratch.norm_buf[..unswept_count * c];
        let tile_n = tile_rows_for_lm_head(c).min(vocab_size);
        let tile_buckets = TileEdgeBuckets::build(vocab_size, tile_n, &unswept_edges);
        let threads = scratch.pool.total_threads();
        if threads <= 1
            || vocab_size < 64
            || unswept_count.saturating_mul(vocab_size) < PARALLEL_LM_HEAD_MIN_ELEMS
        {
            let mut target_hits = Vec::new();
            if !sweep_lm_head_shard(
                buf,
                lm_head_weight,
                lm_norm,
                unswept_count,
                c,
                0,
                vocab_size,
                tile_n,
                &tile_buckets,
                deadline,
                None,
                &mut scratch.worker_scratch,
                &mut row_max,
                &mut row_sum_exp,
                &mut target_hits,
            ) {
                return None;
            }
            for (edge_idx, val) in target_hits {
                edge_logits[edge_idx] = val;
            }
        } else {
            let num_tiles = tile_buckets.num_tiles();
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(threads);
            if num_tiles >= threads {
                for tid in 0..threads {
                    let t0 = (tid * num_tiles) / threads;
                    let t1 = ((tid + 1) * num_tiles) / threads;
                    let v0 = (t0 * tile_n).min(vocab_size);
                    let v1 = (t1 * tile_n).min(vocab_size);
                    if v0 < v1 {
                        ranges.push((v0, v1));
                    }
                }
            } else {
                let blocks = vocab_size.div_ceil(4);
                for tid in 0..threads {
                    let b0 = (tid * blocks) / threads;
                    let b1 = ((tid + 1) * blocks) / threads;
                    let v0 = (b0 * 4).min(vocab_size);
                    let v1 = (b1 * 4).min(vocab_size);
                    if v0 < v1 {
                        ranges.push((v0, v1));
                    }
                }
            }

            let task_count = ranges.len();
            let total_shard_rows = task_count * unswept_count;
            if scratch.lm_shard_max_bits.len() < total_shard_rows {
                scratch
                    .lm_shard_max_bits
                    .resize_with(total_shard_rows, || AtomicU32::new(0));
            }
            if scratch.lm_shard_sum_bits.len() < total_shard_rows {
                scratch
                    .lm_shard_sum_bits
                    .resize_with(total_shard_rows, || AtomicU32::new(0));
            }
            if scratch.lm_shard_ok.len() < task_count {
                scratch
                    .lm_shard_ok
                    .resize_with(task_count, || AtomicBool::new(false));
            }
            if scratch.lm_target_bits.len() < unique_edges.len() {
                scratch
                    .lm_target_bits
                    .resize_with(unique_edges.len(), || AtomicU32::new(0));
            }
            for (edge_idx, &v) in edge_logits.iter().enumerate() {
                scratch.lm_target_bits[edge_idx].store(v.to_bits(), Ordering::Relaxed);
            }

            let shard_max_bits = &scratch.lm_shard_max_bits[..total_shard_rows];
            let shard_sum_bits = &scratch.lm_shard_sum_bits[..total_shard_rows];
            let shard_ok = &scratch.lm_shard_ok[..task_count];
            let target_bits = &scratch.lm_target_bits[..unique_edges.len()];
            let buckets_ref = &tile_buckets;
            let aborted = AtomicBool::new(false);

            scratch
                .pool
                .execute(task_count, &mut scratch.worker_scratch, |tid, ws| {
                    let (v0, v1) = ranges[tid];
                    let mut local_max = core::mem::take(&mut ws.row_max);
                    let mut local_sum = core::mem::take(&mut ws.row_sum_exp);
                    let mut local_hits = core::mem::take(&mut ws.target_hits);
                    local_max.clear();
                    local_max.resize(unswept_count, f32::NEG_INFINITY);
                    local_sum.clear();
                    local_sum.resize(unswept_count, 0.0);
                    local_hits.clear();

                    let ok = sweep_lm_head_shard(
                        buf,
                        lm_head_weight,
                        lm_norm,
                        unswept_count,
                        c,
                        v0,
                        v1,
                        tile_n,
                        buckets_ref,
                        deadline,
                        Some(&aborted),
                        ws,
                        &mut local_max,
                        &mut local_sum,
                        &mut local_hits,
                    );
                    if !ok {
                        aborted.store(true, Ordering::Relaxed);
                    } else {
                        let base = tid * unswept_count;
                        for r in 0..unswept_count {
                            shard_max_bits[base + r]
                                .store(local_max[r].to_bits(), Ordering::Relaxed);
                            shard_sum_bits[base + r]
                                .store(local_sum[r].to_bits(), Ordering::Relaxed);
                        }
                        for &(edge_idx, val) in &local_hits {
                            target_bits[edge_idx].store(val.to_bits(), Ordering::Relaxed);
                        }
                    }
                    shard_ok[tid].store(ok, Ordering::Relaxed);

                    ws.row_max = local_max;
                    ws.row_sum_exp = local_sum;
                    ws.target_hits = local_hits;
                });

            if aborted.load(Ordering::Relaxed) {
                return None;
            }
            for (tid, ok_slot) in shard_ok.iter().enumerate().take(task_count) {
                if !ok_slot.load(Ordering::Relaxed) {
                    return None;
                }
                let base = tid * unswept_count;
                for r in 0..unswept_count {
                    let m_s = f32::from_bits(shard_max_bits[base + r].load(Ordering::Relaxed));
                    let s_s = f32::from_bits(shard_sum_bits[base + r].load(Ordering::Relaxed));
                    if !m_s.is_finite() {
                        continue;
                    }
                    let old_max = row_max[r];
                    let new_max = old_max.max(m_s);
                    let carry = if old_max.is_finite() {
                        row_sum_exp[r] * fast_exp_neg(old_max - new_max)
                    } else {
                        0.0f32
                    };
                    row_max[r] = new_max;
                    row_sum_exp[r] = carry + s_s * fast_exp_neg(m_s - new_max);
                }
            }
            for (edge_idx, dst) in edge_logits.iter_mut().enumerate() {
                *dst = f32::from_bits(target_bits[edge_idx].load(Ordering::Relaxed));
            }
        }
    }

    let mut unswept_lse = vec![0.0f64; unswept_count];
    for r in 0..unswept_count {
        unswept_lse[r] = f64::from(row_max[r]) + f64::from(row_sum_exp[r]).ln();
    }

    let mut lse = vec![0.0f64; lm_u_count];
    if allow_kv_cache && !lm_u_to_unswept.is_empty() {
        for (lm_u, &u) in lm_nodes.iter().enumerate() {
            let r = lm_u_to_unswept[lm_u];
            let cid = local_cid[u];
            if r == usize::MAX {
                lse[lm_u] = scratch.kv_cache.lse[cid as usize];
            } else {
                let val = unswept_lse[r];
                lse[lm_u] = val;
                if cid != u32::MAX && val.is_finite() {
                    let c_idx = cid as usize;
                    scratch.kv_cache.x_norm[c_idx * c..(c_idx + 1) * c]
                        .copy_from_slice(&scratch.norm_buf[r * c..(r + 1) * c]);
                    scratch.kv_cache.lse[c_idx] = val;
                    scratch.kv_cache.has_lse[c_idx] = true;
                    scratch.kv_cache.mark_dirty(c_idx + 1);
                }
            }
        }
    } else {
        lse.copy_from_slice(&unswept_lse);
    }

    scratch.shrink_if_oversized();

    let mut sums = vec![0.0f64; sequences.len()];
    for &(b, edge_idx) in &occ_edges {
        let lm_u = unique_edges[edge_idx].0;
        sums[b] += f64::from(edge_logits[edge_idx]) - lse[lm_u];
    }

    let score_scale = f64::from(header.score_scale);
    let scores: Vec<f32> = sums.into_iter().map(|s| (s * score_scale) as f32).collect();
    if scores.iter().all(|s| s.is_finite()) {
        Some((
            scores,
            ScoreStats {
                total_nodes: u_count,
                lm_head_nodes: lm_u_count,
                cached_prefix_nodes,
                cached_lse_nodes,
            },
        ))
    } else {
        None
    }
}

/// CSR-bucketed unswept `(edge_idx, r, tid)` targets indexed by `tid / tile_n`
/// so each `lm_head` tile inspects only the `O(1)` targets falling in its span
/// instead of linearly scanning every target on every vocabulary tile.
struct TileEdgeBuckets<'a> {
    tile_n: usize,
    offsets: Vec<usize>,
    bucketed: Vec<(usize, usize, usize)>,
    raw: &'a [(usize, usize, usize)],
}

impl<'a> TileEdgeBuckets<'a> {
    fn build(vocab_size: usize, tile_n: usize, raw: &'a [(usize, usize, usize)]) -> Self {
        let tile_n = tile_n.max(1);
        let num_tiles = vocab_size.div_ceil(tile_n);
        let mut counts = vec![0usize; num_tiles];
        for &(_edge_idx, _r, tid) in raw {
            if let Some(slot) = counts.get_mut(tid / tile_n) {
                *slot += 1;
            }
        }
        let mut offsets = Vec::with_capacity(num_tiles + 1);
        offsets.push(0);
        let mut running = 0usize;
        for &cnt in &counts {
            running += cnt;
            offsets.push(running);
        }
        let mut cursors = offsets[..num_tiles].to_vec();
        let mut bucketed = vec![(0usize, 0usize, 0usize); running];
        for &(edge_idx, r, tid) in raw {
            let t = tid / tile_n;
            if let Some(cursor) = cursors.get_mut(t) {
                let dst = *cursor;
                bucketed[dst] = (edge_idx, r, tid);
                *cursor = dst + 1;
            }
        }
        Self {
            tile_n,
            offsets,
            bucketed,
            raw,
        }
    }

    #[inline]
    fn num_tiles(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn record_hits_in_tile(
        &self,
        tile_start: usize,
        tile_end: usize,
        tn: usize,
        y_tile: &[f32],
        scales: Option<&[f32]>,
        target_hits: &mut Vec<(usize, f32)>,
    ) {
        if tile_start.is_multiple_of(self.tile_n)
            && (tile_end - tile_start == self.tile_n
                || tile_end >= self.num_tiles() * self.tile_n
                || (tile_start / self.tile_n) + 1 == self.num_tiles())
        {
            let t_idx = tile_start / self.tile_n;
            let slice = &self.bucketed[self.offsets[t_idx]..self.offsets[t_idx + 1]];
            match scales {
                Some(sc) => {
                    for &(edge_idx, lm_u, tid) in slice {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local] * sc[local]));
                        }
                    }
                }
                None => {
                    for &(edge_idx, lm_u, tid) in slice {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local]));
                        }
                    }
                }
            }
        } else {
            match scales {
                Some(sc) => {
                    for &(edge_idx, lm_u, tid) in self.raw {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local] * sc[local]));
                        }
                    }
                }
                None => {
                    for &(edge_idx, lm_u, tid) in self.raw {
                        if tid >= tile_start && tid < tile_end {
                            let local = tid - tile_start;
                            target_hits.push((edge_idx, y_tile[lm_u * tn + local]));
                        }
                    }
                }
            }
        }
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
    targets: &TileEdgeBuckets<'_>,
    deadline: Option<Instant>,
    aborted: Option<&AtomicBool>,
    ws: &mut WorkerScratch,
    row_max: &mut [f32],
    row_sum_exp: &mut [f32],
    target_hits: &mut Vec<(usize, f32)>,
) -> bool {
    let span = vocab_end - vocab_start;
    let max_tn = tile_n.min(span);
    let neon_direct = cfg!(all(target_arch = "aarch64", target_endian = "little"))
        && (cfg!(all(not(target_os = "macos"), not(feature = "cblas")))
            || (matches!(lm_head_weight, QuantMatrixRef::Q8(_)) && lm_u_count <= 3)
            || (matches!(lm_head_weight, QuantMatrixRef::Q6(_))
                && lm_u_count <= crate::gemm::MACOS_FUSED_NEON_Q6_MAX_M)
            || (matches!(lm_head_weight, QuantMatrixRef::Q4(_))
                && lm_u_count <= crate::gemm::MACOS_FUSED_NEON_MAX_M)
            || (matches!(lm_head_weight, QuantMatrixRef::Q5(_))
                && lm_u_count <= crate::gemm::MACOS_FUSED_NEON_Q5_MAX_M));

    if !neon_direct && ws.w_tile.len() < max_tn * c {
        ws.w_tile.resize(max_tn * c, 0.0);
    }
    if ws.y_tile.len() < lm_u_count * max_tn {
        ws.y_tile.resize(lm_u_count * max_tn, 0.0);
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
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );

                let y_tile = &mut ws.y_tile;
                let scales = &w.scales[tile_start..tile_end];
                // Capture scaled target logits before `lm_head_tile_lse_row`
                // overwrites `y_tile` in-place with shifted exponentials.
                targets.record_hits_in_tile(
                    tile_start,
                    tile_end,
                    tn,
                    y_tile,
                    Some(scales),
                    target_hits,
                );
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
                sgemm_nt_q6(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );
                let y_tile = &mut ws.y_tile;
                targets.record_hits_in_tile(tile_start, tile_end, tn, y_tile, None, target_hits);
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
            QuantMatrixRef::Q4(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                sgemm_nt_q4(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );
                let y_tile = &mut ws.y_tile;
                targets.record_hits_in_tile(tile_start, tile_end, tn, y_tile, None, target_hits);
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
            QuantMatrixRef::Q5(w) => {
                let raw = w.row_bytes(buf, tile_start, tile_end);
                sgemm_nt_q5(
                    lm_u_count,
                    tn,
                    c,
                    lm_norm,
                    raw,
                    &mut ws.w_tile,
                    &mut ws.y_tile[..lm_u_count * tn],
                );
                let y_tile = &mut ws.y_tile;
                targets.record_hits_in_tile(tile_start, tile_end, tn, y_tile, None, target_hits);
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
fn dot_quant_row(
    buf: &[u8],
    mat: &QuantMatrixRef,
    row_id: usize,
    x_norm_row: &[f32],
    q6_tmp: &mut [f32],
) -> f32 {
    match mat {
        QuantMatrixRef::Q8(w) => {
            let scale = w.scales[row_id];
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let (xc, xr) = x_norm_row.as_chunks::<4>();
            let (rc, rr) = raw.as_chunks::<4>();
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for (x, r) in xc.iter().zip(rc.iter()) {
                s0 += x[0] * f32::from(r[0] as i8);
                s1 += x[1] * f32::from(r[1] as i8);
                s2 += x[2] * f32::from(r[2] as i8);
                s3 += x[3] * f32::from(r[3] as i8);
            }
            let mut total = (s0 + s1) + (s2 + s3);
            for (&x, &r) in xr.iter().zip(rr.iter()) {
                total += x * f32::from(r as i8);
            }
            total * scale
        }
        QuantMatrixRef::Q6(w) => {
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let mut out = [0.0f32; 1];
            sgemm_nt_q6(1, 1, w.cols, x_norm_row, raw, q6_tmp, &mut out);
            out[0]
        }
        QuantMatrixRef::Q4(w) => {
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let mut out = [0.0f32; 1];
            sgemm_nt_q4(1, 1, w.cols, x_norm_row, raw, q6_tmp, &mut out);
            out[0]
        }
        QuantMatrixRef::Q5(w) => {
            let raw = w.row_bytes(buf, row_id, row_id + 1);
            let mut out = [0.0f32; 1];
            sgemm_nt_q5(1, 1, w.cols, x_norm_row, raw, q6_tmp, &mut out);
            out[0]
        }
    }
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
    node_parent: &[u32],
    anc_flat: &[usize],
    anc_ranges: &[(usize, usize)],
    hit_cids: &[usize],
    max_active_len: usize,
    c: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    i_dim: usize,
    allow_kv_cache: bool,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
) -> Option<Vec<u32>> {
    let u_count = node_token.len();
    let hit_count = if allow_kv_cache { hit_cids.len() } else { 0 };
    let delta = u_count - hit_count;
    let kv_dim = n_kv_head * head_dim;
    let half = head_dim / 2;
    let eps = header.rms_norm_eps;
    let n_layer = weights.layers.len();

    if allow_kv_cache {
        scratch.kv_cache.prepare(n_layer, c, kv_dim);
    }
    let prev_cache_count = if allow_kv_cache {
        scratch.kv_cache.count
    } else {
        0
    };
    let store_delta = if allow_kv_cache {
        delta.min(MAX_CONV_CACHE_NODES.saturating_sub(prev_cache_count))
    } else {
        0
    };
    if store_delta > 0 {
        scratch
            .kv_cache
            .ensure_node_capacity(prev_cache_count + store_delta);
    }

    // 1. Restore cached layer-N `x_final` for trie-cache hits `0..hit_count`,
    //    and compute token embeddings for uncached miss nodes `hit_count..u_count`.
    scratch.x.resize(u_count * c, 0.0);
    for (u, &cid) in hit_cids.iter().enumerate().take(hit_count) {
        scratch.x[u * c..(u + 1) * c]
            .copy_from_slice(&scratch.kv_cache.x_final[cid * c..(cid + 1) * c]);
    }
    if delta == 0 {
        let local_cid: Vec<u32> = hit_cids.iter().map(|&cid| cid as u32).collect();
        return Some(local_cid);
    }
    for (u, &tok) in node_token.iter().enumerate().skip(hit_count) {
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
    scratch.norm_buf.resize(delta * c, 0.0);
    scratch.qkv.resize(delta * c + 2 * u_count * kv_dim, 0.0);
    scratch.attn_out.resize(delta * c, 0.0);
    scratch.mlp_mid.resize(delta * i_dim, 0.0);
    scratch.mlp_up.resize(delta * i_dim, 0.0);
    scratch.proj_out.resize(delta * c, 0.0);
    scratch.attn_scores.resize(max_active_len, 0.0);

    let x = &mut scratch.x[..u_count * c];
    let norm_buf = &mut scratch.norm_buf[..delta * c];
    let (q, kv_rest) = scratch.qkv[..delta * c + 2 * u_count * kv_dim].split_at_mut(delta * c);
    let (k, v) = kv_rest.split_at_mut(u_count * kv_dim);
    let attn_out = &mut scratch.attn_out[..delta * c];
    let mlp_mid = &mut scratch.mlp_mid[..delta * i_dim];
    let mlp_up = &mut scratch.mlp_up[..delta * i_dim];
    let proj_out = &mut scratch.proj_out[..delta * c];
    let attn_scores = &mut scratch.attn_scores[..max_active_len];
    let rope_cos = &scratch.rope_cos[..max_active_len * half];
    let rope_sin = &scratch.rope_sin[..max_active_len * half];
    let kv_cache = &mut scratch.kv_cache;
    let worker_scratch = &mut scratch.worker_scratch;
    let pool = &mut scratch.pool;

    // 2. Llama transformer layers over uncached miss nodes `hit_count..u_count`,
    //    attending across both trie-cached keys/values `0..hit_count` and fresh nodes.
    let node_kv_stride = if allow_kv_cache {
        kv_cache.node_kv_stride()
    } else {
        0
    };
    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return None;
            }
        }

        rms_norm_parallel(
            &x[hit_count * c..u_count * c],
            delta,
            c,
            &layer.input_layernorm_weight,
            eps,
            norm_buf,
            pool,
            worker_scratch,
        );

        if hit_count > 0 {
            let l_off = layer_idx * kv_dim;
            for (u, &cid) in hit_cids.iter().enumerate().take(hit_count) {
                let src = cid * node_kv_stride + l_off;
                k[u * kv_dim..(u + 1) * kv_dim].copy_from_slice(&kv_cache.k[src..src + kv_dim]);
                v[u * kv_dim..(u + 1) * kv_dim].copy_from_slice(&kv_cache.v[src..src + kv_dim]);
            }
        }

        if !linear_quant_group(
            buf,
            norm_buf,
            delta,
            &mut [
                LinearTarget {
                    weight: &layer.q_proj,
                    bias: None,
                    out: q,
                },
                LinearTarget {
                    weight: &layer.k_proj,
                    bias: None,
                    out: &mut k[hit_count * kv_dim..u_count * kv_dim],
                },
                LinearTarget {
                    weight: &layer.v_proj,
                    bias: None,
                    out: &mut v[hit_count * kv_dim..u_count * kv_dim],
                },
            ],
            pool,
            worker_scratch,
            deadline,
        ) {
            return None;
        }

        apply_rope_split_half_parallel(
            q,
            &node_pos[hit_count..u_count],
            n_head,
            head_dim,
            rope_cos,
            rope_sin,
            pool,
            worker_scratch,
        );
        apply_rope_split_half_parallel(
            &mut k[hit_count * kv_dim..u_count * kv_dim],
            &node_pos[hit_count..u_count],
            n_kv_head,
            head_dim,
            rope_cos,
            rope_sin,
            pool,
            worker_scratch,
        );

        if store_delta > 0 {
            let l_off = layer_idx * kv_dim;
            for i in 0..store_delta {
                let cid = prev_cache_count + i;
                let dst = cid * node_kv_stride + l_off;
                let src = (hit_count + i) * kv_dim;
                kv_cache.k[dst..dst + kv_dim].copy_from_slice(&k[src..src + kv_dim]);
                kv_cache.v[dst..dst + kv_dim].copy_from_slice(&v[src..src + kv_dim]);
            }
            kv_cache.mark_dirty(prev_cache_count + store_delta);
        }

        causal_attention_tree_gqa_parallel(
            q,
            k,
            v,
            anc_flat,
            &anc_ranges[hit_count..u_count],
            max_active_len,
            n_head,
            n_kv_head,
            head_dim,
            pool,
            worker_scratch,
            attn_scores,
            attn_out,
        );

        if !linear_quant_group(
            buf,
            attn_out,
            delta,
            &mut [LinearTarget {
                weight: &layer.o_proj,
                bias: None,
                out: proj_out,
            }],
            pool,
            worker_scratch,
            deadline,
        ) {
            return None;
        }
        add_inplace_parallel(
            &mut x[hit_count * c..u_count * c],
            proj_out,
            pool,
            worker_scratch,
        );

        rms_norm_parallel(
            &x[hit_count * c..u_count * c],
            delta,
            c,
            &layer.post_attention_layernorm_weight,
            eps,
            norm_buf,
            pool,
            worker_scratch,
        );
        if !linear_quant_group(
            buf,
            norm_buf,
            delta,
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
            return None;
        }
        swiglu_inplace_parallel(mlp_mid, mlp_up, pool, worker_scratch);

        if !linear_quant_group(
            buf,
            mlp_mid,
            delta,
            &mut [LinearTarget {
                weight: &layer.down_proj,
                bias: None,
                out: proj_out,
            }],
            pool,
            worker_scratch,
            deadline,
        ) {
            return None;
        }
        add_inplace_parallel(
            &mut x[hit_count * c..u_count * c],
            proj_out,
            pool,
            worker_scratch,
        );
    }

    let mut local_cid = vec![u32::MAX; u_count];
    if allow_kv_cache {
        for (u, &cid) in hit_cids.iter().enumerate().take(hit_count) {
            local_cid[u] = cid as u32;
        }
        if store_delta > 0 {
            kv_cache.x_final[prev_cache_count * c..(prev_cache_count + store_delta) * c]
                .copy_from_slice(&x[hit_count * c..(hit_count + store_delta) * c]);
            for i in 0..store_delta {
                let u = hit_count + i;
                let parent_u = node_parent[u];
                let parent_cid = if parent_u == u32::MAX {
                    u32::MAX
                } else {
                    local_cid[parent_u as usize]
                };
                let cid = kv_cache.insert_committed_node(parent_cid, node_token[u]);
                local_cid[u] = cid as u32;
            }
        }
    }
    Some(local_cid)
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

#[cfg(test)]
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
#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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
    fn parallel_attention_rmsnorm_rope_swiglu_and_add_are_bit_exact() {
        let mut pool = LmPool::new(4);
        let mut ws = WorkerScratch::default();

        // 1. RMSNorm parallel == single-threaded
        let rows = 128usize;
        let cols = 1024usize;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.05)
            .collect();
        let w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 19) as f32 * 0.05).collect();
        let mut out_ref = vec![0.0f32; rows * cols];
        let mut out_par = vec![0.0f32; rows * cols];
        rms_norm(&x, rows, cols, &w, 1e-5, &mut out_ref);
        rms_norm_parallel(&x, rows, cols, &w, 1e-5, &mut out_par, &mut pool, &mut ws);
        assert_eq!(out_ref, out_par);

        // 2. RoPE split-half parallel == single-threaded
        let n_head = 16usize;
        let head_dim = 64usize;
        let mut cos = vec![0.0f32; rows * (head_dim / 2)];
        let mut sin = vec![0.0f32; rows * (head_dim / 2)];
        fill_rope_tables(rows, head_dim, 10_000.0, &mut cos, &mut sin);
        let node_pos: Vec<usize> = (0..rows).map(|u| u % 37).collect();
        let mut rope_ref = x.clone();
        let mut rope_par = x.clone();
        apply_rope_split_half(&mut rope_ref, &node_pos, n_head, head_dim, &cos, &sin);
        apply_rope_split_half_parallel(
            &mut rope_par,
            &node_pos,
            n_head,
            head_dim,
            &cos,
            &sin,
            &mut pool,
            &mut ws,
        );
        assert_eq!(rope_ref, rope_par);

        // 3. Tree GQA causal attention parallel == single-threaded
        let n_kv = 8usize;
        let kv_dim = n_kv * head_dim;
        let k: Vec<f32> = (0..rows * kv_dim)
            .map(|i| ((i % 53) as f32 - 26.0) * 0.04)
            .collect();
        let v: Vec<f32> = (0..rows * kv_dim)
            .map(|i| ((i % 41) as f32 - 20.0) * 0.06)
            .collect();
        let mut anc_flat = Vec::new();
        let mut anc_ranges = Vec::with_capacity(rows);
        for u in 0..rows {
            let s = anc_flat.len();
            for a in 0..=u {
                anc_flat.push(a);
            }
            anc_ranges.push((s, anc_flat.len()));
        }
        let mut scores_buf = vec![0.0f32; rows];
        let mut attn_ref = vec![0.0f32; rows * cols];
        let mut attn_par = vec![0.0f32; rows * cols];
        causal_attention_tree_gqa(
            &rope_ref,
            &k,
            &v,
            &anc_flat,
            &anc_ranges,
            n_head,
            n_kv,
            head_dim,
            &mut scores_buf,
            &mut attn_ref,
        );
        causal_attention_tree_gqa_parallel(
            &rope_par,
            &k,
            &v,
            &anc_flat,
            &anc_ranges,
            rows,
            n_head,
            n_kv,
            head_dim,
            &mut pool,
            &mut ws,
            &mut scores_buf,
            &mut attn_par,
        );
        assert_eq!(attn_ref, attn_par);

        // 4. SwiGLU & residual add parallel == single-threaded
        let mut gate_ref: Vec<f32> = (0..110_000)
            .map(|i| ((i % 61) as f32 - 30.0) * 0.1)
            .collect();
        let mut gate_par = gate_ref.clone();
        let up_vec: Vec<f32> = (0..110_000)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.2)
            .collect();
        swiglu_inplace(&mut gate_ref, &up_vec);
        swiglu_inplace_parallel(&mut gate_par, &up_vec, &mut pool, &mut ws);
        assert_eq!(gate_ref, gate_par);

        add_inplace(&mut gate_ref, &up_vec);
        add_inplace_parallel(&mut gate_par, &up_vec, &mut pool, &mut ws);
        assert_eq!(gate_ref, gate_par);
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
