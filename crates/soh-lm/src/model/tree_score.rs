//! Parallel/serial tiled `lm_head` log-sum-exp coordination, LSE cache commit,
//! and per-sequence log-probability gathering.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use crate::format::{Header, LlamaWeights, QuantMatrixRef};
use crate::gemm::{fast_exp_neg, tile_rows_for_lm_head};

use super::lm_head::{dot_quant_row, sweep_lm_head_shard, TileEdgeBuckets};
use super::ops::rms_norm_indexed;
use super::tree_build::{deduplicate_scored_edges, DeduplicatedEdges};
use super::{ScoreStats, ScratchBuffers};

/// Minimum `lm_u_count * vocab_size` elements before parallelizing `lm_head`
/// across worker threads (avoids wake overhead on tiny synthetic vocabularies).
const PARALLEL_LM_HEAD_MIN_ELEMS: usize = 32_768;

/// Applies Llama Final RMSNorm only to scored nodes without a cached `(x_norm, lse)`
/// entry, populating `lm_u_to_unswept` and returning `(unswept_count, cached_lse_nodes)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_llama_final_norm(
    header: &Header,
    w: &LlamaWeights,
    lm_nodes: &[usize],
    local_cid: &[u32],
    u_count: usize,
    allow_kv_cache: bool,
    lm_u_to_unswept: &mut Vec<usize>,
    scratch: &mut ScratchBuffers,
) -> (usize, usize) {
    let c = header.n_embd as usize;
    let lm_u_count = lm_nodes.len();
    if allow_kv_cache {
        lm_u_to_unswept.reserve_exact(lm_u_count);
        let mut unswept_local_nodes = Vec::with_capacity(lm_u_count);
        let mut cached_lse_nodes = 0usize;
        for &u in lm_nodes {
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
        let unswept_count = unswept_local_nodes.len();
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
        (unswept_count, cached_lse_nodes)
    } else {
        if scratch.norm_buf.len() < lm_u_count * c {
            scratch.norm_buf.resize(lm_u_count * c, 0.0);
        }
        rms_norm_indexed(
            &scratch.x[..u_count * c],
            lm_nodes,
            c,
            &w.norm_weight,
            header.rms_norm_eps,
            &mut scratch.norm_buf[..lm_u_count * c],
        );
        (lm_u_count, 0)
    }
}

pub(super) struct LmHeadInputs<'a> {
    pub(super) targets: &'a [(usize, usize, u32)],
    pub(super) lm_nodes: &'a [usize],
    pub(super) local_cid: &'a [u32],
    pub(super) lm_u_to_unswept: &'a [usize],
    pub(super) u_count: usize,
    pub(super) unswept_count: usize,
    pub(super) cached_prefix_nodes: usize,
    pub(super) cached_lse_nodes: usize,
    pub(super) num_sequences: usize,
    pub(super) allow_kv_cache: bool,
}

pub(super) fn score_lm_head_and_gather(
    buf: &[u8],
    header: &Header,
    lm_head_weight: &QuantMatrixRef,
    inp: LmHeadInputs<'_>,
    deadline: Option<Instant>,
    scratch: &mut ScratchBuffers,
) -> Option<(Vec<f32>, ScoreStats)> {
    let c = header.n_embd as usize;
    let vocab_size = header.vocab_size as usize;
    let lm_u_count = inp.lm_nodes.len();
    let unswept_count = inp.unswept_count;

    // 4. Deduplicate `(lm_u, target_id)` tree edges across all candidates.
    let DeduplicatedEdges {
        unique_edges,
        occ_edges,
    } = deduplicate_scored_edges(inp.targets, lm_u_count, inp.num_sequences);

    // Tiled `lm_head` (`Q8_0` / `Q6_0` / `Q5_0` / `Q4_0`) with online log-sum-exp
    // over only the `unswept_count` uncached scored nodes, plus direct single-row
    // dot products once per unique `(lm_u, tid)` edge whose parent already has
    // `(x_norm, lse)` cached.
    let mut edge_logits = vec![0.0f32; unique_edges.len()];
    let mut unswept_edges: Vec<(usize, usize, usize)> = Vec::with_capacity(unique_edges.len());
    if inp.cached_lse_nodes > 0 {
        if scratch.worker_scratch.w_tile.len() < c {
            scratch.worker_scratch.w_tile.resize(c, 0.0);
        }
        let q6_tmp = &mut scratch.worker_scratch.w_tile[..c];
        for (edge_idx, &(lm_u, tid)) in unique_edges.iter().enumerate() {
            let r = inp.lm_u_to_unswept[lm_u];
            if r == usize::MAX {
                let cid = inp.local_cid[inp.lm_nodes[lm_u]] as usize;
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
    if inp.allow_kv_cache && !inp.lm_u_to_unswept.is_empty() {
        for (lm_u, &u) in inp.lm_nodes.iter().enumerate() {
            let r = inp.lm_u_to_unswept[lm_u];
            let cid = inp.local_cid[u];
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

    let mut sums = vec![0.0f64; inp.num_sequences];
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
                total_nodes: inp.u_count,
                lm_head_nodes: lm_u_count,
                cached_prefix_nodes: inp.cached_prefix_nodes,
                cached_lse_nodes: inp.cached_lse_nodes,
            },
        ))
    } else {
        None
    }
}
