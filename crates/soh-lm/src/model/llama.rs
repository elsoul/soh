//! Causal prefix-tree forward pass for Llama GQA/RoPE/SwiGLU (`.sohlm` v2/v3) models.

use std::time::Instant;

use crate::format::{Header, LlamaWeights};
use crate::gemm::{
    add_inplace_parallel, apply_rope_split_half_parallel, causal_attention_tree_gqa_parallel,
    linear_quant_group, rms_norm_parallel, swiglu_inplace_parallel, LinearTarget,
};

use super::kv_cache::MAX_CONV_CACHE_NODES;
use super::ops::{embed_row, fill_rope_tables};
use super::ScratchBuffers;

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_llama(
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
