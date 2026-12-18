//! Causal prefix-tree construction, intra-conversion KV-cache trie hit
//! partitioning, scored-node compaction, and unique tree-edge deduplication.

use crate::format::{Header, ModelWeights};

use super::kv_cache::PrefixKvCache;

/// Flat sibling-linked causal prefix tree over all active input positions
/// `0..L_b-1` (`add_eos = false`). Dropped at call exit so zero user token IDs
/// persist across conversions.
pub(super) struct PrefixTree {
    pub(super) node_token: Vec<u32>,
    pub(super) node_pos: Vec<usize>,
    pub(super) node_parent: Vec<u32>,
    pub(super) anc_flat: Vec<usize>,
    pub(super) anc_ranges: Vec<(usize, usize)>,
    pub(super) targets: Vec<(usize, usize, u32)>,
    pub(super) max_active_len: usize,
}

pub(super) enum TreeBuildOutcome {
    NoTargets { total_nodes: usize },
    Active(PrefixTree),
}

pub(super) struct DeduplicatedEdges {
    pub(super) unique_edges: Vec<(usize, u32)>,
    pub(super) occ_edges: Vec<(usize, usize)>,
}

/// Builds the exact causal prefix tree over all active input positions `0..L_b-1`
/// (the final token is only a prediction target when `add_eos = false`) using a
/// flat sibling-linked trie and flat ancestor buffer (zero `HashMap`, zero
/// per-node `Vec` heap allocations).
pub(super) fn build_prefix_tree(
    header: &Header,
    sequences: &[Vec<u32>],
    score_from_pos: usize,
) -> Option<TreeBuildOutcome> {
    let n_pos = header.n_positions as usize;
    let vocab_size = header.vocab_size as usize;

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
        return Some(TreeBuildOutcome::NoTargets {
            total_nodes: u_count,
        });
    }

    Some(TreeBuildOutcome::Active(PrefixTree {
        node_token,
        node_pos,
        node_parent,
        anc_flat,
        anc_ranges,
        targets,
        max_active_len,
    }))
}

impl PrefixTree {
    /// Matches local prefix-tree nodes against the intra-conversion Llama trie
    /// cache (`0..hit_count`) and stably partitions hits before misses so every
    /// cached branch across `Pass 1 -> Pass 2 -> Stage 5/7 vetoes` is reused
    /// even when candidates diverge at word 0.
    pub(super) fn resolve_kv_cache_hits(
        &mut self,
        header: &Header,
        weights: &ModelWeights,
        allow_kv_cache: bool,
        kv_cache: &mut PrefixKvCache,
    ) -> Vec<usize> {
        let mut hit_cids: Vec<usize> = Vec::new();
        if !allow_kv_cache {
            return hit_cids;
        }
        let ModelWeights::Llama(w) = weights else {
            return hit_cids;
        };

        let c = header.n_embd as usize;
        let head_dim = c / (header.n_head as usize);
        let kv_dim = usize::from(header.n_kv_head) * head_dim;
        kv_cache.prepare(w.layers.len(), c, kv_dim);
        if kv_cache.count == 0 {
            return hit_cids;
        }

        let u_count = self.node_token.len();
        let mut local_hit_cid = vec![u32::MAX; u_count];
        for u in 0..u_count {
            let p = self.node_parent[u];
            if p == u32::MAX {
                if let Some(cid) = kv_cache.find_child(u32::MAX, self.node_token[u]) {
                    local_hit_cid[u] = cid;
                }
            } else {
                let p_cid = local_hit_cid[p as usize];
                if p_cid != u32::MAX {
                    if let Some(cid) = kv_cache.find_child(p_cid, self.node_token[u]) {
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
                let mut re_anc_flat = Vec::with_capacity(self.anc_flat.len());
                let mut re_anc_ranges = Vec::with_capacity(u_count);
                for &old_u in &new_to_old {
                    re_tok.push(self.node_token[old_u]);
                    re_pos.push(self.node_pos[old_u]);
                    let p = self.node_parent[old_u];
                    re_par.push(if p == u32::MAX {
                        u32::MAX
                    } else {
                        old_to_new[p as usize] as u32
                    });
                    let (s, e) = self.anc_ranges[old_u];
                    let start = re_anc_flat.len();
                    for &old_anc in &self.anc_flat[s..e] {
                        re_anc_flat.push(old_to_new[old_anc]);
                    }
                    re_anc_ranges.push((start, re_anc_flat.len()));
                }
                for &mut (_b, ref mut u, _tid) in &mut self.targets {
                    *u = old_to_new[*u];
                }
                self.node_token = re_tok;
                self.node_pos = re_pos;
                self.node_parent = re_par;
                self.anc_flat = re_anc_flat;
                self.anc_ranges = re_anc_ranges;
            }
        }

        hit_cids
    }

    /// Compacts the subset of prefix-tree nodes that actually predict a scored
    /// target (`t >= score_from_pos`) into dense indices `0..lm_u_count` so
    /// Final LayerNorm/RMSNorm and tiled `lm_head` skip all shared prefix nodes.
    pub(super) fn compact_scored_nodes(&mut self) -> Vec<usize> {
        let u_count = self.node_token.len();
        let mut node_to_lm = vec![usize::MAX; u_count];
        let mut lm_nodes: Vec<usize> = Vec::new();
        for &mut (_b, ref mut u, _tid) in &mut self.targets {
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
        lm_nodes
    }
}

/// Deduplicates `(lm_u, target_id)` tree edges across all candidates so shared
/// prefix/middle branches compute single-row cached dot products and `lm_head`
/// tile target extraction once per unique edge (zero `HashMap`, exact `0.0`-ULP
/// parity with per-sequence evaluation).
pub(super) fn deduplicate_scored_edges(
    targets: &[(usize, usize, u32)],
    lm_u_count: usize,
    num_sequences: usize,
) -> DeduplicatedEdges {
    let max_unique_est = lm_u_count.saturating_add(num_sequences);
    let mut unique_edges: Vec<(usize, u32)> = Vec::with_capacity(max_unique_est);
    let mut first_edge_of_lm_u = vec![u32::MAX; lm_u_count];
    let mut next_edge: Vec<u32> = Vec::with_capacity(max_unique_est);
    let mut occ_edges: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    for &(b, lm_u, tid) in targets {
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
    DeduplicatedEdges {
        unique_edges,
        occ_edges,
    }
}
