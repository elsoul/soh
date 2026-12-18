//! Ephemeral intra-conversion Llama prefix-trie KV & LSE cache.

/// Warm pre-allocated prefix-trie node capacity (~13.0 MiB at `d = 512, L = 12`)
/// kept hot across conversions so everyday phrases incur zero page-fault churn,
/// while long multi-clause paragraphs grow dynamically in-place up to
/// [`MAX_CONV_CACHE_NODES`] and shrink back to warm capacity on scope exit.
pub(super) const WARM_CONV_CACHE_NODES: usize = 256;

/// Maximum prefix-tree nodes cached across LM passes within a single
/// conversion scope (`Pass 1 -> Pass 2 -> Pass 3 -> Stage 5/7 vetoes -> stray recovery`).
/// Zeroized and cleared unconditionally when the conversion scope ends.
pub(super) const MAX_CONV_CACHE_NODES: usize = 1536;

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
    pub(super) count: usize,
    dirty: usize,
    cap_nodes: usize,
    n_layer: usize,
    c: usize,
    kv_dim: usize,
    /// Flat node-major `[cap_nodes, n_layer, kv_dim]` post-RoPE keys.
    pub(super) k: Vec<f32>,
    /// Flat node-major `[cap_nodes, n_layer, kv_dim]` values.
    pub(super) v: Vec<f32>,
    /// Flat `[cap_nodes, c]` post-layer-N hidden states (pre-Final-RMSNorm).
    pub(super) x_final: Vec<f32>,
    /// Flat `[cap_nodes, c]` post-Final-RMSNorm states (for `has_lse` nodes).
    pub(super) x_norm: Vec<f32>,
    /// Cached `log(sum_v exp(logit_v))` per node (`valid iff has_lse[cid]`).
    pub(super) lse: Vec<f64>,
    pub(super) has_lse: Vec<bool>,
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
    pub(super) fn prepare(&mut self, n_layer: usize, c: usize, kv_dim: usize) {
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

    pub(super) fn ensure_node_capacity(&mut self, needed_nodes: usize) {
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
    pub(super) fn find_child(&self, parent_cid: u32, tok: u32) -> Option<u32> {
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
    pub(super) fn mark_dirty(&mut self, end_slot: usize) {
        if end_slot > self.dirty {
            self.dirty = end_slot.min(self.cap_nodes);
        }
    }

    #[inline]
    pub(super) fn insert_committed_node(&mut self, parent_cid: u32, tok: u32) -> usize {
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
    pub(super) fn node_kv_stride(&self) -> usize {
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
