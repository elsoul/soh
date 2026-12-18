//! Sequence window fitting, shared-prefix scoring entry points, and
//! [`SentenceReranker`] implementation for [`SohLm`].

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use soh_core::SentenceReranker;

use crate::tokenizer::Tokenizer;
use crate::{SohLm, MAX_READING_TRUNK_CHARS, READING_PREFIX_END_ID, READING_PREFIX_START_ID};

static NEXT_CONV_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Per-thread active conversion scopes `(lm_instance_id, scope_id, nesting_depth)`.
    /// Keeping scope ownership thread-local with globally unique `u64` scope IDs
    /// prevents two concurrent sessions sharing an `Arc<SohLm>` from ever reading
    /// or retaining each other's intra-conversion KV/LSE cache.
    static ACTIVE_CONV_SCOPES: RefCell<Vec<(u64, u64, usize)>> = const { RefCell::new(Vec::new()) };
}

#[inline]
pub(crate) fn current_thread_scope_id(instance_id: u64) -> u64 {
    ACTIVE_CONV_SCOPES.with(|cell| {
        cell.borrow()
            .iter()
            .find(|&&(id, _, _)| id == instance_id)
            .map_or(0, |&(_, sid, _)| sid)
    })
}

impl SohLm {
    /// Scores candidate sentence surfaces conditioned on immediate preceding
    /// `left_context` (B3-Ctx) using shared-prefix `lm_head` skip.
    ///
    /// Returns conditional log-likelihoods `log P(suffix_b | common_prefix)`
    /// whose pairwise deltas `scores[i] - scores[j]` match full
    /// `score_candidates(&[ctx + s_0, ctx + s_1, ...])` while skipping Final
    /// LayerNorm and `lm_head` on every shared left-context prefix node.
    pub fn score_candidates_with_context(
        &self,
        left_context: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        if surfaces.is_empty() {
            return Some(Vec::new());
        }
        if budget_ms == 0 {
            return None;
        }
        if left_context.is_empty() || surfaces.len() <= 1 {
            return self.score_candidates(surfaces, budget_ms);
        }
        let deadline = Instant::now().checked_add(Duration::from_millis(u64::from(budget_ms)));
        let sequences = fit_left_context_sequences(
            &self.tokenizer,
            left_context,
            surfaces,
            self.header.n_positions as usize,
        )?;
        let lcp_len = longest_common_prefix_len(&sequences);
        let score_from_pos = lcp_len.saturating_sub(1);
        self.score_sequences_with_deadline(&sequences, score_from_pos, deadline)
    }

    /// Scores reading-exact candidate surfaces conditioned on optional
    /// `left_context` and shared input `reading` (`Soh-LM v3`).
    ///
    /// When `header.reading_conditioned()` is true, prepends the shared trunk
    /// `[bos_id] + encode(ctx) + [READING_PREFIX_START_ID (5)] + encode(reading) + [READING_PREFIX_END_ID (6)]`
    /// once across all candidates so Final Norm and `lm_head` skip 100% of both
    /// `left_context` and `reading` while every candidate token causally attends
    /// to the full sentence reading. Non-reading-conditioned `.sohlm` v1/v2
    /// binaries transparently fall back to [`Self::score_candidates_with_context`] /
    /// [`Self::score_candidates_relative`].
    pub fn score_candidates_with_reading(
        &self,
        left_context: Option<&str>,
        reading: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        if surfaces.is_empty() {
            return Some(Vec::new());
        }
        if budget_ms == 0 {
            return None;
        }
        if !self.header.reading_conditioned()
            || reading.is_empty()
            || surfaces.len() <= 1
            || reading.chars().count() > MAX_READING_TRUNK_CHARS
        {
            return match left_context {
                Some(ctx) if !ctx.is_empty() => {
                    self.score_candidates_with_context(ctx, surfaces, budget_ms)
                }
                _ => self.score_candidates_relative(surfaces, budget_ms),
            };
        }
        let deadline = Instant::now().checked_add(Duration::from_millis(u64::from(budget_ms)));
        let sequences = fit_reading_conditioned_sequences(
            &self.tokenizer,
            self.header.bos_id,
            left_context.unwrap_or(""),
            reading,
            surfaces,
            self.header.n_positions as usize,
        )?;
        let lcp_len = longest_common_prefix_len(&sequences);
        let score_from_pos = lcp_len.saturating_sub(1);
        self.score_sequences_with_deadline(&sequences, score_from_pos, deadline)
    }

    /// Scores candidate sentence surfaces with shared-prefix `lm_head` skip,
    /// returning relative log-likelihoods whose pairwise deltas
    /// `scores[i] - scores[j]` match [`SohLm::score_candidates`] while skipping
    /// Final LayerNorm/RMSNorm and `lm_head` on every token position shared by
    /// all candidates.
    pub fn score_candidates_relative(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>> {
        if surfaces.is_empty() {
            return Some(Vec::new());
        }
        if budget_ms == 0 {
            return None;
        }
        if surfaces.len() <= 1 {
            return self.score_candidates(surfaces, budget_ms);
        }
        let deadline = Instant::now().checked_add(Duration::from_millis(u64::from(budget_ms)));
        let sequences: Vec<Vec<u32>> = surfaces
            .iter()
            .map(|&s| self.tokenizer.encode(s, true))
            .collect();
        let lcp_len = longest_common_prefix_len(&sequences);
        let score_from_pos = lcp_len.saturating_sub(1);
        self.score_sequences_with_deadline(&sequences, score_from_pos, deadline)
    }
}

/// Tokenizes `format!("{left_context}{surface}")` for every candidate with
/// `add_bos = true`, shrinking `left_context` from the left on valid UTF-8
/// character boundaries if any sequence would exceed `n_positions`.
pub(crate) fn fit_left_context_sequences(
    tokenizer: &Tokenizer,
    left_context: &str,
    surfaces: &[&str],
    n_positions: usize,
) -> Option<Vec<Vec<u32>>> {
    let mut ctx = left_context;
    let mut joined = String::new();
    loop {
        let mut sequences = Vec::with_capacity(surfaces.len());
        let mut max_len = 0usize;
        for &surface in surfaces {
            joined.clear();
            joined.push_str(ctx);
            joined.push_str(surface);
            let ids = tokenizer.encode(&joined, true);
            if ids.len() > max_len {
                max_len = ids.len();
            }
            sequences.push(ids);
        }
        if max_len <= n_positions {
            return Some(sequences);
        }
        if ctx.is_empty() {
            return None;
        }
        let excess = max_len - n_positions;
        let ctx_chars = ctx.chars().count();
        let drop_chars = excess.max(1).min(ctx_chars);
        let next_start = ctx
            .char_indices()
            .nth(drop_chars)
            .map_or(ctx.len(), |(idx, _)| idx);
        ctx = &ctx[next_start..];
    }
}

/// Builds `[bos_id] + enc(ctx, false) + [5] + enc(reading, false) + [6] + enc(surface, false)`
/// for every candidate, shrinking `ctx` from the left on UTF-8 character boundaries
/// if any sequence would exceed `n_positions`.
pub(crate) fn fit_reading_conditioned_sequences(
    tokenizer: &Tokenizer,
    bos_id: u32,
    left_context: &str,
    reading: &str,
    surfaces: &[&str],
    n_positions: usize,
) -> Option<Vec<Vec<u32>>> {
    let read_ids = tokenizer.encode(reading, false);
    let surf_ids: Vec<Vec<u32>> = surfaces
        .iter()
        .map(|&s| tokenizer.encode(s, false))
        .collect();
    let max_surf_len = surf_ids.iter().map(Vec::len).max().unwrap_or(0);
    let fixed_len = 3usize
        .checked_add(read_ids.len())?
        .checked_add(max_surf_len)?;
    if fixed_len > n_positions {
        return None;
    }

    let mut ctx = left_context;
    let ctx_ids = loop {
        let ids = if ctx.is_empty() {
            Vec::new()
        } else {
            tokenizer.encode(ctx, false)
        };
        if ids.len().saturating_add(fixed_len) <= n_positions {
            break ids;
        }
        if ctx.is_empty() {
            return None;
        }
        let excess = ids.len() + fixed_len - n_positions;
        let ctx_chars = ctx.chars().count();
        let drop_chars = excess.max(1).min(ctx_chars);
        let next_start = ctx
            .char_indices()
            .nth(drop_chars)
            .map_or(ctx.len(), |(idx, _)| idx);
        ctx = &ctx[next_start..];
    };

    let prefix_len = 3 + ctx_ids.len() + read_ids.len();
    let mut prefix = Vec::with_capacity(prefix_len);
    prefix.push(bos_id);
    prefix.extend_from_slice(&ctx_ids);
    prefix.push(READING_PREFIX_START_ID);
    prefix.extend_from_slice(&read_ids);
    prefix.push(READING_PREFIX_END_ID);

    let mut sequences = Vec::with_capacity(surf_ids.len());
    for s_ids in &surf_ids {
        let mut seq = Vec::with_capacity(prefix.len() + s_ids.len());
        seq.extend_from_slice(&prefix);
        seq.extend_from_slice(s_ids);
        sequences.push(seq);
    }
    Some(sequences)
}

/// Length of the longest common token prefix across all sequences.
pub(crate) fn longest_common_prefix_len(sequences: &[Vec<u32>]) -> usize {
    let Some(first) = sequences.first() else {
        return 0;
    };
    let mut lcp = first.len();
    for seq in &sequences[1..] {
        lcp = lcp.min(seq.len());
        let mut i = 0;
        while i < lcp && first[i] == seq[i] {
            i += 1;
        }
        lcp = i;
        if lcp == 0 {
            break;
        }
    }
    lcp
}

impl SentenceReranker for SohLm {
    fn score_candidates(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>> {
        SohLm::score_candidates_relative(self, surfaces, budget_ms)
    }

    fn score_candidates_with_context(
        &self,
        left_context: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        SohLm::score_candidates_with_context(self, left_context, surfaces, budget_ms)
    }

    fn score_candidates_with_reading(
        &self,
        left_context: Option<&str>,
        reading: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        SohLm::score_candidates_with_reading(self, left_context, reading, surfaces, budget_ms)
    }

    fn begin_conversion_scope(&self) {
        let lm_id = self.instance_id;
        ACTIVE_CONV_SCOPES.with(|cell| {
            let mut scopes = cell.borrow_mut();
            if let Some(entry) = scopes.iter_mut().find(|(id, _, _)| *id == lm_id) {
                entry.2 = entry.2.saturating_add(1);
            } else {
                let mut sid = NEXT_CONV_SCOPE_ID.fetch_add(1, Ordering::Relaxed);
                if sid == 0 {
                    sid = NEXT_CONV_SCOPE_ID.fetch_add(1, Ordering::Relaxed);
                }
                scopes.push((lm_id, sid, 1));
            }
        });
    }

    fn end_conversion_scope(&self) {
        let lm_id = self.instance_id;
        let exiting_sid = ACTIVE_CONV_SCOPES.with(|cell| {
            let mut scopes = cell.borrow_mut();
            if let Some(pos) = scopes.iter().position(|&(id, _, _)| id == lm_id) {
                if scopes[pos].2 > 1 {
                    scopes[pos].2 -= 1;
                    None
                } else {
                    let (_, sid, _) = scopes.swap_remove(pos);
                    Some(sid)
                }
            } else {
                Some(0)
            }
        });
        if let Some(sid) = exiting_sid {
            let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            if sid == 0 || guard.kv_cache.owner_scope_id() == sid {
                guard.clear_kv_cache();
            }
        }
    }

    fn conversion_deadline_override_ms(&self) -> Option<u32> {
        self.deadline_override_ms
    }

    fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
        self.tokenizer.bos_dummy_prefix_content_chars(surface)
    }

    fn label(&self) -> &str {
        SohLm::label(self)
    }
}
