//! Local small Japanese GPT-2 / Llama language model reranker (`.sohlm` v1 / v2 / v3) for Soh.
//!
//! Zero external crate dependencies (`std` + `soh-core` only; Apple's system
//! `Accelerate` framework is linked on macOS for AMX-accelerated `cblas_sgemm`,
//! with AVX2+FMA / pure-Rust fallbacks on other platforms).
//!
//! Design invariants:
//! - Only [`SohLm::open`] touches the file system, read-only, once.
//! - After opening, [`SohLm`] is immutable and `Send + Sync`.
//! - Scoring performs zero file I/O, spawns no threads during scoring (a
//!   bounded persistent worker pool is initialized once at [`SohLm::open`] when
//!   `threads > 1`), logs no text, and returns `None` immediately when
//!   `budget_ms` expires (or when `budget_ms == 0`).
#![deny(unsafe_op_in_unsafe_fn)]

pub mod format;
mod gemm;
pub mod mmap;
mod model;
mod pool;
mod tokenizer;

use std::cell::RefCell;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

use soh_core::SentenceReranker;

pub use format::{
    checksum, encode_sohlm, encode_sohlm_v2, encode_sohlm_v3, f16_to_f32, f32_to_f16, parse_header,
    tiny_synthetic_llama_sohlm, tiny_synthetic_sohlm, Header, LayerSpec, LlamaLayerSpec,
    LlamaModelSpec, LmError, LmInfo, ModelSpec, ARCH_GPT2, ARCH_LLAMA, FLAG_ADD_DUMMY_PREFIX,
    FLAG_BYTE_FALLBACK, FLAG_DO_LOWER_CASE, FLAG_ESCAPE_WHITESPACES, FLAG_READING_CONDITIONED,
    FLAG_REMOVE_EXTRA_WHITESPACES, FLAG_UNTIED_LM_HEAD, FLAG_WPE_F16, FORMAT_VERSION,
    FORMAT_VERSION_V2, FORMAT_VERSION_V3, HEADER_SIZE, HEADER_SIZE_V2, HEADER_SIZE_V3, MAGIC,
    MAX_LABEL_BYTES, MAX_MODEL_BYTES, PIECE_TYPE_BYTE, PIECE_TYPE_CONTROL, PIECE_TYPE_NORMAL,
    PIECE_TYPE_UNKNOWN, PIECE_TYPE_UNUSED, PIECE_TYPE_USER_DEFINED, QUANT_Q4_0, QUANT_Q4_Q5_HEAD,
    QUANT_Q5_0, QUANT_Q6_0, QUANT_Q8_0, READING_PREFIX_END_ID, READING_PREFIX_START_ID,
};
use format::{inspect_header_prefix, parse_file, ModelWeights};
pub use mmap::{open_dictionary_readonly, BackingBytes, LoadBytesError, MmapBytes};

/// Maximum reading length (in Unicode scalar values) for which
/// [`SohLm::score_candidates_with_reading`] prepends the `<CLS> reading <SEP>`
/// trunk. Longer multi-clause conversions (> 32 chars) already carry rich
/// intra-sentence context and seamlessly use the dual-mode model's pure-surface
/// `P(Y | C)` path so `p99` stays comfortably inside the 80 ms HCI budget.
pub const MAX_READING_TRUNK_CHARS: usize = 32;
use tokenizer::Tokenizer;

static NEXT_LM_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CONV_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Per-thread active conversion scopes `(lm_instance_id, scope_id, nesting_depth)`.
    /// Keeping scope ownership thread-local with globally unique `u64` scope IDs
    /// prevents two concurrent sessions sharing an `Arc<SohLm>` from ever reading
    /// or retaining each other's intra-conversion KV/LSE cache.
    static ACTIVE_CONV_SCOPES: RefCell<Vec<(u64, u64, usize)>> = const { RefCell::new(Vec::new()) };
}

/// Immutable, thread-safe local small Japanese GPT-2 / Llama language model
/// reranker (`.sohlm` v1 / v2 / v3).
///
/// Weights stay in their compact quantized representation inside a read-only OS
/// memory map ([`BackingBytes::Mapped`], `0` bytes of process Dirty RAM) when
/// opened via [`SohLm::open`], or an owned buffer ([`BackingBytes::Owned`]) when
/// constructed in memory via [`SohLm::from_bytes`].
pub struct SohLm {
    instance_id: u64,
    bytes: BackingBytes,
    header: Header,
    label: String,
    tokenizer: Tokenizer,
    weights: ModelWeights,
    deadline_override_ms: Option<u32>,
    /// Reusable per-conversion numerical scratch buffers (never holds user text)
    /// so repeated `Space` conversions avoid per-call multi-MiB `mmap`/`munmap`
    /// page faults and cross-core TLB shootdowns. Lazily populated on first use.
    scratch: Mutex<model::ScratchBuffers>,
}

impl SohLm {
    /// Opens and validates a compiled `.sohlm` v1 or v2 file read-only.
    ///
    /// Reads the 64-byte header prefix first (plus the 16-byte v2 extension when
    /// `version == 2`) so non-model or oversized files are rejected before
    /// allocating the full buffer. Never panics on corrupt or truncated files.
    pub fn open(path: impl AsRef<Path>) -> Result<SohLm, LmError> {
        let mut file = std::fs::File::open(path).map_err(|_| LmError::Io)?;
        let metadata = file.metadata().map_err(|_| LmError::Io)?;
        let size = metadata.len();
        if !metadata.is_file() {
            return Err(LmError::Io);
        }
        if size < HEADER_SIZE as u64 {
            return Err(LmError::TooSmall);
        }
        if size > MAX_MODEL_BYTES {
            return Err(LmError::TooLarge);
        }

        let mut header_buf = [0u8; HEADER_SIZE_V2];
        file.read_exact(&mut header_buf[..HEADER_SIZE])
            .map_err(|_| LmError::Io)?;
        let (_version, expected_hdr_size) = inspect_header_prefix(&header_buf[..HEADER_SIZE])?;
        if size < expected_hdr_size as u64 {
            return Err(LmError::TooSmall);
        }
        if expected_hdr_size > HEADER_SIZE {
            file.read_exact(&mut header_buf[HEADER_SIZE..expected_hdr_size])
                .map_err(|_| LmError::Io)?;
        }
        let header = parse_header(&header_buf[..expected_hdr_size])?;
        if header.file_size != size {
            return Err(LmError::SizeMismatch);
        }

        let backing =
            BackingBytes::load_file_after_header(&mut file, size, &header_buf[..expected_hdr_size])
                .map_err(|err| match err {
                    LoadBytesError::Io => LmError::Io,
                    LoadBytesError::TooLarge => LmError::TooLarge,
                    LoadBytesError::SizeChanged => LmError::SizeMismatch,
                })?;

        let lm = SohLm::from_backing(backing)?;
        lm.warmup_runtime_buffers();
        Ok(lm)
    }

    /// Pre-allocates and pre-faults warm `PrefixKvCache` (`256` nodes, ~13.0 MiB),
    /// activation scratch buffers, and `LmPool` worker thread tile buffers (+
    /// interactive thread priority) during [`SohLm::open`] (which runs off the
    /// typing path on background loader threads in macOS, Linux, and Windows
    /// hosts), then immediately exits the conversion scope so all touched slots
    /// are zeroized.
    ///
    /// Prevents a user's very first conversion from paying ~50 ms of OS
    /// `VirtualAlloc`/`mmap` zero-page faults inside the 80 ms interactive budget.
    fn warmup_runtime_buffers(&self) {
        if self.header.n_embd < 256 {
            return;
        }
        const WARMUP_SURFACES: [&str; 8] = ["。", "、", "あ", "い", "う", "え", "お", "か"];
        <Self as soh_core::SentenceReranker>::begin_conversion_scope(self);
        let _ = self.score_candidates(&WARMUP_SURFACES, 5_000);
        <Self as soh_core::SentenceReranker>::end_conversion_scope(self);
    }

    /// Validates and constructs a [`SohLm`] from an in-memory `.sohlm` image.
    /// Performs no file I/O and never panics on malformed bytes.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<SohLm, LmError> {
        Self::from_backing(BackingBytes::Owned(bytes))
    }

    /// Validates and constructs a [`SohLm`] from pre-loaded [`BackingBytes`]
    /// (read-only memory map or owned buffer). Performs no file I/O and never
    /// panics on malformed bytes.
    pub fn from_backing(bytes: BackingBytes) -> Result<SohLm, LmError> {
        let parsed = parse_file(bytes.as_slice())?;
        let header = parsed.header;
        let label = parsed.label.to_owned();
        let tokenizer = Tokenizer::build(&header, &parsed.pieces, parsed.charsmap)?;
        let weights = parsed.weights;
        let pool_threads = pool::recommended_threads(header.n_embd as usize);
        let deadline_override_ms = std::env::var("SOH_LM_DEADLINE_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.clamp(100, 15_000));
        let instance_id = NEXT_LM_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(SohLm {
            instance_id,
            bytes,
            header,
            label,
            tokenizer,
            weights,
            deadline_override_ms,
            scratch: Mutex::new(model::ScratchBuffers::with_threads(pool_threads)),
        })
    }

    /// True when the model weights are backed by a read-only OS memory map
    /// (`0` bytes of process Dirty heap RAM).
    #[inline]
    pub fn is_memory_mapped(&self) -> bool {
        self.bytes.is_mapped()
    }

    /// Short ASCII label identifying the loaded model (safe to log).
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Structural metadata from the validated header.
    pub fn info(&self) -> LmInfo {
        LmInfo {
            version: self.header.version,
            file_size: self.header.file_size,
            vocab_size: self.header.vocab_size,
            n_positions: self.header.n_positions,
            n_embd: self.header.n_embd,
            n_layer: self.header.n_layer,
            n_head: self.header.n_head,
            n_kv_head: self.header.n_kv_head,
            n_inner: self.header.n_inner,
            quant_kind: self.header.quant_kind,
            arch_kind: self.header.arch_kind,
            rope_theta: self.header.rope_theta,
            rms_norm_eps: self.header.rms_norm_eps,
            score_scale: self.header.score_scale,
            bos_id: self.header.bos_id,
            unk_id: self.header.unk_id,
            do_lower_case: self.header.do_lower_case(),
            add_dummy_prefix: self.header.add_dummy_prefix(),
            wpe_f16: self.header.wpe_f16(),
            byte_fallback: self.header.byte_fallback(),
            untied_lm_head: self.header.untied_lm_head(),
            reading_conditioned: self.header.reading_conditioned(),
        }
    }

    /// Tokenizes `text` into model token IDs (`add_bos = false` matches raw
    /// SentencePiece `EncodeAsIds`, `add_bos = true` prepends `bos_id`).
    pub fn tokenize(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.tokenizer.encode(text, add_bos)
    }

    /// Scores candidate sentence surfaces with an explicit millisecond budget.
    ///
    /// Budget semantics:
    /// - `budget_ms == 0`: immediate fallback (`None`), so budget-exceeded
    ///   fallback is deterministic and testable without sleeping.
    /// - `budget_ms > 0`: checks the deadline before each transformer layer,
    ///   linear projection tile, and `lm_head` tile; returns `None` immediately
    ///   upon expiry.
    pub fn score_candidates(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>> {
        if surfaces.is_empty() {
            return Some(Vec::new());
        }
        if budget_ms == 0 {
            return None;
        }
        let deadline = Instant::now().checked_add(Duration::from_millis(u64::from(budget_ms)));
        self.score_with_deadline(surfaces, deadline)
    }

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
    /// binaries transparently fall back to [`score_candidates_with_context`] /
    /// [`score_candidates_relative`].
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

    /// Scores candidate sentence surfaces without a time budget (for offline
    /// verification and benchmarks).
    pub fn score_candidates_unbounded(&self, surfaces: &[&str]) -> Option<Vec<f32>> {
        if surfaces.is_empty() {
            return Some(Vec::new());
        }
        self.score_with_deadline(surfaces, None)
    }

    fn score_with_deadline(
        &self,
        surfaces: &[&str],
        deadline: Option<Instant>,
    ) -> Option<Vec<f32>> {
        let sequences: Vec<Vec<u32>> = surfaces
            .iter()
            .map(|&s| self.tokenizer.encode(s, true))
            .collect();
        self.score_sequences_with_deadline(&sequences, 0, deadline)
    }

    #[inline]
    fn current_thread_scope_id(&self) -> u64 {
        ACTIVE_CONV_SCOPES.with(|cell| {
            cell.borrow()
                .iter()
                .find(|&&(id, _, _)| id == self.instance_id)
                .map_or(0, |&(_, sid, _)| sid)
        })
    }

    fn score_sequences_with_deadline(
        &self,
        sequences: &[Vec<u32>],
        score_from_pos: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<f32>> {
        let caller_scope_id = self.current_thread_scope_id();
        let allow_kv_cache = caller_scope_id != 0;
        let maybe_guard = match self.scratch.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        };
        if let Some(mut guard) = maybe_guard {
            if !allow_kv_cache {
                guard.clear_kv_cache();
            } else if guard.kv_cache.owner_scope_id() != caller_scope_id {
                guard.clear_kv_cache();
                guard.kv_cache.set_owner_scope_id(caller_scope_id);
            }
            model::score_sequences_cached(
                self.bytes.as_slice(),
                &self.header,
                &self.weights,
                sequences,
                score_from_pos,
                deadline,
                &mut guard,
                allow_kv_cache,
            )
        } else {
            let mut local = model::ScratchBuffers::default();
            model::score_sequences(
                self.bytes.as_slice(),
                &self.header,
                &self.weights,
                sequences,
                score_from_pos,
                deadline,
                &mut local,
            )
        }
    }
}

/// Tokenizes `format!("{left_context}{surface}")` for every candidate with
/// `add_bos = true`, shrinking `left_context` from the left on valid UTF-8
/// character boundaries if any sequence would exceed `n_positions`.
fn fit_left_context_sequences(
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
fn fit_reading_conditioned_sequences(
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
fn longest_common_prefix_len(sequences: &[Vec<u32>]) -> usize {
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

#[cfg(test)]
mod tests {
    use super::*;

    struct GenerousLm(std::sync::Arc<SohLm>);
    impl SentenceReranker for GenerousLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            self.0.score_candidates_relative(surfaces, 5_000)
        }
        fn score_candidates_with_context(
            &self,
            left_context: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.0
                .score_candidates_with_context(left_context, surfaces, 5_000)
        }
        fn score_candidates_with_reading(
            &self,
            left_context: Option<&str>,
            reading: &str,
            surfaces: &[&str],
            _budget_ms: u32,
        ) -> Option<Vec<f32>> {
            self.0
                .score_candidates_with_reading(left_context, reading, surfaces, 5_000)
        }
        fn begin_conversion_scope(&self) {
            SentenceReranker::begin_conversion_scope(self.0.as_ref());
        }
        fn end_conversion_scope(&self) {
            SentenceReranker::end_conversion_scope(self.0.as_ref());
        }
        fn conversion_deadline_override_ms(&self) -> Option<u32> {
            Some(5_000)
        }
        fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
            SentenceReranker::bos_dummy_prefix_content_chars(self.0.as_ref(), surface)
        }
        fn label(&self) -> &str {
            self.0.label()
        }
    }

    #[test]
    fn soh_lm_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SohLm>();
    }

    #[test]
    fn synthetic_model_scores_batched_identically_to_unbatched_and_respects_zero_budget() {
        let bytes = tiny_synthetic_sohlm("test-lm+123456789abc");
        let lm = SohLm::from_bytes(bytes).expect("open synthetic");
        assert_eq!(lm.label(), "test-lm+123456789abc");
        assert_eq!(lm.info().version, 1);

        let surfaces = ["漢字", "あい", "漢あい", ""];
        // budget_ms == 0 must immediately fall back with None.
        assert_eq!(lm.score_candidates(&surfaces, 0), None);

        let batched = lm
            .score_candidates(&surfaces, 5_000)
            .expect("batched score");
        assert_eq!(batched.len(), surfaces.len());
        assert_eq!(batched[3], 0.0); // empty string -> 0.0

        // Unbatched scores must match batched scores (verifies packing and
        // causal-prefix deduplication exactness!).
        for (idx, &surf) in surfaces.iter().enumerate() {
            let single = lm.score_candidates(&[surf], 5_000).expect("single score");
            assert!(
                (batched[idx] - single[0]).abs() < 1e-4,
                "idx={idx} surf={surf:?}: batched={} single={}",
                batched[idx],
                single[0]
            );
        }

        // Duplicate candidates produce identical finite scores.
        let dup = lm.score_candidates(&["漢字", "漢字"], 5_000).unwrap();
        assert!((dup[0] - dup[1]).abs() < 1e-6);
    }

    #[test]
    fn open_rejects_missing_and_corrupt_files_without_panicking() {
        let missing = std::env::temp_dir().join("soh-lm-nonexistent-999999.sohlm");
        assert_eq!(SohLm::open(&missing).err(), Some(LmError::Io));

        let corrupt_path =
            std::env::temp_dir().join(format!("soh-lm-corrupt-{}.sohlm", std::process::id()));
        std::fs::write(&corrupt_path, b"not a model").unwrap();
        assert_eq!(SohLm::open(&corrupt_path).err(), Some(LmError::TooSmall));
        let _ = std::fs::remove_file(&corrupt_path);
    }

    #[test]
    fn context_scoring_matches_full_deltas_and_skips_shared_prefix_in_lm_head() {
        let bytes = tiny_synthetic_sohlm("test-ctx-lm+abcdef012345");
        let lm = SohLm::from_bytes(bytes).expect("open synthetic");

        let ctx = "あい漢あい";
        let surfaces = ["漢字", "あい", "漢", "漢字あ", ""];
        let joined: Vec<String> = surfaces.iter().map(|s| format!("{ctx}{s}")).collect();
        let joined_refs: Vec<&str> = joined.iter().map(String::as_str).collect();

        let full = lm
            .score_candidates(&joined_refs, 5_000)
            .expect("full context scores");
        let ctx_scores = lm
            .score_candidates_with_context(ctx, &surfaces, 5_000)
            .expect("conditional context scores");
        assert_eq!(ctx_scores.len(), surfaces.len());

        // Pairwise deltas MUST match full log P(ctx + s) within 1e-4 for every pair!
        for i in 0..surfaces.len() {
            for j in 0..surfaces.len() {
                let d_full = full[i] - full[j];
                let d_ctx = ctx_scores[i] - ctx_scores[j];
                assert!(
                    (d_full - d_ctx).abs() < 1e-4,
                    "pair ({i},{j}) ({:?},{:?}): d_full={d_full} d_ctx={d_ctx}",
                    surfaces[i],
                    surfaces[j]
                );
            }
        }

        // Directly verify that `lm_head` genuinely skipped all shared prefix nodes.
        let sequences = fit_left_context_sequences(
            &lm.tokenizer,
            ctx,
            &surfaces,
            lm.header.n_positions as usize,
        )
        .unwrap();
        let lcp_len = longest_common_prefix_len(&sequences);
        assert!(lcp_len >= 5, "expected shared prefix >= 5, got {lcp_len}");
        let mut scratch = model::ScratchBuffers::default();
        let (raw_scores, stats) = model::score_sequences_with_stats(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &sequences,
            lcp_len.saturating_sub(1),
            None,
            &mut scratch,
        )
        .expect("stats score");
        assert_eq!(raw_scores, ctx_scores);
        assert!(
            stats.lm_head_nodes < stats.total_nodes,
            "expected lm_head_nodes ({}) < total_nodes ({})",
            stats.lm_head_nodes,
            stats.total_nodes
        );
        assert_eq!(
            stats.total_nodes - stats.lm_head_nodes,
            lcp_len - 1,
            "every shared prefix node before lcp_len - 1 must be skipped in lm_head"
        );
    }

    #[test]
    fn context_scoring_handles_empty_single_duplicates_utf8_truncation_and_zero_budget() {
        let bytes = tiny_synthetic_sohlm("test-ctx-edge+001122334455");
        let lm = SohLm::from_bytes(bytes).expect("open synthetic");

        // budget == 0 -> immediate None fallback.
        assert_eq!(
            lm.score_candidates_with_context("あい", &["漢字", "あい"], 0),
            None
        );

        // Empty surfaces -> empty vec.
        assert_eq!(
            lm.score_candidates_with_context("あい", &[], 5_000),
            Some(Vec::new())
        );

        // Empty context -> identical to score_candidates.
        let base = lm.score_candidates(&["漢字", "あい"], 5_000).unwrap();
        let empty_ctx = lm
            .score_candidates_with_context("", &["漢字", "あい"], 5_000)
            .unwrap();
        assert_eq!(base, empty_ctx);

        // Single candidate -> delegates cleanly to score_candidates.
        let single_base = lm.score_candidates(&["漢字"], 5_000).unwrap();
        let single_ctx = lm
            .score_candidates_with_context("あい漢", &["漢字"], 5_000)
            .unwrap();
        assert_eq!(single_base, single_ctx);

        // Duplicate identical candidates -> finite equal scores (delta 0).
        let dup = lm
            .score_candidates_with_context("あい漢", &["漢字", "漢字"], 5_000)
            .unwrap();
        assert_eq!(dup.len(), 2);
        assert!((dup[0] - dup[1]).abs() < 1e-6);

        // Overlong multibyte UTF-8 context (> n_positions = 16 on tiny_synthetic_sohlm)
        // truncates cleanly from the left on valid UTF-8 boundaries without panicking.
        let overlong_ctx = "漢字あい漢字あい漢字あい漢字あい漢字あい";
        let truncated = lm
            .score_candidates_with_context(overlong_ctx, &["漢字", "あい"], 5_000)
            .expect("overlong multibyte context should truncate cleanly");
        assert_eq!(truncated.len(), 2);
        assert!(truncated.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn real_model_left_context_disambiguates_synthetic_cases_and_matches_full_deltas() {
        use soh_core::{Dictionary, Engine, Image, Key, KeyEvent, Session, SessionFeatures};
        use std::sync::Arc;

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
        let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }

        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
        let engine = Arc::new(Engine::with_dictionary(dict));
        let lm = Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
        let reranker: Arc<dyn SentenceReranker> = Arc::new(GenerousLm(Arc::clone(&lm)));

        // 1. Exact delta equivalence & shared-prefix lm_head skip on the real model.
        let check_ctx = "新しい論文を";
        let check_cands = ["書き", "下記", "夏季", "牡蠣", "柿"];
        let joined: Vec<String> = check_cands
            .iter()
            .map(|c| format!("{check_ctx}{c}"))
            .collect();
        let joined_refs: Vec<&str> = joined.iter().map(String::as_str).collect();
        let full = lm.score_candidates(&joined_refs, 5_000).expect("full");
        let cond = lm
            .score_candidates_with_context(check_ctx, &check_cands, 5_000)
            .expect("cond");
        for i in 0..check_cands.len() {
            for j in 0..check_cands.len() {
                let d_full = full[i] - full[j];
                let d_cond = cond[i] - cond[j];
                assert!(
                    (d_full - d_cond).abs() < 1e-4,
                    "real model pair ({i},{j}): d_full={d_full} d_cond={d_cond}"
                );
            }
        }
        let seqs = fit_left_context_sequences(
            &lm.tokenizer,
            check_ctx,
            &check_cands,
            lm.header.n_positions as usize,
        )
        .unwrap();
        let lcp = longest_common_prefix_len(&seqs);
        let mut scratch = model::ScratchBuffers::default();
        let (_s, stats) = model::score_sequences_with_stats(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &seqs,
            lcp.saturating_sub(1),
            None,
            &mut scratch,
        )
        .unwrap();
        assert!(
            stats.lm_head_nodes < stats.total_nodes,
            "real model must skip shared prefix in lm_head: {} vs {}",
            stats.lm_head_nodes,
            stats.total_nodes
        );

        // 2. End-to-end Session disambiguation across the 4 synthetic acceptance cases.
        let convert_with_ctx = |ctx: &str, romaji: &str| -> (String, Vec<String>) {
            let mut s = Session::new(Arc::clone(&engine));
            s.set_lm(Some(Arc::clone(&reranker)));
            s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
            s.set_context(1, ctx);
            for ch in romaji.chars() {
                s.handle_key(KeyEvent::plain(Key::Char(ch)));
            }
            let r = s.handle_key(KeyEvent::plain(Key::Space));
            let preedit = r.preedit.to_owned();
            let cands: Vec<String> = (0..r.candidate_count as usize)
                .filter_map(|i| s.candidate(i).map(|c| c.text.to_owned()))
                .collect();
            (preedit, cands)
        };

        let (p1, c1) = convert_with_ctx("新しい論文を", "kaki");
        assert_eq!(p1, "書き");
        assert!(
            c1.iter().any(|c| c == "下記"),
            "下記 must remain selectable"
        );

        let (p2, c2) = convert_with_ctx("詳細は", "kaki");
        assert_eq!(p2, "下記");
        assert!(
            c2.iter().any(|c| c == "書き"),
            "書き must remain selectable"
        );

        let (p3, c3) = convert_with_ctx("宇宙開発の採掘ミッションで珍しい", "kouseki");
        assert_eq!(p3, "鉱石");
        assert!(
            c3.iter().any(|c| c == "功績"),
            "功績 must remain selectable"
        );

        let (p4, c4) = convert_with_ctx("長年の努力で大きな", "kouseki");
        assert_eq!(p4, "功績");
        assert!(
            c4.iter().any(|c| c == "鉱石"),
            "鉱石 must remain selectable"
        );
    }

    #[test]
    fn real_model_right_neighbor_guard_and_recent_committed_fallback() {
        use soh_core::{
            Dictionary, Engine, Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures,
        };
        use std::sync::Arc;

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
        let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }

        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
        let engine = Arc::new(Engine::with_dictionary(dict));
        let lm = Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
        let reranker: Arc<dyn SentenceReranker> = Arc::new(GenerousLm(lm));

        let type_keys = |s: &mut Session, romaji: &str| {
            for ch in romaji.chars() {
                s.handle_key(KeyEvent::plain(Key::Char(ch)));
            }
        };

        // --- Fix B: Right-neighbor morphosyntactic connection guard ---
        // 1. B2 ctx = "下記" must NOT corrupt compound verbs ("下記終えてる",
        //    "下記始める"), while standalone "下記", "下記に", "下記の",
        //    "下記について", realistic sentence ctx "下記を参照してください。",
        //    and same-POS "描き終えてる" all work.
        let mut s = Session::new(Arc::clone(&engine));
        s.set_lm(Some(Arc::clone(&reranker)));
        s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        s.set_context(1, "下記");

        // Bare unpunctuated "下記" directly before "書き終えてる" / "書き始める"
        // may nudge a strong LM toward same-POS verb variants ("描き終えてる" /
        // "かき始める") to avoid adjacent kanji repetition ("下記書"), but must
        // never allow Noun "下記終えてる" / "下記始める".
        type_keys(&mut s, "kakioeteru");
        let bare_kaki_preedit = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
        assert!(
            bare_kaki_preedit == "書き終えてる" || bare_kaki_preedit == "描き終えてる",
            "B2 ctx=下記 must block Noun 下記終えてる on kakioeteru, got {bare_kaki_preedit:?}"
        );
        s.cancel();

        type_keys(&mut s, "kakihajimeru");
        let bare_hajimeru_preedit = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
        assert!(
            bare_hajimeru_preedit == "書き始める"
                || bare_hajimeru_preedit == "かき始める"
                || bare_hajimeru_preedit == "描き始める",
            "B2 ctx=下記 must block Noun 下記始める on kakihajimeru, got {bare_hajimeru_preedit:?}"
        );
        s.cancel();

        for (romaji, want) in [
            ("ronbunmokakioeteru?", "論文も書き終えてる？"),
            ("kaki", "下記"),
            ("kakini", "下記に"),
            ("kakino", "下記の"),
            ("kakinitsuite", "下記について"),
        ] {
            type_keys(&mut s, romaji);
            let preedit = s.handle_key(KeyEvent::plain(Key::Space)).preedit.to_owned();
            assert_eq!(preedit, want, "B2 ctx=下記 on {romaji}");
            s.cancel();
        }

        // Realistic sentence context containing "下記" yields exact "書き終えてる" & "書き始める".
        s.set_context(1, "下記を参照してください。");
        for (romaji, want) in [
            ("kakioeteru", "書き終えてる"),
            ("kakihajimeru", "書き始める"),
        ] {
            type_keys(&mut s, romaji);
            assert_eq!(
                s.handle_key(KeyEvent::plain(Key::Space)).preedit,
                want,
                "B2 sentence ctx=下記を参照してください。 on {romaji}"
            );
            s.cancel();
        }

        // Same-POS verb homophone "描き" in B2 context still promotes "描き終えてる".
        s.set_context(2, "描き");
        type_keys(&mut s, "kakioeteru");
        assert_eq!(
            s.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "描き終えてる"
        );
        s.cancel();

        // 2. M4 personal unigram "かき -> 下記" must NOT corrupt "書き終えてる"
        //    or "論文も書き終えてる？", while standalone "kaki" still promotes "下記".
        let learner = Arc::new(PersonalLearner::new());
        learner
            .record_explicit_choice(None, "かき", "下記")
            .unwrap();
        let mut s_lrn = Session::new(Arc::clone(&engine));
        s_lrn.set_lm(Some(Arc::clone(&reranker)));
        s_lrn.set_learner(Some(Arc::clone(&learner)));
        s_lrn.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);

        for (romaji, want) in [
            ("kakioeteru", "書き終えてる"),
            ("ronbunmokakioeteru?", "論文も書き終えてる？"),
            ("kaki", "下記"),
        ] {
            type_keys(&mut s_lrn, romaji);
            let preedit = s_lrn
                .handle_key(KeyEvent::plain(Key::Space))
                .preedit
                .to_owned();
            assert_eq!(preedit, want, "M4 unigram kaki->下記 on {romaji}");
            s_lrn.cancel();
        }

        // --- Fix A: Ephemeral recent_committed fallback for B3-Ctx ---
        // Without any host set_context (simulating Electron / Linux terminals),
        // committing "論文も" or "論文を" and then converting "kaki" disambiguates
        // to "書き", even when clear_context() is called before Space (Linux IBus pattern).
        let mut s_fb = Session::new(Arc::clone(&engine));
        s_fb.set_lm(Some(Arc::clone(&reranker)));
        s_fb.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);

        for (prefix_romaji, prefix_surface) in [("ronbunmo", "論文も"), ("ronbunwo", "論文を")]
        {
            type_keys(&mut s_fb, prefix_romaji);
            assert_eq!(
                s_fb.handle_key(KeyEvent::plain(Key::Space)).preedit,
                prefix_surface
            );
            assert_eq!(
                s_fb.handle_key(KeyEvent::plain(Key::Enter)).commit,
                prefix_surface
            );

            // Linux IBus calls clear_context() when surrounding text is NULL right before Space.
            s_fb.clear_context();
            type_keys(&mut s_fb, "kaki");
            let r = s_fb.handle_key(KeyEvent::plain(Key::Space));
            assert_eq!(
                r.preedit, "書き",
                "recent_committed fallback should pick 書き after {prefix_surface}"
            );
            s_fb.handle_key(KeyEvent::plain(Key::Escape));
            s_fb.handle_key(KeyEvent::plain(Key::Escape));

            // Pressing Enter while IDLE breaks paragraph and clears recent_committed -> back to stateless "下記".
            let idle_enter = s_fb.handle_key(KeyEvent::plain(Key::Enter));
            assert!(!idle_enter.handled);
            type_keys(&mut s_fb, "kaki");
            assert_eq!(
                s_fb.handle_key(KeyEvent::plain(Key::Space)).preedit,
                "下記",
                "IDLE Enter must clear recent_committed fallback after {prefix_surface}"
            );
            s_fb.cancel();
        }

        // --- Direct-mode inline digit & English left-context fallback ("2週間", "mainに追いついて") ---
        for (direct_text, hiragana_romaji, want, expected_stateless) in [
            ("2", "shuukan", "週間", Some("習慣")),
            ("main", "nioitsuite", "に追いついて", None),
            ("main ", "nioitsuite", "に追いついて", None),
        ] {
            let mut s_base = Session::new(Arc::clone(&engine));
            s_base.set_lm(Some(Arc::clone(&reranker)));
            s_base.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
            type_keys(&mut s_base, hiragana_romaji);
            let stateless_want = s_base
                .handle_key(KeyEvent::plain(Key::Space))
                .preedit
                .to_owned();
            if let Some(exact) = expected_stateless {
                assert_eq!(stateless_want, exact);
            }

            let mut s_dir = Session::new(Arc::clone(&engine));
            s_dir.set_lm(Some(Arc::clone(&reranker)));
            s_dir.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
            s_dir.set_input_mode(soh_core::InputMode::Direct);
            for ch in direct_text.chars() {
                let key = if ch == ' ' {
                    KeyEvent::plain(Key::Space)
                } else {
                    KeyEvent::plain(Key::Char(ch))
                };
                assert!(!s_dir.handle_key(key).handled);
            }
            s_dir.set_input_mode(soh_core::InputMode::Hiragana);
            s_dir.clear_context();
            type_keys(&mut s_dir, hiragana_romaji);
            assert_eq!(
                s_dir.handle_key(KeyEvent::plain(Key::Space)).preedit,
                want,
                "Direct-mode left context {direct_text:?} should steer {hiragana_romaji} to {want}"
            );
            s_dir.handle_key(KeyEvent::plain(Key::Escape));
            s_dir.handle_key(KeyEvent::plain(Key::Escape));

            // Direct-mode Enter clears recent_committed -> back to stateless conversion.
            s_dir.set_input_mode(soh_core::InputMode::Direct);
            assert!(!s_dir.handle_key(KeyEvent::plain(Key::Enter)).handled);
            s_dir.set_input_mode(soh_core::InputMode::Hiragana);
            type_keys(&mut s_dir, hiragana_romaji);
            assert_eq!(
                s_dir.handle_key(KeyEvent::plain(Key::Space)).preedit,
                stateless_want,
                "Direct Enter must clear left context before {hiragana_romaji}"
            );
            s_dir.cancel();
        }

        // --- Colloquial long sentence "...してたの..." must not fall back to "...して他の..." ---
        // Also verifies valid "他の人" (tanohito) is preserved (no word banning).
        let mut s_col = Session::new(Arc::clone(&engine));
        s_col.set_lm(Some(Arc::clone(&reranker)));
        s_col.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
        for (romaji, want) in [
            (
                "zuttonokottetarishitetanonandattandaro",
                "ずっと残ってたりしてたのなんだったんだろ",
            ),
            ("ninatteta", "になってた"),
            ("tanohito", "他の人"),
        ] {
            type_keys(&mut s_col, romaji);
            assert_eq!(
                s_col.handle_key(KeyEvent::plain(Key::Space)).preedit,
                want,
                "colloquial LM check failed for {romaji}"
            );
            s_col.cancel();
        }
    }

    #[test]
    fn real_model_heteronym_prior_prevents_false_reading_promotion() {
        use soh_core::{Dictionary, Engine, Image, Reading};
        use std::sync::Arc;

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
        let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }

        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
        let engine = Engine::with_dictionary(dict);
        let lm = Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));

        // Use a generous test budget so concurrent host load never masks the real LM result.
        let reranker = GenerousLm(lm);

        // "これけがしそう" must stay "これ怪我しそう" (not falsely promoted to "これ汚しそう"
        // by surface-only LM scoring of the much commoner "よごしそう" reading).
        let r_kega = Reading::untyped("これけがしそう");
        let plan_kega =
            engine.plan_with_context_and_lm(&r_kega, 0..r_kega.len(), None, Some(&reranker));
        let hyp_kega: String = plan_kega
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect();
        assert_eq!(hyp_kega, "これ怪我しそう");

        // Common reading "くちまわりのぶぶん" stays "口周りの部分" (no word banning).
        let r_kuchi = Reading::untyped("くちまわりのぶぶん");
        let plan_kuchi =
            engine.plan_with_context_and_lm(&r_kuchi, 0..r_kuchi.len(), None, Some(&reranker));
        let hyp_kuchi: String = plan_kuchi
            .segments
            .iter()
            .map(|s| s.shown.as_str())
            .collect();
        assert_eq!(hyp_kuchi, "口周りの部分");
    }

    #[test]
    fn real_model_lm_sanity_veto_blocks_cross_pos_bias_overrides() {
        use soh_core::{
            Dictionary, Engine, Image, Key, KeyEvent, PersonalLearner, Session, SessionFeatures,
        };
        use std::sync::Arc;

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dict_path = manifest_dir.join("../../target/dict/system.sohdict");
        let lm_path = manifest_dir.join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }

        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = Dictionary::from_image(Image::new(dict_bytes)).expect("open system.sohdict");
        let engine = Arc::new(Engine::with_dictionary(dict));
        let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
        let reranker: Arc<dyn SentenceReranker> = Arc::new(GenerousLm(lm));

        let type_str = |s: &mut Session, text: &str| {
            for ch in text.chars() {
                s.handle_key(KeyEvent::plain(Key::Char(ch)));
            }
        };

        // 1. B2 work context containing "沿う" must not corrupt "そう感じましたか？" / "そう感じた".
        for ctx in ["沿う", "方針に沿う", "方針に沿う。"] {
            for (romaji, want) in [
                ("soukanjimashitaka?", "そう感じましたか？"),
                ("soukanjita", "そう感じた"),
            ] {
                let mut s = Session::new(Arc::clone(&engine));
                s.set_lm(Some(Arc::clone(&reranker)));
                s.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
                s.set_context(1, ctx);
                type_str(&mut s, romaji);
                let (preedit, count) = {
                    let resp = s.handle_key(KeyEvent::plain(Key::Space));
                    (resp.preedit.to_owned(), resp.candidate_count as usize)
                };
                assert_eq!(preedit, want, "B2 ctx={ctx} must not corrupt {romaji}");
                assert!(
                    (0..count)
                        .filter_map(|i| s.candidate(i))
                        .any(|c| c.text == "沿う"),
                    "沿う must remain selectable in seg[0] candidates"
                );
            }
        }

        // 2. M3 session adaptation & M4 personal unigram ("そう" -> "沿う"):
        let learner = Arc::new(PersonalLearner::new());
        let mut s_m3 = Session::new(Arc::clone(&engine));
        s_m3.set_lm(Some(Arc::clone(&reranker)));
        s_m3.set_learner(Some(Arc::clone(&learner)));
        s_m3.set_features(
            SessionFeatures::SESSION_ADAPTATION
                | SessionFeatures::PERSONAL_LEARNING
                | SessionFeatures::LM_RERANK,
        );
        type_str(&mut s_m3, "sou");
        let (list_id, count) = {
            let resp = s_m3.handle_key(KeyEvent::plain(Key::Space));
            (resp.candidate_list_id, resp.candidate_count as usize)
        };
        let sou_id = (0..count)
            .filter_map(|i| s_m3.candidate(i))
            .find(|c| c.text == "沿う")
            .expect("沿う candidate")
            .id;
        s_m3.select_candidate(list_id, sou_id).expect("select 沿う");
        s_m3.handle_key(KeyEvent::plain(Key::Enter));

        // Standalone "そう" still promotes "沿う", and "ほうしんにそうかたち" -> "方針に沿う形".
        type_str(&mut s_m3, "sou");
        assert_eq!(s_m3.handle_key(KeyEvent::plain(Key::Space)).preedit, "沿う");
        s_m3.cancel();

        type_str(&mut s_m3, "houshinnnisoukatachi");
        assert_eq!(
            s_m3.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "方針に沿う形"
        );
        s_m3.cancel();

        // Multi-segment "そうかんじましたか？" & "そうかんじた" stay clean under M3+M4.
        for (romaji, want) in [
            ("soukanjimashitaka?", "そう感じましたか？"),
            ("soukanjita", "そう感じた"),
        ] {
            type_str(&mut s_m3, romaji);
            assert_eq!(
                s_m3.handle_key(KeyEvent::plain(Key::Space)).preedit,
                want,
                "M3+M4 must not corrupt {romaji}"
            );
            s_m3.cancel();
        }

        // Fresh session with M4 personal unigram only (no M3) stays clean.
        let mut s_m4 = Session::new(Arc::clone(&engine));
        s_m4.set_lm(Some(Arc::clone(&reranker)));
        s_m4.set_learner(Some(Arc::clone(&learner)));
        s_m4.set_features(SessionFeatures::PERSONAL_LEARNING | SessionFeatures::LM_RERANK);
        type_str(&mut s_m4, "soukanjimashitaka?");
        assert_eq!(
            s_m4.handle_key(KeyEvent::plain(Key::Space)).preedit,
            "そう感じましたか？"
        );

        // 3. Legitimate same-POS homophone B2 overrides that flip defaults still succeed.
        for (ctx, romaji, want) in [
            ("使用", "shiyouwokakuninnsuru", "使用を確認する"),
            ("制度", "seidogatakai", "制度が高い"),
        ] {
            let mut s_hom = Session::new(Arc::clone(&engine));
            s_hom.set_lm(Some(Arc::clone(&reranker)));
            s_hom.set_features(SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK);
            s_hom.set_context(1, ctx);
            type_str(&mut s_hom, romaji);
            assert_eq!(
                s_hom.handle_key(KeyEvent::plain(Key::Space)).preedit,
                want,
                "legitimate same-POS homophone B2 ctx={ctx} must still flip {romaji}"
            );
        }
    }

    #[test]
    fn synthetic_v2_llama_q8_and_q6_score_scale_context_gqa_and_open_checks() {
        for &(qk, n_kv, untied, expected_ver) in &[
            (QUANT_Q8_0, 4u16, true, FORMAT_VERSION_V2),
            (QUANT_Q6_0, 4u16, true, FORMAT_VERSION_V2),
            (QUANT_Q6_0, 2u16, false, FORMAT_VERSION_V2),
            (QUANT_Q4_0, 4u16, true, FORMAT_VERSION_V3),
            (QUANT_Q5_0, 2u16, false, FORMAT_VERSION_V3),
            (QUANT_Q4_Q5_HEAD, 4u16, true, FORMAT_VERSION_V3),
        ] {
            let bytes_s1 = tiny_synthetic_llama_sohlm("v2-llama-s1+0001", qk, n_kv, untied, 1.0);
            let bytes_s2 = tiny_synthetic_llama_sohlm("v2-llama-s2+0001", qk, n_kv, untied, 1.19);
            let lm1 = SohLm::from_bytes(bytes_s1).expect("open v2/v3 scale=1.0");
            let lm2 = SohLm::from_bytes(bytes_s2.clone()).expect("open v2/v3 scale=1.19");

            assert_eq!(lm2.info().version, expected_ver);
            assert_eq!(lm2.info().arch_kind, ARCH_LLAMA);
            assert_eq!(lm2.info().quant_kind, qk);
            assert_eq!(lm2.info().n_kv_head, n_kv);
            assert_eq!(lm2.info().untied_lm_head, untied);
            assert!(lm2.info().byte_fallback);
            assert!((lm2.info().score_scale - 1.19).abs() < 1e-6);

            let surfaces = ["漢字", "あい", "漢あい", "🍣漢字", ""];
            // budget_ms == 0 must immediately fall back with None.
            assert_eq!(lm2.score_candidates(&surfaces, 0), None);
            assert_eq!(
                lm2.score_candidates_with_context("あい", &surfaces, 0),
                None
            );

            let batched1 = lm1.score_candidates(&surfaces, 5_000).expect("batched s1");
            let batched2 = lm2.score_candidates(&surfaces, 5_000).expect("batched s2");
            assert_eq!(batched1.len(), surfaces.len());
            assert_eq!(batched1[4], 0.0);
            assert_eq!(batched2[4], 0.0);

            // score_scale must scale every score linearly with tight tolerance.
            for idx in 0..surfaces.len() {
                assert!(
                    (batched2[idx] - batched1[idx] * 1.19).abs() < 1e-4,
                    "qk={qk} idx={idx}: s1={} s2={}",
                    batched1[idx],
                    batched2[idx]
                );
                // Batched == unbatched (verifies causal prefix tree + RoPE + GQA).
                let single = lm2
                    .score_candidates(&[surfaces[idx]], 5_000)
                    .expect("single");
                assert!(
                    (batched2[idx] - single[0]).abs() < 1e-4,
                    "qk={qk} idx={idx}: batched={} single={}",
                    batched2[idx],
                    single[0]
                );
            }

            // Context scoring pairwise deltas must match full log P(ctx + s) * score_scale.
            let ctx = "あい漢あい";
            let joined: Vec<String> = surfaces.iter().map(|s| format!("{ctx}{s}")).collect();
            let joined_refs: Vec<&str> = joined.iter().map(String::as_str).collect();
            let full = lm2.score_candidates(&joined_refs, 5_000).expect("full");
            let cond = lm2
                .score_candidates_with_context(ctx, &surfaces, 5_000)
                .expect("cond");
            for i in 0..surfaces.len() {
                for j in 0..surfaces.len() {
                    let d_full = full[i] - full[j];
                    let d_cond = cond[i] - cond[j];
                    assert!(
                        (d_full - d_cond).abs() < 1e-4,
                        "qk={qk} pair ({i},{j}): d_full={d_full} d_cond={d_cond}"
                    );
                }
            }

            // Roundtrip through SohLm::open on disk + truncated 70-byte v2 header rejection.
            let ok_path = std::env::temp_dir().join(format!(
                "soh-lm-v2-ok-{}-{qk}-{n_kv}.sohlm",
                std::process::id()
            ));
            std::fs::write(&ok_path, &bytes_s2).unwrap();
            let opened = SohLm::open(&ok_path).expect("open v2 from file");
            assert_eq!(opened.label(), lm2.label());
            assert_eq!(opened.score_candidates(&surfaces, 5_000).unwrap(), batched2);
            let _ = std::fs::remove_file(&ok_path);

            let trunc_path = std::env::temp_dir().join(format!(
                "soh-lm-v2-trunc-{}-{qk}-{n_kv}.sohlm",
                std::process::id()
            ));
            std::fs::write(&trunc_path, &bytes_s2[..70]).unwrap();
            assert_eq!(SohLm::open(&trunc_path).err(), Some(LmError::TooSmall));
            let _ = std::fs::remove_file(&trunc_path);
        }
    }

    #[test]
    fn score_candidates_relative_matches_exact_deltas_and_skips_shared_prefix() {
        for qk in [
            QUANT_Q8_0,
            QUANT_Q6_0,
            QUANT_Q4_0,
            QUANT_Q5_0,
            QUANT_Q4_Q5_HEAD,
        ] {
            let lm = SohLm::from_bytes(tiny_synthetic_llama_sohlm("test-rel", qk, 2, true, 1.19))
                .expect("load synthetic llama v2");

            // Edge cases: empty, zero budget, single candidate, identical pair.
            assert_eq!(lm.score_candidates_relative(&[], 5_000), Some(Vec::new()));
            assert_eq!(lm.score_candidates_relative(&["漢字", "あい"], 0), None);
            let single_full = lm.score_candidates(&["漢字"], 5_000).unwrap();
            let single_rel = lm.score_candidates_relative(&["漢字"], 5_000).unwrap();
            assert_eq!(single_rel, single_full);
            let dup = lm
                .score_candidates_relative(&["漢字", "漢字"], 5_000)
                .unwrap();
            assert_eq!(dup, vec![0.0, 0.0]);

            // Candidates sharing a multi-token prefix ("あい漢") plus strict prefix pair.
            let surfaces = ["あい漢あ", "あい漢い", "あい漢漢字", "あい漢"];
            let full = lm.score_candidates(&surfaces, 5_000).expect("full");
            let rel = lm
                .score_candidates_relative(&surfaces, 5_000)
                .expect("relative");
            assert_eq!(rel.len(), surfaces.len());
            for i in 0..surfaces.len() {
                for j in 0..surfaces.len() {
                    let d_full = full[i] - full[j];
                    let d_rel = rel[i] - rel[j];
                    assert!(
                        (d_full - d_rel).abs() < 1e-4,
                        "qk={qk} pair ({i},{j}): d_full={d_full} d_rel={d_rel}"
                    );
                }
            }

            // Verify shared prefix actually reduces `lm_head_nodes` below `total_nodes`.
            let sequences: Vec<Vec<u32>> = surfaces
                .iter()
                .map(|&s| lm.tokenizer.encode(s, true))
                .collect();
            let lcp = longest_common_prefix_len(&sequences);
            assert!(lcp >= 2, "expected shared prefix lcp >= 2, got {lcp}");
            let mut scratch = model::ScratchBuffers::default();
            let (_scores, stats) = model::score_sequences_with_stats(
                &lm.bytes,
                &lm.header,
                &lm.weights,
                &sequences,
                lcp.saturating_sub(1),
                None,
                &mut scratch,
            )
            .expect("stats");
            assert!(
                stats.lm_head_nodes < stats.total_nodes,
                "qk={qk}: shared prefix must skip lm_head nodes: {stats:?}"
            );
        }
    }

    #[test]
    fn real_soh_lm_v2_stray_consonant_recovery_and_protection() {
        let dict_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
        let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }
        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
            .expect("open system.sohdict");
        let engine = soh_core::Engine::with_dictionary(dict);
        let raw_lm = SohLm::open(&lm_path).expect("open system.sohlm");
        struct GenerousReadingLm(SohLm);
        impl soh_core::SentenceReranker for GenerousReadingLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                self.0.score_candidates(surfaces, 5_000)
            }
            fn score_candidates_with_context(
                &self,
                left_context: &str,
                surfaces: &[&str],
                _budget_ms: u32,
            ) -> Option<Vec<f32>> {
                self.0
                    .score_candidates_with_context(left_context, surfaces, 5_000)
            }
            fn score_candidates_with_reading(
                &self,
                left_context: Option<&str>,
                reading: &str,
                surfaces: &[&str],
                _budget_ms: u32,
            ) -> Option<Vec<f32>> {
                soh_core::SentenceReranker::score_candidates_with_reading(
                    &self.0,
                    left_context,
                    reading,
                    surfaces,
                    5_000,
                )
            }
            fn begin_conversion_scope(&self) {
                soh_core::SentenceReranker::begin_conversion_scope(&self.0);
            }
            fn end_conversion_scope(&self) {
                soh_core::SentenceReranker::end_conversion_scope(&self.0);
            }
            fn conversion_deadline_override_ms(&self) -> Option<u32> {
                Some(5_000)
            }
            fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
                soh_core::SentenceReranker::bos_dummy_prefix_content_chars(&self.0, surface)
            }
            fn label(&self) -> &str {
                self.0.label()
            }
        }
        let glm = GenerousReadingLm(raw_lm);

        let convert = |keys: &str| -> (String, soh_core::ConversionPlan, soh_core::Reading) {
            let mut c = soh_core::composer::Composer::new();
            for ch in keys.chars() {
                c.insert(ch, engine.romaji());
            }
            let reading = c.reading();
            let plan = engine.plan_with_lm(&reading, 0..reading.len(), Some(&glm));
            let text: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
            (text, plan, reading)
        };

        // 1. Typo recovery (intra-word + QWERTY-adjacent boundary) + candidate #2 reversibility.
        let (shown, plan, reading) = convert("tatoebaskonoyouni");
        assert_eq!(shown, "例えばこのように");
        let seg0 = engine.list(&reading, &plan, 0).expect("seg 0");
        assert_eq!(seg0.candidates[0].surface, "例えば");
        assert_eq!(seg0.candidates[1].surface, "例えばs");

        for (keys, expected) in [
            ("kakuninshikmashita", "確認しました"),
            ("onegairshimasu", "お願いします"),
            ("yoroshikuornegaishimasu", "よろしくお願いします"),
            ("arigatoufgozaimasu", "ありがとうございます"),
            ("kyouhartenkigaii", "今日は天気がいい"),
            ("korekarajkakuninshimasu", "これから確認します"),
            ("chottokmatte", "ちょっと待って"),
        ] {
            let (got, _, _) = convert(keys);
            assert_eq!(got, expected, "keys={keys}");
        }

        // 2. Mixed 2-stray sentence: preserves intentional `l` while fixing stray `k`.
        let (mixed, _, _) = convert("konolsaizuwokakuninshikmashita");
        assert_eq!(mixed, "このlサイズを確認しました");

        // 3. Protected intentional 1-letter Latin tokens: 0 false deletions.
        for (keys, expected_letter) in [
            ("pchiga0.05miman", 'p'),
            ("cgengodekaku", 'c'),
            ("tkenteiwookonau", 't'),
            ("xjikunisotte", 'x'),
            ("yzahyouwomotomeru", 'y'),
            ("fki-woosu", 'f'),
            ("jki-woosu", 'j'),
            ("konoxjikunisotte", 'x'),
            ("konotkenteiwookonau", 't'),
            ("konolsaizuwoerabu", 'l'),
            ("konojki-woosu", 'j'),
            ("hensuukwofuyasu", 'k'),
            ("hensuujwofuyasu", 'j'),
            ("taipubnoseihin", 'b'),
            ("reberubnomondai", 'b'),
            ("gyouretsumnoseki", 'm'),
        ] {
            let (got, _, _) = convert(keys);
            assert!(
                got.contains(expected_letter),
                "false deletion on protected keys={keys}: got={got}"
            );
        }
    }

    #[test]
    fn real_soh_lm_v2_unpunctuated_clause_final_disambiguation() {
        let dict_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
        let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }
        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
            .expect("open system.sohdict");
        let engine = soh_core::Engine::with_dictionary(dict);
        let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
        let glm = GenerousLm(lm);

        let convert = |ctx: Option<&str>, reading_str: &str| -> String {
            let reading = soh_core::Reading::untyped(reading_str);
            let plan = match ctx {
                Some(c) => {
                    engine.plan_with_context_and_lm(&reading, 0..reading.len(), Some(c), Some(&glm))
                }
                None => engine.plan_with_lm(&reading, 0..reading.len(), Some(&glm)),
            };
            plan.segments.iter().map(|s| s.shown.as_str()).collect()
        };

        // 1. Unpunctuated clause-final verb predicates rescued from phantom-`する` noun bias.
        for (ctx, reading, expected) in [
            (Some("Skeet"), "とおなじにしよう", "と同じにしよう"),
            (Some("Skeetと"), "おなじにしよう", "同じにしよう"),
            (None, "おなじにしよう", "同じにしよう"),
            (None, "それにしよう", "それにしよう"),
            (None, "これにしよう", "これにしよう"),
            (None, "べつにしよう", "別にしよう"),
            (None, "そのままにしよう", "そのままにしよう"),
            (None, "いっしょにしよう", "一緒にしよう"),
            (None, "ほんばんにしよう", "本番にしよう"),
            (None, "かわりにしよう", "代わりにしよう"),
            (None, "めもにしよう", "メモにしよう"),
            (None, "ちゅうしにしよう", "中止にしよう"),
            (None, "ひかえめにしよう", "控えめにしよう"),
            (None, "きほんにしよう", "基本にしよう"),
            (None, "テストをしよう", "テストをしよう"),
            (None, "かいぎをしよう", "会議をしよう"),
            (None, "あとでしよう", "後でしよう"),
            (None, "いましよう", "今しよう"),
            (None, "それにしそう", "それにしそう"),
        ] {
            let got = convert(ctx, reading);
            assert_eq!(got, expected, "ctx={ctx:?} reading={reading}");
        }

        // 2. Legitimate noun/headline/compound `使用` and `仕様` phrases stay intact.
        for (reading, expected) in [
            ("しよう", "使用"),
            ("しようする", "使用する"),
            ("しようほうほう", "使用方法"),
            ("しようをへんこうする", "仕様を変更する"),
            ("かいぎしつをしようする", "会議室を使用する"),
            ("かいぎしつをしよう", "会議室を使用"),
            ("このツールをしよう", "このツールを使用"),
            ("ほんばんかんきょうでしよう", "本番環境で使用"),
            ("きほんしよう", "基本仕様"),
            ("きのうしよう", "機能仕様"),
            ("せいひんしよう", "製品仕様"),
            ("ひょうじゅんしよう", "標準仕様"),
            ("かれは", "彼は"),
            ("きのうのてんき", "昨日の天気"),
        ] {
            let got = convert(None, reading);
            assert_eq!(got, expected, "protected reading={reading}");
        }
    }

    #[test]
    fn real_soh_lm_v2_v034_kidou_prompt_and_dev_lexicon() {
        let dict_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
        let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }
        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
            .expect("open system.sohdict");
        let engine = soh_core::Engine::with_dictionary(dict);
        let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
        let glm = GenerousLm(lm);

        let convert = |ctx: Option<&str>, reading_str: &str| -> String {
            let reading = soh_core::Reading::untyped(reading_str);
            let plan = match ctx {
                Some(c) => {
                    engine.plan_with_context_and_lm(&reading, 0..reading.len(), Some(c), Some(&glm))
                }
                None => engine.plan_with_lm(&reading, 0..reading.len(), Some(&glm)),
            };
            plan.segments.iter().map(|s| s.shown.as_str()).collect()
        };

        // 1. 起動 (startup) software/AI cues win over 軌道 (orbit), with and without left context.
        for (ctx, reading, expected) in [
            (None, "きどうぷろんぷと", "起動プロンプト"),
            (Some("エージェントの"), "きどうぷろんぷと", "起動プロンプト"),
            (None, "きどうぷろんぷとをさくせい", "起動プロンプトを作成"),
            (
                Some("まずは"),
                "きどうぷろんぷとをさくせい",
                "起動プロンプトを作成",
            ),
            (None, "きどうぷろんぷとをかく", "起動プロンプトを書く"),
            (None, "きどうぷろんぷとをつくる", "起動プロンプトを作る"),
            (None, "きどうぷろんぷとをしゅうせい", "起動プロンプトを修正"),
            (
                Some("新しい"),
                "きどうぷろんぷとをしゅうせい",
                "起動プロンプトを修正",
            ),
            (None, "きどうぷろんぷとのしゅうせい", "起動プロンプトの修正"),
            (
                Some("今回は"),
                "きどうぷろんぷとのしゅうせい",
                "起動プロンプトの修正",
            ),
            (None, "きどうぷろんぷとをへんこう", "起動プロンプトを変更"),
            (
                Some("まずは"),
                "きどうぷろんぷとをへんこう",
                "起動プロンプトを変更",
            ),
            (None, "きどうせっていをしゅうせい", "起動設定を修正"),
            (None, "きどうせっていのへんこう", "起動設定の変更"),
            (None, "きどうしょりをしゅうせい", "起動処理を修正"),
            (None, "きどうすくりぷとをしゅうせい", "起動スクリプトを修正"),
            (None, "きどうかくにん", "起動確認"),
            (None, "きどうえらー", "起動エラー"),
            (None, "じどうきどう", "自動起動"),
            (None, "きどうふぁいる", "起動ファイル"),
            (None, "えーじぇんとのきどう", "エージェントの起動"),
            (None, "せっしょんのきどう", "セッションの起動"),
            (None, "こんてなのきどう", "コンテナの起動"),
            // 軌道 / 機動 / 気道 protections remain intact (including compound status/action phrases).
            (None, "きどうしゅうせい", "軌道修正"),
            (Some("方針の"), "きどうしゅうせい", "軌道修正"),
            (None, "きどうをしゅうせいする", "軌道を修正する"),
            (None, "きどうにのる", "軌道に乗る"),
            (None, "きどうにのせる", "軌道に乗せる"),
            (None, "えいせいのきどう", "衛星の軌道"),
            (None, "えいせいのきどうしゅうせい", "衛星の軌道修正"),
            (None, "えいせいのきどうえらー", "衛星の軌道エラー"),
            (None, "ろけっとのきどうせってい", "ロケットの軌道設定"),
            (Some("衛星の"), "きどうせってい", "軌道設定"),
            (None, "じぎょうのきどうしゅうせい", "事業の軌道修正"),
            (None, "きどうけいさん", "軌道計算"),
            (None, "きどうけいさんのかくにん", "軌道計算の確認"),
            (None, "きどうけいさんがかんりょう", "軌道計算が完了"),
            (None, "きどうけいさんにしっぱい", "軌道計算に失敗"),
            (None, "きどうけいさんのえらー", "軌道計算のエラー"),
            (None, "きどうけいさんのぱらめーた", "軌道計算のパラメータ"),
            (None, "きどうけいさんのふぁいる", "軌道計算のファイル"),
            (None, "きどうけいさんのしょり", "軌道計算の処理"),
            (None, "じどうきどうけいさん", "自動軌道計算"),
            (None, "きどうへんこう", "軌道変更"),
            (None, "きどうへんこうのかくにん", "軌道変更の確認"),
            (None, "きどうへんこうのてじゅん", "軌道変更の手順"),
            (None, "きどうへんこうがかんりょう", "軌道変更が完了"),
            (None, "きどうへんこうにしっぱい", "軌道変更に失敗"),
            (None, "きどうへんこうのえらー", "軌道変更のエラー"),
            (None, "きどうへんこうちょくご", "軌道変更直後"),
            (None, "きどうへんこうのぱらめーた", "軌道変更のパラメータ"),
            (None, "きどうぶたい", "機動部隊"),
            (None, "きどうかくほ", "気道確保"),
        ] {
            let got = convert(ctx, reading);
            assert_eq!(got, expected, "ctx={ctx:?} reading={reading}");
        }

        // 2. Modern developer lexicon direct conversions.
        for (reading, expected) in [
            ("じゃばすくりぷと", "JavaScript"),
            ("じぇいえす", "JS"),
            ("ぱいそん", "Python"),
            ("すうぃふと", "Swift"),
            ("ことりん", "Kotlin"),
            ("じゃば", "Java"),
            ("らすとげんご", "Rust言語"),
            ("ごーげんご", "Go言語"),
            ("しーしゃーぷ", "C#"),
            ("しーぷらすぷらす", "C++"),
            ("しーぷらぷら", "C++"),
            ("ぴーえいちぴー", "PHP"),
            ("えいちてぃーえむえる", "HTML"),
            ("しーえすえす", "CSS"),
            ("のーどじぇいえす", "Node.js"),
            ("うぇぶあせんぶり", "WebAssembly"),
            ("わすむ", "Wasm"),
            ("わずむ", "Wasm"),
            ("えすきゅーらいと", "SQLite"),
            ("えすきゅーえるらいと", "SQLite"),
            ("ぽすとぐれす", "PostgreSQL"),
            ("だっくでぃーびー", "DuckDB"),
            ("ぷろとばふ", "Protobuf"),
            ("とむる", "TOML"),
            ("りあくと", "React"),
            ("びゅーじぇいえす", "Vue.js"),
            ("なっくすと", "Nuxt"),
            ("あんぎゅらー", "Angular"),
            ("ふらったー", "Flutter"),
            ("てーるうぃんど", "Tailwind"),
            ("うぇぶぱっく", "Webpack"),
            ("ぷれいらいと", "Playwright"),
            ("ぎっと", "Git"),
            ("ぎっとらぶ", "GitLab"),
            ("びっとばけっと", "Bitbucket"),
            ("ぶいえすこーど", "VS Code"),
            ("ずぃーしぇる", "Zsh"),
            ("ぜっどしぇる", "Zsh"),
            ("じら", "Jira"),
            ("ふぃぐま", "Figma"),
            ("でぃすこーど", "Discord"),
            ("のーしょん", "Notion"),
            ("くらうどふれあ", "Cloudflare"),
            ("ばーせる", "Vercel"),
            ("すぱべーす", "Supabase"),
            ("すーぱーべーす", "Supabase"),
            ("ふぁいあべーす", "Firebase"),
            ("ふぁいやべーす", "Firebase"),
            ("じーしーぴー", "GCP"),
            ("あじゅーる", "Azure"),
            ("くりっくはうす", "ClickHouse"),
            ("まいえすきゅーえる", "MySQL"),
            ("もんごでぃーびー", "MongoDB"),
            ("えぬじんえっくす", "Nginx"),
            ("ぽっどまん", "Podman"),
            ("だたどっぐ", "Datadog"),
            ("でーたどっぐ", "Datadog"),
            ("えむしーぴー", "MCP"),
            ("じーぴーてぃー", "GPT"),
            ("おーぷんえーあい", "OpenAI"),
            ("あんすろぴっく", "Anthropic"),
            ("きゅーうぇん", "Qwen"),
            ("でぃーぷしーく", "DeepSeek"),
            ("こぱいろっと", "Copilot"),
            ("ぱいとーち", "PyTorch"),
            ("てんそるふろー", "TensorFlow"),
            ("はぎんぐふぇいす", "Hugging Face"),
            ("はぎんぐふぇーす", "Hugging Face"),
            ("くーだ", "CUDA"),
            ("てぃーぴーゆー", "TPU"),
            ("えぬぴーゆー", "NPU"),
            ("うぇぶそけっと", "WebSocket"),
            ("おーおーす", "OAuth"),
            ("じぇいだぶりゅーてぃー", "JWT"),
            ("えすえすえいち", "SSH"),
            ("でぃーえぬえす", "DNS"),
            ("てぃーえるえす", "TLS"),
            ("えすえすえる", "SSL"),
            ("あいえーえむ", "IAM"),
            ("えすえすおー", "SSO"),
            ("えいちてぃーてぃーぴー", "HTTP"),
            ("えいちてぃーてぃーぴーえす", "HTTPS"),
            ("ゆーあい", "UI"),
            ("でぃーえっくす", "DX"),
            ("れすとえーぴーあい", "REST API"),
            ("しーでぃーえぬ", "CDN"),
            ("ぶいぴーしー", "VPC"),
            ("あーるぴーしー", "RPC"),
            ("ふぇいるおーぷん", "フェイルオープン"),
            ("ふぇいるくろーず", "フェイルクローズ"),
        ] {
            let got = convert(None, reading);
            assert_eq!(got, expected, "dev lexicon reading={reading}");
        }

        // 3. Normal Japanese homophones remain #1 while developer terms are selectable candidates.
        for (reading, expected_top, expected_cand) in [
            ("らすと", "ラスト", Some("Rust")),
            ("すべると", "滑ると", Some("Svelte")),
            ("るびー", "ルビー", Some("Ruby")),
            ("ばっしゅ", "バッシュ", Some("Bash")),
            ("かふか", "カフカ", Some("Kafka")),
            ("こーでっくす", "コーデックス", Some("Codex")),
            ("くろーど", "クロード", Some("Claude")),
            ("じぇみに", "双子座", Some("Gemini")),
            ("じぇいそん", "ジェイソン", Some("JSON")),
            ("れでぃす", "レディス", Some("Redis")),
            ("らぐ", "ラグ", Some("RAG")),
            ("ぷろめてうす", "プロメテウス", Some("Prometheus")),
            ("まーくだうん", "マークダウン", Some("Markdown")),
            ("えれくとろん", "エレクトロン", Some("Electron")),
            ("すらっく", "スラック", Some("Slack")),
            ("あんそろぴっく", "アンソロピック", Some("Anthropic")),
            ("そらな", "ソラナ", Some("Solana")),
            ("ぱいそんがら", "パイソン柄", None),
        ] {
            let r = soh_core::Reading::untyped(reading);
            let segs = engine.convert_with_lm(&r, 0..r.len(), Some(&glm));
            let got: String = segs
                .iter()
                .map(|s| s.candidates[0].surface.as_str())
                .collect();
            assert_eq!(got, expected_top, "homophone protection reading={reading}");
            if let Some(cand) = expected_cand {
                let cands = &segs[0].candidates;
                assert!(
                    cands.iter().any(|c| c.surface == cand),
                    "expected selectable candidate {cand:?} for reading={reading}, got {:?}",
                    cands
                        .iter()
                        .take(6)
                        .map(|c| c.surface.as_str())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    /// Real-model regression for v0.3.5:
    /// 1. Uncontextualized M4 personal unigrams (`よんで -> 呼んで`, `おく -> 置く`,
    ///    `いきたい -> 生きたい`, `いきたいです -> 生きたいです`, `こうせき -> 鉱石`)
    ///    are vetoed when they strongly contradict multi-segment or unfinished
    ///    left-context continuations (`論文も読んでもらっておく？`, `進めていきたいです。`,
    ///    `大きな功績を残す`).
    /// 2. Cross-sentence induction-head contamination (`進めて生きたいです。進めて` +
    ///    `いきたいです。` / `いきたい`) is caught by clause-stripped LM re-check.
    /// 3. Standalone empty-context unigrams, explicit M4 `(prev, reading)` pairs,
    ///    and legitimate domain homophones remain intact.
    /// 4. Modern developer document cues (`コード`, `仕様書`, `設計書`, `ドキュメント`,
    ///    `ログ`, `プロンプト`) rank `読む` first.
    #[test]
    fn real_soh_lm_v2_v035_unigram_left_context_veto_and_yomu() {
        use std::sync::Arc;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let dict_path = root.join("target/dict/system.sohdict");
        let lm_path = root.join("target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            eprintln!("skipping real_soh_lm_v2_v035_unigram_left_context_veto_and_yomu: dict or lm absent");
            return;
        }
        let image = soh_core::Image::new(std::fs::read(&dict_path).expect("read dict image"));
        let dict = soh_core::Dictionary::from_image(image).expect("open dict");
        let engine = Arc::new(soh_core::Engine::with_dictionary(dict));
        let lm = SohLm::open(&lm_path).expect("open lm");
        struct GenerousLm(SohLm);
        impl soh_core::SentenceReranker for GenerousLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                self.0.score_candidates(surfaces, 5_000)
            }
            fn score_candidates_with_context(
                &self,
                left_context: &str,
                surfaces: &[&str],
                _budget_ms: u32,
            ) -> Option<Vec<f32>> {
                self.0
                    .score_candidates_with_context(left_context, surfaces, 5_000)
            }
            fn begin_conversion_scope(&self) {
                soh_core::SentenceReranker::begin_conversion_scope(&self.0);
            }
            fn end_conversion_scope(&self) {
                soh_core::SentenceReranker::end_conversion_scope(&self.0);
            }
            fn conversion_deadline_override_ms(&self) -> Option<u32> {
                Some(5_000)
            }
            fn label(&self) -> &str {
                self.0.label()
            }
        }
        let reranker: Arc<dyn soh_core::SentenceReranker> = Arc::new(GenerousLm(lm));
        let learner = Arc::new(soh_core::PersonalLearner::new());
        for (reading, surface) in [
            ("よんで", "呼んで"),
            ("おく", "置く"),
            ("いきたい", "生きたい"),
            ("いきたいです", "生きたいです"),
            ("こうせき", "鉱石"),
            ("そう", "沿う"),
        ] {
            learner
                .record_explicit_choice(None, reading, surface)
                .expect("record unigram");
        }

        let type_str = |s: &mut soh_core::Session, text: &str| {
            for ch in text.chars() {
                s.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Char(ch)));
            }
        };
        let run = |ctx: Option<&str>, keys: &str, use_learner: bool| -> String {
            let mut s = soh_core::Session::new(Arc::clone(&engine));
            s.set_lm(Some(Arc::clone(&reranker)));
            let flags = if use_learner {
                s.set_learner(Some(Arc::clone(&learner)));
                soh_core::SessionFeatures::WORK_CONTEXT
                    | soh_core::SessionFeatures::SESSION_ADAPTATION
                    | soh_core::SessionFeatures::LM_RERANK
                    | soh_core::SessionFeatures::PERSONAL_LEARNING
            } else {
                soh_core::SessionFeatures::WORK_CONTEXT
                    | soh_core::SessionFeatures::SESSION_ADAPTATION
                    | soh_core::SessionFeatures::LM_RERANK
            };
            s.set_features(flags);
            if let Some(c) = ctx {
                s.set_context(1, c);
            }
            type_str(&mut s, keys);
            s.handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
                .preedit
                .to_string()
        };

        // 1. M4 unigram vetoes on multi-segment and unfinished-clause continuations
        //    (including out-of-top-K / Stage 7 multi-segment continuations).
        for (ctx, keys, expected) in [
            (
                None,
                "ronnbunnmoyonndemoratteoku?",
                "論文も読んでもらっておく？",
            ),
            (Some("論文も"), "yonndemoratteoku?", "読んでもらっておく？"),
            (Some("論文も"), "yonnde", "読んで"),
            (Some("論文も"), "yonndeokitaidesu", "読んでおきたいです"),
            (Some("論文も読んでもらって"), "oku?", "おく？"),
            (Some("やって"), "oku", "おく"),
            (Some("確認して"), "oku", "おく"),
            (Some("進めて"), "ikitaidesu.", "いきたいです。"),
            (Some("進めて"), "ikitai", "いきたい"),
            (
                Some("進めて"),
                "ikitaitokanngaeteimasu",
                "いきたいと考えています",
            ),
            (
                Some("進めて"),
                "ikitaitoomotteimasu",
                "いきたいと思っています",
            ),
            (Some("進めて"), "ikitainode", "いきたいので"),
            (None, "susumeteikitaidesu.", "進めていきたいです。"),
            (None, "ookinakousekiwonokosu", "大きな功績を残す"),
            (
                Some("担当者に確認してもらいますか？\n"),
                "ronnbunnmoyonndemoratteoku?",
                "論文も読んでもらっておく？",
            ),
        ] {
            assert_eq!(
                run(ctx, keys, true),
                expected,
                "M4 unigram veto ctx={ctx:?} keys={keys}"
            );
        }

        // 2. Cross-sentence induction-head & Unicode-whitespace contamination (B2-only and B2+M4).
        for (ctx, keys, use_learner, expected) in [
            (
                Some("沿う\u{3000}"),
                "soukannjimashitaka?",
                false,
                "そう感じましたか？",
            ),
            (
                Some("方針を確認した。沿う"),
                "soukannjimashitaka?",
                false,
                "そう感じましたか？",
            ),
            (
                Some("方針を確認した。沿う"),
                "soukannjimashitaka?",
                true,
                "そう感じましたか？",
            ),
            (
                Some("方針に沿う。"),
                "soukannjimashitaka?",
                true,
                "そう感じましたか？",
            ),
            (
                Some("進めて生きたいです。進めて"),
                "ikitaidesu.",
                false,
                "いきたいです。",
            ),
            (
                Some("進めて生きたいです。進めて"),
                "ikitaidesu.",
                true,
                "いきたいです。",
            ),
            (
                Some("進めて生きたいです。進めて"),
                "ikitai",
                false,
                "いきたい",
            ),
            (
                Some("進めて生きたいです。進めて"),
                "ikitai",
                true,
                "いきたい",
            ),
        ] {
            assert_eq!(
                run(ctx, keys, use_learner),
                expected,
                "cross-sentence induction veto ctx={ctx:?} keys={keys} m4={use_learner}"
            );
        }

        // 3. Protections: standalone empty-context unigrams, legitimate homophones, and explicit M4 pair.
        for (ctx, keys, expected) in [
            (None, "yonnde", "呼んで"),
            (None, "oku", "置く"),
            (None, "ikitai", "生きたい"),
            (Some("名前を"), "yonnde", "呼んで"),
            (Some("Fixed bug. "), "yonnde", "呼んで"),
            (Some("Updated README.md. "), "oku", "置く"),
            (Some("机に"), "oku", "置く"),
            (Some("ここに"), "oku", "置く"),
            (Some("自由に"), "ikitai", "生きたい"),
        ] {
            assert_eq!(
                run(ctx, keys, true),
                expected,
                "protection ctx={ctx:?} keys={keys}"
            );
        }
        let pair_learner = Arc::new(soh_core::PersonalLearner::new());
        pair_learner
            .record_explicit_choice(Some("論文も"), "よんで", "呼んで")
            .expect("record explicit pair");
        let mut s_pair = soh_core::Session::new(Arc::clone(&engine));
        s_pair.set_lm(Some(Arc::clone(&reranker)));
        s_pair.set_learner(Some(pair_learner));
        s_pair.set_features(
            soh_core::SessionFeatures::PERSONAL_LEARNING | soh_core::SessionFeatures::LM_RERANK,
        );
        type_str(&mut s_pair, "ronnbunnmoyonnde");
        assert_eq!(
            s_pair
                .handle_key(soh_core::KeyEvent::plain(soh_core::Key::Space))
                .preedit,
            "論文も呼んで",
            "explicit M4 (prev_surface, reading) pair must not be vetoed"
        );

        // 4. Modern developer document cues for 読む.
        for (keys, expected) in [
            ("ko-dowoyomu", "コードを読む"),
            ("shiyoushowoyonnde", "仕様書を読んで"),
            ("sekkeishowoyomu", "設計書を読む"),
            ("dokyumenntowoyonnde", "ドキュメントを読んで"),
            ("roguwoyonnde", "ログを読んで"),
            ("puronnputowoyomu", "プロンプトを読む"),
            ("senseijkonnnichiha", "先生こんにちは"),
        ] {
            assert_eq!(run(None, keys, false), expected, "dev yomu cue keys={keys}");
        }
        assert_eq!(
            run(None, "ronnbunnmoyonndesmoratteoku?", true),
            "論文も読んでもらっておく？",
            "post-stray-recovery Stage 7 must still enforce 5.5-nat LM veto on M4 unigrams"
        );
    }

    #[test]
    fn reading_conditioned_v2_skips_shared_reading_trunk_in_lm_head_and_matches_full_deltas() {
        let n_embd = 32u32;
        let n_layer = 2u16;
        let n_head = 4u16;
        let n_inner = 64u32;
        let c = n_embd as usize;
        let i_dim = n_inner as usize;

        let mut pieces: Vec<(String, u8, f32)> = vec![
            ("<unk>".to_owned(), PIECE_TYPE_UNKNOWN, -127.5),
            ("<s>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
            ("</s>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
            ("<MASK>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
            ("<PAD>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
            ("<CLS>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
            ("<SEP>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
            ("<EOD>".to_owned(), PIECE_TYPE_CONTROL, -127.5),
        ];
        for b in 0u16..256 {
            pieces.push((format!("<0x{b:02X}>"), PIECE_TYPE_BYTE, -127.5));
        }
        for (txt, sc) in [
            ("▁", -1.0),
            ("あ", -1.5),
            ("い", -1.5),
            ("漢", -1.2),
            ("字", -1.2),
            ("漢字", -1.8),
        ] {
            pieces.push((txt.to_owned(), PIECE_TYPE_NORMAL, sc));
        }
        let v = pieces.len();
        let det = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|k| (((k * 29 + seed * 17) % 31) as f32 - 15.0) * 0.015)
                .collect()
        };
        let spec = LlamaModelSpec {
            label: "test-v3-read+123456789abc",
            vocab_size: v as u32,
            n_positions: 32,
            n_embd,
            n_layer,
            n_head,
            n_kv_head: n_head,
            n_inner,
            quant_kind: QUANT_Q8_0,
            flags: FLAG_ADD_DUMMY_PREFIX
                | FLAG_ESCAPE_WHITESPACES
                | FLAG_BYTE_FALLBACK
                | FLAG_UNTIED_LM_HEAD
                | FLAG_READING_CONDITIONED,
            bos_id: 1,
            unk_id: 0,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            score_scale: 1.15,
            pieces,
            charsmap: Vec::new(),
            embed_tokens: det(v, c, 1),
            layers: (0..n_layer as usize)
                .map(|l| LlamaLayerSpec {
                    input_layernorm_weight: vec![1.0; c],
                    q_proj: det(c, c, 10 + l),
                    k_proj: det(c, c, 20 + l),
                    v_proj: det(c, c, 30 + l),
                    o_proj: det(c, c, 40 + l),
                    post_attention_layernorm_weight: vec![1.0; c],
                    gate_proj: det(i_dim, c, 50 + l),
                    up_proj: det(i_dim, c, 60 + l),
                    down_proj: det(c, i_dim, 70 + l),
                })
                .collect(),
            norm_weight: vec![1.0; c],
            lm_head: Some(det(v, c, 99)),
        };
        let bytes = encode_sohlm_v2(&spec).expect("encode reading-conditioned v2");
        let lm = SohLm::from_bytes(bytes).expect("open reading-conditioned v2");
        assert!(lm.info().reading_conditioned);

        let ctx = "あい";
        let reading = "あいあい";
        let surfaces = ["漢字", "漢", "あい", "漢字あ"];
        let cond_scores = lm
            .score_candidates_with_reading(Some(ctx), reading, &surfaces, 5_000)
            .expect("reading-conditioned scores");
        assert_eq!(cond_scores.len(), surfaces.len());

        // Verify exact equivalence against full unskipped sequence scores (`score_from_pos = 0`).
        let seqs = fit_reading_conditioned_sequences(
            &lm.tokenizer,
            lm.header.bos_id,
            ctx,
            reading,
            &surfaces,
            lm.header.n_positions as usize,
        )
        .unwrap();
        let lcp = longest_common_prefix_len(&seqs);
        assert!(
            lcp >= 8,
            "shared trunk [BOS, ctx..., <CLS>, reading..., <SEP>] must be >= 8 tokens, got {lcp}"
        );
        let mut scratch = model::ScratchBuffers::default();
        let full_scores = model::score_sequences(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &seqs,
            0,
            None,
            &mut scratch,
        )
        .unwrap();
        let (skipped_scores, stats) = model::score_sequences_with_stats(
            &lm.bytes,
            &lm.header,
            &lm.weights,
            &seqs,
            lcp.saturating_sub(1),
            None,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(skipped_scores, cond_scores);
        assert_eq!(stats.total_nodes - stats.lm_head_nodes, lcp - 1);
        for i in 0..surfaces.len() {
            for j in 0..surfaces.len() {
                let d_full = full_scores[i] - full_scores[j];
                let d_cond = cond_scores[i] - cond_scores[j];
                assert!(
                    (d_full - d_cond).abs() < 1e-4,
                    "pair ({i},{j}): d_full={d_full} d_cond={d_cond}"
                );
            }
        }
    }

    #[test]
    fn conversion_scoped_prefix_kv_cache_matches_uncached_deltas_and_zeroizes_on_exit() {
        for quant in [
            QUANT_Q8_0,
            QUANT_Q6_0,
            QUANT_Q4_0,
            QUANT_Q5_0,
            QUANT_Q4_Q5_HEAD,
        ] {
            let bytes =
                tiny_synthetic_llama_sohlm("test-kv-cache+123456789abc", quant, 1, true, 1.19);
            let lm = SohLm::from_bytes(bytes).expect("open synthetic llama");

            let ctx = "あい漢字あい";
            let pass1 = ["漢字あい漢", "漢字ああい", "あい漢字漢"];
            // Include both shared-prefix edits and a word-0 divergent probe ("あ漢字あい").
            let pass2 = ["漢字あい漢", "漢字あい字", "あ漢字あい"];
            // Stage-7 veto pair: both candidates already visited in Pass 1 / Pass 2!
            let veto_pair = ["漢字あい漢", "漢字あい字"];

            // 1. Standalone uncached reference scores (outside any conversion scope).
            let ref_p1 = lm
                .score_candidates_with_context(ctx, &pass1, 5_000)
                .expect("uncached pass 1");
            let ref_p2 = lm
                .score_candidates_with_context(ctx, &pass2, 5_000)
                .expect("uncached pass 2");
            let ref_veto = lm
                .score_candidates_with_context(ctx, &veto_pair, 5_000)
                .expect("uncached veto");
            {
                let guard = lm.scratch.lock().unwrap();
                assert_eq!(guard.kv_cache.cached_token_count(), 0);
                assert!(!guard.kv_cache.has_nonzero_kv());
            }

            // 2. Direct low-level stats check: full-trie KV + LSE reuse across Pass 1 -> Pass 2 -> Veto.
            let seqs1 = fit_left_context_sequences(
                &lm.tokenizer,
                ctx,
                &pass1,
                lm.header.n_positions as usize,
            )
            .unwrap();
            let seqs2 = fit_left_context_sequences(
                &lm.tokenizer,
                ctx,
                &pass2,
                lm.header.n_positions as usize,
            )
            .unwrap();
            let seqs_veto = fit_left_context_sequences(
                &lm.tokenizer,
                ctx,
                &veto_pair,
                lm.header.n_positions as usize,
            )
            .unwrap();
            let lcp1 = longest_common_prefix_len(&seqs1);
            let lcp2 = longest_common_prefix_len(&seqs2);
            let lcp_v = longest_common_prefix_len(&seqs_veto);
            let mut local_scratch = model::ScratchBuffers::default();
            let (_s1, st1) = model::score_sequences_with_stats_cached(
                &lm.bytes,
                &lm.header,
                &lm.weights,
                &seqs1,
                lcp1.saturating_sub(1),
                None,
                &mut local_scratch,
                true,
            )
            .unwrap();
            assert_eq!(st1.cached_prefix_nodes, 0);
            assert_eq!(st1.cached_lse_nodes, 0);
            assert_eq!(local_scratch.kv_cache.cached_token_count(), st1.total_nodes);

            let (s2_cached, st2) = model::score_sequences_with_stats_cached(
                &lm.bytes,
                &lm.header,
                &lm.weights,
                &seqs2,
                lcp2.saturating_sub(1),
                None,
                &mut local_scratch,
                true,
            )
            .unwrap();
            assert!(
                st2.cached_prefix_nodes > lcp2.saturating_sub(1),
                "full-trie KV cache must reuse nodes beyond batch LCP"
            );
            assert!(
                st2.cached_lse_nodes > 0,
                "LSE cache must reuse already-swept lm_head parent nodes"
            );
            for i in 0..pass2.len() {
                for j in 0..pass2.len() {
                    let d_ref = ref_p2[i] - ref_p2[j];
                    let d_got = s2_cached[i] - s2_cached[j];
                    assert!(
                        (d_ref - d_got).abs() < 1e-4,
                        "synthetic quant={quant} pair ({i},{j}): d_ref={d_ref} d_got={d_got}"
                    );
                }
            }

            // Stage-7 veto pair hits 100% of KV nodes (0 Llama layers) and 100% of LSE nodes (0 lm_head sweeps).
            let (sv_cached, st_v) = model::score_sequences_with_stats_cached(
                &lm.bytes,
                &lm.header,
                &lm.weights,
                &seqs_veto,
                lcp_v.saturating_sub(1),
                None,
                &mut local_scratch,
                true,
            )
            .unwrap();
            assert_eq!(st_v.cached_prefix_nodes, st_v.total_nodes);
            assert_eq!(st_v.cached_lse_nodes, st_v.lm_head_nodes);
            assert!(
                ((ref_veto[0] - ref_veto[1]) - (sv_cached[0] - sv_cached[1])).abs() < 1e-4,
                "veto delta mismatch for quant={quant}"
            );

            // 2b. `no_ctx` word-0 (`k = 0`) divergence check (`lcp == 1`, just `[BOS]`).
            local_scratch.clear_kv_cache();
            let noctx_p1: Vec<Vec<u32>> =
                pass1.iter().map(|s| lm.tokenizer.encode(s, true)).collect();
            let noctx_p2: Vec<Vec<u32>> =
                pass2.iter().map(|s| lm.tokenizer.encode(s, true)).collect();
            let ref_noctx_p2 = lm
                .score_candidates_relative(&pass2, 5_000)
                .expect("uncached noctx p2");
            let lcp_np1 = longest_common_prefix_len(&noctx_p1);
            let lcp_np2 = longest_common_prefix_len(&noctx_p2);
            assert!(
                lcp_np2 <= 2,
                "word-0 edit collapses no_ctx batch LCP to [BOS] (plus optional dummy prefix), got {lcp_np2}"
            );
            let _ = model::score_sequences_with_stats_cached(
                &lm.bytes,
                &lm.header,
                &lm.weights,
                &noctx_p1,
                lcp_np1.saturating_sub(1),
                None,
                &mut local_scratch,
                true,
            )
            .unwrap();
            let (s_np2, st_np2) = model::score_sequences_with_stats_cached(
                &lm.bytes,
                &lm.header,
                &lm.weights,
                &noctx_p2,
                lcp_np2.saturating_sub(1),
                None,
                &mut local_scratch,
                true,
            )
            .unwrap();
            assert!(
                st_np2.cached_prefix_nodes >= noctx_p2[0].len().saturating_sub(1),
                "no_ctx word-0 edit must still reuse 100% of pass1_best's trie nodes"
            );
            for i in 0..pass2.len() {
                for j in 0..pass2.len() {
                    let d_ref = ref_noctx_p2[i] - ref_noctx_p2[j];
                    let d_got = s_np2[i] - s_np2[j];
                    assert!(
                        (d_ref - d_got).abs() < 1e-4,
                        "no_ctx quant={quant} pair ({i},{j}): d_ref={d_ref} d_got={d_got}"
                    );
                }
            }

            // Mid-pass expired deadline aborts cleanly without poisoning existing cached nodes.
            let expired = Instant::now().checked_sub(Duration::from_millis(1));
            assert!(model::score_sequences_with_stats_cached(
                &lm.bytes,
                &lm.header,
                &lm.weights,
                &seqs2,
                lcp2.saturating_sub(1),
                expired,
                &mut local_scratch,
                true,
            )
            .is_none());

            // 3. End-to-end SentenceReranker scope lifecycle + zeroization check.
            SentenceReranker::begin_conversion_scope(&lm);
            let scoped_p1 = lm
                .score_candidates_with_context(ctx, &pass1, 5_000)
                .expect("scoped pass 1");
            {
                let guard = lm.scratch.lock().unwrap();
                assert!(guard.kv_cache.cached_token_count() > 0);
                assert!(guard.kv_cache.has_nonzero_kv());
            }
            let scoped_p2 = lm
                .score_candidates_with_context(ctx, &pass2, 5_000)
                .expect("scoped pass 2");
            let scoped_veto = lm
                .score_candidates_with_context(ctx, &veto_pair, 5_000)
                .expect("scoped veto");
            SentenceReranker::end_conversion_scope(&lm);
            {
                let guard = lm.scratch.lock().unwrap();
                assert_eq!(
                    guard.kv_cache.cached_token_count(),
                    0,
                    "token IDs must be cleared immediately on scope exit"
                );
                assert!(
                    !guard.kv_cache.has_nonzero_kv(),
                    "KV/hidden/LSE buffers must be zeroized immediately on scope exit"
                );
            }
            for i in 0..pass1.len() {
                for j in 0..pass1.len() {
                    assert!(((ref_p1[i] - ref_p1[j]) - (scoped_p1[i] - scoped_p1[j])).abs() < 1e-4);
                }
            }
            for i in 0..pass2.len() {
                for j in 0..pass2.len() {
                    assert!(((ref_p2[i] - ref_p2[j]) - (scoped_p2[i] - scoped_p2[j])).abs() < 1e-4);
                }
            }
            assert!(((ref_veto[0] - ref_veto[1]) - (scoped_veto[0] - scoped_veto[1])).abs() < 1e-4);
        }

        // 4. Real 102.4 MB `Soh-LM v2` multi-pass (including word-0 divergence + veto) parity & zeroization check.
        let real_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
        if real_path.is_file() {
            let real_lm = SohLm::open(&real_path).expect("open system.sohlm");
            if real_lm.info().arch_kind == ARCH_LLAMA {
                {
                    let guard = real_lm.scratch.lock().unwrap();
                    assert!(
                        guard.kv_cache.is_preallocated(),
                        "SohLm::open must pre-allocate and pre-fault PrefixKvCache off the typing path"
                    );
                    assert_eq!(guard.kv_cache.cached_token_count(), 0);
                    assert!(
                        !guard.kv_cache.has_nonzero_kv(),
                        "SohLm::open warmup must leave zero residual KV/token state"
                    );
                }
                let r_ctx = "今回のリリースに向けて社内で設計書と仕様書を確認したうえで、";
                let r_p1 = [
                    "機関の記録を更新する方針とした。",
                    "期間の記録を更新する方針とした。",
                    "機関の記録を行進する方針とした。",
                ];
                let r_p2 = [
                    "期間の記録を更新する方針とした。",
                    "貴館の記録を更新する方針とした。",
                    "期間の記録を更新する方針にした。",
                ];
                let r_veto = [
                    "期間の記録を更新する方針とした。",
                    "機関の記録を更新する方針とした。",
                ];
                let uncached_p2 = real_lm
                    .score_candidates_with_context(r_ctx, &r_p2, 5_000)
                    .expect("real uncached p2");
                let uncached_noctx_p2 = real_lm
                    .score_candidates_relative(&r_p2, 5_000)
                    .expect("real uncached noctx p2");
                let uncached_veto = real_lm
                    .score_candidates_with_context(r_ctx, &r_veto, 5_000)
                    .expect("real uncached veto");

                SentenceReranker::begin_conversion_scope(&real_lm);
                let _ = real_lm
                    .score_candidates_with_context(r_ctx, &r_p1, 5_000)
                    .expect("real scoped p1");
                let cached_p2 = real_lm
                    .score_candidates_with_context(r_ctx, &r_p2, 5_000)
                    .expect("real scoped p2");
                let cached_veto = real_lm
                    .score_candidates_with_context(r_ctx, &r_veto, 5_000)
                    .expect("real scoped veto");
                SentenceReranker::end_conversion_scope(&real_lm);
                {
                    let guard = real_lm.scratch.lock().unwrap();
                    assert_eq!(guard.kv_cache.cached_token_count(), 0);
                    assert!(!guard.kv_cache.has_nonzero_kv());
                }

                SentenceReranker::begin_conversion_scope(&real_lm);
                let _ = real_lm
                    .score_candidates_relative(&r_p1, 5_000)
                    .expect("real scoped noctx p1");
                let cached_noctx_p2 = real_lm
                    .score_candidates_relative(&r_p2, 5_000)
                    .expect("real scoped noctx p2");
                SentenceReranker::end_conversion_scope(&real_lm);
                {
                    let guard = real_lm.scratch.lock().unwrap();
                    assert_eq!(guard.kv_cache.cached_token_count(), 0);
                    assert!(!guard.kv_cache.has_nonzero_kv());
                }

                for i in 0..r_p2.len() {
                    for j in 0..r_p2.len() {
                        let d_u = uncached_p2[i] - uncached_p2[j];
                        let d_c = cached_p2[i] - cached_p2[j];
                        assert!(
                            (d_u - d_c).abs() < 1e-3,
                            "real Soh-LM v2 ctx pair ({i},{j}): d_u={d_u} d_c={d_c}"
                        );
                        let dn_u = uncached_noctx_p2[i] - uncached_noctx_p2[j];
                        let dn_c = cached_noctx_p2[i] - cached_noctx_p2[j];
                        assert!(
                            (dn_u - dn_c).abs() < 1e-3,
                            "real Soh-LM v2 noctx word-0 pair ({i},{j}): dn_u={dn_u} dn_c={dn_c}"
                        );
                    }
                }
                assert!(
                    ((uncached_veto[0] - uncached_veto[1]) - (cached_veto[0] - cached_veto[1]))
                        .abs()
                        < 1e-3
                );

                // End-to-end Engine::plan_with_context_and_lm RAII zeroization & val500 homophone check.
                let dict_path =
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
                if dict_path.is_file() {
                    let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
                    let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
                        .expect("open system.sohdict");
                    let engine = soh_core::Engine::with_dictionary(dict);
                    for (reading_str, want) in [
                        (
                            "ひじょうにせんえいながぞうがえられます。",
                            "非常に鮮鋭な画像が得られます。",
                        ),
                        ("せんえいかするたいりつ", "先鋭化する対立"),
                        ("ごうほうおよびほうきゅう", "号俸及び俸給"),
                        ("ごうほうてきなてつづき", "合法的な手続き"),
                    ] {
                        let r = soh_core::Reading::untyped(reading_str);
                        let plan =
                            engine.plan_with_context_and_lm(&r, 0..r.len(), None, Some(&real_lm));
                        let got: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
                        assert_eq!(got, want, "reading={reading_str}");
                        let guard = real_lm.scratch.lock().unwrap();
                        assert_eq!(
                            guard.kv_cache.cached_token_count(),
                            0,
                            "Engine::plan_with RAII guard must clear cached tokens on exit"
                        );
                        assert!(
                            !guard.kv_cache.has_nonzero_kv(),
                            "Engine::plan_with RAII guard must zeroize KV/LSE buffers on exit"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn concurrent_scopes_and_poisoned_scratch_isolate_and_zeroize_kv_cache() {
        use std::sync::{Arc, Barrier};

        let bytes =
            tiny_synthetic_llama_sohlm("test-concurrent-kv+12345678", QUANT_Q8_0, 1, true, 1.19);
        let lm = Arc::new(SohLm::from_bytes(bytes).expect("open synthetic llama"));

        let ctx_a = "あい漢字あい";
        let cands_a = ["漢字あい漢", "漢字あい字", "あ漢字あい"];
        let ctx_b = "字漢字あいあ";
        let cands_b = ["あい漢字漢", "漢字ああい", "字あい漢字"];
        let ref_a = lm
            .score_candidates_with_context(ctx_a, &cands_a, 5_000)
            .unwrap();
        let ref_b = lm
            .score_candidates_with_context(ctx_b, &cands_b, 5_000)
            .unwrap();

        // 1. Two threads sharing one `Arc<SohLm>` with interleaved scope lifecycles.
        let barrier = Arc::new(Barrier::new(2));
        let lm_a = Arc::clone(&lm);
        let bar_a = Arc::clone(&barrier);
        let t_a = std::thread::spawn(move || {
            SentenceReranker::begin_conversion_scope(lm_a.as_ref());
            let _ = lm_a
                .score_candidates_with_context(ctx_a, &cands_a, 5_000)
                .unwrap();
            bar_a.wait();
            let s2 = lm_a
                .score_candidates_with_context(ctx_a, &cands_a, 5_000)
                .unwrap();
            SentenceReranker::end_conversion_scope(lm_a.as_ref());
            bar_a.wait();
            s2
        });

        let lm_b = Arc::clone(&lm);
        let bar_b = Arc::clone(&barrier);
        let t_b = std::thread::spawn(move || {
            SentenceReranker::begin_conversion_scope(lm_b.as_ref());
            bar_b.wait();
            let s1 = lm_b
                .score_candidates_with_context(ctx_b, &cands_b, 5_000)
                .unwrap();
            bar_b.wait();
            let s2 = lm_b
                .score_candidates_with_context(ctx_b, &cands_b, 5_000)
                .unwrap();
            SentenceReranker::end_conversion_scope(lm_b.as_ref());
            (s1, s2)
        });

        let got_a = t_a.join().unwrap();
        let (got_b1, got_b2) = t_b.join().unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!(((ref_a[i] - ref_a[j]) - (got_a[i] - got_a[j])).abs() < 1e-4);
                assert!(((ref_b[i] - ref_b[j]) - (got_b1[i] - got_b1[j])).abs() < 1e-4);
                assert!(((ref_b[i] - ref_b[j]) - (got_b2[i] - got_b2[j])).abs() < 1e-4);
            }
        }
        {
            let guard = lm.scratch.lock().unwrap();
            assert_eq!(guard.kv_cache.cached_token_count(), 0);
            assert!(!guard.kv_cache.has_nonzero_kv());
        }

        // 2. Poisoned `scratch` mutex must still be recovered and zeroized on `end_conversion_scope`.
        struct ScopeDrop<'a>(&'a SohLm);
        impl Drop for ScopeDrop<'_> {
            fn drop(&mut self) {
                SentenceReranker::end_conversion_scope(self.0);
            }
        }
        let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            SentenceReranker::begin_conversion_scope(lm.as_ref());
            let _guard_drop = ScopeDrop(lm.as_ref());
            let _ = lm
                .score_candidates_with_context(ctx_a, &cands_a, 5_000)
                .unwrap();
            let _lock_while_panicking = lm.scratch.lock().unwrap();
            panic!("synthetic panic while holding scratch mutex");
        }));
        assert!(unwind_res.is_err());
        assert!(lm.scratch.is_poisoned());
        let recovered = lm.scratch.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            recovered.kv_cache.cached_token_count(),
            0,
            "poisoned scratch mutex must still clear cached tokens during unwind"
        );
        assert!(
            !recovered.kv_cache.has_nonzero_kv(),
            "poisoned scratch mutex must still zeroize KV/LSE buffers during unwind"
        );
    }

    #[test]
    fn real_soh_lm_v2_v060_setsu_nai_euro_symbols_and_work_context_compounds() {
        let dict_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
        let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }
        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
            .expect("open system.sohdict");
        let engine = soh_core::Engine::with_dictionary(dict);
        let raw_lm = SohLm::open(&lm_path).expect("open system.sohlm");
        struct GenerousReadingLm(SohLm);
        impl soh_core::SentenceReranker for GenerousReadingLm {
            fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
                self.0.score_candidates(surfaces, 5_000)
            }
            fn score_candidates_with_context(
                &self,
                left_context: &str,
                surfaces: &[&str],
                _budget_ms: u32,
            ) -> Option<Vec<f32>> {
                self.0
                    .score_candidates_with_context(left_context, surfaces, 5_000)
            }
            fn score_candidates_with_reading(
                &self,
                left_context: Option<&str>,
                reading: &str,
                surfaces: &[&str],
                _budget_ms: u32,
            ) -> Option<Vec<f32>> {
                soh_core::SentenceReranker::score_candidates_with_reading(
                    &self.0,
                    left_context,
                    reading,
                    surfaces,
                    5_000,
                )
            }
            fn begin_conversion_scope(&self) {
                soh_core::SentenceReranker::begin_conversion_scope(&self.0);
            }
            fn end_conversion_scope(&self) {
                soh_core::SentenceReranker::end_conversion_scope(&self.0);
            }
            fn conversion_deadline_override_ms(&self) -> Option<u32> {
                Some(5_000)
            }
            fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
                soh_core::SentenceReranker::bos_dummy_prefix_content_chars(&self.0, surface)
            }
            fn label(&self) -> &str {
                self.0.label()
            }
        }
        let lm = GenerousReadingLm(raw_lm);

        let convert = |ctx: Option<&str>, reading_str: &str| -> String {
            let reading = soh_core::Reading::untyped(reading_str);
            let plan = engine.plan_with_context_and_lm(&reading, 0..reading.len(), ctx, Some(&lm));
            plan.segments.iter().map(|s| s.shown.as_str()).collect()
        };

        // 1. Bound suffix `〜説` + predicate `ないの？` disambiguated from single-word
        // adjective `切ない`, while preserving genuine `胸が切ないの？`.
        assert_eq!(
            convert(
                None,
                "このじゃまがはいらなければ、もう90こえてるせつないの？"
            ),
            "この邪魔が入らなければ、もう90超えてる説ないの？"
        );
        assert_eq!(
            convert(
                Some("この邪魔が入らなければ、"),
                "もう90こえてるせつないの？"
            ),
            "もう90超えてる説ないの？"
        );
        assert_eq!(convert(None, "むねがせつないの？"), "胸が切ないの？");

        // 2. Multi-morpheme `WorkContext` compound (`ワードフリック`) and `ワード文書` default.
        assert_eq!(
            convert(
                Some("スマートフォンではワードフリック入力が便利だ。"),
                "わーどふりっくをつかう"
            ),
            "ワードフリックを使う"
        );
        assert_eq!(convert(None, "わーどぶんしょをひらく"), "ワード文書を開く");

        // 3. Deverbal noun / suffix `〜被り` (`タスク被り`) vs 1-kanji nanori heteronym
        // `たすく -> 佐` + archaic `かぶり -> 頭` (`佐頭`), while keeping verb `を被り`.
        assert_eq!(convert(None, "たすくかぶり"), "タスク被り");
        assert_eq!(
            convert(None, "たすくかぶりになってた"),
            "タスク被りになってた"
        );
        assert_eq!(convert(None, "これはたすくかぶり"), "これはタスク被り");
        assert_eq!(convert(None, "きゃらかぶりをさける"), "キャラ被りを避ける");
        assert_eq!(convert(None, "かくにんぬけをふせぐ"), "確認抜けを防ぐ");
        assert_eq!(
            convert(None, "ぼうしをかぶり、でかけた"),
            "帽子を被り、出かけた"
        );

        // 4. Euro (`€`) and everyday symbols convertible via `ゆーろ`, `ゆーろきごう`,
        // `やじるし`, `こめじるし`, `ぷらまい` without hijacking normal 1-best prose,
        // and with `€` strictly ahead of emoji `💶` on `ゆーろ`.
        assert_eq!(
            convert(None, "ゆーろきごうがへんかんできない"),
            "ユーロ記号が変換できない"
        );
        {
            let r_euro = soh_core::Reading::untyped("ゆーろ");
            let seg_euro = engine.convert_as_one(&r_euro, 0..r_euro.len());
            let euro_pos = seg_euro
                .candidates
                .iter()
                .position(|c| c.surface == "€")
                .expect("€ in ゆーろ candidates");
            let bill_pos = seg_euro
                .candidates
                .iter()
                .position(|c| c.surface == "💶")
                .expect("💶 in ゆーろ candidates");
            assert!(euro_pos < bill_pos);
        }
        for (reading_str, top1, sym) in [
            ("ゆーろ", "ユーロ", "€"),
            ("ゆーろきごう", "ユーロ記号", "€"),
            ("やじるし", "矢印", "→"),
            ("こめじるし", "米印", "※"),
            ("ぷらまい", "プラマイ", "±"),
        ] {
            let r = soh_core::Reading::untyped(reading_str);
            let plan = engine.plan_with_lm(&r, 0..r.len(), Some(&lm));
            let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
            assert_eq!(shown, top1, "1-best prose preserved for {reading_str}");
            let seg = engine.convert_as_one(&r, 0..r.len());
            assert!(
                seg.candidates.iter().any(|c| c.surface == sym),
                "expected symbol {sym} in candidates for {reading_str}: {:?}",
                seg.candidates
                    .iter()
                    .take(8)
                    .map(|c| &c.surface)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn bos_dummy_prefix_asymmetry_calibration_rescues_pruned_compound_verbs() {
        let dict_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
        let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/lm/system.sohlm");
        if !dict_path.is_file() || !lm_path.is_file() {
            return;
        }
        let dict_bytes = std::fs::read(&dict_path).expect("read system.sohdict");
        let dict = soh_core::Dictionary::from_image(soh_core::Image::new(dict_bytes))
            .expect("open system.sohdict");
        let engine = soh_core::Engine::with_dictionary(dict);
        let lm = std::sync::Arc::new(SohLm::open(&lm_path).expect("open system.sohlm"));
        assert_eq!(
            SentenceReranker::bos_dummy_prefix_content_chars(lm.as_ref(), "退役する"),
            Some(0)
        );
        assert_eq!(
            SentenceReranker::bos_dummy_prefix_content_chars(lm.as_ref(), "体液する"),
            Some(1)
        );
        assert_eq!(
            SentenceReranker::bos_dummy_prefix_content_chars(lm.as_ref(), "起動設定の変更"),
            Some(2)
        );
        let glm = GenerousLm(lm);
        for (ctx, reading_str, expected) in [
            (None, "たいえきする", "退役する"),
            (None, "たいえきする。", "退役する。"),
            (None, "たいえきした。", "退役した。"),
            (None, "たいえきさせる", "退役させる"),
            (None, "たいえきをおねがいします", "退役をお願いします"),
            (
                None,
                "たいえきだけおねがいできませんか",
                "退役だけお願いできませんか",
            ),
            (Some("このスレッドの、旧SWQoS "), "たいえきだけ", "退役だけ"),
            (Some("旧 v0.7.2 "), "たいえきだけ", "退役だけ"),
            (Some("旧v0.7.2の"), "たいえき", "退役"),
            (Some("旧 .sohlm の"), "たいえき", "退役"),
            (Some("旧 API-v2.1 "), "たいえきだけ", "退役だけ"),
            (
                Some("このスレッドの、旧SWQoS "),
                "たいえきだけおねがいできませんか",
                "退役だけお願いできませんか",
            ),
            (Some("- "), "たいえきする", "退役する"),
            (Some("1. "), "たいえきする", "退役する"),
            (
                Some("PR #145 "),
                "きどうせっていのへんこう",
                "起動設定の変更",
            ),
            (None, "たいえきをさいしゅする", "体液を採取する"),
            (
                None,
                "たいえきのけんさをおねがいします",
                "体液の検査をお願いします",
            ),
            (
                None,
                "たいえきのさいしゅだけおねがいできませんか",
                "体液の採取だけお願いできませんか",
            ),
            (Some("患者の"), "たいえきだけ", "体液だけ"),
        ] {
            let r = soh_core::Reading::untyped(reading_str);
            let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), ctx, Some(&glm));
            let shown: String = plan.segments.iter().map(|s| s.shown.as_str()).collect();
            assert_eq!(shown, expected, "ctx={ctx:?} reading={reading_str}");
        }
    }

    #[test]
    fn prefix_kv_cache_grows_across_256_to_1536_boundary_saturates_and_shrinks_zeroized() {
        let bytes =
            tiny_synthetic_llama_sohlm("test-kv-grow+123456789abc", QUANT_Q8_0, 1, true, 1.15);
        let lm = SohLm::from_bytes(bytes).expect("open synthetic llama");

        // Build distinct `<= n_positions` sequences diverging right after BOS so
        // multi-pass trie insertion crosses `256 -> 512 -> 1024 -> 1536` and
        // overflows past `1536`.
        let vocab = lm.header.vocab_size;
        let seq_tokens = (lm.header.n_positions as usize).min(25);
        let body_len = seq_tokens - 1;
        let mk_batch = |batch_offset: usize, count: usize| -> Vec<Vec<u32>> {
            (0..count)
                .map(|i| {
                    let mut seq = Vec::with_capacity(seq_tokens);
                    seq.push(lm.header.bos_id);
                    for t in 0..body_len {
                        let id = 4
                            + (((batch_offset + i) * 13 + t * 7 + ((batch_offset + i) ^ t)) as u32)
                                % (vocab - 4);
                        seq.push(id);
                    }
                    seq
                })
                .collect()
        };
        let batch1 = mk_batch(0, 16); // > 300 unique nodes -> crosses 256 -> 512
        let batch2 = mk_batch(100, 32); // + > 600 nodes -> crosses 512 -> 1024
        let batch3 = mk_batch(300, 48); // + > 900 nodes -> crosses 1024 -> 1536 and saturates past 1536

        let mut uncached_scratch = model::ScratchBuffers::default();
        let ref1 = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &batch1,
            0,
            None,
            &mut uncached_scratch,
            false,
        )
        .unwrap()
        .0;
        let ref2 = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &batch2,
            0,
            None,
            &mut uncached_scratch,
            false,
        )
        .unwrap()
        .0;
        let ref3 = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &batch3,
            0,
            None,
            &mut uncached_scratch,
            false,
        )
        .unwrap()
        .0;

        let mut cached_scratch = model::ScratchBuffers::default();
        let got1 = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &batch1,
            0,
            None,
            &mut cached_scratch,
            true,
        )
        .unwrap()
        .0;
        assert_eq!(cached_scratch.kv_cache.allocated_node_capacity(), 512);
        assert!(cached_scratch.kv_cache.cached_token_count() > 256);

        let got2 = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &batch2,
            0,
            None,
            &mut cached_scratch,
            true,
        )
        .unwrap()
        .0;
        assert!(cached_scratch.kv_cache.allocated_node_capacity() >= 1024);

        let got3 = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &batch3,
            0,
            None,
            &mut cached_scratch,
            true,
        )
        .unwrap()
        .0;
        assert_eq!(cached_scratch.kv_cache.allocated_node_capacity(), 1536);
        assert_eq!(cached_scratch.kv_cache.cached_token_count(), 1536);

        // Re-scoring a cross-batch subset spanning nodes `< 256`, `256..1536`, and `> 1536`
        // must match uncached log-likelihoods within floating-point tolerance.
        let mixed = vec![batch1[0].clone(), batch2[5].clone(), batch3[47].clone()];
        let ref_mixed = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &mixed,
            0,
            None,
            &mut uncached_scratch,
            false,
        )
        .unwrap()
        .0;
        let (got_mixed, st_mixed) = model::score_sequences_with_stats_cached(
            lm.bytes.as_slice(),
            &lm.header,
            &lm.weights,
            &mixed,
            0,
            None,
            &mut cached_scratch,
            true,
        )
        .unwrap();
        assert!(st_mixed.cached_prefix_nodes >= 45);
        for (a, b) in ref1
            .iter()
            .zip(&got1)
            .chain(ref2.iter().zip(&got2))
            .chain(ref3.iter().zip(&got3))
            .chain(ref_mixed.iter().zip(&got_mixed))
        {
            assert!((a - b).abs() < 1e-4, "ref={a} got={b}");
        }

        // Scope exit must zeroize all 1,536 slots and shrink back to 256 warm nodes.
        cached_scratch.clear_kv_cache();
        assert_eq!(cached_scratch.kv_cache.allocated_node_capacity(), 256);
        assert_eq!(cached_scratch.kv_cache.cached_token_count(), 0);
        assert!(!cached_scratch.kv_cache.has_nonzero_kv());
    }
}
