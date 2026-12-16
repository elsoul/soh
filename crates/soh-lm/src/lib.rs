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
mod tests;
