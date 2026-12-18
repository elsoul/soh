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
mod sequences;
mod tokenizer;

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

#[cfg(test)]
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

#[cfg(test)]
use sequences::{
    fit_left_context_sequences, fit_reading_conditioned_sequences, longest_common_prefix_len,
};
use tokenizer::Tokenizer;

/// Maximum reading length (in Unicode scalar values) for which
/// [`SohLm::score_candidates_with_reading`] prepends the `<CLS> reading <SEP>`
/// trunk. Longer multi-clause conversions (> 32 chars) already carry rich
/// intra-sentence context and seamlessly use the dual-mode model's pure-surface
/// `P(Y | C)` path so `p99` stays comfortably inside the 80 ms HCI budget.
pub const MAX_READING_TRUNK_CHARS: usize = 32;

static NEXT_LM_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Immutable, thread-safe local small Japanese GPT-2 / Llama language model
/// reranker (`.sohlm` v1 / v2 / v3).
///
/// Weights stay in their compact quantized representation inside a read-only OS
/// memory map ([`BackingBytes::Mapped`], `0` bytes of process Dirty RAM) when
/// opened via [`SohLm::open`], or an owned buffer ([`BackingBytes::Owned`]) when
/// constructed in memory via [`SohLm::from_bytes`].
pub struct SohLm {
    pub(crate) instance_id: u64,
    pub(crate) bytes: BackingBytes,
    pub(crate) header: Header,
    pub(crate) label: String,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) weights: ModelWeights,
    pub(crate) deadline_override_ms: Option<u32>,
    /// Reusable per-conversion numerical scratch buffers (never holds user text)
    /// so repeated `Space` conversions avoid per-call multi-MiB `mmap`/`munmap`
    /// page faults and cross-core TLB shootdowns. Lazily populated on first use.
    pub(crate) scratch: Mutex<model::ScratchBuffers>,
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

    /// Scores candidate sentence surfaces without a time budget (for offline
    /// verification and benchmarks).
    pub fn score_candidates_unbounded(&self, surfaces: &[&str]) -> Option<Vec<f32>> {
        if surfaces.is_empty() {
            return Some(Vec::new());
        }
        self.score_with_deadline(surfaces, None)
    }

    pub(crate) fn score_with_deadline(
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

    pub(crate) fn score_sequences_with_deadline(
        &self,
        sequences: &[Vec<u32>],
        score_from_pos: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<f32>> {
        let caller_scope_id = sequences::current_thread_scope_id(self.instance_id);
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

#[cfg(test)]
mod tests;
