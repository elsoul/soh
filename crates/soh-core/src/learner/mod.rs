//! Controllable on-device personal learning store (M4; contract section 4.12).
//!
//! Design invariants:
//! - Pure Rust (`#![forbid(unsafe_code)]`), zero external dependencies, and
//!   **zero file I/O** inside `soh-core`. Persistence (`open` / atomic `save` /
//!   `delete` with `0600` permissions) lives strictly in `soh-ffi` off the
//!   typing path; this module handles only bounded in-memory tables and pure
//!   binary serialization (`.sohlearn` v1).
//! - Thread-safe (`Send + Sync`) via internal `Mutex<LearnerState>`, shareable
//!   across sessions and background saves via `Arc<PersonalLearner>`. Never
//!   silently recovers a poisoned lock.
//! - Stores only bounded explicit-selection `(reading, surface)` unigrams and
//!   `(prev_surface, reading) -> surface` pairs — never raw sentences, work
//!   context, or secrets.
//! - Two-tier bounded LRU tables with instant 1-step overwrite recovery,
//!   16-entry undo history (`forget_last`), per-reading deletion
//!   (`forget_reading`), and full wipe (`clear`).

mod codec;
mod record;
mod snapshot;
mod tail;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::{Mutex, MutexGuard};

pub use snapshot::LearnerSnapshot;
pub(crate) use tail::{strip_pair_grammatical_tail, strip_pair_grammatical_tail_in};

/// Maximum learned single-segment `reading -> surface` entries.
pub const MAX_LEARNER_UNIGRAMS: usize = 2_048;

/// Maximum learned left-context `(prev_surface, reading) -> surface` entries.
pub const MAX_LEARNER_PAIRS: usize = 2_048;

/// Maximum undoable learning events kept for one-click `forget_last`.
pub const MAX_LEARNER_HISTORY: usize = 16;

/// Maximum length (Unicode scalar values) of any stored reading or surface.
pub const MAX_LEARNER_TEXT_CHARS: usize = 32;

/// Saturating cap on per-entry selection count.
pub const MAX_LEARNER_COUNT: u32 = 1_000;

/// Maximum `.sohlearn` serialized file size accepted or written (4 MiB).
pub const MAX_LEARNER_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Bounded cost bonus when `(prev_surface, seg_reading) -> seg_surface` matches
/// and segment boundaries preserve the baseline.
pub const PERSONAL_PAIR_BONUS: i64 = 6_000;

/// Bounded cost bonus when a left-context pair matches across changed segment
/// boundaries.
pub const PERSONAL_PAIR_CROSS_BOUNDARY_BONUS: i64 = 1_400;

/// Initial bounded single-segment bonus for a fresh standalone/leading-segment
/// explicit selection or 1-step overwrite recovery (matches `ADAPTATION_BONUS`).
pub const PERSONAL_UNIGRAM_BASE_BONUS: i64 = 6_000;

/// Minimum decayed single-segment bonus (when boundaries match baseline).
pub const PERSONAL_UNIGRAM_MIN_BONUS: i64 = 1_800;

/// Maximum single-segment bonus (when boundaries match baseline).
pub const PERSONAL_UNIGRAM_MAX_BONUS: i64 = 6_000;

/// Bounded single-segment bonus across changed segment boundaries.
pub const PERSONAL_UNIGRAM_CROSS_BOUNDARY_BONUS: i64 = 1_400;

/// Half-life constant (in recorded learning events) for smooth unigram decay.
pub const PERSONAL_DECAY_HALF_EVENTS: u64 = 256;

/// Base lattice-scale word cost assigned to a dynamic out-of-base-dictionary
/// node injected from personal learning (matches `EPHEMERAL_CANDIDATE_COST`).
pub const PERSONAL_OOV_COST: i32 = 4_500;

/// Hard per-segment ceiling across all combined context/adaptation/personal
/// biases so no candidate is ever banned or unboundedly boosted.
pub const MAX_SEGMENT_BIAS: i64 = 6_000;

/// `.sohlearn` v1 binary header constants.
pub const MAGIC: [u8; 8] = *b"SOHLRN\0\0";
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 48;

pub(super) mod at {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 8;
    pub const HEADER_SIZE: usize = 12;
    pub const FILE_SIZE: usize = 16;
    pub const CHECKSUM: usize = 24;
    pub const CHECKSUM_START: usize = 32;
    pub const SEQ: usize = 32;
    pub const UNIGRAM_COUNT: usize = 40;
    pub const PAIR_COUNT: usize = 42;
    pub const HISTORY_COUNT: usize = 44;
    pub const RESERVED: usize = 46;
}

pub(super) const HISTORY_FLAG_PREV_UNIGRAM: u8 = 1 << 0;
pub(super) const HISTORY_FLAG_PREV_SURFACE: u8 = 1 << 1;
pub(super) const HISTORY_FLAG_PREV_PAIR: u8 = 1 << 2;
pub(super) const HISTORY_FLAG_WROTE_UNIGRAM: u8 = 1 << 3;

/// One learned `reading -> surface` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnigramEntry {
    pub surface: String,
    pub count: u32,
    pub last_seq: u64,
}

/// One learned `(prev_surface, reading) -> surface` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairEntry {
    pub surface: String,
    pub count: u32,
    pub last_seq: u64,
}

/// One undoable learning event in the 16-entry ring buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LearningEvent {
    pub(super) reading: String,
    pub(super) wrote_unigram: bool,
    pub(super) prev_unigram: Option<UnigramEntry>,
    pub(super) prev_surface: Option<String>,
    pub(super) prev_pair: Option<PairEntry>,
}

/// Non-text statistics safe to log or inspect (mirrors `SohLearnerStats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LearnerStats {
    pub unigram_count: u32,
    pub pair_count: u32,
    pub revision: u64,
}

/// Errors produced by `.sohlearn` serialization, validation, or lock failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LearnerError {
    TooSmall,
    TooLarge,
    BadMagic,
    UnsupportedVersion(u32),
    BadHeader,
    SizeMismatch,
    BadChecksum,
    BadPayload,
    LockPoisoned,
}

impl fmt::Display for LearnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            LearnerError::TooSmall => "learning file is smaller than header",
            LearnerError::TooLarge => "learning file exceeds size limit",
            LearnerError::BadMagic => "learning file has wrong magic bytes",
            LearnerError::UnsupportedVersion(v) => {
                return write!(f, "unsupported .sohlearn version {v}")
            }
            LearnerError::BadHeader => "learning file header is invalid",
            LearnerError::SizeMismatch => "learning file size does not match header",
            LearnerError::BadChecksum => "learning file checksum mismatch",
            LearnerError::BadPayload => "learning file payload is invalid",
            LearnerError::LockPoisoned => "personal learner lock is poisoned",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for LearnerError {}

#[derive(Clone, Debug, Default)]
pub(super) struct LearnerState {
    pub(super) seq: u64,
    pub(super) revision: u64,
    pub(super) unigrams: HashMap<String, UnigramEntry>,
    pub(super) pairs: HashMap<(String, String), PairEntry>,
    pub(super) history: VecDeque<LearningEvent>,
}

/// Thread-safe, bounded on-device personal learning store.
#[derive(Debug, Default)]
pub struct PersonalLearner {
    pub(super) state: Mutex<LearnerState>,
}

impl PersonalLearner {
    /// Creates an empty in-memory personal learning store. Performs no I/O.
    pub fn new() -> PersonalLearner {
        PersonalLearner {
            state: Mutex::new(LearnerState::default()),
        }
    }

    pub(super) fn lock(&self) -> Result<MutexGuard<'_, LearnerState>, LearnerError> {
        self.state.lock().map_err(|_| LearnerError::LockPoisoned)
    }

    /// Returns non-text summary statistics safe to log or inspect.
    pub fn stats(&self) -> Result<LearnerStats, LearnerError> {
        let state = self.lock()?;
        Ok(LearnerStats {
            unigram_count: u32::try_from(state.unigrams.len()).unwrap_or(u32::MAX),
            pair_count: u32::try_from(state.pairs.len()).unwrap_or(u32::MAX),
            revision: state.revision,
        })
    }

    /// Captures an immutable snapshot of only the entries whose reading occurs
    /// inside `reading_text`, keeping conversion-start cloning minimal while
    /// preserving exact isolation from subsequent learner mutations.
    pub fn snapshot_for(&self, reading_text: &str) -> Option<LearnerSnapshot> {
        if reading_text.is_empty() {
            return None;
        }
        let state = self.lock().ok()?;
        if state.unigrams.is_empty() && state.pairs.is_empty() {
            return None;
        }
        let mut unigrams = Vec::new();
        for (r, entry) in &state.unigrams {
            if reading_text.contains(r.as_str()) {
                unigrams.push((r.clone(), entry.clone()));
            }
        }
        unigrams
            .sort_by(|(ra, ea), (rb, eb)| eb.last_seq.cmp(&ea.last_seq).then_with(|| ra.cmp(rb)));
        let mut pairs = Vec::new();
        for ((prev, r), entry) in &state.pairs {
            let (r_stem, s_stem, _) = strip_pair_grammatical_tail(r, &entry.surface);
            let stem_matches =
                s_stem != r_stem && r_stem.chars().count() >= 2 && reading_text.contains(r_stem);
            if reading_text.contains(r.as_str()) || stem_matches {
                pairs.push((prev.clone(), r.clone(), entry.clone()));
            }
        }
        pairs.sort_by(|(pa, ra, ea), (pb, rb, eb)| {
            eb.last_seq
                .cmp(&ea.last_seq)
                .then_with(|| ra.cmp(rb))
                .then_with(|| pa.cmp(pb))
        });
        if unigrams.is_empty() && pairs.is_empty() {
            return None;
        }
        Some(LearnerSnapshot {
            seq: state.seq,
            unigrams,
            pairs,
        })
    }
}
