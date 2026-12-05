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

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::{Mutex, MutexGuard};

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

mod at {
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

const HISTORY_FLAG_PREV_UNIGRAM: u8 = 1 << 0;
const HISTORY_FLAG_PREV_SURFACE: u8 = 1 << 1;
const HISTORY_FLAG_PREV_PAIR: u8 = 1 << 2;
const HISTORY_FLAG_WROTE_UNIGRAM: u8 = 1 << 3;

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
struct LearningEvent {
    reading: String,
    wrote_unigram: bool,
    prev_unigram: Option<UnigramEntry>,
    prev_surface: Option<String>,
    prev_pair: Option<PairEntry>,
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
struct LearnerState {
    seq: u64,
    revision: u64,
    unigrams: HashMap<String, UnigramEntry>,
    pairs: HashMap<(String, String), PairEntry>,
    history: VecDeque<LearningEvent>,
}

/// Thread-safe, bounded on-device personal learning store.
#[derive(Debug, Default)]
pub struct PersonalLearner {
    state: Mutex<LearnerState>,
}

/// Frozen, lightweight per-conversion snapshot captured from
/// [`PersonalLearner`] at conversion start so an open conversion never
/// mutates when learning state changes mid-conversion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LearnerSnapshot {
    seq: u64,
    unigrams: Vec<(String, UnigramEntry)>,
    pairs: Vec<(String, String, PairEntry)>,
}

impl LearnerSnapshot {
    pub(crate) fn is_empty(&self) -> bool {
        self.unigrams.is_empty() && self.pairs.is_empty()
    }

    pub(crate) fn pair_entry(&self, prev_surface: &str, reading: &str) -> Option<&PairEntry> {
        self.pairs
            .iter()
            .find(|(p, r, _)| p == prev_surface && r == reading)
            .map(|(_, _, e)| e)
    }

    pub(crate) fn unigram_entry(&self, reading: &str) -> Option<&UnigramEntry> {
        self.unigrams
            .iter()
            .find(|(r, _)| r == reading)
            .map(|(_, e)| e)
    }

    pub(crate) fn unigrams(&self) -> &[(String, UnigramEntry)] {
        &self.unigrams
    }

    pub(crate) fn pairs(&self) -> &[(String, String, PairEntry)] {
        &self.pairs
    }

    /// Computes the bounded single-segment unigram bonus with smooth
    /// event-age decay (`6_000 * 256 / (256 + age)` clamped to `1_800..=6_000`).
    pub(crate) fn unigram_bonus(&self, entry: &UnigramEntry, same_boundaries: bool) -> i64 {
        if !same_boundaries {
            return PERSONAL_UNIGRAM_CROSS_BOUNDARY_BONUS;
        }
        let age = self.seq.saturating_sub(entry.last_seq);
        let denom = PERSONAL_DECAY_HALF_EVENTS.saturating_add(age);
        let decayed =
            (PERSONAL_UNIGRAM_BASE_BONUS as u64).saturating_mul(PERSONAL_DECAY_HALF_EVENTS) / denom;
        (decayed as i64).clamp(PERSONAL_UNIGRAM_MIN_BONUS, PERSONAL_UNIGRAM_MAX_BONUS)
    }

    /// Returns the bounded personal-learning cost bonus for one segment.
    ///
    /// Left-context pair matches `(prev_surface, seg_reading) -> seg_surface`
    /// take priority (`PERSONAL_PAIR_BONUS = 6_000` on matching boundaries).
    /// When no pair matches and session-level adaptation did not fire on this
    /// reading, falls back to the smoothly decayed unigram bonus.
    pub(crate) fn segment_bonus(
        &self,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        same_boundaries: bool,
        session_adaptation_active_for_reading: bool,
    ) -> i64 {
        if let Some(prev) = prev_surface {
            if let Some(pair) = self.pair_entry(prev, seg_reading) {
                if pair.surface == seg_surface {
                    return if same_boundaries {
                        PERSONAL_PAIR_BONUS
                    } else {
                        PERSONAL_PAIR_CROSS_BOUNDARY_BONUS
                    };
                }
                // A different surface is learned for this exact left context:
                // do not boost a competing unigram surface here.
                return 0;
            }
        }
        if !session_adaptation_active_for_reading {
            if let Some(uni) = self.unigram_entry(seg_reading) {
                if uni.surface == seg_surface {
                    return self.unigram_bonus(uni, same_boundaries);
                }
            }
        }
        0
    }

    /// Returns the preferred learned `(surface, max_bonus)` for a segment when
    /// checking whether a rare learned candidate was pruned outside top-N paths.
    pub(crate) fn preferred_for(
        &self,
        prev_surface: Option<&str>,
        seg_reading: &str,
    ) -> Option<(&str, i64)> {
        if let Some(prev) = prev_surface {
            if let Some(pair) = self.pair_entry(prev, seg_reading) {
                return Some((pair.surface.as_str(), PERSONAL_PAIR_BONUS));
            }
        }
        self.unigram_entry(seg_reading)
            .map(|u| (u.surface.as_str(), self.unigram_bonus(u, true)))
    }
}

impl PersonalLearner {
    /// Creates an empty in-memory personal learning store. Performs no I/O.
    pub fn new() -> PersonalLearner {
        PersonalLearner {
            state: Mutex::new(LearnerState::default()),
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, LearnerState>, LearnerError> {
        self.state.lock().map_err(|_| LearnerError::LockPoisoned)
    }

    /// Records one explicit non-script-form user candidate selection.
    ///
    /// Strictly separates context-conditioned pairs from standalone/leading
    /// unigrams:
    /// - When `prev_surface` is `Some(prev)` (a 2nd+ segment), records ONLY
    ///   `pairs[(prev, reading)] -> surface` and never writes to `unigrams`
    ///   (zero unigram contamination of unrelated sentences).
    /// - When `prev_surface` is `None` (standalone or leading segment),
    ///   records ONLY `unigrams[reading] -> surface`.
    ///
    /// Invalid or overlong (`> 32` scalar values, empty, or containing control
    /// characters) inputs are ignored without changing state.
    pub fn record_explicit_choice(
        &self,
        prev_surface: Option<&str>,
        reading: &str,
        surface: &str,
    ) -> Result<(), LearnerError> {
        if !is_valid_text(reading) || !is_valid_text(surface) {
            return Ok(());
        }
        let valid_prev = match prev_surface {
            Some(prev) if is_valid_text(prev) => Some(prev),
            Some(_) => return Ok(()),
            None => None,
        };
        let mut state = self.lock()?;

        state.seq = state.seq.saturating_add(1);
        let seq = state.seq;

        let event = if let Some(prev) = valid_prev {
            let key = (prev.to_owned(), reading.to_owned());
            let old = state.pairs.get(&key).cloned();
            if let Some(entry) = state.pairs.get_mut(&key) {
                if entry.surface == surface {
                    entry.count = entry.count.saturating_add(1).min(MAX_LEARNER_COUNT);
                    entry.last_seq = seq;
                } else {
                    // Instant 1-step recovery overwrite when user chooses a new surface.
                    entry.surface = surface.to_owned();
                    entry.count = 1;
                    entry.last_seq = seq;
                }
            } else {
                if state.pairs.len() >= MAX_LEARNER_PAIRS {
                    evict_lru_pair(&mut state.pairs);
                }
                state.pairs.insert(
                    key,
                    PairEntry {
                        surface: surface.to_owned(),
                        count: 1,
                        last_seq: seq,
                    },
                );
            }
            LearningEvent {
                reading: reading.to_owned(),
                wrote_unigram: false,
                prev_unigram: None,
                prev_surface: Some(prev.to_owned()),
                prev_pair: old,
            }
        } else {
            let prev_unigram = state.unigrams.get(reading).cloned();
            if let Some(entry) = state.unigrams.get_mut(reading) {
                if entry.surface == surface {
                    entry.count = entry.count.saturating_add(1).min(MAX_LEARNER_COUNT);
                    entry.last_seq = seq;
                } else {
                    // Instant 1-step recovery overwrite when user chooses a new surface.
                    entry.surface = surface.to_owned();
                    entry.count = 1;
                    entry.last_seq = seq;
                }
            } else {
                if state.unigrams.len() >= MAX_LEARNER_UNIGRAMS {
                    evict_lru_unigram(&mut state.unigrams);
                }
                state.unigrams.insert(
                    reading.to_owned(),
                    UnigramEntry {
                        surface: surface.to_owned(),
                        count: 1,
                        last_seq: seq,
                    },
                );
            }
            LearningEvent {
                reading: reading.to_owned(),
                wrote_unigram: true,
                prev_unigram,
                prev_surface: None,
                prev_pair: None,
            }
        };

        state.history.push_back(event);
        while state.history.len() > MAX_LEARNER_HISTORY {
            state.history.pop_front();
        }
        state.revision = state.revision.saturating_add(1);
        Ok(())
    }

    /// Undoes the most recently recorded learning event, restoring the prior
    /// unigram and/or pair state cleanly. Returns `true` if an event was undone.
    pub fn forget_last(&self) -> Result<bool, LearnerError> {
        let mut state = self.lock()?;
        let Some(event) = state.history.pop_back() else {
            return Ok(false);
        };
        if event.wrote_unigram {
            match event.prev_unigram {
                Some(old) => {
                    if !state.unigrams.contains_key(&event.reading)
                        && state.unigrams.len() >= MAX_LEARNER_UNIGRAMS
                    {
                        evict_lru_unigram(&mut state.unigrams);
                    }
                    state.unigrams.insert(event.reading.clone(), old);
                }
                None => {
                    state.unigrams.remove(&event.reading);
                }
            }
        }
        if let Some(prev_surface) = event.prev_surface {
            let key = (prev_surface, event.reading);
            match event.prev_pair {
                Some(old) => {
                    if !state.pairs.contains_key(&key) && state.pairs.len() >= MAX_LEARNER_PAIRS {
                        evict_lru_pair(&mut state.pairs);
                    }
                    state.pairs.insert(key, old);
                }
                None => {
                    state.pairs.remove(&key);
                }
            }
        }
        state.revision = state.revision.saturating_add(1);
        Ok(true)
    }

    /// Removes every learned unigram and context pair matching `reading`, and
    /// purges matching entries from undo history so `forget_last` cannot
    /// resurrect forgotten entries. Returns the total count of removed entries.
    pub fn forget_reading(&self, reading: &str) -> Result<u32, LearnerError> {
        if reading.is_empty() {
            return Ok(0);
        }
        let mut state = self.lock()?;
        let mut removed = 0u32;
        if state.unigrams.remove(reading).is_some() {
            removed = removed.saturating_add(1);
        }
        let before_pairs = state.pairs.len();
        state.pairs.retain(|(_, r), _| r != reading);
        let removed_pairs = before_pairs.saturating_sub(state.pairs.len());
        removed = removed.saturating_add(u32::try_from(removed_pairs).unwrap_or(u32::MAX));

        state.history.retain(|ev| ev.reading != reading);
        if removed > 0 {
            state.revision = state.revision.saturating_add(1);
        }
        Ok(removed)
    }

    /// Removes every entry and undo event from the store.
    pub fn clear(&self) -> Result<(), LearnerError> {
        let mut state = self.lock()?;
        if !state.unigrams.is_empty() || !state.pairs.is_empty() || !state.history.is_empty() {
            state.unigrams.clear();
            state.pairs.clear();
            state.history.clear();
            state.revision = state.revision.saturating_add(1);
        }
        Ok(())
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
            if reading_text.contains(r.as_str()) {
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

    /// Validates the 48-byte `.sohlearn` header and returns the expected file
    /// size before the caller allocates a buffer for the entire file.
    pub fn check_header(bytes: &[u8]) -> Result<u64, LearnerError> {
        let header = parse_header(bytes)?;
        Ok(header.file_size)
    }

    /// Serializes the store deterministically into `.sohlearn` v1 bytes.
    /// Performs no file I/O.
    pub fn to_bytes(&self) -> Result<Vec<u8>, LearnerError> {
        let state = self.lock()?;
        let unigram_count =
            u16::try_from(state.unigrams.len()).map_err(|_| LearnerError::BadPayload)?;
        let pair_count = u16::try_from(state.pairs.len()).map_err(|_| LearnerError::BadPayload)?;
        let history_count =
            u16::try_from(state.history.len()).map_err(|_| LearnerError::BadPayload)?;

        let mut out = vec![0u8; HEADER_BYTES];

        // Deterministic sorted order for unigrams.
        let mut unigrams: Vec<(&String, &UnigramEntry)> = state.unigrams.iter().collect();
        unigrams.sort_by_key(|(a, _)| *a);
        for (reading, entry) in unigrams {
            write_str(&mut out, reading)?;
            write_str(&mut out, &entry.surface)?;
            out.extend_from_slice(&entry.count.to_le_bytes());
            out.extend_from_slice(&entry.last_seq.to_le_bytes());
        }

        // Deterministic sorted order for pairs.
        let mut pairs: Vec<(&(String, String), &PairEntry)> = state.pairs.iter().collect();
        pairs.sort_by_key(|(a, _)| *a);
        for ((prev_surface, reading), entry) in pairs {
            write_str(&mut out, prev_surface)?;
            write_str(&mut out, reading)?;
            write_str(&mut out, &entry.surface)?;
            out.extend_from_slice(&entry.count.to_le_bytes());
            out.extend_from_slice(&entry.last_seq.to_le_bytes());
        }

        // Oldest-to-newest undo history.
        for ev in &state.history {
            write_str(&mut out, &ev.reading)?;
            let mut flags = 0u8;
            if ev.wrote_unigram {
                flags |= HISTORY_FLAG_WROTE_UNIGRAM;
            }
            if ev.prev_unigram.is_some() {
                flags |= HISTORY_FLAG_PREV_UNIGRAM;
            }
            if ev.prev_surface.is_some() {
                flags |= HISTORY_FLAG_PREV_SURFACE;
            }
            if ev.prev_pair.is_some() {
                flags |= HISTORY_FLAG_PREV_PAIR;
            }
            out.push(flags);
            if let Some(u) = &ev.prev_unigram {
                write_str(&mut out, &u.surface)?;
                out.extend_from_slice(&u.count.to_le_bytes());
                out.extend_from_slice(&u.last_seq.to_le_bytes());
            }
            if let Some(prev) = &ev.prev_surface {
                write_str(&mut out, prev)?;
            }
            if let Some(p) = &ev.prev_pair {
                write_str(&mut out, &p.surface)?;
                out.extend_from_slice(&p.count.to_le_bytes());
                out.extend_from_slice(&p.last_seq.to_le_bytes());
            }
        }

        if out.len() > MAX_LEARNER_FILE_BYTES {
            return Err(LearnerError::TooLarge);
        }
        let file_size = out.len() as u64;

        out[at::MAGIC..at::MAGIC + 8].copy_from_slice(&MAGIC);
        out[at::VERSION..at::VERSION + 4].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        out[at::HEADER_SIZE..at::HEADER_SIZE + 4]
            .copy_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
        out[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&file_size.to_le_bytes());
        out[at::SEQ..at::SEQ + 8].copy_from_slice(&state.seq.to_le_bytes());
        out[at::UNIGRAM_COUNT..at::UNIGRAM_COUNT + 2].copy_from_slice(&unigram_count.to_le_bytes());
        out[at::PAIR_COUNT..at::PAIR_COUNT + 2].copy_from_slice(&pair_count.to_le_bytes());
        out[at::HISTORY_COUNT..at::HISTORY_COUNT + 2].copy_from_slice(&history_count.to_le_bytes());
        out[at::RESERVED..at::RESERVED + 2].copy_from_slice(&0u16.to_le_bytes());

        let sum = checksum(&out[at::CHECKSUM_START..]);
        out[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        Ok(out)
    }

    /// Parses and strictly validates `.sohlearn` v1 bytes. Never panics.
    pub fn from_bytes(bytes: &[u8]) -> Result<PersonalLearner, LearnerError> {
        let header = parse_header(bytes)?;
        if bytes.len() as u64 != header.file_size {
            return Err(LearnerError::SizeMismatch);
        }
        let computed = checksum(&bytes[at::CHECKSUM_START..]);
        if computed != header.checksum {
            return Err(LearnerError::BadChecksum);
        }

        let mut cur = Reader::new(bytes, HEADER_BYTES);
        let mut unigrams = HashMap::with_capacity(header.unigram_count as usize);
        for _ in 0..header.unigram_count {
            let reading = cur.read_valid_str()?;
            let surface = cur.read_valid_str()?;
            let count = cur.read_u32()?;
            let last_seq = cur.read_u64()?;
            if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                return Err(LearnerError::BadPayload);
            }
            if unigrams
                .insert(
                    reading,
                    UnigramEntry {
                        surface,
                        count,
                        last_seq,
                    },
                )
                .is_some()
            {
                return Err(LearnerError::BadPayload);
            }
        }

        let mut pairs = HashMap::with_capacity(header.pair_count as usize);
        for _ in 0..header.pair_count {
            let prev_surface = cur.read_valid_str()?;
            let reading = cur.read_valid_str()?;
            let surface = cur.read_valid_str()?;
            let count = cur.read_u32()?;
            let last_seq = cur.read_u64()?;
            if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                return Err(LearnerError::BadPayload);
            }
            if pairs
                .insert(
                    (prev_surface, reading),
                    PairEntry {
                        surface,
                        count,
                        last_seq,
                    },
                )
                .is_some()
            {
                return Err(LearnerError::BadPayload);
            }
        }

        let mut history = VecDeque::with_capacity(header.history_count as usize);
        for _ in 0..header.history_count {
            let reading = cur.read_valid_str()?;
            let flags = cur.read_u8()?;
            let allowed = HISTORY_FLAG_PREV_UNIGRAM
                | HISTORY_FLAG_PREV_SURFACE
                | HISTORY_FLAG_PREV_PAIR
                | HISTORY_FLAG_WROTE_UNIGRAM;
            if flags & !allowed != 0 {
                return Err(LearnerError::BadPayload);
            }
            let wrote_unigram = flags & HISTORY_FLAG_WROTE_UNIGRAM != 0;
            if (flags & HISTORY_FLAG_PREV_UNIGRAM != 0) && !wrote_unigram {
                return Err(LearnerError::BadPayload);
            }
            if (flags & HISTORY_FLAG_PREV_PAIR != 0) && (flags & HISTORY_FLAG_PREV_SURFACE == 0) {
                return Err(LearnerError::BadPayload);
            }
            if !wrote_unigram && (flags & HISTORY_FLAG_PREV_SURFACE == 0) {
                return Err(LearnerError::BadPayload);
            }
            let prev_unigram = if flags & HISTORY_FLAG_PREV_UNIGRAM != 0 {
                let surface = cur.read_valid_str()?;
                let count = cur.read_u32()?;
                let last_seq = cur.read_u64()?;
                if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                    return Err(LearnerError::BadPayload);
                }
                Some(UnigramEntry {
                    surface,
                    count,
                    last_seq,
                })
            } else {
                None
            };
            let prev_surface = if flags & HISTORY_FLAG_PREV_SURFACE != 0 {
                Some(cur.read_valid_str()?)
            } else {
                None
            };
            let prev_pair = if flags & HISTORY_FLAG_PREV_PAIR != 0 {
                let surface = cur.read_valid_str()?;
                let count = cur.read_u32()?;
                let last_seq = cur.read_u64()?;
                if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                    return Err(LearnerError::BadPayload);
                }
                Some(PairEntry {
                    surface,
                    count,
                    last_seq,
                })
            } else {
                None
            };
            history.push_back(LearningEvent {
                reading,
                wrote_unigram,
                prev_unigram,
                prev_surface,
                prev_pair,
            });
        }

        if cur.pos != bytes.len() {
            return Err(LearnerError::BadPayload);
        }

        Ok(PersonalLearner {
            state: Mutex::new(LearnerState {
                seq: header.seq,
                revision: 0,
                unigrams,
                pairs,
                history,
            }),
        })
    }
}

struct ParsedHeader {
    file_size: u64,
    checksum: u64,
    seq: u64,
    unigram_count: u16,
    pair_count: u16,
    history_count: u16,
}

fn parse_header(bytes: &[u8]) -> Result<ParsedHeader, LearnerError> {
    if bytes.len() < HEADER_BYTES {
        return Err(LearnerError::TooSmall);
    }
    if bytes[at::MAGIC..at::MAGIC + 8] != MAGIC {
        return Err(LearnerError::BadMagic);
    }
    let version = u32_at(bytes, at::VERSION).ok_or(LearnerError::BadHeader)?;
    if version != FORMAT_VERSION {
        return Err(LearnerError::UnsupportedVersion(version));
    }
    let header_size = u32_at(bytes, at::HEADER_SIZE).ok_or(LearnerError::BadHeader)?;
    if header_size as usize != HEADER_BYTES {
        return Err(LearnerError::BadHeader);
    }
    let file_size = u64_at(bytes, at::FILE_SIZE).ok_or(LearnerError::BadHeader)?;
    if file_size < HEADER_BYTES as u64 {
        return Err(LearnerError::BadHeader);
    }
    if file_size > MAX_LEARNER_FILE_BYTES as u64 {
        return Err(LearnerError::TooLarge);
    }
    let saved_checksum = u64_at(bytes, at::CHECKSUM).ok_or(LearnerError::BadHeader)?;
    let seq = u64_at(bytes, at::SEQ).ok_or(LearnerError::BadHeader)?;
    let unigram_count = u16_at(bytes, at::UNIGRAM_COUNT).ok_or(LearnerError::BadHeader)?;
    let pair_count = u16_at(bytes, at::PAIR_COUNT).ok_or(LearnerError::BadHeader)?;
    let history_count = u16_at(bytes, at::HISTORY_COUNT).ok_or(LearnerError::BadHeader)?;
    let reserved = u16_at(bytes, at::RESERVED).ok_or(LearnerError::BadHeader)?;
    if reserved != 0
        || (unigram_count as usize) > MAX_LEARNER_UNIGRAMS
        || (pair_count as usize) > MAX_LEARNER_PAIRS
        || (history_count as usize) > MAX_LEARNER_HISTORY
    {
        return Err(LearnerError::BadHeader);
    }
    Ok(ParsedHeader {
        file_size,
        checksum: saved_checksum,
        seq,
        unigram_count,
        pair_count,
        history_count,
    })
}

fn is_valid_text(s: &str) -> bool {
    !s.is_empty()
        && s.chars().count() <= MAX_LEARNER_TEXT_CHARS
        && !s
            .chars()
            .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
}

fn evict_lru_unigram(map: &mut HashMap<String, UnigramEntry>) {
    if let Some(victim) = map
        .iter()
        .min_by(|(ka, va), (kb, vb)| va.last_seq.cmp(&vb.last_seq).then_with(|| ka.cmp(kb)))
        .map(|(k, _)| k.clone())
    {
        map.remove(&victim);
    }
}

fn evict_lru_pair(map: &mut HashMap<(String, String), PairEntry>) {
    if let Some(victim) = map
        .iter()
        .min_by(|(ka, va), (kb, vb)| va.last_seq.cmp(&vb.last_seq).then_with(|| ka.cmp(kb)))
        .map(|(k, _)| k.clone())
    {
        map.remove(&victim);
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), LearnerError> {
    let len = u16::try_from(s.len()).map_err(|_| LearnerError::BadPayload)?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn read_u8(&mut self) -> Result<u8, LearnerError> {
        let b = *self.bytes.get(self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, LearnerError> {
        let val = u16_at(self.bytes, self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 2;
        Ok(val)
    }

    fn read_u32(&mut self) -> Result<u32, LearnerError> {
        let val = u32_at(self.bytes, self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 4;
        Ok(val)
    }

    fn read_u64(&mut self) -> Result<u64, LearnerError> {
        let val = u64_at(self.bytes, self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 8;
        Ok(val)
    }

    fn read_valid_str(&mut self) -> Result<String, LearnerError> {
        let len = self.read_u16()? as usize;
        let end = self.pos.checked_add(len).ok_or(LearnerError::BadPayload)?;
        let raw = self
            .bytes
            .get(self.pos..end)
            .ok_or(LearnerError::BadPayload)?;
        let s = core::str::from_utf8(raw).map_err(|_| LearnerError::BadPayload)?;
        if !is_valid_text(s) {
            return Err(LearnerError::BadPayload);
        }
        self.pos = end;
        Ok(s.to_owned())
    }
}

fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    let raw = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes(raw.try_into().ok()?))
}

fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let raw = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(raw.try_into().ok()?))
}

fn u64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    let raw = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_le_bytes(raw.try_into().ok()?))
}

/// Deterministic 64-bit integrity checksum over `bytes` (8 bytes at a time, LE).
fn checksum(bytes: &[u8]) -> u64 {
    const MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut state = (bytes.len() as u64) ^ MULTIPLIER;
    let mut mix = |word: u64| {
        state = (state ^ word).wrapping_mul(MULTIPLIER);
        state ^= state >> 29;
    };
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        mix(u64::from_le_bytes(*word));
    }
    if !rest.is_empty() {
        let mut word = [0u8; 8];
        for (to, from) in word.iter_mut().zip(rest) {
            *to = *from;
        }
        mix(u64::from_le_bytes(word));
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learner_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PersonalLearner>();
    }

    #[test]
    fn record_overwrite_forget_last_forget_reading_and_clear() {
        let learner = PersonalLearner::new();
        assert_eq!(learner.stats().unwrap(), LearnerStats::default());
        assert!(!learner.forget_last().unwrap());

        // Record ("宇宙", "こうせき") -> "鉱石": writes ONLY pairs, zero unigram pollution!
        learner
            .record_explicit_choice(Some("宇宙"), "こうせき", "鉱石")
            .unwrap();
        let st1 = learner.stats().unwrap();
        assert_eq!(st1.unigram_count, 0);
        assert_eq!(st1.pair_count, 1);
        assert_eq!(st1.revision, 1);

        // Repeat same choice increments pair count, still 0 unigrams.
        learner
            .record_explicit_choice(Some("宇宙"), "こうせき", "鉱石")
            .unwrap();
        let snap = learner.snapshot_for("うちゅうこうせき").unwrap();
        assert!(snap.unigram_entry("こうせき").is_none());
        assert_eq!(snap.pair_entry("宇宙", "こうせき").unwrap().count, 2);
        assert_eq!(
            snap.segment_bonus(Some("宇宙"), "こうせき", "鉱石", true, false),
            PERSONAL_PAIR_BONUS
        );
        // Without "宇宙" left context, bonus is strictly 0 (zero contamination!).
        assert_eq!(snap.segment_bonus(None, "こうせき", "鉱石", true, false), 0);
        assert_eq!(
            snap.segment_bonus(Some("大きな"), "こうせき", "鉱石", true, false),
            0
        );

        // 1-step overwrite recovery on pair: choosing "功績" resets count to 1.
        learner
            .record_explicit_choice(Some("宇宙"), "こうせき", "功績")
            .unwrap();
        let snap2 = learner.snapshot_for("うちゅうこうせき").unwrap();
        assert!(snap2.unigram_entry("こうせき").is_none());
        assert_eq!(
            snap2.pair_entry("宇宙", "こうせき").unwrap().surface,
            "功績"
        );
        assert_eq!(snap2.pair_entry("宇宙", "こうせき").unwrap().count, 1);

        // forget_last restores ("宇宙", "こうせき") -> "鉱石" (count 2)!
        assert!(learner.forget_last().unwrap());
        let snap3 = learner.snapshot_for("うちゅうこうせき").unwrap();
        assert!(snap3.unigram_entry("こうせき").is_none());
        assert_eq!(
            snap3.pair_entry("宇宙", "こうせき").unwrap().surface,
            "鉱石"
        );
        assert_eq!(snap3.pair_entry("宇宙", "こうせき").unwrap().count, 2);

        // Now also record a standalone unigram for "こうせき" -> "功績", then
        // record a different pair and undo it: forget_last must preserve the unigram!
        learner
            .record_explicit_choice(None, "こうせき", "功績")
            .unwrap();
        assert_eq!(learner.stats().unwrap().unigram_count, 1);
        assert_eq!(learner.stats().unwrap().pair_count, 1);
        learner
            .record_explicit_choice(Some("銀河"), "こうせき", "鉱石")
            .unwrap();
        assert_eq!(learner.stats().unwrap().pair_count, 2);
        assert!(learner.forget_last().unwrap());
        let snap4 = learner.snapshot_for("こうせき").unwrap();
        assert_eq!(snap4.unigram_entry("こうせき").unwrap().surface, "功績");
        assert!(snap4.pair_entry("銀河", "こうせき").is_none());
        assert_eq!(
            snap4.pair_entry("宇宙", "こうせき").unwrap().surface,
            "鉱石"
        );

        // forget_reading removes both unigram and pair and cleans history so
        // forget_last cannot resurrect it.
        assert_eq!(learner.forget_reading("こうせき").unwrap(), 2);
        assert_eq!(learner.forget_reading("こうせき").unwrap(), 0);
        assert!(!learner.forget_last().unwrap());
        assert!(learner.snapshot_for("うちゅうこうせき").is_none());

        // Clear wipes everything and bumps revision only when non-empty.
        learner
            .record_explicit_choice(None, "かんじ", "幹事")
            .unwrap();
        let before = learner.stats().unwrap();
        assert_eq!(before.unigram_count, 1);
        assert_eq!(before.pair_count, 0);
        learner.clear().unwrap();
        let after = learner.stats().unwrap();
        assert_eq!(after.unigram_count, 0);
        assert_eq!(after.pair_count, 0);
        assert_eq!(after.revision, before.revision + 1);
        learner.clear().unwrap();
        assert_eq!(learner.stats().unwrap().revision, after.revision);
    }

    #[test]
    fn unigram_bonus_decays_smoothly_and_invalid_inputs_are_ignored() {
        let learner = PersonalLearner::new();
        // Empty, control chars, or >32 chars are ignored (including invalid prev_surface).
        learner.record_explicit_choice(None, "", "あ").unwrap();
        learner.record_explicit_choice(None, "あ", "").unwrap();
        learner
            .record_explicit_choice(None, "あ\nい", "愛")
            .unwrap();
        let too_long = "あ".repeat(MAX_LEARNER_TEXT_CHARS + 1);
        learner
            .record_explicit_choice(None, &too_long, "愛")
            .unwrap();
        learner
            .record_explicit_choice(Some(&too_long), "こうせき", "鉱石")
            .unwrap();
        assert_eq!(learner.stats().unwrap().unigram_count, 0);
        assert_eq!(learner.stats().unwrap().pair_count, 0);

        // Fresh standalone choice (age=0) -> PERSONAL_UNIGRAM_BASE_BONUS (6000).
        learner
            .record_explicit_choice(None, "こうせき", "鉱石")
            .unwrap();
        let fresh = learner.snapshot_for("こうせき").unwrap();
        assert_eq!(
            fresh.segment_bonus(None, "こうせき", "鉱石", true, false),
            PERSONAL_UNIGRAM_BASE_BONUS
        );
        assert_eq!(
            fresh.segment_bonus(None, "こうせき", "鉱石", false, false),
            PERSONAL_UNIGRAM_CROSS_BOUNDARY_BONUS
        );

        // Advance seq by 256 unrelated recordings -> age=256 halves 6000 -> 3000.
        for i in 0..256u32 {
            learner
                .record_explicit_choice(None, &format!("よみ{i}"), "語")
                .unwrap();
        }
        let aged = learner.snapshot_for("こうせき").unwrap();
        assert_eq!(
            aged.segment_bonus(None, "こうせき", "鉱石", true, false),
            3_000
        );

        // Advance much further -> clamped at PERSONAL_UNIGRAM_MIN_BONUS (1800).
        for i in 256..1000u32 {
            learner
                .record_explicit_choice(None, &format!("よみ{i}"), "語")
                .unwrap();
        }
        let very_aged = learner.snapshot_for("こうせき").unwrap();
        assert_eq!(
            very_aged.segment_bonus(None, "こうせき", "鉱石", true, false),
            PERSONAL_UNIGRAM_MIN_BONUS
        );

        // 1-step overwrite recovery immediately restores full 6000 bonus (age=0).
        learner
            .record_explicit_choice(None, "こうせき", "功績")
            .unwrap();
        let recovered = learner.snapshot_for("こうせき").unwrap();
        assert_eq!(
            recovered.segment_bonus(None, "こうせき", "功績", true, false),
            PERSONAL_UNIGRAM_BASE_BONUS
        );
    }

    #[test]
    fn lru_bounds_unigrams_pairs_and_history() {
        let learner = PersonalLearner::new();
        for i in 0..(MAX_LEARNER_UNIGRAMS + 10) {
            learner
                .record_explicit_choice(None, &format!("単{i}"), "表")
                .unwrap();
        }
        for i in 0..(MAX_LEARNER_PAIRS + 10) {
            learner
                .record_explicit_choice(Some(&format!("前{i}")), &format!("対{i}"), "表")
                .unwrap();
        }
        let st = learner.stats().unwrap();
        assert_eq!(st.unigram_count as usize, MAX_LEARNER_UNIGRAMS);
        assert_eq!(st.pair_count as usize, MAX_LEARNER_PAIRS);
        // Oldest entries (0..10) were evicted, newest retained.
        assert!(learner.snapshot_for("単0").is_none());
        assert!(learner
            .snapshot_for(&format!("単{}", MAX_LEARNER_UNIGRAMS + 9))
            .is_some());
        assert!(learner.snapshot_for("対0").is_none());
        assert!(learner
            .snapshot_for(&format!("対{}", MAX_LEARNER_PAIRS + 9))
            .is_some());

        // Only MAX_LEARNER_HISTORY events can be undone.
        let mut undone = 0;
        while learner.forget_last().unwrap() {
            undone += 1;
        }
        assert_eq!(undone, MAX_LEARNER_HISTORY);
    }

    #[test]
    fn binary_format_roundtrips_deterministically_and_rejects_corruption() {
        let learner = PersonalLearner::new();
        learner
            .record_explicit_choice(Some("宇宙"), "こうせき", "鉱石")
            .unwrap();
        learner
            .record_explicit_choice(None, "かんじ", "幹事")
            .unwrap();
        learner
            .record_explicit_choice(Some("宇宙"), "こうせき", "功績")
            .unwrap();

        let bytes = learner.to_bytes().unwrap();
        assert_eq!(bytes, learner.to_bytes().unwrap());
        assert_eq!(
            PersonalLearner::check_header(&bytes).unwrap(),
            bytes.len() as u64
        );

        let restored = PersonalLearner::from_bytes(&bytes).unwrap();
        let st = restored.stats().unwrap();
        assert_eq!(st.unigram_count, 1);
        assert_eq!(st.pair_count, 1);
        assert_eq!(st.revision, 0);
        // History survives serialization so forget_last restores 鉱石 without
        // disturbing the unigram table!
        assert!(restored.forget_last().unwrap());
        let snap = restored.snapshot_for("うちゅうこうせき").unwrap();
        assert!(snap.unigram_entry("こうせき").is_none());
        assert_eq!(snap.pair_entry("宇宙", "こうせき").unwrap().surface, "鉱石");
        assert_eq!(
            restored
                .snapshot_for("かんじ")
                .unwrap()
                .unigram_entry("かんじ")
                .unwrap()
                .surface,
            "幹事"
        );

        // Corruption checks: truncated, bad magic, unsupported version, bad checksum, trailing byte.
        assert_eq!(
            PersonalLearner::from_bytes(&bytes[..20]).err(),
            Some(LearnerError::TooSmall)
        );
        assert_eq!(
            PersonalLearner::from_bytes(&bytes[..bytes.len() - 1]).err(),
            Some(LearnerError::SizeMismatch)
        );
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            PersonalLearner::from_bytes(&bad_magic).err(),
            Some(LearnerError::BadMagic)
        );
        let mut bad_ver = bytes.clone();
        bad_ver[at::VERSION..at::VERSION + 4].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            PersonalLearner::from_bytes(&bad_ver).err(),
            Some(LearnerError::UnsupportedVersion(2))
        );
        let mut bad_csum = bytes.clone();
        let last = bad_csum.len() - 1;
        bad_csum[last] ^= 0xFF;
        assert_eq!(
            PersonalLearner::from_bytes(&bad_csum).err(),
            Some(LearnerError::BadChecksum)
        );
        // Trailing garbage with updated file_size + checksum -> BadPayload.
        let mut extra = bytes.clone();
        extra.push(0);
        let new_sz = extra.len() as u64;
        extra[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&new_sz.to_le_bytes());
        let new_sum = checksum(&extra[at::CHECKSUM_START..]);
        extra[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&new_sum.to_le_bytes());
        assert_eq!(
            PersonalLearner::from_bytes(&extra).err(),
            Some(LearnerError::BadPayload)
        );
    }
}
