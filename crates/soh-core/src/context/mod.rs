//! Session work context, ephemeral vocabulary, and short-term adaptation
//! (M3-A; contract sections 4.9 and 4.10). Pure, deterministic, bounded, and
//! strictly in-memory: no I/O, no threads, no global mutable state, no logging.

use std::ops::BitOr;

use crate::candidate::{Candidate, CandidateSource, SegmentRequest};
use crate::text::{is_cjk_ideograph, is_hiragana, is_katakana};

/// Maximum UTF-8 byte length of a work-context snapshot kept for extraction.
pub const MAX_CONTEXT_BYTES: usize = 4_096;

/// Maximum Unicode scalar values of a work-context snapshot kept for extraction.
pub const MAX_CONTEXT_CHARS: usize = 1_024;

/// Maximum Unicode scalar values of immediate preceding-paragraph text kept for
/// left-context-conditioned local LM reranking (B3-Ctx).
pub const MAX_LM_LEFT_CONTEXT_CHARS: usize = 192;

/// Maximum deduplicated content terms (and verb/adjective stems) per snapshot.
pub const MAX_CONTEXT_TERMS: usize = 128;

/// Maximum ephemeral vocabulary entries extracted from one work-context snapshot.
pub const MAX_EPHEMERAL_ENTRIES: usize = 32;

/// Maximum `(reading, surface)` entries retained in a session's LRU adaptation table.
pub const MAX_ADAPTATION_ENTRIES: usize = 64;

/// Minimum top whole-reading paths explored when work context or adaptation is active.
pub const CONTEXT_PLAN_PATHS: usize = 30;

/// Bounded cost bonus for a word-level content-word or stem match from work context.
pub const CONTEXT_WORD_BONUS: i64 = 1_400;

/// Bounded cost bonus when a segment's full surface matches a work-context term
/// on preserved baseline boundaries (also the per-segment cap for `B2`).
pub const CONTEXT_EXACT_SEGMENT_BONUS: i64 = 4_500;

/// Bounded cost bonus for an explicit in-session adaptation match on preserved
/// baseline boundaries (exceeds [`CONTEXT_EXACT_SEGMENT_BONUS`]).
pub const ADAPTATION_BONUS: i64 = 6_000;

/// Bounded cost bonus for an adapted `(reading, surface)` across changed boundaries.
pub const ADAPTATION_CROSS_BOUNDARY_BONUS: i64 = 1_400;

/// Base lattice-scale cost assigned to an `EphemeralVocabulary` candidate.
pub const EPHEMERAL_CANDIDATE_COST: i64 = 4_500;

/// Maximum right-neighbor connection-cost jump tolerated on a non-final segment
/// before uncontextualized `B2`, `M3`, or `M4`-unigram bonuses are suppressed.
pub const RIGHT_CONN_CLASH_THRESHOLD: i64 = 3_000;

/// Longest context clause fed into a single surface-lattice pass.
const MAX_CONTEXT_CHUNK_CHARS: usize = 64;

/// Length bounds for katakana runs considered for ephemeral vocabulary.
const MIN_KATAKANA_RUN_CHARS: usize = 2;
const MAX_KATAKANA_RUN_CHARS: usize = 16;

/// Length bounds for OOV kanji compounds considered for ephemeral vocabulary.
const MIN_KANJI_COMPOUND_CHARS: usize = 2;
const MAX_KANJI_COMPOUND_CHARS: usize = 8;

/// Breakdown of whole-sentence bias bonus into passive `B2` work context vs
/// explicit (`M3`/`M4`) and ephemeral signals (`b2_passive + explicit_or_ephemeral == total`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentenceBonusBreakdown {
    pub total: i64,
    pub b2_passive: i64,
    pub explicit_or_ephemeral: i64,
}

/// Optional per-session M3/M4 features (contract sections 4.9–4.12; `SOH_FEATURE_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SessionFeatures(u32);

impl SessionFeatures {
    /// All optional features disabled: stateless M2 baseline.
    pub const NONE: SessionFeatures = SessionFeatures(0);
    /// Use work context (`Session::set_context`) for ephemeral vocabulary and `B2` boosts.
    pub const WORK_CONTEXT: SessionFeatures = SessionFeatures(1);
    /// Remember explicit candidate choices in session memory only (`M3`).
    pub const SESSION_ADAPTATION: SessionFeatures = SessionFeatures(2);
    /// Rerank reading-constrained lattice paths with the local language model.
    pub const LM_RERANK: SessionFeatures = SessionFeatures(4);
    /// Use the shared `PersonalLearner` (`Session::set_learner`) for ranking and learning (`M4`).
    pub const PERSONAL_LEARNING: SessionFeatures = SessionFeatures(8);
    /// All defined feature flags.
    pub const ALL: SessionFeatures = SessionFeatures(
        Self::WORK_CONTEXT.0
            | Self::SESSION_ADAPTATION.0
            | Self::LM_RERANK.0
            | Self::PERSONAL_LEARNING.0,
    );

    /// Decodes a bitmask, rejecting unknown flag bits.
    pub const fn from_bits(bits: u32) -> Option<SessionFeatures> {
        if bits & !Self::ALL.0 != 0 {
            None
        } else {
            Some(SessionFeatures(bits))
        }
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn work_context(self) -> bool {
        self.0 & Self::WORK_CONTEXT.0 != 0
    }

    pub const fn session_adaptation(self) -> bool {
        self.0 & Self::SESSION_ADAPTATION.0 != 0
    }

    pub const fn lm_rerank(self) -> bool {
        self.0 & Self::LM_RERANK.0 != 0
    }

    pub const fn personal_learning(self) -> bool {
        self.0 & Self::PERSONAL_LEARNING.0 != 0
    }

    pub const fn union(self, other: SessionFeatures) -> SessionFeatures {
        SessionFeatures(self.0 | other.0)
    }
}

impl BitOr for SessionFeatures {
    type Output = SessionFeatures;

    fn bitor(self, rhs: SessionFeatures) -> SessionFeatures {
        self.union(rhs)
    }
}

/// One out-of-base-dictionary `(reading, surface)` pair derived from active work context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EphemeralEntry {
    pub reading: String,
    pub surface: String,
}

mod bias;
mod oov_guard;
#[cfg(test)]
mod tests;
mod work;

pub use bias::ConversionBias;
#[allow(unused_imports)]
pub(crate) use bias::{
    base_right_transitions, has_base_entry, has_lexical_base_entry_for_reading,
    is_in_vocab_composed_for_base_reading, segment_reading_spans, BaseRightTransition,
};
#[allow(unused_imports)]
pub(crate) use oov_guard::{
    is_eligible_personal_oov_surface, is_pure_katakana_loanword,
    is_shredded_katakana_chimera_surface, is_single_char_particle, personal_oov_cost_for_reading,
};
pub(crate) use work::WorkContext;

/// Bounded in-memory LRU table of explicit `(reading, surface)` choices owned
/// by one [`crate::Session`]. Never persisted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdaptationTable {
    /// Oldest entry at index 0, most recently recorded entry at the back.
    pub(super) entries: Vec<(String, String)>,
}

impl AdaptationTable {
    pub(crate) fn record(&mut self, reading: &str, surface: &str) {
        if reading.is_empty() || surface.is_empty() {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(r, _)| r == reading) {
            self.entries.remove(pos);
        } else if self.entries.len() >= MAX_ADAPTATION_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push((reading.to_owned(), surface.to_owned()));
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Generates `CandidateSource::EphemeralVocabulary` candidates for a segment
/// from the active work context. Separate from ranking (contract section 4.2).
pub(crate) struct EphemeralVocabularyGenerator<'a> {
    entries: &'a [EphemeralEntry],
}

impl<'a> EphemeralVocabularyGenerator<'a> {
    pub(crate) fn new(entries: &'a [EphemeralEntry]) -> EphemeralVocabularyGenerator<'a> {
        EphemeralVocabularyGenerator { entries }
    }

    /// Appends ephemeral candidates matching `request.reading` when not already
    /// present in `out` as `BaseVocabulary`.
    pub(crate) fn generate(&self, request: &SegmentRequest<'_>, out: &mut Vec<Candidate>) {
        if self.entries.is_empty() || request.reading.is_empty() {
            return;
        }
        for entry in self.entries {
            if entry.reading != request.reading {
                continue;
            }
            let already_base = out
                .iter()
                .any(|c| c.source == CandidateSource::BaseVocabulary && c.surface == entry.surface);
            if !already_base {
                out.push(Candidate {
                    surface: entry.surface.clone(),
                    source: CandidateSource::EphemeralVocabulary,
                    cost: EPHEMERAL_CANDIDATE_COST,
                    inner_boundaries: 0,
                    words: Vec::new(),
                });
            }
        }
    }
}

/// Extracts immediate preceding-paragraph text for local LM conditioning (B3-Ctx),
/// keeping at most the trailing [`MAX_LM_LEFT_CONTEXT_CHARS`] scalar values.
pub(crate) fn extract_lm_left_context(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let paragraph = match text.rfind(['\n', '\r', '\u{2028}', '\u{2029}']) {
        Some(pos) => {
            let sep_len = text[pos..].chars().next().map_or(1, char::len_utf8);
            &text[pos + sep_len..]
        }
        None => text,
    };
    if paragraph.is_empty() {
        return String::new();
    }
    let cleaned: String = paragraph.chars().filter(|c| !c.is_control()).collect();
    let trimmed = cleaned.trim_start();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut start = trimmed.len();
    for (count, (offset, _)) in trimmed.char_indices().rev().enumerate() {
        if count >= MAX_LM_LEFT_CONTEXT_CHARS {
            break;
        }
        start = offset;
    }
    trimmed[start..].trim_start().to_owned()
}

/// Returns a trailing suffix of `text` bounded by `max_bytes` and `max_chars`
/// on valid UTF-8 scalar boundaries.
pub(crate) fn trailing_suffix(text: &str, max_bytes: usize, max_chars: usize) -> &str {
    if text.len() <= max_bytes && text.chars().count() <= max_chars {
        return text;
    }
    let mut start = text.len();
    for (chars, (offset, _)) in text.char_indices().rev().enumerate() {
        if text.len() - offset > max_bytes || chars >= max_chars {
            break;
        }
        start = offset;
    }
    &text[start..]
}

/// True when `surface` contains at least one kanji, or `>= 2` katakana-word
/// characters starting with a katakana letter.
pub(crate) fn is_content_term(surface: &str) -> bool {
    if surface.is_empty() {
        return false;
    }
    if surface.chars().any(is_cjk_ideograph) {
        return true;
    }
    surface.chars().next().is_some_and(is_katakana)
        && surface.chars().count() >= MIN_KATAKANA_RUN_CHARS
        && surface.chars().any(is_katakana)
}

/// Extracts the leading kanji stem of a conjugated `[kanji+][hiragana+]` word.
pub(crate) fn extract_kanji_stem(surface: &str) -> Option<&str> {
    let mut split_at = 0usize;
    for (offset, c) in surface.char_indices() {
        if is_cjk_ideograph(c) {
            split_at = offset + c.len_utf8();
        } else {
            break;
        }
    }
    if split_at == 0 || split_at == surface.len() {
        return None;
    }
    surface[split_at..]
        .chars()
        .all(is_hiragana)
        .then_some(&surface[..split_at])
}
