//! Session work context, ephemeral vocabulary, and short-term adaptation
//! (M3-A; contract sections 4.9 and 4.10).
//!
//! Everything here is pure, deterministic, bounded, and kept strictly in
//! session memory: no I/O, no threads, no global mutable state, and no text
//! logging.
//!
//! Separation of concerns (contract section 4.2):
//! - [`EphemeralVocabularyGenerator`] produces out-of-base-dictionary
//!   candidates from the active work context (`CandidateSource::EphemeralVocabulary`).
//! - [`ConversionBias`] scores whole-reading paths and segment candidates with
//!   bounded work-context and explicit-selection adaptation bonuses; it never
//!   adds, removes, or rewrites candidates.

use std::ops::BitOr;

use crate::candidate::{Candidate, CandidateSource, SegmentRequest};
use crate::learner::PERSONAL_OOV_COST;
use crate::text::{is_emoji_surface, is_hiragana, is_katakana, LONG_VOWEL_MARK};

/// Maximum UTF-8 byte length of a work-context snapshot kept for extraction.
/// Longer snapshots are truncated to a trailing suffix on UTF-8 scalar
/// boundaries. Provisional.
pub const MAX_CONTEXT_BYTES: usize = 4_096;

/// Maximum Unicode scalar values of a work-context snapshot kept for
/// extraction. Provisional.
pub const MAX_CONTEXT_CHARS: usize = 1_024;

/// Maximum Unicode scalar values of immediate preceding-paragraph text kept
/// for left-context-conditioned local LM reranking (B3-Ctx). Provisional.
pub const MAX_LM_LEFT_CONTEXT_CHARS: usize = 192;

/// Maximum number of deduplicated content terms (and verb/adjective stems)
/// extracted from one work-context snapshot. Provisional.
pub const MAX_CONTEXT_TERMS: usize = 128;

/// Maximum number of ephemeral vocabulary entries extracted from one
/// work-context snapshot. Provisional.
pub const MAX_EPHEMERAL_ENTRIES: usize = 32;

/// Maximum number of `(reading, surface)` entries retained in a session's
/// in-memory LRU explicit-selection adaptation table. Provisional.
pub const MAX_ADAPTATION_ENTRIES: usize = 64;

/// Minimum number of top whole-reading paths explored when work context or
/// session adaptation is active, so both `DictionaryFirstRanker` (built-in
/// dictionary) and `PairRanker` (system dictionary) can promote context or
/// adapted homophones consistently. Provisional.
pub const CONTEXT_PLAN_PATHS: usize = 30;

/// Bounded cost bonus for a word-level content-word or verb/adjective stem
/// match from work context (also the cap for word-level matches within one
/// segment). Provisional.
pub const CONTEXT_WORD_BONUS: i64 = 1_400;

/// Bounded cost bonus when a segment's full surface exactly matches a content
/// word in work context and preserves the baseline segment boundaries (also
/// the hard per-segment cap for work-context bonuses). Provisional.
pub const CONTEXT_EXACT_SEGMENT_BONUS: i64 = 4_500;

/// Bounded cost bonus for a segment whose `(reading, surface)` matches an
/// explicit user choice recorded in the session's short-term adaptation table,
/// when segment boundaries match the baseline. Exceeds
/// [`CONTEXT_EXACT_SEGMENT_BONUS`] so an explicit user choice overrides
/// passive work context. Provisional.
pub const ADAPTATION_BONUS: i64 = 6_000;

/// Maximum reading length (Unicode scalar values) eligible for dynamic
/// `NodeKind::Personal` OOV lattice injection. Prevents whole multi-word
/// clauses from being injected as flat-cost proper nouns.
const MAX_PERSONAL_OOV_READING_CHARS: usize = 16;

/// Additional lattice-cost slope per reading character beyond 2 for dynamic
/// `NodeKind::Personal` entries so un-boosted OOV nodes never unfairly beat
/// multi-morpheme dictionary paths in raw Viterbi before bonuses/guards run.
const PERSONAL_OOV_COST_PER_EXTRA_CHAR: i32 = 600;

/// True when `surface` (`>= 4` chars) consists solely of katakana letters and
/// `ー` (`LONG_VOWEL_MARK`) with at least two katakana letters (e.g. `レビュワー`).
pub(crate) fn is_pure_katakana_loanword(surface: &str) -> bool {
    let mut count = 0usize;
    let mut kata = 0usize;
    for c in surface.chars() {
        if is_katakana(c) {
            kata += 1;
        } else if c != LONG_VOWEL_MARK {
            return false;
        }
        count += 1;
    }
    count >= 4 && kata >= 2
}

/// True when `surface` is a shredded Hiragana+Katakana loanword chimera with
/// zero kanji/ASCII (such as `れビュワー` from `れ[動詞接尾]` + `ビュワー`, or
/// `レビュわー` / `インタビューわー`), while keeping polite/emphatic prefixes
/// (`お`/`ご`/`ど` + katakana) and katakana stems + grammatical hiragana
/// inflections/particles (`コピーする`, `レビュワーが`) untouched.
pub(crate) fn is_shredded_katakana_chimera_surface(surface: &str) -> bool {
    let chars: Vec<char> = surface.chars().collect();
    if chars.len() < 4 {
        return false;
    }
    let mut hira_count = 0usize;
    let mut kata_count = 0usize;
    let mut has_loan_marker = false;
    for &c in &chars {
        if is_hiragana(c) {
            hira_count += 1;
        } else if is_katakana(c) {
            kata_count += 1;
            if matches!(
                c,
                'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ヮ' | 'ヴ'
            ) {
                has_loan_marker = true;
            }
        } else if c == LONG_VOWEL_MARK {
            has_loan_marker = true;
        } else {
            return false;
        }
    }
    if hira_count == 0 || kata_count < 2 || !has_loan_marker {
        return false;
    }
    // Pattern 1: single non-prefix hiragana + >=3 consecutive katakana/ー loanword
    // characters (optionally followed by trailing hiragana particles such as `が`/`を`/`に`),
    // e.g. `れビュワー`, `れビュワーが` (while 2-char words like `これ` have `is_hiragana(chars[1])`).
    let first = chars[0];
    if is_hiragana(first) && !matches!(first, 'お' | 'ご' | 'ど') {
        let kata_run = chars[1..]
            .iter()
            .take_while(|&&c| is_katakana(c) || c == LONG_VOWEL_MARK)
            .count();
        if kata_run >= 3 && chars[1 + kata_run..].iter().all(|&c| is_hiragana(c)) {
            return true;
        }
    }
    // Pattern 2: >=2 katakana/ー head + non-`い` hiragana + trailing `ー`
    // (`レビュわー`, `インタビューわー`), excluding colloquial elongated inflections
    // such as `エモいー` or `コピーするー`.
    chars.last() == Some(&LONG_VOWEL_MARK)
        && chars.len() >= 4
        && is_hiragana(chars[chars.len() - 2])
        && chars[chars.len() - 2] != 'い'
        && (is_katakana(chars[chars.len() - 3]) || chars[chars.len() - 3] == LONG_VOWEL_MARK)
        && (is_katakana(chars[0]) || chars[0] == LONG_VOWEL_MARK)
        && (is_katakana(chars[1]) || chars[1] == LONG_VOWEL_MARK)
}

/// True when `surface` has the shape of a compact content word / compound /
/// proper name eligible for dynamic `NodeKind::Personal` lattice injection and
/// OOV LM-veto exemption, rather than a multi-word inflected Japanese bunsetsu
/// or clause (such as `済んでいますか`, `確認しました`, `ポスターを`) or a shredded
/// Hiragana+Katakana loanword chimera (`れビュワー`, `レビュわー`).
pub(crate) fn is_eligible_personal_oov_surface(surface: &str) -> bool {
    if surface.is_empty()
        || is_emoji_surface(surface)
        || is_shredded_katakana_chimera_surface(surface)
    {
        return false;
    }
    let has_content_script = surface
        .chars()
        .any(|c| is_cjk_ideograph(c) || is_katakana(c) || c.is_ascii_alphanumeric());
    if !has_content_script {
        return false;
    }
    let trailing_hiragana = surface
        .chars()
        .rev()
        .take_while(|&c| is_hiragana(c))
        .count();
    if trailing_hiragana >= 3 {
        return false;
    }
    if trailing_hiragana > 0 {
        if let Some(last) = surface.chars().next_back() {
            if matches!(
                last,
                'は' | 'が'
                    | 'を'
                    | 'に'
                    | 'へ'
                    | 'で'
                    | 'と'
                    | 'も'
                    | 'の'
                    | 'か'
                    | 'よ'
                    | 'ね'
                    | 'た'
                    | 'だ'
            ) {
                return false;
            }
        }
        for tail in ["です", "ます", "ない", "てる", "でる", "てた", "でた"] {
            if surface.ends_with(tail) {
                return false;
            }
        }
    }
    true
}

/// Length-scaled lattice cost assigned to a dynamic `NodeKind::Personal` node.
pub(crate) fn personal_oov_cost_for_reading(reading: &str) -> i32 {
    let extra_chars = i32::try_from(reading.chars().count().saturating_sub(2)).unwrap_or(0);
    PERSONAL_OOV_COST.saturating_add(PERSONAL_OOV_COST_PER_EXTRA_CHAR.saturating_mul(extra_chars))
}

/// Breakdown of whole-sentence bias bonus into passive `B2` work context vs
/// explicit (`M3`/`M4`) and ephemeral signals, preserving `b2_passive + explicit_or_ephemeral == total`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentenceBonusBreakdown {
    pub total: i64,
    pub b2_passive: i64,
    pub explicit_or_ephemeral: i64,
}

/// Bounded cost bonus for an adapted `(reading, surface)` on a sentence path
/// whose segment boundaries differ from the baseline path. Keeps short
/// adapted readings from splitting longer compound words. Provisional.
pub const ADAPTATION_CROSS_BOUNDARY_BONUS: i64 = 1_400;

/// Base lattice-scale cost assigned to an out-of-base-dictionary
/// `EphemeralVocabulary` candidate before context/adaptation bonuses are
/// applied. Provisional.
pub const EPHEMERAL_CANDIDATE_COST: i64 = 4_500;

/// Maximum increase in right-neighbor dictionary connection cost
/// (`connection(cand_last.right, next.left) - connection(base_last.right, base_next.left)`)
/// tolerated on a non-final segment before uncontextualized work-context (`B2`),
/// session-adaptation (`M3`), or personal-unigram (`M4`) bonuses and overrides
/// are suppressed as a cross-POS morphosyntactic clash (for example, a noun
/// such as `下記` forced immediately before a bound compound verb such as
/// `終えてる` where Mozc connection cost jumps by `+5,800..+11,200`, whereas
/// compatible same-POS homophones stay well below `+2,500`). Provisional.
pub const RIGHT_CONN_CLASH_THRESHOLD: i64 = 3_000;

/// Longest context clause fed into a single surface-lattice pass.
const MAX_CONTEXT_CHUNK_CHARS: usize = 64;

/// Length bounds for katakana runs considered for ephemeral vocabulary.
const MIN_KATAKANA_RUN_CHARS: usize = 2;
const MAX_KATAKANA_RUN_CHARS: usize = 16;

/// Length bounds for out-of-dictionary kanji compounds considered for
/// ephemeral vocabulary.
const MIN_KANJI_COMPOUND_CHARS: usize = 2;
const MAX_KANJI_COMPOUND_CHARS: usize = 8;

/// Optional per-session M3/M4 features (contract sections 4.9–4.12).
/// Mirrors `SOH_FEATURE_*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SessionFeatures(u32);

impl SessionFeatures {
    /// All optional features disabled: stateless M2 baseline.
    pub const NONE: SessionFeatures = SessionFeatures(0);
    /// Use work context supplied via `Session::set_context` for ephemeral
    /// vocabulary generation and bounded ranking boosts.
    pub const WORK_CONTEXT: SessionFeatures = SessionFeatures(1);
    /// Remember explicit candidate choices in session memory only.
    pub const SESSION_ADAPTATION: SessionFeatures = SessionFeatures(2);
    /// Rerank top-K reading-constrained whole-sentence lattice paths with the
    /// local small language model attached via `Session::set_lm`.
    pub const LM_RERANK: SessionFeatures = SessionFeatures(4);
    /// Use the shared `PersonalLearner` attached via `Session::set_learner`
    /// to rank conversions and record explicit non-script-form choices (M4).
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

/// One out-of-base-dictionary `(reading, surface)` pair derived from the
/// active work context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EphemeralEntry {
    pub reading: String,
    pub surface: String,
}

mod bias;
#[cfg(test)]
mod tests;
mod work;

pub use bias::ConversionBias;
#[allow(unused_imports)]
pub(crate) use bias::{
    base_right_transitions, has_base_entry, has_lexical_base_entry_for_reading,
    is_in_vocab_composed_for_base_reading, is_single_char_particle, segment_reading_spans,
    BaseRightTransition,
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

    #[cfg(test)]
    pub(crate) fn preferred(&self, reading: &str) -> Option<&str> {
        self.entries
            .iter()
            .rev()
            .find(|(r, _)| r == reading)
            .map(|(_, s)| s.as_str())
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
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

    /// Appends ephemeral candidates matching `request.reading` when no
    /// `BaseVocabulary` candidate with the identical surface is already
    /// present in `out`.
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
            if already_base {
                continue;
            }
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

/// Extracts immediate preceding-paragraph text for local LM conditioning
/// (B3-Ctx): takes only the trailing paragraph after the last line/paragraph
/// break, removes control characters and leading whitespace (preserving
/// trailing particles/clauses right up to the cursor), and keeps at most the
/// trailing [`MAX_LM_LEFT_CONTEXT_CHARS`] Unicode scalar values.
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

/// Returns a trailing suffix of `text` bounded by both `max_bytes` and
/// `max_chars` on valid UTF-8 scalar boundaries.
pub(crate) fn trailing_suffix(text: &str, max_bytes: usize, max_chars: usize) -> &str {
    if text.len() <= max_bytes && text.chars().count() <= max_chars {
        return text;
    }
    let mut start = text.len();
    for (chars, (offset, _)) in text.char_indices().rev().enumerate() {
        let candidate_bytes = text.len() - offset;
        if candidate_bytes > max_bytes || chars >= max_chars {
            break;
        }
        start = offset;
    }
    &text[start..]
}

/// True for CJK ideographs (BMP, Compatibility, Extensions A–F) and the
/// ideographic iteration mark 々 (U+3005).
pub(crate) fn is_cjk_ideograph(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FFFF
    ) || c == '\u{3005}'
}

/// True when `surface` is a content word suitable for work-context boosting:
/// contains at least one kanji, or at least two katakana-word characters
/// starting with a katakana letter. Pure hiragana function words/particles,
/// single-character katakana, ASCII/digits, punctuation, and emoji are
/// excluded.
pub(crate) fn is_content_term(surface: &str) -> bool {
    if surface.is_empty() {
        return false;
    }
    if surface.chars().any(is_cjk_ideograph) {
        return true;
    }
    let mut chars = surface.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    is_katakana(first)
        && surface.chars().count() >= MIN_KATAKANA_RUN_CHARS
        && surface.chars().any(is_katakana)
}

/// Extracts the leading kanji stem of a conjugated `[kanji+][hiragana+]` word
/// (e.g. `"打つ"` -> `Some("打")`, `"打っ"` -> `Some("打")`,
/// `"損ね"` -> `Some("損")`, `"刷る"` -> `Some("刷")`).
///
/// Returns `None` for pure-kanji nouns (no trailing okurigana), pure hiragana,
/// katakana, or mixed words with non-hiragana after the leading kanji.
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
    let rest = &surface[split_at..];
    if rest.chars().all(is_hiragana) {
        Some(&surface[..split_at])
    } else {
        None
    }
}
