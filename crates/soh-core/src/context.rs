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

use std::collections::HashSet;
use std::ops::BitOr;

use crate::candidate::{
    Candidate, CandidateSource, SegmentRequest, SentencePath, Word, UNRANKED_COST,
};
use crate::dict::{IndexKind, View};
use crate::generate::MAX_READING_CHARS;
use crate::lattice::{Lattice, LatticeExtraWord, NodeKind, MAX_EXTRA_LATTICE_WORDS};
use crate::learner::{
    LearnerSnapshot, PersonalLearner, MAX_SEGMENT_BIAS, PERSONAL_OOV_COST, PERSONAL_PAIR_BONUS,
    PERSONAL_PAIR_CROSS_BOUNDARY_BONUS,
};
use crate::text::{
    has_hiragana, is_emoji_surface, is_hiragana, is_japanese_symbol, is_katakana, to_hiragana,
    LONG_VOWEL_MARK,
};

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

/// Extracted, deduplicated, bounded work context owned by one [`crate::Session`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkContext {
    scope_id: Option<u64>,
    /// Distinct content words (closest to the caret first), capped at
    /// [`MAX_CONTEXT_TERMS`].
    terms: Vec<String>,
    /// Distinct 2-kanji dictionary prefix/suffix sub-compounds extracted from
    /// 3–4-kanji pure-kanji `terms` (e.g. `"恒星"` from `"恒星時"`), used strictly
    /// for Stage-4 LM shortlist recall (`matching_context_terms`) without
    /// granting passive Stage-5/7 `B2` overrides.
    subterms: Vec<String>,
    /// Distinct leading-kanji verb/adjective stems from `[kanji+][hiragana+]`
    /// content words (closest to the caret first), capped at
    /// [`MAX_CONTEXT_TERMS`].
    stems: Vec<String>,
    /// Distinct out-of-base-dictionary terms with derivable readings (closest
    /// to the caret first), capped at [`MAX_EPHEMERAL_ENTRIES`].
    ephemeral: Vec<EphemeralEntry>,
    /// Stage-4-only Sino-Japanese readings derived from sibling 2-kanji
    /// compounds for 2-kanji `terms` whose constituent kanji lacks a standalone
    /// on-yomi entry (e.g. `"閏年"` -> `"じゅんねん"` from `"閏月[じゅんげつ]"` + `"年[ねん]"`).
    derived_oov: Vec<EphemeralEntry>,
    /// Immediate preceding-paragraph text right up to the cursor (bounded to
    /// [`MAX_LM_LEFT_CONTEXT_CHARS`], never crossing paragraph breaks) used to
    /// condition local LM reranking (B3-Ctx).
    lm_left_context: String,
}

impl WorkContext {
    pub(crate) fn clear(&mut self) {
        self.scope_id = None;
        self.terms.clear();
        self.subterms.clear();
        self.stems.clear();
        self.ephemeral.clear();
        self.derived_oov.clear();
        self.lm_left_context.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.terms.is_empty()
            && self.subterms.is_empty()
            && self.stems.is_empty()
            && self.ephemeral.is_empty()
            && self.derived_oov.is_empty()
            && self.lm_left_context.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn lm_left_context(&self) -> Option<&str> {
        (!self.lm_left_context.is_empty()).then_some(self.lm_left_context.as_str())
    }

    #[cfg(test)]
    pub(crate) fn scope_id(&self) -> Option<u64> {
        self.scope_id
    }

    /// Extracts bounded content terms, verb/adjective stems, ephemeral
    /// vocabulary entries, and immediate preceding-paragraph LM left context
    /// from a UTF-8 work-context snapshot.
    ///
    /// Empty text yields an empty context. Overlong text is truncated to a
    /// bounded trailing suffix (closest to the caret) on UTF-8 scalar
    /// boundaries. Duplicate occurrences in the same snapshot count once.
    pub(crate) fn extract(view: View<'_>, scope_id: u64, text: &str) -> WorkContext {
        if text.is_empty() {
            return WorkContext::default();
        }
        let suffix = trailing_suffix(text, MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS);
        let lm_left_context = extract_lm_left_context(suffix);
        let chunks = split_chunks(suffix);
        if chunks.is_empty() && lm_left_context.is_empty() {
            return WorkContext::default();
        }

        let mut terms: Vec<String> = Vec::new();
        let mut term_set: HashSet<String> = HashSet::new();
        let mut subterms: Vec<String> = Vec::new();
        let mut subterm_set: HashSet<String> = HashSet::new();
        let mut stems: Vec<String> = Vec::new();
        let mut stem_set: HashSet<String> = HashSet::new();
        let mut ephemeral: Vec<EphemeralEntry> = Vec::new();
        let mut ephemeral_set: HashSet<(String, String)> = HashSet::new();
        let mut derived_oov: Vec<EphemeralEntry> = Vec::new();
        let mut derived_oov_set: HashSet<(String, String)> = HashSet::new();

        fn push_bounded(
            list: &mut Vec<String>,
            seen: &mut HashSet<String>,
            cap: usize,
            value: &str,
        ) {
            if list.len() < cap && !seen.contains(value) {
                let owned = value.to_owned();
                seen.insert(owned.clone());
                list.push(owned);
            }
        }

        // Process chunks from the end (closest to the caret) so any cap keeps
        // the most local context terms and ephemeral words.
        for chunk in chunks.into_iter().rev() {
            // Collect maximal katakana runs and short OOV kanji compounds first so
            // surface-lattice segmentation of unbroken OOV katakana compounds
            // (`"ニンジャエントランス"` -> `"ニンジャ" + "エントランス"`) never injects
            // internal katakana sub-fragments as standalone passive `B2` terms.
            let mut runs: Vec<(RunKind, &str)> = Vec::new();
            collect_ephemeral_runs(chunk, &mut runs);

            let mut extracted_words: Vec<String> = Vec::new();
            extract_known_words(view, chunk, &mut extracted_words);
            for word in extracted_words.into_iter().rev() {
                let is_shredded_katakana_subrun = word.chars().all(is_katakana_continuation)
                    && !runs
                        .iter()
                        .any(|&(k, r)| k == RunKind::Katakana && r == word);
                if is_content_term(&word) && !is_shredded_katakana_subrun {
                    push_bounded(&mut terms, &mut term_set, MAX_CONTEXT_TERMS, &word);
                    // Extract 2-kanji dictionary prefix/suffix sub-compounds from
                    // 3–6-kanji pure-kanji words (e.g. `"恒星時"` -> `"恒星"`,
                    // `"太陽系外惑星"` -> `"太陽"`, `"惑星"`) for symmetric Stage-4 LM
                    // shortlist anchoring (`"恒星日"`).
                    let k_chars: Vec<(usize, char)> = word.char_indices().collect();
                    if (3..=6).contains(&k_chars.len())
                        && k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch))
                    {
                        let p2_end = k_chars[2].0;
                        let prefix2 = &word[..p2_end];
                        if !term_set.contains(prefix2)
                            && view.find(IndexKind::Surface, prefix2).is_some()
                        {
                            push_bounded(
                                &mut subterms,
                                &mut subterm_set,
                                MAX_CONTEXT_TERMS,
                                prefix2,
                            );
                        }
                        let s2_start = k_chars[k_chars.len() - 2].0;
                        let suffix2 = &word[s2_start..];
                        if suffix2 != prefix2
                            && !term_set.contains(suffix2)
                            && view.find(IndexKind::Surface, suffix2).is_some()
                        {
                            push_bounded(
                                &mut subterms,
                                &mut subterm_set,
                                MAX_CONTEXT_TERMS,
                                suffix2,
                            );
                        }
                    }
                }
                if let Some(stem) = extract_kanji_stem(&word) {
                    push_bounded(&mut stems, &mut stem_set, MAX_CONTEXT_TERMS, stem);
                }
            }

            // Extract katakana runs and short OOV kanji compounds (right to left).
            for (kind, run) in runs.into_iter().rev() {
                match kind {
                    RunKind::Katakana => {
                        push_bounded(&mut terms, &mut term_set, MAX_CONTEXT_TERMS, run);
                        let reading = to_hiragana(run);
                        if has_hiragana(&reading)
                            && reading.chars().count() <= MAX_READING_CHARS
                            && !has_base_entry(view, &reading, run)
                            && ephemeral.len() < MAX_EPHEMERAL_ENTRIES
                            && ephemeral_set.insert((reading.clone(), run.to_owned()))
                        {
                            ephemeral.push(EphemeralEntry {
                                reading,
                                surface: run.to_owned(),
                            });
                        }
                    }
                    RunKind::Kanji => {
                        if view.find(IndexKind::Surface, run).is_some() {
                            continue;
                        }
                        let readings = derive_top_readings(view, run, 3, 2_400);
                        if let Some(reading) = readings.first().cloned() {
                            if has_hiragana(&reading)
                                && reading.chars().count() <= MAX_READING_CHARS
                                && !has_base_entry(view, &reading, run)
                            {
                                push_bounded(&mut terms, &mut term_set, MAX_CONTEXT_TERMS, run);
                                let k_chars: Vec<(usize, char)> = run.char_indices().collect();
                                if (3..=6).contains(&k_chars.len())
                                    && k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch))
                                {
                                    let prefix2 = &run[..k_chars[2].0];
                                    if !term_set.contains(prefix2)
                                        && view.find(IndexKind::Surface, prefix2).is_some()
                                    {
                                        push_bounded(
                                            &mut subterms,
                                            &mut subterm_set,
                                            MAX_CONTEXT_TERMS,
                                            prefix2,
                                        );
                                    }
                                    let suffix2 = &run[k_chars[k_chars.len() - 2].0..];
                                    if suffix2 != prefix2
                                        && !term_set.contains(suffix2)
                                        && view.find(IndexKind::Surface, suffix2).is_some()
                                    {
                                        push_bounded(
                                            &mut subterms,
                                            &mut subterm_set,
                                            MAX_CONTEXT_TERMS,
                                            suffix2,
                                        );
                                    }
                                }
                                if ephemeral.len() < MAX_EPHEMERAL_ENTRIES
                                    && ephemeral_set.insert((reading.clone(), run.to_owned()))
                                {
                                    ephemeral.push(EphemeralEntry {
                                        reading,
                                        surface: run.to_owned(),
                                    });
                                }
                                for alt_r in readings.into_iter().skip(1) {
                                    if derived_oov.len() < MAX_EPHEMERAL_ENTRIES
                                        && has_hiragana(&alt_r)
                                        && alt_r.chars().count() <= MAX_READING_CHARS
                                        && !has_base_entry(view, &alt_r, run)
                                        && derived_oov_set.insert((alt_r.clone(), run.to_owned()))
                                    {
                                        derived_oov.push(EphemeralEntry {
                                            reading: alt_r,
                                            surface: run.to_owned(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if terms.len() >= MAX_CONTEXT_TERMS
                && stems.len() >= MAX_CONTEXT_TERMS
                && ephemeral.len() >= MAX_EPHEMERAL_ENTRIES
            {
                break;
            }
        }

        subterms.retain(|s| !term_set.contains(s));

        for term_w in terms.iter().chain(subterms.iter()) {
            if derived_oov.len() >= MAX_EPHEMERAL_ENTRIES {
                break;
            }
            for r in derive_sibling_compound_readings(view, term_w) {
                if derived_oov.len() >= MAX_EPHEMERAL_ENTRIES {
                    break;
                }
                if !has_base_entry(view, &r, term_w)
                    && derived_oov_set.insert((r.clone(), term_w.clone()))
                {
                    derived_oov.push(EphemeralEntry {
                        reading: r,
                        surface: term_w.clone(),
                    });
                }
            }
        }

        WorkContext {
            scope_id: Some(scope_id),
            terms,
            subterms,
            stems,
            ephemeral,
            derived_oov,
            lm_left_context,
        }
    }
}

/// Bounded in-memory LRU table of explicit `(reading, surface)` choices owned
/// by one [`crate::Session`]. Never persisted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdaptationTable {
    /// Oldest entry at index 0, most recently recorded entry at the back.
    entries: Vec<(String, String)>,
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

/// Immutable snapshot of active work-context, session-adaptation, and
/// personal-learning signals captured at conversion start. Stored in
/// [`crate::ConversionPlan`] so an open conversion stays frozen even if
/// session context, adaptation, personal learning, or feature flags change
/// while converting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversionBias {
    terms: Vec<String>,
    subterms: Vec<String>,
    stems: Vec<String>,
    ephemeral: Vec<EphemeralEntry>,
    derived_oov: Vec<EphemeralEntry>,
    lm_left_context: String,
    adaptations: Vec<(String, String)>,
    learner: Option<LearnerSnapshot>,
}

impl ConversionBias {
    /// Captures the active session signals for a new conversion over
    /// `reading_text`. Returns `None` when all active bias sources have no
    /// applicable data, allowing the engine to run the exact stateless M2
    /// baseline path with zero overhead.
    ///
    /// When `WORK_CONTEXT` is enabled and the host supplied no surrounding
    /// text (`context.is_empty()`), `recent_committed` is used strictly as a
    /// fallback `lm_left_context` for left-context-conditioned LM reranking
    /// (B3-Ctx) and is never exposed to `B2` term/stem/ephemeral extraction.
    pub(crate) fn from_session(
        features: SessionFeatures,
        context: &WorkContext,
        recent_committed: &str,
        adaptation: &AdaptationTable,
        learner: Option<&PersonalLearner>,
        reading_text: &str,
    ) -> Option<ConversionBias> {
        let use_context = features.work_context() && !context.is_empty();
        let lm_left_context = if features.work_context() {
            if !context.is_empty() {
                context.lm_left_context().unwrap_or("").to_owned()
            } else {
                recent_committed.to_owned()
            }
        } else {
            String::new()
        };
        let use_adaptation = features.session_adaptation() && !adaptation.is_empty();
        let learner_snap = if features.personal_learning() {
            learner.and_then(|l| l.snapshot_for(reading_text))
        } else {
            None
        };
        if !use_context && lm_left_context.is_empty() && !use_adaptation && learner_snap.is_none() {
            return None;
        }
        Some(ConversionBias {
            terms: if use_context {
                context.terms.clone()
            } else {
                Vec::new()
            },
            subterms: if use_context {
                context.subterms.clone()
            } else {
                Vec::new()
            },
            stems: if use_context {
                context.stems.clone()
            } else {
                Vec::new()
            },
            ephemeral: if use_context {
                context.ephemeral.clone()
            } else {
                Vec::new()
            },
            derived_oov: if use_context {
                context.derived_oov.clone()
            } else {
                Vec::new()
            },
            lm_left_context,
            adaptations: if use_adaptation {
                adaptation.entries.clone()
            } else {
                Vec::new()
            },
            learner: learner_snap,
        })
    }

    pub(crate) fn has_context(&self) -> bool {
        !self.terms.is_empty()
            || !self.subterms.is_empty()
            || !self.stems.is_empty()
            || !self.ephemeral.is_empty()
            || !self.derived_oov.is_empty()
    }

    /// True when this bias carries any lattice/candidate bonus or ephemeral
    /// vocabulary signal beyond passive `lm_left_context`.
    pub(crate) fn has_ranking_bias(&self) -> bool {
        self.has_context()
            || !self.adaptations.is_empty()
            || self.learner.as_ref().is_some_and(|l| !l.is_empty())
    }

    pub(crate) fn lm_left_context(&self) -> Option<&str> {
        (!self.lm_left_context.is_empty()).then_some(self.lm_left_context.as_str())
    }

    /// Returns a copy of this bias with `appended` glued onto the end of
    /// `lm_left_context` (bounded to [`MAX_LM_LEFT_CONTEXT_CHARS`]) when
    /// left-context LM conditioning is active.
    pub(crate) fn with_appended_lm_left_context(&self, appended: &str) -> ConversionBias {
        let mut cloned = self.clone();
        if !appended.is_empty() {
            cloned.lm_left_context.push_str(appended);
            cloned.lm_left_context = extract_lm_left_context(&cloned.lm_left_context);
        }
        cloned
    }

    /// Creates a passive bias carrying only an in-conversion LM left-context
    /// prefix (`has_ranking_bias() == false`).
    pub(crate) fn from_lm_left_context(prefix: &str) -> Option<ConversionBias> {
        let lm_left_context = extract_lm_left_context(prefix);
        (!lm_left_context.is_empty()).then_some(ConversionBias {
            terms: Vec::new(),
            subterms: Vec::new(),
            stems: Vec::new(),
            ephemeral: Vec::new(),
            derived_oov: Vec::new(),
            lm_left_context,
            adaptations: Vec::new(),
            learner: None,
        })
    }

    pub(crate) fn ephemeral_entries(&self) -> &[EphemeralEntry] {
        &self.ephemeral
    }

    pub(crate) fn ephemeral_for(&self, reading: &str) -> Option<&EphemeralEntry> {
        self.ephemeral.iter().find(|e| e.reading == reading)
    }

    pub(crate) fn is_ephemeral(&self, reading: &str, surface: &str) -> bool {
        self.ephemeral
            .iter()
            .any(|e| e.reading == reading && e.surface == surface)
    }

    /// Collects bounded, deduplicated out-of-base-dictionary `(reading, surface)`
    /// entries from active M3 session adaptation and M4 personal learning whose
    /// `reading` actually occurs inside `text` (or equals `text` when
    /// `exact_only` is true).
    ///
    /// Filtering against `text` before checking the base dictionary and before
    /// enforcing [`MAX_EXTRA_LATTICE_WORDS`] guarantees that unrelated session
    /// adaptations can never crowd out matching persisted M4 OOV entries.
    /// Strictly excludes single-character readings, overlong clauses, emoji,
    /// inflected multi-word bunsetsu surfaces, and entries already present as
    /// exact `(reading, surface)` words in the base dictionary.
    pub(crate) fn personal_oov_words<'a>(
        &'a self,
        view: View<'_>,
        text: &str,
        exact_only: bool,
    ) -> Vec<LatticeExtraWord<'a>> {
        self.personal_oov_words_for(view, text, None, exact_only)
    }

    pub(crate) fn personal_oov_words_for<'a>(
        &'a self,
        view: View<'_>,
        text: &str,
        prev_surface: Option<&str>,
        exact_only: bool,
    ) -> Vec<LatticeExtraWord<'a>> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<LatticeExtraWord<'a>> = Vec::new();
        let mut push_if_oov = |reading: &'a str, surface: &'a str| {
            if out.len() >= MAX_EXTRA_LATTICE_WORDS {
                return;
            }
            let r_chars = reading.chars().count();
            if !(2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
                || !is_eligible_personal_oov_surface(surface)
                || (exact_only && reading != text)
                || (!exact_only && !text.contains(reading))
                || has_base_entry(view, reading, surface)
                || is_in_vocab_composed_for_base_reading(view, reading, surface)
            {
                return;
            }
            if out
                .iter()
                .any(|existing| existing.reading == reading && existing.surface == surface)
            {
                return;
            }
            out.push(LatticeExtraWord {
                reading,
                surface,
                cost: personal_oov_cost_for_reading(reading),
            });
        };

        for (reading, surface) in self.adaptations.iter().rev() {
            push_if_oov(reading, surface);
        }
        if let Some(learner) = &self.learner {
            for (reading, entry) in learner.unigrams() {
                push_if_oov(reading, &entry.surface);
            }
            for (pair_prev, reading, entry) in learner.pairs() {
                let pair_eligible = if exact_only {
                    prev_surface == Some(pair_prev.as_str())
                } else {
                    // Context pairs only apply to 2nd+ segments, so require a
                    // non-empty prefix before `reading` in whole-sentence mode.
                    text.len() > reading.len() && text.rfind(reading).is_some_and(|pos| pos > 0)
                };
                if pair_eligible {
                    push_if_oov(reading, &entry.surface);
                }
            }
        }
        out
    }

    /// Like [`ConversionBias::personal_oov_words`], also appending matching
    /// out-of-base-dictionary `WorkContext` ephemeral entries when a local LM is
    /// active so OOV domain/proper nouns followed by particles (`〇〇は`, `〇〇の`)
    /// can be segmented and vetted in whole-sentence LM scoring.
    pub(crate) fn extra_lattice_words_for_lm<'a>(
        &'a self,
        view: View<'_>,
        text: &str,
    ) -> Vec<LatticeExtraWord<'a>> {
        let mut out = self.personal_oov_words(view, text, false);
        if text.is_empty() {
            return out;
        }
        for e in &self.ephemeral {
            if out.len() >= MAX_EXTRA_LATTICE_WORDS {
                break;
            }
            let r_chars = e.reading.chars().count();
            if !(2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
                || !is_eligible_personal_oov_surface(&e.surface)
                || !text.contains(&e.reading)
                || has_base_entry(view, &e.reading, &e.surface)
                || out
                    .iter()
                    .any(|x| x.reading == e.reading && x.surface == e.surface)
            {
                continue;
            }
            out.push(LatticeExtraWord {
                reading: &e.reading,
                surface: &e.surface,
                cost: EPHEMERAL_CANDIDATE_COST as i32,
            });
        }
        for e in &self.derived_oov {
            if out.len() >= MAX_EXTRA_LATTICE_WORDS {
                break;
            }
            let r_chars = e.reading.chars().count();
            if !(2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
                || !is_eligible_personal_oov_surface(&e.surface)
                || !text.contains(&e.reading)
                || has_base_entry(view, &e.reading, &e.surface)
                || out
                    .iter()
                    .any(|x| x.reading == e.reading && x.surface == e.surface)
            {
                continue;
            }
            out.push(LatticeExtraWord {
                reading: &e.reading,
                surface: &e.surface,
                cost: personal_oov_cost_for_reading(&e.reading),
            });
        }
        out
    }

    /// Collects `(full_reading, sub_words)` from active `WorkContext` terms
    /// (including multi-morpheme compounds decomposed via the surface lattice)
    /// and ephemeral entries whose `full_reading` (`>= 2` chars) occurs inside
    /// `reading_text`.
    pub(crate) fn matching_context_terms(
        &self,
        view: View<'_>,
        reading_text: &str,
    ) -> Vec<(String, Vec<(String, String)>)> {
        if reading_text.is_empty() {
            return Vec::new();
        }
        let specials = *view.specials();
        let mut out: Vec<(String, Vec<(String, String)>)> = Vec::new();
        let mut push_unique = |full_r: String, sub_words: Vec<(String, String)>| {
            if full_r.chars().count() >= 2
                && !sub_words.is_empty()
                && reading_text.contains(&full_r)
                && !out.iter().any(|(er, ew)| er == &full_r && ew == &sub_words)
            {
                out.push((full_r, sub_words));
            }
        };
        let mut emit_surface_term = |term_surf: &str, allow_multi_decomp: bool| {
            let mut found_single = false;
            if let Some(s_key) = view.find(IndexKind::Surface, term_surf) {
                view.for_each_entry(IndexKind::Surface, s_key, &mut |entry| {
                    found_single = true;
                    let r = view.entry_reading(entry);
                    push_unique(r.to_owned(), vec![(r.to_owned(), term_surf.to_owned())]);
                });
            }
            if !found_single && allow_multi_decomp && term_surf.chars().count() >= 2 {
                let surf_lat = Lattice::build(view, term_surf, IndexKind::Surface);
                let fwd = surf_lat.forward(Some(specials.bos_right));
                if let Some(best) = surf_lat.best_path(&fwd, Some(specials.eos_left)) {
                    if (2..=4).contains(&best.len()) {
                        let mut subs = Vec::with_capacity(best.len());
                        let mut all_dict = true;
                        for nid in best {
                            match surf_lat.node(nid).map(|n| n.kind) {
                                Some(NodeKind::Entry(eid)) => {
                                    subs.push((
                                        view.entry_reading(eid).to_owned(),
                                        view.entry_surface(eid).to_owned(),
                                    ));
                                }
                                _ => {
                                    all_dict = false;
                                    break;
                                }
                            }
                        }
                        if all_dict {
                            let full_r: String = subs.iter().map(|(r, _)| r.as_str()).collect();
                            push_unique(full_r, subs);
                        }
                    }
                }
            }
        };
        for term_surf in &self.terms {
            emit_surface_term(term_surf, true);
        }
        for sub_surf in &self.subterms {
            emit_surface_term(sub_surf, false);
        }
        for e in &self.ephemeral {
            push_unique(
                e.reading.clone(),
                vec![(e.reading.clone(), e.surface.clone())],
            );
        }
        for e in &self.derived_oov {
            push_unique(
                e.reading.clone(),
                vec![(e.reading.clone(), e.surface.clone())],
            );
        }
        out
    }

    /// True when `cand_path` introduces at least one exact `WorkContext` term
    /// (single-word or contiguous multi-word compound) or ephemeral surface not
    /// already present in `base_path`.
    pub(crate) fn path_introduces_exact_context_term(
        &self,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if cand_path.words.iter().any(|cw| {
            let is_synth_derived =
                !cw.from_dictionary && self.is_derived_oov_only(&cw.reading, &cw.surface);
            !is_synth_derived
                && (self.has_exact_term(&cw.surface) || self.is_ephemeral(&cw.reading, &cw.surface))
                && !base_path.words.iter().any(|bw| bw.surface == cw.surface)
        }) {
            return true;
        }
        if cand_path.words.len() >= 2 && !self.terms.is_empty() {
            let base_full = base_path.surface();
            for a in 0..cand_path.words.len() {
                let mut acc = String::new();
                for (offset, w) in cand_path.words[a..cand_path.words.len().min(a + 4)]
                    .iter()
                    .enumerate()
                {
                    if !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface) {
                        break;
                    }
                    acc.push_str(&w.surface);
                    if offset > 0 && self.has_exact_term(&acc) && !base_full.contains(&acc) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// True when `cand_path` introduces at least one symmetric 2-kanji
    /// sub-compound anchor with `WorkContext` (either a 2-kanji `subterm` /
    /// sibling `derived_oov` extracted from a 3–6-kanji context compound, or a
    /// 3–5-kanji dictionary compound whose 2-kanji head/tail matches an active
    /// 2-kanji `WorkContext` term/subterm, e.g. `"恒星"` <-> `"恒星日"`) not
    /// already present in `base_path`, used strictly for Stage-4 LM shortlist
    /// admission (zero passive Stage-5/7 `B2` bonus).
    pub(crate) fn path_introduces_context_subterm(
        &self,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if self.terms.is_empty() && self.subterms.is_empty() && self.derived_oov.is_empty() {
            return false;
        }
        let base_full = base_path.surface();
        let matches_2kanji_anchor = |stem2: &str| -> bool {
            !base_full.contains(stem2)
                && (self.terms.iter().any(|t| t == stem2)
                    || self.subterms.iter().any(|st| st == stem2))
        };
        if cand_path.words.iter().any(|cw| {
            if base_full.contains(&cw.surface) {
                return false;
            }
            if self.subterms.iter().any(|st| st == &cw.surface)
                || self
                    .derived_oov
                    .iter()
                    .any(|e| e.reading == cw.reading && e.surface == cw.surface)
            {
                return true;
            }
            if cw.from_dictionary {
                let k_chars: Vec<(usize, char)> = cw.surface.char_indices().collect();
                if (3..=5).contains(&k_chars.len())
                    && k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch))
                {
                    let prefix2 = &cw.surface[..k_chars[2].0];
                    let suffix2 = &cw.surface[k_chars[k_chars.len() - 2].0..];
                    if matches_2kanji_anchor(prefix2)
                        || (suffix2 != prefix2 && matches_2kanji_anchor(suffix2))
                    {
                        return true;
                    }
                }
            }
            false
        }) {
            return true;
        }
        if cand_path.words.len() >= 2 && !self.subterms.is_empty() {
            for pair in cand_path.words.windows(2) {
                let acc = format!("{}{}", pair[0].surface, pair[1].surface);
                if self.subterms.iter().any(|st| st == &acc) && !base_full.contains(&acc) {
                    return true;
                }
            }
        }
        false
    }

    /// True when `(reading, surface)` is a learned out-of-base-dictionary content
    /// word preferred in `prev_surface` context by M3 session adaptation or M4
    /// personal learning.
    pub(crate) fn is_personal_oov_for(
        &self,
        view: View<'_>,
        prev_surface: Option<&str>,
        reading: &str,
        surface: &str,
    ) -> bool {
        let r_chars = reading.chars().count();
        if !(2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
            || !is_eligible_personal_oov_surface(surface)
            || has_base_entry(view, reading, surface)
            || is_in_vocab_composed_for_base_reading(view, reading, surface)
        {
            return false;
        }
        if self.adapted_surface(reading) == Some(surface) {
            return true;
        }
        self.learner.as_ref().is_some_and(|l| {
            l.preferred_for(prev_surface, reading)
                .is_some_and(|(preferred, _)| preferred == surface)
        })
    }

    /// Appends learned out-of-base-dictionary candidates matching
    /// `request.reading` when not already listed as `BaseVocabulary`.
    pub(crate) fn generate_personal_oov_candidates(
        &self,
        view: View<'_>,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        out: &mut Vec<Candidate>,
    ) {
        if request.reading.chars().count() < 2 {
            return;
        }
        let extras = self.personal_oov_words_for(view, request.reading, prev_surface, true);
        if extras.is_empty() {
            return;
        }
        let unknown = view.specials().unknown_kana;
        let lc = request
            .left_context
            .map_or(0, |l| i64::from(view.connection(l, unknown.left)));
        let rc = request
            .right_context
            .map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        for extra in extras {
            if extra.reading != request.reading {
                continue;
            }
            let already_base = out
                .iter()
                .any(|c| c.source == CandidateSource::BaseVocabulary && c.surface == extra.surface);
            if already_base {
                continue;
            }
            let cost = lc.saturating_add(i64::from(extra.cost)).saturating_add(rc);
            let words = if request.with_words {
                vec![Word {
                    reading: request.reading.to_owned(),
                    surface: extra.surface.to_owned(),
                    left: unknown.left,
                    right: unknown.right,
                    cost: extra.cost,
                    from_dictionary: false,
                }]
            } else {
                Vec::new()
            };
            out.push(Candidate {
                surface: extra.surface.to_owned(),
                source: CandidateSource::Composed,
                cost,
                inner_boundaries: 0,
                words,
            });
        }
    }

    /// True when `cand_path` differs from `base_path` on at least one segment
    /// promoted by an ephemeral OOV entry, a learned M3/M4 OOV entry (not
    /// splitting a longer base dictionary word), or an explicit `M4`
    /// `(prev_surface, reading) -> surface` context pair. Such promotions carry
    /// explicit out-of-vocabulary or pairwise context evidence and must not be
    /// vetoed by the uncontextualized-bias LM sanity guard.
    pub(crate) fn path_has_contextualized_override(
        &self,
        view: View<'_>,
        reading: &str,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if self.ephemeral.is_empty()
            && self.adaptations.is_empty()
            && self.learner.as_ref().is_none_or(|l| l.is_empty())
        {
            return false;
        }
        let mut base_segments: Vec<(usize, usize, String)> =
            Vec::with_capacity(base_path.segments.len());
        let mut byte_pos = 0usize;
        for seg in &base_path.segments {
            let start = byte_pos;
            let mut surf = String::new();
            if let Some(words) = base_path.words.get(seg.clone()) {
                for w in words {
                    byte_pos = byte_pos.saturating_add(w.reading.len());
                    surf.push_str(&w.surface);
                }
            }
            base_segments.push((start, byte_pos.min(reading.len()), surf));
        }

        let mut cand_pos = 0usize;
        let mut prev_surface = String::new();
        let mut surface = String::new();
        for (seg_idx, seg) in cand_path.segments.iter().enumerate() {
            let start = cand_pos;
            surface.clear();
            if let Some(words) = cand_path.words.get(seg.clone()) {
                for w in words {
                    cand_pos = cand_pos.saturating_add(w.reading.len());
                    surface.push_str(&w.surface);
                }
            }
            let end = cand_pos.min(reading.len());
            let seg_reading = reading.get(start..end).unwrap_or("");
            let matches_base = base_segments
                .iter()
                .any(|(bs, be, bsurf)| *bs == start && *be == end && bsurf == &surface);
            if !matches_base {
                let prev =
                    (seg_idx > 0 && !prev_surface.is_empty()).then_some(prev_surface.as_str());
                if self.is_ephemeral(seg_reading, &surface) {
                    return true;
                }
                let seg_breaks = breaks_single_base_word(reading, base_path, start, end);
                if !seg_breaks && self.is_personal_oov_for(view, prev, seg_reading, &surface) {
                    return true;
                }
                if let Some(words) = cand_path.words.get(seg.clone()) {
                    if !seg_breaks && words.len() >= 2 {
                        let head = &words[0];
                        let head_end = start.saturating_add(head.reading.len()).min(end);
                        if self.is_personal_oov_for(view, prev, &head.reading, &head.surface)
                            && !splits_single_base_word(reading, base_path, start, head_end)
                        {
                            return true;
                        }
                    }
                }
                if let Some(prev) = prev {
                    if let Some(learner) = &self.learner {
                        if learner.pair_entry(prev, seg_reading).is_some_and(|pair| {
                            pair.surface == surface
                                && !is_shredded_katakana_chimera_surface(&pair.surface)
                        }) {
                            return true;
                        }
                    }
                }
            }
            prev_surface.clear();
            prev_surface.push_str(&surface);
        }
        false
    }

    pub(crate) fn adapted_surface(&self, reading: &str) -> Option<&str> {
        self.adaptations
            .iter()
            .rev()
            .find(|(r, s)| r == reading && !is_shredded_katakana_chimera_surface(s))
            .map(|(_, s)| s.as_str())
    }

    /// Returns `(surface, max_bonus, is_pair)` for personal learning, where
    /// `is_pair` is true when matched from an explicit `(prev_surface, reading)`
    /// pair rather than a standalone unigram.
    pub(crate) fn personal_preferred(
        &self,
        prev_surface: Option<&str>,
        seg_reading: &str,
    ) -> Option<(&str, i64, bool)> {
        let snap = self.learner.as_ref()?;
        let (surface, max_bonus) = snap.preferred_for(prev_surface, seg_reading)?;
        if is_shredded_katakana_chimera_surface(surface) {
            return None;
        }
        let is_pair = prev_surface
            .and_then(|prev| snap.pair_entry(prev, seg_reading))
            .is_some();
        Some((surface, max_bonus, is_pair))
    }

    fn has_exact_term(&self, surface: &str) -> bool {
        self.terms.iter().any(|term| term == surface)
    }

    fn is_derived_oov_only(&self, reading: &str, surface: &str) -> bool {
        !self.is_ephemeral(reading, surface)
            && self
                .derived_oov
                .iter()
                .any(|e| e.reading == reading && e.surface == surface)
    }

    fn matches_stem(&self, surface: &str) -> bool {
        if self.stems.is_empty() {
            return false;
        }
        extract_kanji_stem(surface).is_some_and(|stem| self.stems.iter().any(|s| s == stem))
    }

    /// Bounded bonus for one segment (higher reduces effective cost), capped
    /// at [`MAX_SEGMENT_BIAS`].
    ///
    /// Both whole-reading sentence selection and single-segment candidate
    /// ranking use this exact formula so `plan` and `list` always agree.
    pub(crate) fn segment_bonus(
        &self,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        words: &[Word],
        same_boundaries: bool,
    ) -> i64 {
        self.segment_bonus_with_guard(
            prev_surface,
            seg_reading,
            seg_surface,
            words,
            same_boundaries,
            false,
            false,
            &[],
        )
    }

    /// Like [`ConversionBias::segment_bonus`], suppressing uncontextualized
    /// `B2` exact/word/stem, `M3` session adaptation, and `M4` unigram bonuses
    /// when `right_clash` flags a severe morphosyntactic transition clash with
    /// the following segment, and suppressing passive `B2` work-context bonuses
    /// when `word_breaks_base` indicates the candidate splits a single
    /// `from_dictionary` base word (while preserving `B2` ephemeral vocabulary
    /// and `M4` explicit `(prev_surface, reading)` pair learning).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn segment_bonus_with_guard(
        &self,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        words: &[Word],
        same_boundaries: bool,
        right_clash: bool,
        seg_breaks_base_word: bool,
        word_breaks_base: &[bool],
    ) -> i64 {
        self.segment_bonus_breakdown_with_guard(
            prev_surface,
            seg_reading,
            seg_surface,
            words,
            same_boundaries,
            right_clash,
            seg_breaks_base_word,
            word_breaks_base,
        )
        .total
    }

    #[allow(clippy::too_many_arguments)]
    fn segment_bonus_breakdown_with_guard(
        &self,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        words: &[Word],
        same_boundaries: bool,
        right_clash: bool,
        seg_breaks_base_word: bool,
        word_breaks_base: &[bool],
    ) -> SentenceBonusBreakdown {
        if is_emoji_surface(seg_surface) || is_shredded_katakana_chimera_surface(seg_surface) {
            return SentenceBonusBreakdown::default();
        }
        let mut b2_passive = 0i64;
        let mut explicit_or_ephemeral = 0i64;
        let seg_is_ephemeral = self
            .ephemeral
            .iter()
            .any(|e| e.reading == seg_reading && e.surface == seg_surface);
        let word_is_ephemeral = !words.is_empty()
            && words
                .iter()
                .any(|w| self.is_ephemeral(&w.reading, &w.surface));
        let is_ephemeral = seg_is_ephemeral || word_is_ephemeral;

        if self.has_context() && (!right_clash || is_ephemeral) {
            let seg_has_derived_oov_only = !is_ephemeral
                && (words.iter().any(|w| {
                    !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface)
                }) || (words.is_empty() && self.is_derived_oov_only(seg_reading, seg_surface)));
            let allow_exact = is_ephemeral || !seg_breaks_base_word;
            let seg_is_passive_aux_kanji = !is_ephemeral
                && (is_closed_class_aux_kanji_surface(seg_reading, seg_surface)
                    || (!words.is_empty()
                        && is_closed_class_aux_kanji_surface(
                            &words[0].reading,
                            &words[0].surface,
                        )
                        && words[1..].iter().all(|w| w.surface == w.reading)));
            let multi_word_exact = words.len() >= 2
                && (0..words.len()).any(|a| {
                    let mut acc = String::new();
                    for (offset, w) in words[a..words.len().min(a + 4)].iter().enumerate() {
                        let b = a + offset;
                        let breaks = seg_breaks_base_word
                            || word_breaks_base.get(b).copied().unwrap_or(false);
                        let is_synth_derived =
                            !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface);
                        if (!is_ephemeral && breaks) || is_synth_derived {
                            break;
                        }
                        acc.push_str(&w.surface);
                        if offset > 0 && self.has_exact_term(&acc) {
                            return true;
                        }
                    }
                    false
                });
            let ctx_bonus = if seg_has_derived_oov_only {
                0
            } else if allow_exact
                && same_boundaries
                && !seg_is_passive_aux_kanji
                && (seg_is_ephemeral || self.has_exact_term(seg_surface))
            {
                CONTEXT_EXACT_SEGMENT_BONUS
            } else if word_is_ephemeral
                || multi_word_exact
                || (!words.is_empty()
                    && words.iter().enumerate().any(|(idx, w)| {
                        let breaks = seg_breaks_base_word
                            || word_breaks_base.get(idx).copied().unwrap_or(false);
                        let word_is_passive_aux = !is_ephemeral
                            && is_closed_class_aux_kanji_surface(&w.reading, &w.surface);
                        let is_synth_derived =
                            !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface);
                        !is_synth_derived
                            && (is_ephemeral || (!breaks && !word_is_passive_aux))
                            && (self.has_exact_term(&w.surface) || self.matches_stem(&w.surface))
                    }))
                || (words.is_empty()
                    && allow_exact
                    && !seg_is_passive_aux_kanji
                    && (self.has_exact_term(seg_surface) || self.matches_stem(seg_surface)))
            {
                CONTEXT_WORD_BONUS
            } else {
                0
            };
            if is_ephemeral {
                explicit_or_ephemeral = explicit_or_ephemeral.saturating_add(ctx_bonus);
            } else {
                b2_passive = b2_passive.saturating_add(ctx_bonus);
            }
        }

        let adapted = self.adapted_surface(seg_reading);
        if !right_clash && !seg_breaks_base_word {
            if let Some(preferred) = adapted {
                if preferred == seg_surface {
                    let adapt_bonus = if same_boundaries {
                        ADAPTATION_BONUS
                    } else {
                        ADAPTATION_CROSS_BOUNDARY_BONUS
                    };
                    explicit_or_ephemeral = explicit_or_ephemeral.saturating_add(adapt_bonus);
                }
            }
        }

        if let Some(learner) = &self.learner {
            if !learner.is_empty() {
                let personal_bonus = if right_clash || seg_breaks_base_word {
                    prev_surface
                        .and_then(|prev| learner.pair_entry(prev, seg_reading))
                        .filter(|pair| pair.surface == seg_surface)
                        .map_or(0, |_| {
                            if same_boundaries {
                                PERSONAL_PAIR_BONUS
                            } else {
                                PERSONAL_PAIR_CROSS_BOUNDARY_BONUS
                            }
                        })
                } else {
                    learner.segment_bonus(
                        prev_surface,
                        seg_reading,
                        seg_surface,
                        same_boundaries,
                        adapted.is_some(),
                    )
                };
                explicit_or_ephemeral = explicit_or_ephemeral.saturating_add(personal_bonus);
            }
        }

        let total = b2_passive
            .saturating_add(explicit_or_ephemeral)
            .min(MAX_SEGMENT_BIAS);
        let clamped_explicit = explicit_or_ephemeral.min(MAX_SEGMENT_BIAS);
        let clamped_b2 = total.saturating_sub(clamped_explicit).max(0);
        SentenceBonusBreakdown {
            total,
            b2_passive: clamped_b2,
            explicit_or_ephemeral: clamped_explicit,
        }
    }

    /// Total bounded bonus across all segments of `path`, broken down into
    /// passive `B2` work context vs explicit (`M3`/`M4`)/ephemeral bonuses.
    pub(crate) fn sentence_bonus_breakdown(
        &self,
        view: View<'_>,
        reading: &str,
        base_path: &SentencePath,
        path: &SentencePath,
        base_spans: &[(usize, usize)],
        base_transitions: &[BaseRightTransition],
    ) -> SentenceBonusBreakdown {
        let mut total = 0i64;
        let mut total_b2 = 0i64;
        let mut total_explicit = 0i64;
        let mut byte_pos = 0usize;
        let mut prev_surface = String::new();
        let mut surface = String::new();
        let mut word_breaks: Vec<bool> = Vec::new();
        for (seg_idx, seg) in path.segments.iter().enumerate() {
            let seg_words = path.words.get(seg.clone()).unwrap_or(&[]);
            let start = byte_pos;
            surface.clear();
            word_breaks.clear();
            for word in seg_words {
                let w_start = byte_pos;
                byte_pos = byte_pos.saturating_add(word.reading.len());
                let w_end = byte_pos.min(reading.len());
                word_breaks.push(breaks_single_base_word(reading, base_path, w_start, w_end));
                surface.push_str(&word.surface);
            }
            let end = byte_pos.min(reading.len());
            let seg_reading = reading.get(start..end).unwrap_or("");
            let seg_breaks_base = breaks_single_base_word(reading, base_path, start, end);
            let prev = (seg_idx > 0 && !prev_surface.is_empty()).then_some(prev_surface.as_str());
            let same_boundaries = base_spans.contains(&(start, end))
                || (!seg_breaks_base
                    && self.is_personal_oov_for(view, prev, seg_reading, &surface));
            let right_clash = if seg_idx + 1 < path.segments.len() {
                let cand_last = seg_words.last();
                let cand_next = path.words.get(path.segments[seg_idx + 1].start);
                let base_tx = base_transitions.iter().find(|t| t.end_byte == end);
                let particle_clash = is_single_char_particle(seg_reading)
                    && surface != seg_reading
                    && base_tx.is_some_and(|tx| tx.base_is_single_particle);
                let conn_clash = match (cand_last, cand_next, base_tx) {
                    (Some(last), Some(next), Some(tx)) => {
                        let to_base_next = i64::from(view.connection(last.right, tx.next_left));
                        let to_cand_next = i64::from(view.connection(last.right, next.left));
                        to_base_next.saturating_sub(tx.base_conn) > RIGHT_CONN_CLASH_THRESHOLD
                            || to_cand_next.saturating_sub(tx.base_conn)
                                > RIGHT_CONN_CLASH_THRESHOLD
                    }
                    _ => false,
                };
                particle_clash || conn_clash
            } else {
                false
            };
            let mut seg_bd = self.segment_bonus_breakdown_with_guard(
                prev,
                seg_reading,
                &surface,
                seg_words,
                same_boundaries,
                right_clash,
                seg_breaks_base,
                &word_breaks,
            );
            // When a learned OOV noun heads a Japanese bunsetsu followed by
            // attached particles/auxiliaries (`未達 + か`, `未達 + です`,
            // `ELSOUL + です`), `seg_reading` includes the suffix while the
            // learned key is `seg_words[0]`. Rewarding the head OOV word
            // equally prevents a spurious split (`未達 | 禍`, `未達 | デス`)
            // from stealing the bare-segment bonus over the natural bunsetsu,
            // while refusing to reward segments that slice across a base word.
            if !seg_breaks_base && seg_words.len() >= 2 {
                let head = &seg_words[0];
                let head_end = start.saturating_add(head.reading.len()).min(end);
                if self.is_personal_oov_for(view, prev, &head.reading, &head.surface) {
                    let head_splits = splits_single_base_word(reading, base_path, start, head_end);
                    let head_same = base_spans.contains(&(start, head_end)) || !head_splits;
                    let head_bd = self.segment_bonus_breakdown_with_guard(
                        prev,
                        &head.reading,
                        &head.surface,
                        &seg_words[..1],
                        head_same,
                        right_clash,
                        head_splits,
                        &[head_splits],
                    );
                    if head_bd.total > seg_bd.total {
                        seg_bd = head_bd;
                    }
                }
            }
            total = total.saturating_add(seg_bd.total);
            total_b2 = total_b2.saturating_add(seg_bd.b2_passive);
            total_explicit = total_explicit.saturating_add(seg_bd.explicit_or_ephemeral);
            prev_surface.clear();
            prev_surface.push_str(&surface);
        }
        SentenceBonusBreakdown {
            total,
            b2_passive: total_b2,
            explicit_or_ephemeral: total_explicit,
        }
    }

    /// Per-candidate bounded bonuses for one segment's candidate list.
    /// Script-form candidates always receive `0`.
    pub(crate) fn candidate_bonuses(
        &self,
        view: View<'_>,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        candidates: &[Candidate],
    ) -> Vec<i64> {
        let min_boundaries = candidates
            .iter()
            .filter(|c| !c.source.is_script_form() && c.cost != UNRANKED_COST)
            .map(|c| c.inner_boundaries)
            .min()
            .unwrap_or(0);

        let eos_left = view.specials().eos_left;
        let base_right_guard = request
            .right_context
            .filter(|&right_id| right_id != eos_left)
            .and_then(|right_id| {
                let sentence = request.sentence?;
                let path = sentence.paths.get(sentence.chosen)?;
                let seg = path.segments.get(sentence.segment)?;
                let base_last = path.words.get(seg.end.checked_sub(1)?)?;
                let base_is_single_particle = is_single_char_particle(request.reading)
                    && seg.len() == 1
                    && base_last.reading == request.reading
                    && base_last.surface == request.reading;
                Some((
                    right_id,
                    i64::from(view.connection(base_last.right, right_id)),
                    base_is_single_particle,
                ))
            });

        candidates
            .iter()
            .map(|c| {
                if c.source.is_script_form() || c.cost == UNRANKED_COST {
                    0
                } else {
                    let same_boundaries = c.inner_boundaries <= min_boundaries;
                    let right_clash = base_right_guard.is_some_and(
                        |(right_id, base_rc, base_is_single_particle)| {
                            let particle_clash =
                                base_is_single_particle && c.surface != request.reading;
                            let conn_clash = c.words.last().is_some_and(|cand_last| {
                                let cand_rc = i64::from(view.connection(cand_last.right, right_id));
                                cand_rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD
                            });
                            particle_clash || conn_clash
                        },
                    );
                    let breaks_single = min_boundaries == 0 && c.inner_boundaries > 0;
                    self.segment_bonus_with_guard(
                        prev_surface,
                        request.reading,
                        &c.surface,
                        &c.words,
                        same_boundaries,
                        right_clash,
                        breaks_single,
                        &[],
                    )
                }
            })
            .collect()
    }
}

/// True when `(reading, surface)` is a closed-class Japanese auxiliary verb or
/// formal noun written in standard hiragana (`ある`, `いる`, `こと`, `もの`,
/// `ため`, `できる`, `ない`, `もらう`) inflated into heavy kanji (`有る`, `居る`,
/// `事`, `物`, `為`, `出来る`, `無い`, `貰う`).
///
/// Passive `B2` work-context term/stem matches (e.g. stem `有` extracted from
/// `有効`/`共有` or `事` in surrounding prose) must not force these hiragana
/// functional words into kanji, whereas explicit user selections in `M3`
/// session adaptation and `M4` personal learning remain unaffected.
fn is_closed_class_aux_kanji_surface(reading: &str, surface: &str) -> bool {
    matches!(
        (reading, surface),
        ("ある", "有る")
            | ("あった", "有った")
            | ("あって", "有って")
            | ("いる", "居る")
            | ("いた", "居た")
            | ("いて", "居て")
            | ("こと", "事")
            | ("もの", "物")
            | ("ため", "為")
            | ("できる", "出来る")
            | ("できた", "出来た")
            | ("ない", "無い")
            | ("もらう", "貰う")
            | ("もらって", "貰って")
    )
}

/// True when `reading` is a single-character Japanese case/binding particle
/// whose non-final hiragana occurrence should not be overridden by
/// uncontextualized `B2`, `M3`, or `M4`-unigram content-noun bonuses (e.g.
/// `と -> 都` turning `とおもってるの？` into `都思ってるの？`).
pub(crate) fn is_single_char_particle(reading: &str) -> bool {
    matches!(
        reading,
        "は" | "が" | "を" | "に" | "へ" | "で" | "と" | "も" | "の"
    )
}

/// Right-neighbor dictionary transition at a non-final word end on the
/// baseline path (`paths[base_chosen]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BaseRightTransition {
    end_byte: usize,
    next_left: u16,
    base_conn: i64,
    base_is_single_particle: bool,
}

/// Collects every inter-word right-neighbor transition along `base_path`
/// keyed by the reading byte offset at the end of the left word.
pub(crate) fn base_right_transitions(
    view: View<'_>,
    reading: &str,
    base_path: &SentencePath,
) -> Vec<BaseRightTransition> {
    let mut transitions = Vec::with_capacity(base_path.words.len().saturating_sub(1));
    let mut byte_pos = 0usize;
    for pair in base_path.words.windows(2) {
        let [before, after] = pair else {
            continue;
        };
        byte_pos = byte_pos
            .saturating_add(before.reading.len())
            .min(reading.len());
        transitions.push(BaseRightTransition {
            end_byte: byte_pos,
            next_left: after.left,
            base_conn: i64::from(view.connection(before.right, after.left)),
            base_is_single_particle: before.surface == before.reading
                && is_single_char_particle(&before.reading),
        });
    }
    transitions
}

/// Computes the byte-offset reading spans of every segment in `path`.
pub(crate) fn segment_reading_spans(reading: &str, path: &SentencePath) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(path.segments.len());
    let mut byte_pos = 0usize;
    for seg in &path.segments {
        let start = byte_pos;
        if let Some(words) = path.words.get(seg.clone()) {
            for word in words {
                byte_pos = byte_pos.saturating_add(word.reading.len());
            }
        }
        spans.push((start, byte_pos.min(reading.len())));
    }
    spans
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

fn is_chunk_separator(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || matches!(
            c,
            '\u{2028}'
                | '\u{2029}'
                | '『'
                | '』'
                | '【'
                | '】'
                | '〔'
                | '〕'
                | '〈'
                | '〉'
                | '《'
                | '》'
                | '…'
                | '—'
                | '―'
                | '　'
        )
        || (c.is_ascii_punctuation())
        || (is_japanese_symbol(c) && c != LONG_VOWEL_MARK)
}

/// Splits `text` into bounded natural clauses of at most
/// [`MAX_CONTEXT_CHUNK_CHARS`] scalar values each.
fn split_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start: Option<usize> = None;
    let mut char_count = 0usize;

    for (offset, c) in text.char_indices() {
        if is_chunk_separator(c) {
            if let Some(s) = start.take() {
                if s < offset {
                    chunks.push(&text[s..offset]);
                }
            }
            char_count = 0;
            continue;
        }
        if start.is_none() {
            start = Some(offset);
            char_count = 1;
        } else if char_count >= MAX_CONTEXT_CHUNK_CHARS {
            if let Some(s) = start {
                chunks.push(&text[s..offset]);
            }
            start = Some(offset);
            char_count = 1;
        } else {
            char_count += 1;
        }
    }
    if let Some(s) = start {
        if s < text.len() {
            chunks.push(&text[s..]);
        }
    }
    chunks
}

/// Segments `chunk` into known dictionary surfaces using the surface lattice,
/// falling back to greedy longest-prefix surface matching if the chunk
/// contains an out-of-dictionary ideograph that prevents a full lattice path.
fn extract_known_words(view: View<'_>, chunk: &str, out: &mut Vec<String>) {
    let specials = *view.specials();
    let lattice = Lattice::build(view, chunk, IndexKind::Surface);
    let forward = lattice.forward(Some(specials.bos_right));
    if let Some(path) = lattice.best_path(&forward, Some(specials.eos_left)) {
        for &index in &path {
            if let Some(node) = lattice.node(index) {
                if matches!(node.kind, NodeKind::Entry(_)) {
                    let surf = lattice.covered(node);
                    if !surf.is_empty() {
                        out.push(surf.to_owned());
                    }
                }
            }
        }
        return;
    }

    // Fallback when an OOV kanji broke the full-clause Viterbi path: walk
    // greedily left-to-right taking the longest dictionary surface at each
    // position so all surrounding known words are still captured.
    let mut offset = 0usize;
    while offset < chunk.len() {
        let tail = &chunk[offset..];
        let mut best_bytes = 0usize;
        view.walk_prefixes(IndexKind::Surface, tail, &mut |_chars, key| {
            let key_len = view.key(IndexKind::Surface, key).len();
            if key_len > best_bytes {
                best_bytes = key_len;
            }
        });
        if best_bytes > 0 {
            if let Some(matched) = tail.get(..best_bytes) {
                out.push(matched.to_owned());
                offset += best_bytes;
                continue;
            }
        }
        let step = tail.chars().next().map_or(1, char::len_utf8);
        offset += step;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunKind {
    Katakana,
    Kanji,
}

fn is_katakana_continuation(c: char) -> bool {
    is_katakana(c) || c == LONG_VOWEL_MARK || matches!(c, '\u{30FD}' | '\u{30FE}')
}

/// Collects maximal katakana runs (`2..=16` chars starting with a katakana
/// letter) and short kanji runs (`2..=8` chars) in `chunk`.
fn collect_ephemeral_runs<'a>(chunk: &'a str, out: &mut Vec<(RunKind, &'a str)>) {
    let mut iter = chunk.char_indices().peekable();
    while let Some((start, c)) = iter.next() {
        if is_katakana(c) {
            let mut end = start + c.len_utf8();
            let mut len = 1usize;
            while let Some(&(next_off, next_c)) = iter.peek() {
                if is_katakana_continuation(next_c) {
                    end = next_off + next_c.len_utf8();
                    len += 1;
                    iter.next();
                } else {
                    break;
                }
            }
            if (MIN_KATAKANA_RUN_CHARS..=MAX_KATAKANA_RUN_CHARS).contains(&len) {
                out.push((RunKind::Katakana, &chunk[start..end]));
            }
        } else if is_cjk_ideograph(c) {
            let mut end = start + c.len_utf8();
            let mut len = 1usize;
            while let Some(&(next_off, next_c)) = iter.peek() {
                if is_cjk_ideograph(next_c) {
                    end = next_off + next_c.len_utf8();
                    len += 1;
                    iter.next();
                } else {
                    break;
                }
            }
            if (MIN_KANJI_COMPOUND_CHARS..=MAX_KANJI_COMPOUND_CHARS).contains(&len) {
                out.push((RunKind::Kanji, &chunk[start..end]));
            }
        }
    }
}

/// True when byte span `start..end` cuts across the interior of any single
/// `from_dictionary` word on `base_path` (either `w_start < start < w_end` or
/// `w_start < end < w_end`), meaning this span breaks apart a contiguous base
/// dictionary word (for example splitting `非効率` [6..21] into `この日` [0..9]
/// + `効率` [9..21]).
fn breaks_single_base_word(
    reading: &str,
    base_path: &SentencePath,
    start: usize,
    end: usize,
) -> bool {
    let mut byte_pos = 0usize;
    for w in &base_path.words {
        let w_start = byte_pos;
        byte_pos = byte_pos.saturating_add(w.reading.len()).min(reading.len());
        let w_end = byte_pos;
        if w.from_dictionary
            && ((w_start < start && start < w_end) || (w_start < end && end < w_end))
        {
            return true;
        }
    }
    false
}

/// True when byte span `start..end` lies strictly inside one single
/// `from_dictionary` word of `base_path` (for example, `みたつ` inside
/// `みなみたつみ -> 南巽` or `もくひょうみたつ -> 目標未達`), so a learned OOV
/// entry must not receive a full same-boundary bonus to split a real longer
/// base dictionary word.
fn splits_single_base_word(
    reading: &str,
    base_path: &SentencePath,
    start: usize,
    end: usize,
) -> bool {
    let mut byte_pos = 0usize;
    for w in &base_path.words {
        let w_start = byte_pos;
        byte_pos = byte_pos.saturating_add(w.reading.len()).min(reading.len());
        let w_end = byte_pos;
        if w.from_dictionary && w_start <= start && end <= w_end && (w_start < start || end < w_end)
        {
            return true;
        }
    }
    false
}

pub(crate) fn has_base_entry(view: View<'_>, reading: &str, surface: &str) -> bool {
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return false;
    };
    let mut found = false;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if !found && view.entry_surface(entry) == surface {
            found = true;
        }
    });
    found
}

/// Raw dictionary word-cost ceiling separating normal lexical entries (`<= 23_500`)
/// from `symbol.tsv` / emoji entries (`>= 30_000`).
const LEXICAL_BASE_ENTRY_COST_CEILING: i32 = 30_000;

/// True when `reading` already has at least one lexical (non-emoji, non-symbol)
/// single-word `BaseVocabulary` entry in `view`.
pub(crate) fn has_lexical_base_entry_for_reading(view: View<'_>, reading: &str) -> bool {
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return false;
    };
    let mut found = false;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if found {
            return;
        }
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        if class.cost < LEXICAL_BASE_ENTRY_COST_CEILING
            && !is_emoji_surface(view.entry_surface(entry))
        {
            found = true;
        }
    });
    found
}

/// True when `(reading, surface)` is NOT a true out-of-vocabulary word, but an
/// in-vocabulary multi-morpheme `Composed` segmentation (`2+` existing
/// dictionary entries) of a `reading` that already has a lexical single-word
/// `BaseVocabulary` entry (for example `けんきゅうろんぶん -> 研究論分` or
/// `ろんぶん -> 論分` / `ロン分`). Such surfaces remain normal `Composed`
/// candidates in the lattice rather than synthetic `NodeKind::Personal` OOV
/// nodes, and remain subject to `Soh-LM` sanity vetoes.
pub(crate) fn is_in_vocab_composed_for_base_reading(
    view: View<'_>,
    reading: &str,
    surface: &str,
) -> bool {
    has_lexical_base_entry_for_reading(view, reading)
        && crate::ranking::is_decomposable_in_dictionary(view, surface, reading)
}

fn derive_top_readings(view: View<'_>, text: &str, max_k: usize, margin: i64) -> Vec<String> {
    let specials = *view.specials();
    let lattice = Lattice::build(view, text, IndexKind::Surface);
    let forward = lattice.forward(Some(specials.bos_right));
    let mut out: Vec<String> = Vec::new();
    let mut visited = 0usize;
    lattice.next_best(
        &forward,
        Some(specials.eos_left),
        Some(margin),
        &mut |_c, path| {
            visited += 1;
            let mut reading = String::new();
            for node in path.iter().filter_map(|&index| lattice.node(index)) {
                lattice.write_output(node, &mut reading);
            }
            if !reading.is_empty() && !out.iter().any(|r| r == &reading) {
                out.push(reading);
            }
            out.len() < max_k && visited < 16
        },
    );
    out
}

/// Derives Sino-Japanese readings for a 2-kanji compound `[c0, c1]` when `c0`
/// has an on-yomi attested only inside sibling 2-kanji dictionary compounds
/// `[c0, d]` (e.g. `"閏年"` -> `"じゅんねん"` from `"閏月[じゅんげつ]"` + `"年[ねん]"`).
fn derive_sibling_compound_readings(view: View<'_>, word: &str) -> Vec<String> {
    let k_chars: Vec<(usize, char)> = word.char_indices().collect();
    if k_chars.len() != 2 || !k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch)) {
        return Vec::new();
    }
    let c0_s = &word[..k_chars[1].0];
    let c1_s = &word[k_chars[1].0..];
    let (Some(k0), Some(k1)) = (
        view.find(IndexKind::Surface, c0_s),
        view.find(IndexKind::Surface, c1_s),
    ) else {
        return Vec::new();
    };
    let mut standalone_r0: Vec<String> = Vec::new();
    view.for_each_entry(IndexKind::Surface, k0, &mut |e0| {
        let r = view.entry_reading(e0);
        if !r.is_empty() && !standalone_r0.iter().any(|x| x == r) {
            standalone_r0.push(r.to_owned());
        }
    });
    let mut r1_scored: Vec<(i32, String)> = Vec::new();
    view.for_each_entry(IndexKind::Surface, k1, &mut |e1| {
        let r = view.entry_reading(e1);
        let rc = r.chars().count();
        if (1..=3).contains(&rc) && r.chars().all(is_hiragana) {
            let c = view.entry_class(e1).map_or(10_000, |cls| cls.cost);
            if let Some(existing) = r1_scored.iter_mut().find(|(_, er)| er == r) {
                if c < existing.0 {
                    existing.0 = c;
                }
            } else {
                r1_scored.push((c, r.to_owned()));
            }
        }
    });
    if r1_scored.is_empty() {
        return Vec::new();
    }
    r1_scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let min_r1_cost = r1_scored[0].0;
    let total_keys = view.key_count(IndexKind::Surface);
    let mut sibling_r0: Vec<String> = Vec::new();
    for k in k0.saturating_add(1)..k0.saturating_add(64).min(total_keys) {
        let sk = view.key(IndexKind::Surface, k);
        if !sk.starts_with(c0_s) {
            break;
        }
        let d_s = &sk[c0_s.len()..];
        if d_s.chars().count() != 1 || !d_s.chars().all(is_cjk_ideograph) {
            continue;
        }
        let Some(kd) = view.find(IndexKind::Surface, d_s) else {
            continue;
        };
        let mut rds: Vec<String> = Vec::new();
        view.for_each_entry(IndexKind::Surface, kd, &mut |ed| {
            let rd = view.entry_reading(ed);
            let rdc = rd.chars().count();
            if (1..=3).contains(&rdc) && rd.chars().all(is_hiragana) && !rds.iter().any(|x| x == rd)
            {
                rds.push(rd.to_owned());
            }
        });
        if rds.is_empty() {
            continue;
        }
        view.for_each_entry(IndexKind::Surface, k, &mut |esk| {
            let r_sk = view.entry_reading(esk);
            for rd in &rds {
                if let Some(pref) = r_sk.strip_suffix(rd.as_str()) {
                    let pc = pref.chars().count();
                    if (1..=3).contains(&pc)
                        && pref.chars().all(is_hiragana)
                        && !standalone_r0.iter().any(|x| x == pref)
                        && !sibling_r0.iter().any(|x| x == pref)
                    {
                        sibling_r0.push(pref.to_owned());
                    }
                }
            }
        });
        if sibling_r0.len() >= 4 {
            break;
        }
    }
    let mut out = Vec::new();
    for r0 in &sibling_r0 {
        for &(r1_cost, ref r1) in &r1_scored {
            let full = format!("{r0}{r1}");
            let sino_suffix_ok =
                looks_like_sino_on_yomi(r1) && r1_cost <= min_r1_cost.saturating_add(1_200);
            if (2..=6).contains(&full.chars().count())
                && !out.iter().any(|x| x == &full)
                && (view.find(IndexKind::Reading, &full).is_some() || sino_suffix_ok)
            {
                out.push(full);
                if out.len() >= 12 {
                    return out;
                }
            }
        }
    }
    out
}

/// True when `r` has canonical 1–2 mora Sino-Japanese (`音読み`) phonological
/// shape (1 mora, or 2 moras ending in `ん/う/い/つ/ち/く`, or `-き` after an
/// *i*-/*e*-row first mora such as `てき`/`しき`/`えき`), rejecting native
/// `訓読み` stems such as `"とし"` (`年`) and `"つき"` (`月`).
fn looks_like_sino_on_yomi(r: &str) -> bool {
    if r.is_empty() || !r.chars().all(is_hiragana) {
        return false;
    }
    let moras = r
        .chars()
        .filter(|c| !matches!(c, 'ゃ' | 'ゅ' | 'ょ' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'))
        .count();
    match moras {
        1 => true,
        2 => match r.chars().last() {
            Some('ん' | 'う' | 'い' | 'つ' | 'ち' | 'く') => true,
            Some('き') => r.chars().next().is_some_and(|first| {
                matches!(
                    first,
                    'い' | 'き'
                        | 'ぎ'
                        | 'し'
                        | 'じ'
                        | 'ち'
                        | 'ぢ'
                        | 'に'
                        | 'ひ'
                        | 'び'
                        | 'ぴ'
                        | 'み'
                        | 'り'
                        | 'え'
                        | 'け'
                        | 'げ'
                        | 'せ'
                        | 'ぜ'
                        | 'て'
                        | 'で'
                        | 'ね'
                        | 'へ'
                        | 'べ'
                        | 'ぺ'
                        | 'め'
                        | 'れ'
                )
            }),
            _ => false,
        },
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::Dictionary;

    #[test]
    fn session_features_validates_bits() {
        assert_eq!(SessionFeatures::from_bits(0), Some(SessionFeatures::NONE));
        assert_eq!(
            SessionFeatures::from_bits(1),
            Some(SessionFeatures::WORK_CONTEXT)
        );
        assert_eq!(
            SessionFeatures::from_bits(2),
            Some(SessionFeatures::SESSION_ADAPTATION)
        );
        assert_eq!(
            SessionFeatures::from_bits(4),
            Some(SessionFeatures::LM_RERANK)
        );
        assert_eq!(
            SessionFeatures::from_bits(8),
            Some(SessionFeatures::PERSONAL_LEARNING)
        );
        assert_eq!(
            SessionFeatures::from_bits(3),
            Some(SessionFeatures::WORK_CONTEXT | SessionFeatures::SESSION_ADAPTATION)
        );
        assert_eq!(SessionFeatures::from_bits(15), Some(SessionFeatures::ALL));
        for unknown in [16, 17, 32, 0x8000_0000, u32::MAX] {
            assert_eq!(SessionFeatures::from_bits(unknown), None, "{unknown:#x}");
        }
        assert!(!SessionFeatures::NONE.work_context());
        assert!(!SessionFeatures::NONE.session_adaptation());
        assert!(!SessionFeatures::NONE.lm_rerank());
        assert!(!SessionFeatures::NONE.personal_learning());
        assert!(SessionFeatures::WORK_CONTEXT.work_context());
        assert!(!SessionFeatures::WORK_CONTEXT.session_adaptation());
        assert!(!SessionFeatures::WORK_CONTEXT.lm_rerank());
        assert!(!SessionFeatures::WORK_CONTEXT.personal_learning());
        assert!(SessionFeatures::SESSION_ADAPTATION.session_adaptation());
        assert!(!SessionFeatures::SESSION_ADAPTATION.work_context());
        assert!(!SessionFeatures::SESSION_ADAPTATION.lm_rerank());
        assert!(!SessionFeatures::SESSION_ADAPTATION.personal_learning());
        assert!(SessionFeatures::LM_RERANK.lm_rerank());
        assert!(!SessionFeatures::LM_RERANK.work_context());
        assert!(!SessionFeatures::LM_RERANK.session_adaptation());
        assert!(!SessionFeatures::LM_RERANK.personal_learning());
        assert!(SessionFeatures::PERSONAL_LEARNING.personal_learning());
        assert!(!SessionFeatures::PERSONAL_LEARNING.work_context());
        assert!(!SessionFeatures::PERSONAL_LEARNING.session_adaptation());
        assert!(!SessionFeatures::PERSONAL_LEARNING.lm_rerank());
        assert!(SessionFeatures::ALL.work_context());
        assert!(SessionFeatures::ALL.session_adaptation());
        assert!(SessionFeatures::ALL.lm_rerank());
        assert!(SessionFeatures::ALL.personal_learning());
    }

    #[test]
    fn trailing_suffix_truncates_on_utf8_boundaries() {
        assert_eq!(trailing_suffix("", 10, 10), "");
        assert_eq!(trailing_suffix("あいう", 9, 3), "あいう");
        // Byte bound tighter than char bound: 3 bytes per char -> keep last 1 char.
        assert_eq!(trailing_suffix("あいう", 5, 10), "う");
        assert_eq!(trailing_suffix("あいう", 6, 10), "いう");
        // Char bound tighter than byte bound.
        assert_eq!(trailing_suffix("abcdef", 100, 3), "def");
        // 4-byte emoji: 1024 emojis = 4096 bytes.
        let emojis = "🍣".repeat(1500);
        let cut = trailing_suffix(&emojis, MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS);
        assert_eq!(cut.len(), MAX_CONTEXT_BYTES);
        assert_eq!(cut.chars().count(), MAX_CONTEXT_CHARS);
        // 4-byte emoji with tight byte limit never splits a scalar.
        assert_eq!(trailing_suffix("🍣🔥🎉", 7, 10), "🎉");
        assert_eq!(trailing_suffix("🍣🔥🎉", 8, 10), "🔥🎉");
    }

    #[test]
    fn content_term_and_kanji_stem_filters_exclude_function_words() {
        for excluded in [
            "", "は", "が", "を", "に", "の", "て", "で", "する", "いる", "ソ", "ー", "Mac", "123",
            "🍣",
        ] {
            assert!(!is_content_term(excluded), "{excluded:?} must be excluded");
        }
        for included in [
            "漢字",
            "打つ",
            "刷る",
            "損ね",
            "ソウ",
            "ポスター",
            "キー",
            "ソフラボ",
        ] {
            assert!(is_content_term(included), "{included:?} should be included");
        }

        assert_eq!(extract_kanji_stem("打つ"), Some("打"));
        assert_eq!(extract_kanji_stem("打っ"), Some("打"));
        assert_eq!(extract_kanji_stem("損ね"), Some("損"));
        assert_eq!(extract_kanji_stem("刷る"), Some("刷"));
        assert_eq!(extract_kanji_stem("新しい"), Some("新"));
        assert_eq!(extract_kanji_stem("気持ち"), Some("気持"));
        assert_eq!(extract_kanji_stem("日本語"), None);
        assert_eq!(extract_kanji_stem("する"), None);
        assert_eq!(extract_kanji_stem("ポスター"), None);
        assert_eq!(extract_kanji_stem("打ち込む"), None);
    }

    #[test]
    fn work_context_deduplicates_and_respects_caps() {
        let dict = Dictionary::builtin();
        let view = dict.view();
        let repeated = "ポスターを刷る。".repeat(20);
        let ctx = WorkContext::extract(view, 7, &repeated);
        assert_eq!(ctx.scope_id(), Some(7));
        assert_eq!(ctx.terms.iter().filter(|t| *t == "刷る").count(), 1);
        assert_eq!(ctx.terms.iter().filter(|t| *t == "ポスター").count(), 1);
        assert!(!ctx.terms.iter().any(|t| t == "を"));
        assert_eq!(ctx.stems.iter().filter(|s| *s == "刷").count(), 1);

        // Distinct katakana OOV terms exceed MAX_EPHEMERAL_ENTRIES; closest
        // to the caret are retained and bounded by the cap.
        let mut many = String::new();
        for i in 0..50u32 {
            let a = char::from_u32('ア' as u32 + (i % 20)).unwrap();
            let b = char::from_u32('カ' as u32 + (i / 20)).unwrap();
            many.push(a);
            many.push(b);
            many.push('ン');
            many.push(' ');
        }
        let capped = WorkContext::extract(view, 9, &many);
        assert_eq!(capped.ephemeral.len(), MAX_EPHEMERAL_ENTRIES);
        assert!(capped.terms.len() <= MAX_CONTEXT_TERMS);
        // The very last term (closest to the caret) must be kept first.
        let last_a = char::from_u32('ア' as u32 + (49 % 20)).unwrap();
        let last_b = char::from_u32('カ' as u32 + (49 / 20)).unwrap();
        let last_surf = format!("{last_a}{last_b}ン");
        assert_eq!(capped.ephemeral[0].surface, last_surf);
    }

    #[test]
    fn work_context_extracts_oov_katakana_and_kanji_compounds_on_builtin() {
        let dict = Dictionary::builtin();
        let view = dict.view();
        // On built-in dictionary, ソウ and ソフラボ are OOV katakana;
        // 漢字屋 is NOT in builtin while 漢字/家 or 医者漢字 -> test with built-in kanji:
        // Builtin has 漢字(かんじ) and 日本(にほん) -> 漢字日本 is an OOV compound!
        let ctx = WorkContext::extract(view, 1, "新しいIMEのソウとソフラボと漢字日本を開発");
        assert!(
            ctx.ephemeral
                .iter()
                .any(|e| e.reading == "そう" && e.surface == "ソウ"),
            "ephemeral={:?}",
            ctx.ephemeral
        );
        assert!(
            ctx.ephemeral
                .iter()
                .any(|e| e.reading == "そふらぼ" && e.surface == "ソフラボ"),
            "ephemeral={:?}",
            ctx.ephemeral
        );
        assert!(
            ctx.ephemeral
                .iter()
                .any(|e| e.reading == "かんじにほん" && e.surface == "漢字日本"),
            "ephemeral={:?}",
            ctx.ephemeral
        );
    }

    #[test]
    fn adaptation_table_overwrites_and_evicts_lru() {
        let mut table = AdaptationTable::default();
        assert!(table.is_empty());
        table.record("そこね", "損ね");
        assert_eq!(table.preferred("そこね"), Some("損ね"));
        table.record("そこね", "底値");
        assert_eq!(table.preferred("そこね"), Some("底値"));
        assert_eq!(table.len(), 1);

        // Fill beyond MAX_ADAPTATION_ENTRIES and verify LRU eviction.
        for i in 0..MAX_ADAPTATION_ENTRIES {
            table.record(&format!("よみ{i}"), &format!("語{i}"));
        }
        assert_eq!(table.len(), MAX_ADAPTATION_ENTRIES);
        assert_eq!(table.preferred("そこね"), None);
        assert_eq!(table.preferred("よみ0"), Some("語0"));

        // Touching よみ0 moves it to MRU so よみ1 is evicted next.
        table.record("よみ0", "語0改");
        table.record("あたらしい", "新しい");
        assert_eq!(table.len(), MAX_ADAPTATION_ENTRIES);
        assert_eq!(table.preferred("よみ0"), Some("語0改"));
        assert_eq!(table.preferred("よみ1"), None);
        assert_eq!(table.preferred("あたらしい"), Some("新しい"));

        table.clear();
        assert!(table.is_empty());
    }

    #[test]
    fn lm_left_context_stays_within_trailing_paragraph_and_bounds_utf8_chars() {
        let dict = Dictionary::builtin();
        let view = dict.view();

        assert_eq!(extract_lm_left_context(""), "");
        assert_eq!(extract_lm_left_context("前の段落の話。\n"), "");
        assert_eq!(
            extract_lm_left_context("前の段落。\r\n\t  詳細は"),
            "詳細は"
        );
        assert_eq!(extract_lm_left_context("前の段落。\n論文\x00を"), "論文を");
        // Preserves trailing particle/clause right up to the cursor.
        assert_eq!(
            extract_lm_left_context("私たちの発想と実装によるものであるという論文を"),
            "私たちの発想と実装によるものであるという論文を"
        );

        // Overlong paragraph keeps trailing MAX_LM_LEFT_CONTEXT_CHARS Unicode scalars.
        let long = format!("{}宇宙開発の採掘ミッションで珍しい", "あ".repeat(200));
        let bounded = extract_lm_left_context(&long);
        assert_eq!(bounded.chars().count(), MAX_LM_LEFT_CONTEXT_CHARS);
        assert!(bounded.ends_with("宇宙開発の採掘ミッションで珍しい"));

        // Pure-hiragana context still populates WorkContext::lm_left_context.
        let kana_only = WorkContext::extract(view, 7, "それでは");
        assert!(!kana_only.is_empty());
        assert_eq!(kana_only.lm_left_context(), Some("それでは"));

        // Trailing newline leaves lm_left_context as None (no cross-paragraph leak).
        let after_break = WorkContext::extract(view, 8, "ポスターを刷る\n");
        assert_eq!(after_break.lm_left_context(), None);
    }

    #[test]
    fn passive_b2_skips_closed_class_aux_kanji_inflation_while_preserving_m3_adaptation() {
        let wc = WorkContext {
            scope_id: Some(1),
            terms: vec!["有る".to_owned(), "事".to_owned(), "漢字".to_owned()],
            subterms: Vec::new(),
            stems: vec!["有".to_owned()],
            ephemeral: Vec::new(),
            derived_oov: Vec::new(),
            lm_left_context: "有効な事".to_owned(),
        };
        let empty_adapt = AdaptationTable::default();
        let b2_only = ConversionBias::from_session(
            SessionFeatures::WORK_CONTEXT,
            &wc,
            "",
            &empty_adapt,
            None,
            "ある",
        )
        .unwrap();
        let w_aru = crate::candidate::Word {
            reading: "ある".to_owned(),
            surface: "有る".to_owned(),
            left: 1,
            right: 1,
            cost: 3000,
            from_dictionary: true,
        };
        assert_eq!(
            b2_only.segment_bonus(None, "ある", "有る", std::slice::from_ref(&w_aru), true),
            0,
            "passive B2 stem/term `有` must not inflate `ある -> 有る`"
        );
        let w_kanji = crate::candidate::Word {
            reading: "かんじ".to_owned(),
            surface: "漢字".to_owned(),
            left: 1,
            right: 1,
            cost: 3000,
            from_dictionary: true,
        };
        assert_eq!(
            b2_only.segment_bonus(None, "かんじ", "漢字", &[w_kanji], true),
            CONTEXT_EXACT_SEGMENT_BONUS,
            "content noun `漢字` still receives full B2 bonus"
        );

        // Explicit M3 session adaptation for `ある -> 有る` must still be honored.
        let mut adapt = AdaptationTable::default();
        adapt.record("ある", "有る");
        let with_m3 = ConversionBias::from_session(
            SessionFeatures::WORK_CONTEXT | SessionFeatures::SESSION_ADAPTATION,
            &wc,
            "",
            &adapt,
            None,
            "ある",
        )
        .unwrap();
        assert_eq!(
            with_m3.segment_bonus(None, "ある", "有る", &[w_aru], true),
            ADAPTATION_BONUS
        );
    }

    #[test]
    fn work_context_extracts_stage4_subterms_and_sibling_compound_readings_without_passive_b2_pollution(
    ) {
        use crate::candidate::{SentencePath, Word};
        use crate::dict::compile::{compile, Source};
        use crate::dict::{Dictionary, Image};

        let meta = "\
label\tcontext-subterm-sibling-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
        // `恒星` (`こうせい`) is in dict, while `恒星時` is an exact 3-kanji context compound.
        // `閏年` only has `うるうどし` in dict, while `閏月` (`じゅんげつ`) and `年` (`ねん` Sino-Japanese
        // on-yomi low cost, `とし` kun-yomi higher cost) allow deriving `閏年 -> じゅんねん` even when
        // `じゅんねん` is split into 2 words (`準[じゅん]` + `年[ねん]`) rather than a single dict entry.
        let entries = "\
こうせいじ\t恒星時\t1\t1\t3200
たいようじ\t太陽時\t1\t1\t3200
さ\t差\t1\t1\t2000
ひょうじ\t表示\t1\t1\t2000
こうせい\t構成\t1\t1\t2200
こうせい\t恒星\t1\t1\t4800
び\t日\t1\t1\t2400
うるう\t閏\t1\t1\t5000
うるうどし\t閏年\t1\t1\t4500
じゅんげつ\t閏月\t1\t1\t5200
げつ\t月\t1\t1\t1800
つき\t月\t1\t1\t2100
じゅん\t準\t1\t1\t3100
ねん\t年\t1\t1\t1800
とし\t年\t1\t1\t2200
";
        let connection = "2 2\n* * 150\n";
        let boundary = "* * 1\n";
        let compiled = compile(&Source {
            meta,
            entries: &[entries],
            connection,
            boundary,
        })
        .expect("compile context test dict");
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();

        let wc = WorkContext::extract(dict.view(), 42, "恒星時と太陽時の差および閏年表示");
        assert!(
            wc.subterms.iter().any(|s| s == "恒星"),
            "3-kanji compound `恒星時` should yield 2-kanji dictionary subterm `恒星`: {:?}",
            wc.subterms
        );
        assert!(
            wc.derived_oov
                .iter()
                .any(|e| e.surface == "閏年" && e.reading == "じゅんねん"),
            "sibling compound `閏月[じゅんげつ]` + `年[ねん]` should derive `閏年[じゅんねん]`: {:?}",
            wc.derived_oov
        );
        assert!(
            !wc.derived_oov.iter().any(|e| e.reading == "じゅんとし" || e.reading == "じゅんつき"),
            "unattested hybrid on+kun readings `じゅんとし` / `じゅんつき` must not be synthesized: {:?}",
            wc.derived_oov
        );

        let empty_adapt = AdaptationTable::default();
        let bias = ConversionBias::from_session(
            SessionFeatures::WORK_CONTEXT,
            &wc,
            "",
            &empty_adapt,
            None,
            "こうせいび",
        )
        .unwrap();

        // Subterms must NOT fire passive Stage-5/7 `segment_bonus` without LM validation...
        let w_kousei = Word {
            reading: "こうせい".into(),
            surface: "恒星".into(),
            left: 1,
            right: 1,
            cost: 4800,
            from_dictionary: true,
        };
        assert_eq!(
            bias.segment_bonus(
                None,
                "こうせい",
                "恒星",
                std::slice::from_ref(&w_kousei),
                true,
            ),
            0,
            "subterm `恒星` must not apply passive B2 segment_bonus outside Stage 4"
        );
        // ...but MUST be recognized for Stage-4 shortlist / Pass-2 probe admission.
        let base_path = SentencePath {
            cost: 4600,
            words: vec![Word {
                reading: "こうせいび".into(),
                surface: "構成比".into(),
                left: 1,
                right: 1,
                cost: 4600,
                from_dictionary: true,
            }],
            segments: std::iter::once(0..1).collect(),
        };
        let cand_path = SentencePath {
            cost: 7200,
            words: vec![
                w_kousei,
                Word {
                    reading: "び".into(),
                    surface: "日".into(),
                    left: 1,
                    right: 1,
                    cost: 2400,
                    from_dictionary: true,
                },
            ],
            segments: std::iter::once(0..2).collect(),
        };
        assert!(bias.path_introduces_context_subterm(&base_path, &cand_path));

        // Derived sibling OOV (`閏年[じゅんねん]`) must ALSO stay strictly Stage-4-only
        // (`segment_bonus == 0` and `path_introduces_exact_context_term == false`) even
        // though `閏年` itself is in `wc.terms` via `うるうどし -> 閏年`.
        let bias_j = ConversionBias::from_session(
            SessionFeatures::WORK_CONTEXT,
            &wc,
            "",
            &empty_adapt,
            None,
            "じゅんねん",
        )
        .unwrap();
        let w_junnen_synth = Word {
            reading: "じゅんねん".into(),
            surface: "閏年".into(),
            left: 1,
            right: 1,
            cost: 5700,
            from_dictionary: false,
        };
        assert_eq!(
            bias_j.segment_bonus(
                None,
                "じゅんねん",
                "閏年",
                std::slice::from_ref(&w_junnen_synth),
                true,
            ),
            0,
            "derived_oov `閏年[じゅんねん]` must not receive passive Stage-5/7 B2 segment_bonus"
        );
        assert_eq!(
            bias_j.segment_bonus(None, "じゅんねん", "閏年", &[], true),
            0,
            "empty-word segment_bonus check on derived_oov `閏年[じゅんねん]` must also return 0"
        );
        let base_j = SentencePath {
            cost: 5900,
            words: vec![Word {
                reading: "じゅんねん".into(),
                surface: "準年".into(),
                left: 1,
                right: 1,
                cost: 5900,
                from_dictionary: true,
            }],
            segments: std::iter::once(0..1).collect(),
        };
        let cand_j = SentencePath {
            cost: 5700,
            words: vec![w_junnen_synth],
            segments: std::iter::once(0..1).collect(),
        };
        assert!(!bias_j.path_introduces_exact_context_term(&base_j, &cand_j));
        assert!(bias_j.path_introduces_context_subterm(&base_j, &cand_j));
    }

    #[test]
    fn sino_on_yomi_and_chimera_surface_guards_preserve_colloquials() {
        assert!(looks_like_sino_on_yomi("じゅん"));
        assert!(looks_like_sino_on_yomi("ねん"));
        assert!(looks_like_sino_on_yomi("てき"));
        assert!(looks_like_sino_on_yomi("しき"));
        assert!(!looks_like_sino_on_yomi("とし"));
        assert!(!looks_like_sino_on_yomi("つき"));
        assert!(!looks_like_sino_on_yomi("かき"));

        assert!(is_shredded_katakana_chimera_surface("レビュわー"));
        assert!(is_shredded_katakana_chimera_surface("インタビューわー"));
        assert!(!is_shredded_katakana_chimera_surface("エモいー"));
        assert!(!is_shredded_katakana_chimera_surface("コピーするー"));
    }

    #[test]
    fn context_window_192_and_symmetric_two_kanji_subcompound_anchoring() {
        use crate::dict::compile::{compile, Source};
        use crate::dict::Image;

        assert_eq!(MAX_LM_LEFT_CONTEXT_CHARS, 192);
        let long_para = "あ".repeat(220);
        let clipped = extract_lm_left_context(&long_para);
        assert_eq!(clipped.chars().count(), 192);

        let meta = "\
label\tsubcomp-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
        let entries = "\
こうせい\t恒星\t1\t1\t3200
かんそく\t観測\t1\t1\t2200
こうせいび\t構成比\t1\t1\t4200
こうせいび\t恒星日\t1\t1\t5800
たいようけいがいわくせい\t太陽系外惑星\t1\t1\t4000
たいよう\t太陽\t1\t1\t2500
わくせい\t惑星\t1\t1\t2800
";
        let compiled = compile(&Source {
            meta,
            entries: &[entries],
            connection: "2 2\n* * 150\n",
            boundary: "* * 1\n",
        })
        .expect("compile subcompound test dict");
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let view = dict.view();

        // 1. 6-kanji compound (`太陽系外惑星`) extracts 2-kanji head/tail subterms (`太陽`, `惑星`).
        let wc6 = WorkContext::extract(view, 1, "太陽系外惑星の観測");
        assert!(wc6.subterms.iter().any(|s| s == "太陽"));
        assert!(wc6.subterms.iter().any(|s| s == "惑星"));

        // 2. 2-kanji context term (`恒星`) symmetrically anchors 3-kanji dictionary
        // compound (`恒星日`) for Stage-4 LM shortlist admission without Stage-5/7 B2 bonus.
        let wc = WorkContext::extract(view, 2, "恒星の観測");
        let empty_adapt = AdaptationTable::default();
        let bias = ConversionBias::from_session(
            SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK,
            &wc,
            "",
            &empty_adapt,
            None,
            "こうせいび",
        )
        .unwrap();
        let base_p = SentencePath {
            cost: 4_200,
            words: vec![Word {
                reading: "こうせいび".into(),
                surface: "構成比".into(),
                left: 1,
                right: 1,
                cost: 4_200,
                from_dictionary: true,
            }],
            segments: std::iter::once(0..1).collect(),
        };
        let cand_p = SentencePath {
            cost: 5_800,
            words: vec![Word {
                reading: "こうせいび".into(),
                surface: "恒星日".into(),
                left: 1,
                right: 1,
                cost: 5_800,
                from_dictionary: true,
            }],
            segments: std::iter::once(0..1).collect(),
        };
        assert!(!bias.path_introduces_exact_context_term(&base_p, &cand_p));
        assert!(bias.path_introduces_context_subterm(&base_p, &cand_p));
    }
}
