//! The engine: the dictionary, the tables and the conversion pipeline
//! shared by every session. Immutable after creation.
//!
//! Submodules:
//! - [`plan_lattice`]: Stages 1–3 lattice construction, N-best extraction,
//!   whole-sentence `PairRanker` scoring, and offline shortlist inspection.
//! - [`plan_stage4`]: Stage-4 Pass-1 LM reranking, disjoint node-span splicing,
//!   Pass-2 coordinate-ascent beam refinement, and Stage-5 bias arbitration.
//! - [`plan_finalize`]: Pass-3 beam refinement, Stage-6 per-segment bias
//!   promotion, and Stage-7 multi-stray consonant recovery finalization.
//! - [`candidates`]: lazy per-segment candidate generation and ranking.
//! - [`segments`]: lattice path-to-segment construction and list ordering helpers.
//! - [`scoring_ctx`]: unified `ScoringContext` contract for left-context
//!   normalization, SentencePiece dummy-prefix neutralization, and `alpha`.
//! - [`priors`]: Bayesian reading-conditioned heteronym priors (`WordPriorCache`),
//!   post-quantity approximator licensing, and `TaperRefPath`.
//! - [`taper`]: static lexical-rarity tapering and morphosyntactic split guards.
//! - [`shortlist`]: diverse causal-prefix-tree-budgeted Pass-1 shortlist selection.
//! - [`lm_rerank`]: Stage-4 Pass-1 LM reranking and first-order recombination.
//! - [`probes`]: Pass-1 local morpheme-window confusion-set probe synthesis.
//! - [`splice`]: zero-extra-LM-pass coordinate-ascent node-span splicing.
//! - [`beam`]: Pass-2 and Pass-3 multi-clause coordinate-ascent beam refinement.
//! - [`veto`]: clause-boundary isolation, passive `B2` vs explicit `M3`/`M4`
//!   Stage-5 arbitration, and Stage-6 per-segment bias promotion.
//! - [`stray`]: counterfactual Latin-slot stray-consonant typo recovery.

mod beam;
mod candidates;
mod lm_rerank;
mod plan_beam;
mod plan_finalize;
mod plan_lattice;
mod plan_stage4;
mod priors;
mod probes;
mod scoring_ctx;
mod segments;
mod shortlist;
mod splice;
mod stray;
mod taper;
#[cfg(test)]
mod tests;
mod veto;

use std::ops::Range;
use std::sync::Arc;

use crate::candidate::{
    CandidateGenerator, CandidateSource, DictionaryFirstRanker, Ranker, SentencePath,
    SentenceReranker,
};
use crate::composer::Reading;
use crate::context::ConversionBias;
use crate::dict::{Dictionary, IndexKind};
use crate::generate::{LatticeGenerator, ScriptFormGenerator};
use crate::lattice::Lattice;
use crate::ranking::PairRanker;
use crate::romaji::RomajiTable;

pub use self::lm_rerank::{InspectedShortlist, InspectedShortlistCandidate};
pub(in crate::engine) use self::segments::sentence_path;

#[cfg(test)]
use self::lm_rerank::{
    apply_lm_rerank, apply_lm_rerank_factorized, heteronym_log_reading_prior,
    splits_kana_word_into_secondary_heteronym,
};
#[cfg(test)]
use self::veto::{current_clause_left_context, veto_recheck_left_context};
#[cfg(test)]
use crate::candidate::{Candidate, SegmentRequest};
#[cfg(test)]
use crate::generate::MAX_READING_CHARS;
#[cfg(test)]
use crate::text::to_katakana;
#[cfg(test)]
use std::collections::HashSet;

/// Number of initial global `next_best` lattice paths collected when a local
/// language model is active, before local morpheme-window probe expansion.
pub(in crate::engine) const LM_INITIAL_LATTICE_PATHS: usize = 128;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 1-word morpheme confusion-set probes around `P_0`.
pub(in crate::engine) const LOCAL_WORD1_PROBE_MARGIN: i64 = 5_800;

/// Local lattice sub-span cost margin for non-particle 1-character words.
pub(in crate::engine) const LOCAL_WORD1_SINGLE_CHAR_MARGIN: i64 = 4_200;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 2-word boundary-changing / compound-merge probes around `P_0`.
pub(in crate::engine) const LOCAL_WORD2_PROBE_MARGIN: i64 = 4_400;

/// Maximum combined reading length (in scalar chars) of an adjacent 2-word window.
pub(in crate::engine) const MAX_LOCAL_WORD2_PROBE_CHARS: usize = 16;

/// Maximum 2-word probes synthesized per adjacent word pair.
pub(in crate::engine) const MAX_LOCAL_PROBES_PER_WORD2: usize = 4;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 3-word compound-merge probes around `P_0`.
pub(in crate::engine) const LOCAL_WORD3_PROBE_MARGIN: i64 = 3_600;

/// Maximum combined reading length (in scalar chars) of a 3-word window.
pub(in crate::engine) const MAX_LOCAL_WORD3_PROBE_CHARS: usize = 14;

/// Maximum 3-word compound probes synthesized per 3-word window.
pub(in crate::engine) const MAX_LOCAL_PROBES_PER_WORD3: usize = 3;

/// Number of top base-ranked whole-sentence lattice paths scored by a local
/// language model when `SessionFeatures::LM_RERANK` is enabled (M3-B).
pub const LM_RERANK_TOP_K: usize = 8;

/// Time budget in milliseconds passed to [`SentenceReranker::score_candidates`]
/// on each conversion before falling back immediately to base ranking.
pub const LM_RERANK_BUDGET_MS: u32 = 80;

/// Interpolation weight converting LM log-likelihood delta (natural log) into
/// lattice cost units (`delta_logp * LM_RERANK_ALPHA`) when no left context is
/// active (M3-B).
pub const LM_RERANK_ALPHA: f64 = 280.0;

/// Interpolation weight converting left-context-conditioned LM log-likelihood
/// delta (natural log) into lattice cost units (B3-Ctx).
pub const LM_CTX_RERANK_ALPHA: f64 = 350.0;

/// A candidate as it appears in a segment's list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedCandidate {
    /// Identifies the candidate inside its list. Assigned in generation
    /// order starting at 1, before ranking, so it is unrelated to the
    /// display position. Hosts must not rely on this numbering (contract
    /// section 4.2); only uniqueness within the list is promised.
    pub id: u64,
    pub surface: String,
    pub source: CandidateSource,
    pub cost: i64,
    /// True when this candidate was synthesized from a noisy-channel typo
    /// recovery reading (stray consonant deletion, V-C transposition, or
    /// romaji `n`/`nn` omission) rather than the literal segment reading, so
    /// explicit selection never records `(raw_reading -> surface)` into M3/M4.
    pub(crate) typo_recovered: bool,
}

/// One segment of a conversion: a range of the reading, counted in scalar
/// values, and its candidates in display order. Never empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvertedSegment {
    pub range: Range<usize>,
    /// The alphanumeric spelling of the range (typed keys or romaji).
    pub spelling: String,
    pub candidates: Vec<ListedCandidate>,
}

/// A segment of a planned conversion, before its candidates are listed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentPlan {
    /// The scalar values of the reading the segment covers.
    pub range: Range<usize>,
    /// Right id of the word before the segment and left id of the word after
    /// it on the path the conversion shows.
    pub left_context: Option<u16>,
    pub right_context: Option<u16>,
    /// The text the conversion shows for the segment. It is the first
    /// candidate of the segment's list.
    pub shown: String,
    /// False for a range that is too long to search.
    pub(super) searched: bool,
    /// Clean reading (with recovered stray romaji consonant(s) removed) when
    /// this segment absorbed a stray consonant; `None` for all normal segments.
    pub(super) clean_reading: Option<String>,
    /// Raw stray-preserving `(surface, source)` over `range` so [`Engine::list`]
    /// keeps the original conversion immediately reachable at candidate #2.
    pub(super) raw_fallback: Option<(String, CandidateSource)>,
}

/// How a range of a reading is split into segments and what each segment
/// shows first. The candidate list of a segment is built from the plan when
/// it is needed ([`Engine::list`]); it depends on nothing else, so it is the
/// same whenever it is built.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversionPlan {
    /// Left to right, covering the range without gaps. Empty only for an
    /// empty range.
    pub segments: Vec<SegmentPlan>,
    /// For a ranker that asked for them: the lowest-cost paths over the
    /// range, and the one the plan follows.
    pub(super) paths: Vec<SentencePath>,
    pub(super) chosen: usize,
    /// Immutable snapshot of session context/adaptation signals captured when
    /// this plan was created. Keeps lazily listed segments frozen and
    /// consistent with `SegmentPlan::shown`.
    pub(super) bias: Option<Arc<ConversionBias>>,
}

impl ConversionPlan {
    /// Number of whole-sentence candidate paths retained in this plan.
    pub fn path_count(&self) -> usize {
        self.paths.len()
    }

    /// True if any retained whole-sentence path in this plan equals `surface`.
    pub fn has_path_surface(&self, surface: &str) -> bool {
        self.paths.iter().any(|p| p.surface() == surface)
    }
}

/// Romaji table, dictionary, candidate generators and ranker. Immutable
/// after creation, so one engine can serve sessions on several threads.
pub struct Engine {
    pub(super) romaji: RomajiTable,
    pub(super) dictionary: Dictionary,
    pub(super) generators: Vec<Box<dyn CandidateGenerator>>,
    pub(super) ranker: Box<dyn Ranker>,
}

impl Engine {
    /// The engine on the built-in synthetic dictionary. Performs no I/O.
    pub fn new() -> Engine {
        Engine::with_dictionary(Dictionary::builtin())
    }

    /// The same pipeline on another dictionary. Uses [`PairRanker`] when the
    /// dictionary carries a ranking section and [`DictionaryFirstRanker`]
    /// otherwise.
    pub fn with_dictionary(dictionary: Dictionary) -> Engine {
        let ranker: Box<dyn Ranker> = if dictionary.has_ranking() {
            Box::new(PairRanker::new(dictionary.clone()))
        } else {
            Box::new(DictionaryFirstRanker)
        };
        Engine::with_parts(
            dictionary,
            vec![Box::new(LatticeGenerator), Box::new(ScriptFormGenerator)],
            ranker,
        )
    }

    /// An engine with the given generators (asked in order) and ranker.
    pub fn with_parts(
        dictionary: Dictionary,
        generators: Vec<Box<dyn CandidateGenerator>>,
        ranker: Box<dyn Ranker>,
    ) -> Engine {
        Engine {
            romaji: RomajiTable::new(),
            dictionary,
            generators,
            ranker,
        }
    }

    pub fn romaji(&self) -> &RomajiTable {
        &self.romaji
    }

    pub fn dictionary(&self) -> &Dictionary {
        &self.dictionary
    }

    /// The short name of the dictionary this engine runs on.
    pub fn dictionary_label(&self) -> &str {
        self.dictionary.label()
    }

    /// Splits a range of a reading into segments (contract sections 4.5 and
    /// 4.8) without listing their candidates.
    pub fn plan(&self, reading: &Reading, range: Range<usize>) -> ConversionPlan {
        self.plan_with(reading, range, None, None)
    }

    /// Like [`Engine::plan`], optionally reranking the top-K base-ranked
    /// whole-sentence paths with a local small language model (M3-B).
    pub fn plan_with_lm(
        &self,
        reading: &Reading,
        range: Range<usize>,
        lm: Option<&dyn SentenceReranker>,
    ) -> ConversionPlan {
        self.plan_with(reading, range, None, lm)
    }

    /// Like [`Engine::plan_with_lm`], optionally extracting an ephemeral work
    /// context (`B2` + `B3-Ctx`) from `context` when `Some` and non-empty.
    pub fn plan_with_context_and_lm(
        &self,
        reading: &Reading,
        range: Range<usize>,
        context: Option<&str>,
        lm: Option<&dyn SentenceReranker>,
    ) -> ConversionPlan {
        let bias = context.filter(|c| !c.is_empty()).and_then(|ctx| {
            let wc = crate::context::WorkContext::extract(self.dictionary.view(), 1, ctx);
            let empty_adapt = crate::context::AdaptationTable::default();
            let features = if lm.is_some() {
                crate::context::SessionFeatures::WORK_CONTEXT
                    | crate::context::SessionFeatures::LM_RERANK
            } else {
                crate::context::SessionFeatures::WORK_CONTEXT
            };
            ConversionBias::from_session(
                features,
                &wc,
                "",
                &empty_adapt,
                None,
                reading.slice(range.clone()),
            )
            .map(Arc::new)
        });
        self.plan_with(reading, range, bias, lm)
    }

    /// Plans a conversion and lists every segment at once.
    pub fn convert(&self, reading: &Reading, range: Range<usize>) -> Vec<ConvertedSegment> {
        let plan = self.plan(reading, range);
        (0..plan.segments.len())
            .filter_map(|index| self.list(reading, &plan, index))
            .collect()
    }

    /// Like [`Engine::convert`], optionally reranking whole-sentence paths
    /// with a local small language model (M3-B).
    pub fn convert_with_lm(
        &self,
        reading: &Reading,
        range: Range<usize>,
        lm: Option<&dyn SentenceReranker>,
    ) -> Vec<ConvertedSegment> {
        let plan = self.plan_with_lm(reading, range, lm);
        (0..plan.segments.len())
            .filter_map(|index| self.list(reading, &plan, index))
            .collect()
    }

    /// Derives a reading for committed text (contract section 4.7).
    pub fn reading_of(&self, text: &str) -> Option<String> {
        let view = self.dictionary.view();
        let specials = *view.specials();
        let lattice = Lattice::build(view, text, IndexKind::Surface);
        let forward = lattice.forward(Some(specials.bos_right));
        let path = lattice.best_path(&forward, Some(specials.eos_left))?;
        let mut reading = String::new();
        for node in path.iter().filter_map(|&index| lattice.node(index)) {
            lattice.write_output(node, &mut reading);
        }
        (!reading.is_empty()).then_some(reading)
    }
}

impl Default for Engine {
    fn default() -> Engine {
        Engine::new()
    }
}
