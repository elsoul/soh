//! The engine: the dictionary, the tables and the conversion pipeline
//! shared by every session. Immutable after creation.
//!
//! Submodules:
//! - [`lm_rerank`]: top-K language-model reranking, Bayesian same-POS heteronym
//!   reading priors, virtual trailing-period disambiguation, and first-order
//!   top-K segment recombination.
//! - [`veto`]: contextual plausibility guards, clause-boundary isolation,
//!   2-candidate LM sanity vetoes, and Stage 7 per-segment bias promotion.
//! - [`stray`]: counterfactual Latin-slot stray-consonant typo recovery and
//!   staggered-QWERTY motor gating.

mod lm_rerank;
mod stray;
#[cfg(test)]
mod tests;
mod veto;

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::candidate::{
    Candidate, CandidateGenerator, CandidateSource, DictionaryFirstRanker, Ranker, SegmentRequest,
    SentenceContext, SentencePath, SentenceRequest, SentenceReranker, UNRANKED_COST,
};
use crate::composer::Reading;
use crate::context::{
    base_right_transitions, segment_reading_spans, ConversionBias, EphemeralVocabularyGenerator,
    CONTEXT_PLAN_PATHS, CONTEXT_WORD_BONUS, EPHEMERAL_CANDIDATE_COST,
};
use crate::dict::{Dictionary, IndexKind, View};
use crate::generate::{word_of, LatticeGenerator, ScriptFormGenerator, MAX_READING_CHARS};
use crate::lattice::{Lattice, Node};
use crate::ranking::{
    extract_intra_clause_left_words, intra_clause_sentence_pair_deltas, neighbor_pair_bonuses,
    PairRanker,
};
use crate::romaji::RomajiTable;
use crate::text::to_katakana;

use self::lm_rerank::{
    apply_lm_rerank_factorized_with_bias_and_budget, build_inspected_shortlist,
    compute_tapered_effective_base_cost, contains_kanji,
    corrupts_interior_particle_to_content_word, effective_lm_alpha,
    extract_disjoint_word_span_edits, heteronym_log_reading_prior, is_auxiliary_kanji_inflation,
    is_interior_attached_grammatical_particle, is_syntactic_compound_decomposition,
    period_vs_eos_gap, saturating_lm_penalty, should_clamp_to_base_score_with_context,
    FactorizedOverride, LmRerankOutcome, LM_HETERONYM_PRIOR_GAMMA,
};
pub use self::lm_rerank::{InspectedShortlist, InspectedShortlistCandidate};
use self::veto::{
    current_clause_left_context, promote_segment_biases, select_stage5_bias_winner,
    LM_CONVERSION_DEADLINE_MS,
};

#[cfg(test)]
use self::lm_rerank::{
    apply_lm_rerank, apply_lm_rerank_factorized, splits_kana_word_into_secondary_heteronym,
};
#[cfg(test)]
use self::veto::veto_recheck_left_context;

struct SplicedNodePath {
    path: SentencePath,
    nodes: Vec<u32>,
    pre_cost: i64,
    eff_cost: i64,
    score: Option<f64>,
}

struct BeamBatchResult {
    tested_splice: bool,
    newly_scored: Vec<SplicedNodePath>,
    promoted_in_new: Option<usize>,
}

enum BeamRefineOutcome {
    SkippedOrTimedOut,
    ScoredBatch(BeamBatchResult),
}

/// Computes the Stage-4 multi-pass beam-search wall-clock timeout ceiling in milliseconds.
/// Short context-free phrases (`<= 20` effective chars) keep the strict 80 ms ceiling
/// (`p50 ~ 11–18 ms`), while long multi-clause inputs or long `lm_left_context`
/// prefills scale linearly (`200 ms + 14 ms/char` up to `900 ms`) so `K <= 32` + Pass-2/Pass-3
/// beam search never aborts prematurely.
#[inline]
fn stage4_conversion_budget_ms(reading_chars: usize, left_ctx_chars: usize) -> u32 {
    let eff_chars = reading_chars.saturating_add(left_ctx_chars.div_ceil(2));
    if eff_chars <= 20 {
        LM_RERANK_BUDGET_MS
    } else {
        let extra = (120 + (eff_chars - 20) * 14).min(820) as u32;
        LM_RERANK_BUDGET_MS.saturating_add(extra)
    }
}

/// Number of initial global `next_best` lattice paths collected when a local
/// language model is active, before local morpheme-window probe expansion.
const LM_INITIAL_LATTICE_PATHS: usize = 128;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 1-word morpheme confusion-set probes around `P_0`.
const LOCAL_WORD1_PROBE_MARGIN: i64 = 5_800;

/// Local lattice sub-span cost margin for non-particle 1-character words so
/// genuine 1-mora content words (`機`/`目`/`市`/`氏`/`木`/`気`/`店`/`点`) are probed
/// while interior attached grammatical particles are skipped explicitly.
const LOCAL_WORD1_SINGLE_CHAR_MARGIN: i64 = 4_200;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 2-word boundary-changing / compound-merge probes around `P_0`.
const LOCAL_WORD2_PROBE_MARGIN: i64 = 4_400;

/// Maximum combined reading length (in scalar chars) of an adjacent 2-word window.
const MAX_LOCAL_WORD2_PROBE_CHARS: usize = 16;

/// Maximum 2-word probes synthesized per adjacent word pair.
const MAX_LOCAL_PROBES_PER_WORD2: usize = 4;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 3-word compound-merge probes around `P_0`.
const LOCAL_WORD3_PROBE_MARGIN: i64 = 3_600;

/// Maximum combined reading length (in scalar chars) of a 3-word window.
const MAX_LOCAL_WORD3_PROBE_CHARS: usize = 14;

/// Maximum 3-word compound probes synthesized per 3-word window.
const MAX_LOCAL_PROBES_PER_WORD3: usize = 3;

/// Number of top base-ranked whole-sentence lattice paths scored by a local
/// language model when `SessionFeatures::LM_RERANK` is enabled (M3-B).
pub const LM_RERANK_TOP_K: usize = 8;

/// Time budget in milliseconds passed to [`SentenceReranker::score_candidates`]
/// on each conversion before falling back immediately to base ranking.
///
/// Sized at 80 ms so total key-to-glass latency (including ~15–20 ms of OS key
/// event, InputMethodKit/IBus/TSF IPC, and 60/120 Hz display composition) stays
/// within the 100 ms HCI instantaneous-response threshold.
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
    /// Raw stray-preserving surface over `range` so [`Engine::list`] always
    /// keeps the original conversion immediately reachable at candidate #2.
    pub(super) raw_fallback: Option<String>,
}

struct LmConversionScopeGuard<'a>(Option<&'a dyn SentenceReranker>);

impl<'a> LmConversionScopeGuard<'a> {
    fn enter(lm: Option<&'a dyn SentenceReranker>) -> Self {
        if let Some(reranker) = lm {
            reranker.begin_conversion_scope();
        }
        Self(lm)
    }
}

impl Drop for LmConversionScopeGuard<'_> {
    fn drop(&mut self) {
        if let Some(reranker) = self.0 {
            reranker.end_conversion_scope();
        }
    }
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
    /// Stateless and zero-learning: never mutates or persists any state.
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

    /// Captures the exact production `v0.4.0` diverse LM shortlist (`K <= 13`),
    /// active `B2` work-context priority, virtual-period disambiguation state,
    /// Bayesian heteronym reading-prior offsets, and single-span static rarity
    /// tapering without invoking an LM. Used for 1:1 decoder-matched training
    /// data mining (`mine-nbest --v040-shortlist`).
    pub fn inspect_lm_shortlist(
        &self,
        reading: &Reading,
        range: Range<usize>,
        context: Option<&str>,
    ) -> Option<InspectedShortlist> {
        let text = reading.slice(range.clone());
        if text.is_empty() || range.len() > MAX_READING_CHARS {
            return None;
        }
        let view = self.dictionary.view();
        let specials = *view.specials();
        let bias = context.filter(|c| !c.is_empty()).and_then(|ctx| {
            let wc = crate::context::WorkContext::extract(view, 1, ctx);
            let empty_adapt = crate::context::AdaptationTable::default();
            let features = crate::context::SessionFeatures::WORK_CONTEXT
                | crate::context::SessionFeatures::LM_RERANK;
            ConversionBias::from_session(features, &wc, "", &empty_adapt, None, text).map(Arc::new)
        });

        let needs = self.ranker.needs();
        let want_paths = needs.sentence_paths.max(LM_INITIAL_LATTICE_PATHS);
        let extra_words = bias
            .as_deref()
            .filter(|b| b.has_ranking_bias())
            .map(|b| b.extra_lattice_words_for_lm(view, text))
            .unwrap_or_default();
        let lattice = Lattice::build_for_lm(view, text, &extra_words);
        let forward = lattice.forward(Some(specials.bos_right));
        let sentence_end = Some(specials.eos_left);

        let mut paths: Vec<SentencePath> = Vec::new();
        let mut path_nodes: Vec<Vec<u32>> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let margin = match specials.path_cost_margin {
            0 => None,
            m => Some(i64::from(m)),
        };
        lattice.next_best(&forward, sentence_end, margin, &mut |cost, path| {
            let sentence = sentence_path(&lattice, cost, path);
            if seen.insert(sentence.surface()) {
                paths.push(sentence);
                path_nodes.push(path.to_vec());
            }
            paths.len() < want_paths
        });
        if paths.len() < 2 {
            return None;
        }
        let lm_left_context = bias.as_deref().and_then(ConversionBias::lm_left_context);
        self.expand_local_confusion_probes(
            text,
            lm_left_context,
            bias.as_deref(),
            &lattice,
            &mut paths,
            &mut path_nodes,
            &mut seen,
        );

        let sentence_req = SentenceRequest {
            reading: text,
            paths: &paths,
        };
        let mut base_costs = self.sentence_costs_with_left_context(&sentence_req, lm_left_context);
        if base_costs.len() != paths.len() {
            base_costs = paths.iter().map(|p| p.cost).collect();
        }
        let bias_priority = bias
            .as_deref()
            .filter(|b| b.has_ranking_bias())
            .map(|active_bias| {
                Self::select_bias_priority_paths(view, text, &paths, &base_costs, active_bias).0
            })
            .unwrap_or_default();

        build_inspected_shortlist(
            view,
            &base_costs,
            &paths,
            lm_left_context,
            true,
            &bias_priority,
        )
    }

    /// Plans a conversion using an optional frozen snapshot of session work
    /// context and short-term adaptation and an optional whole-sentence
    /// language model reranker. When both are `None`, runs the exact stateless
    /// M2 baseline path.
    pub(crate) fn plan_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        bias: Option<Arc<ConversionBias>>,
        lm: Option<&dyn SentenceReranker>,
    ) -> ConversionPlan {
        let text = reading.slice(range.clone());
        if text.is_empty() {
            return ConversionPlan::default();
        }
        let view = self.dictionary.view();
        let specials = *view.specials();
        let unconverted =
            |searched: bool, saved_bias: Option<Arc<ConversionBias>>| ConversionPlan {
                segments: vec![SegmentPlan {
                    range: range.clone(),
                    left_context: Some(specials.bos_right),
                    right_context: None,
                    shown: text.to_owned(),
                    searched,
                    clean_reading: None,
                    raw_fallback: None,
                }],
                paths: Vec::new(),
                chosen: 0,
                bias: saved_bias,
            };
        if range.len() > MAX_READING_CHARS {
            return unconverted(false, bias);
        }
        let _lm_conversion_scope = LmConversionScopeGuard::enter(lm);
        let needs = self.ranker.needs();
        let has_ranking_bias = bias
            .as_deref()
            .is_some_and(ConversionBias::has_ranking_bias);
        let want_paths = if lm.is_some() {
            needs.sentence_paths.max(LM_INITIAL_LATTICE_PATHS)
        } else if has_ranking_bias {
            needs.sentence_paths.max(CONTEXT_PLAN_PATHS)
        } else {
            needs.sentence_paths
        };
        let extra_words = bias
            .as_deref()
            .filter(|b| b.has_ranking_bias())
            .map(|b| {
                if lm.is_some() {
                    b.extra_lattice_words_for_lm(view, text)
                } else {
                    b.personal_oov_words(view, text, false)
                }
            })
            .unwrap_or_default();
        let lattice = if lm.is_some() {
            Lattice::build_for_lm(view, text, &extra_words)
        } else {
            Lattice::build_with_extras(view, text, IndexKind::Reading, &extra_words)
        };
        let forward = lattice.forward(Some(specials.bos_right));
        let sentence_end = Some(specials.eos_left);

        let mut paths: Vec<SentencePath> = Vec::new();
        let mut path_nodes: Vec<Vec<u32>> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        if want_paths > 0 {
            let margin = match specials.path_cost_margin {
                0 => None,
                margin => Some(i64::from(margin)),
            };
            lattice.next_best(&forward, sentence_end, margin, &mut |cost, path| {
                let sentence = sentence_path(&lattice, cost, path);
                if seen.insert(sentence.surface()) {
                    paths.push(sentence);
                    path_nodes.push(path.to_vec());
                }
                paths.len() < want_paths
            });
        }

        let mut chosen_effective_cost = i64::MAX;
        let lm_left_context = bias.as_deref().and_then(ConversionBias::lm_left_context);

        // Single-pass `K <= 8` fast path for the common 1-stray-consonant case
        // without ranking bias (`3 raw + 2 clean + 3 counterfactual probes <= 8`).
        if let Some(reranker) = lm {
            if !has_ranking_bias && reading.has_recoverable_stray_romaji() && !paths.is_empty() {
                let stray_list = reading.stray_romaji_in(range.clone());
                if stray_list.len() == 1 {
                    let sentence_req = SentenceRequest {
                        reading: text,
                        paths: &paths,
                    };
                    let mut base_costs =
                        self.sentence_costs_with_left_context(&sentence_req, lm_left_context);
                    if base_costs.len() != paths.len() {
                        base_costs = paths.iter().map(|path| path.cost).collect();
                    }
                    if let Some(plan) = self.plan_single_stray_single_pass(
                        reading,
                        range.clone(),
                        &paths,
                        &path_nodes,
                        &base_costs,
                        &lattice,
                        stray_list[0],
                        bias.clone(),
                        reranker,
                        lm_left_context,
                    ) {
                        return plan;
                    }
                }
            }
        }

        let natural_paths_len = paths.len();
        if lm.is_some() && paths.len() >= 2 {
            self.expand_local_confusion_probes(
                text,
                lm_left_context,
                bias.as_deref(),
                &lattice,
                &mut paths,
                &mut path_nodes,
                &mut seen,
            );
        }

        let mut lm_outcome = LmRerankOutcome::Skipped;
        let mut factorized_override: Option<FactorizedOverride> = None;
        let mut lm_veto_checks = 0usize;
        let mut lm_veto_timed_out = false;
        let mut lm_vetoed_surfaces: Vec<String> = Vec::new();
        let default_deadline_ms = lm
            .and_then(SentenceReranker::conversion_deadline_override_ms)
            .unwrap_or(LM_CONVERSION_DEADLINE_MS);
        let mut lm_deadline =
            Instant::now() + Duration::from_millis(u64::from(default_deadline_ms));

        let chosen = if paths.is_empty() {
            0
        } else if bias.is_some() || lm.is_some() {
            let sentence_req = SentenceRequest {
                reading: text,
                paths: &paths,
            };
            let mut base_costs =
                self.sentence_costs_with_left_context(&sentence_req, lm_left_context);
            let valid_costs = base_costs.len() == paths.len();
            if !valid_costs && lm.is_some() {
                base_costs = paths.iter().map(|path| path.cost).collect();
            }
            let mut pre_lm_costs = base_costs.clone();
            let reading_char_count = text.chars().count();
            let left_ctx_chars = lm_left_context
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .map_or(0, |c| c.chars().count());
            let mut stage4_budget_ms =
                stage4_conversion_budget_ms(reading_char_count, left_ctx_chars);
            let mut stage4_bias_priority: Vec<usize> = Vec::new();
            let stage4_t0 = Instant::now();
            if let Some(reranker) = lm {
                let override_ms = reranker.conversion_deadline_override_ms();
                if let Some(ovr) = override_ms {
                    stage4_budget_ms = stage4_budget_ms.max(ovr / 3);
                }
                let base_deadline_ms = override_ms.unwrap_or(LM_CONVERSION_DEADLINE_MS);
                let total_deadline_ms = base_deadline_ms.max(stage4_budget_ms.saturating_add(40));
                lm_deadline = stage4_t0 + Duration::from_millis(u64::from(total_deadline_ms));
                let (shortlist_prio, stage5_prio) = bias
                    .as_deref()
                    .filter(|b| b.has_ranking_bias())
                    .map(|active_bias| {
                        Self::select_bias_priority_paths(
                            view,
                            text,
                            &paths,
                            &base_costs,
                            active_bias,
                        )
                    })
                    .unwrap_or_default();
                let (outcome, fact) = apply_lm_rerank_factorized_with_bias_and_budget(
                    view,
                    &mut base_costs,
                    &paths,
                    reranker,
                    lm_left_context,
                    true,
                    &shortlist_prio,
                    stage4_budget_ms,
                );
                stage4_bias_priority = stage5_prio;
                lm_outcome = outcome;
                factorized_override = fact;
                if matches!(lm_outcome, LmRerankOutcome::TimedOut) {
                    lm_veto_timed_out = true;
                }
            }
            let mut base_chosen = if base_costs.len() == paths.len() {
                base_costs
                    .iter()
                    .enumerate()
                    .min_by_key(|&(idx, &cost)| (cost, idx))
                    .map_or(0, |(idx, _)| idx)
            } else {
                let choice = self.ranker.choose_sentence(&sentence_req);
                if choice < paths.len() {
                    choice
                } else {
                    0
                }
            };
            let pass1_best_idx = base_chosen;
            if let LmRerankOutcome::Scored {
                ref mut scores,
                virtual_period,
            } = lm_outcome
            {
                let strict_splice = self.try_splice_disjoint_node_edits(
                    &lattice,
                    &paths,
                    &path_nodes,
                    &pre_lm_costs,
                    &base_costs,
                    scores,
                    pass1_best_idx,
                    &[],
                    lm_left_context,
                    -75,
                );
                let mut relaxed_splice = self.try_splice_disjoint_node_edits(
                    &lattice,
                    &paths,
                    &path_nodes,
                    &pre_lm_costs,
                    &base_costs,
                    scores,
                    pass1_best_idx,
                    &[],
                    lm_left_context,
                    -10,
                );
                let mut overlap_cleared_factorized = false;
                if strict_splice.is_none()
                    && relaxed_splice.is_none()
                    && factorized_override.is_some()
                {
                    if let Some((p0_scored_idx, _)) = pre_lm_costs
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
                        .min_by_key(|&(idx, &c)| (c, idx))
                    {
                        if p0_scored_idx != pass1_best_idx {
                            relaxed_splice = self.try_splice_disjoint_node_edits(
                                &lattice,
                                &paths,
                                &path_nodes,
                                &pre_lm_costs,
                                &base_costs,
                                scores,
                                p0_scored_idx,
                                &[],
                                lm_left_context,
                                -10,
                            );
                            overlap_cleared_factorized = relaxed_splice.is_some();
                        }
                    }
                }
                let strict_splice_surf = strict_splice.as_ref().map(|s| s.path.surface());
                let mut ran_beam_pass2 = false;
                if let Some(reranker) = lm {
                    let elapsed_ms =
                        stage4_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                    let rem_ms = stage4_budget_ms.saturating_sub(elapsed_ms);
                    let reading_char_len = reading_char_count;
                    let eff_chars = reading_char_len.saturating_add(left_ctx_chars.div_ceil(2));
                    let n_segs = paths.get(pass1_best_idx).map_or(0, |p| p.segments.len());
                    let pass2_k = if n_segs >= 5 && eff_chars > 20 {
                        28
                    } else if n_segs >= 5 {
                        24
                    } else {
                        18
                    };
                    let pass3_k = if n_segs >= 5 && eff_chars > 20 {
                        24
                    } else if n_segs >= 5 {
                        20
                    } else {
                        14
                    };
                    if rem_ms >= 48 && !reading.has_recoverable_stray_romaji() {
                        if let BeamRefineOutcome::ScoredBatch(batch2) = self.try_refine_stage4_beam(
                            text,
                            &lattice,
                            &paths,
                            &path_nodes,
                            &pre_lm_costs,
                            &base_costs,
                            scores,
                            pass1_best_idx,
                            strict_splice.as_ref(),
                            relaxed_splice.as_ref(),
                            bias.as_deref(),
                            reranker,
                            lm_left_context,
                            virtual_period,
                            pass2_k,
                            rem_ms.saturating_sub(2),
                        ) {
                            ran_beam_pass2 = true;
                            let mut promoted_pass2 = false;
                            for (new_i, sp) in batch2.newly_scored.into_iter().enumerate() {
                                let surf = sp.path.surface();
                                let rec_idx = if let Some(existing_idx) =
                                    paths.iter().position(|p| p.surface() == surf)
                                {
                                    pre_lm_costs[existing_idx] = sp.pre_cost;
                                    base_costs[existing_idx] = sp.eff_cost;
                                    scores[existing_idx] = sp.score;
                                    existing_idx
                                } else {
                                    let idx = paths.len();
                                    paths.push(sp.path);
                                    path_nodes.push(sp.nodes);
                                    pre_lm_costs.push(sp.pre_cost);
                                    base_costs.push(sp.eff_cost);
                                    scores.push(sp.score);
                                    idx
                                };
                                if let Some(active_bias) =
                                    bias.as_deref().filter(|b| b.has_ranking_bias())
                                {
                                    if (active_bias.path_introduces_exact_context_term(
                                        &paths[0],
                                        &paths[rec_idx],
                                    ) || active_bias.path_introduces_exact_context_term(
                                        &paths[base_chosen],
                                        &paths[rec_idx],
                                    )) && !stage4_bias_priority.contains(&rec_idx)
                                    {
                                        stage4_bias_priority.push(rec_idx);
                                    }
                                }
                                if batch2.promoted_in_new == Some(new_i) {
                                    base_chosen = rec_idx;
                                    promoted_pass2 = true;
                                }
                            }
                            // Pass 2 directly LM-scored any valid multi-span splice (`strict`
                            // or `relaxed`, including against `P_0`), and any combination not
                            // materialized by `try_splice_disjoint_node_edits` failed its
                            // clamping/safety checks; never keep an unverified Pass-1 linear
                            // `factorized_override` after Pass 2 has run.
                            let _ = overlap_cleared_factorized;
                            factorized_override = None;

                            // Post-Pass-2 multi-span coordinate-ascent splice + Pass 3:
                            // combines disjoint single-clause improvements scored in
                            // Pass 1 & Pass 2 and sweeps remaining unscored bunsetsus
                            // on 5+-segment sentences.
                            let mut extra_anchors = vec![pass1_best_idx];
                            if let Some(ref s_surf) = strict_splice_surf {
                                if let Some(s_idx) =
                                    paths.iter().position(|p| p.surface() == *s_surf)
                                {
                                    if !extra_anchors.contains(&s_idx) {
                                        extra_anchors.push(s_idx);
                                    }
                                }
                            }
                            let pass2_strict_splice = self.try_splice_disjoint_node_edits(
                                &lattice,
                                &paths,
                                &path_nodes,
                                &pre_lm_costs,
                                &base_costs,
                                scores,
                                base_chosen,
                                &extra_anchors,
                                lm_left_context,
                                -75,
                            );
                            let pass2_relaxed_splice = self.try_splice_disjoint_node_edits(
                                &lattice,
                                &paths,
                                &path_nodes,
                                &pre_lm_costs,
                                &base_costs,
                                scores,
                                base_chosen,
                                &extra_anchors,
                                lm_left_context,
                                -10,
                            );
                            let mut ran_beam_pass3 = false;
                            let pass2_changed = promoted_pass2
                                || pass2_strict_splice.is_some()
                                || pass2_relaxed_splice.is_some();
                            if pass2_changed
                                || (n_segs >= 5 && (25..=76).contains(&reading_char_len))
                            {
                                let eff_pass3_k = if !pass2_changed && reading_char_len > 56 {
                                    10
                                } else {
                                    pass3_k
                                };
                                let elapsed3_ms =
                                    stage4_t0.elapsed().as_millis().min(u128::from(u32::MAX))
                                        as u32;
                                let rem3_ms = stage4_budget_ms.saturating_sub(elapsed3_ms);
                                if rem3_ms >= 45 {
                                    if let BeamRefineOutcome::ScoredBatch(batch3) = self
                                        .try_refine_stage4_beam(
                                            text,
                                            &lattice,
                                            &paths,
                                            &path_nodes,
                                            &pre_lm_costs,
                                            &base_costs,
                                            scores,
                                            base_chosen,
                                            pass2_strict_splice.as_ref(),
                                            pass2_relaxed_splice.as_ref(),
                                            bias.as_deref(),
                                            reranker,
                                            lm_left_context,
                                            virtual_period,
                                            eff_pass3_k,
                                            rem3_ms.saturating_sub(2),
                                        )
                                    {
                                        ran_beam_pass3 = true;
                                        let pre_pass3_chosen = base_chosen;
                                        for (new_i, sp) in
                                            batch3.newly_scored.into_iter().enumerate()
                                        {
                                            let surf = sp.path.surface();
                                            let rec_idx = if let Some(existing_idx) =
                                                paths.iter().position(|p| p.surface() == surf)
                                            {
                                                pre_lm_costs[existing_idx] = sp.pre_cost;
                                                base_costs[existing_idx] = sp.eff_cost;
                                                scores[existing_idx] = sp.score;
                                                existing_idx
                                            } else {
                                                let idx = paths.len();
                                                paths.push(sp.path);
                                                path_nodes.push(sp.nodes);
                                                pre_lm_costs.push(sp.pre_cost);
                                                base_costs.push(sp.eff_cost);
                                                scores.push(sp.score);
                                                idx
                                            };
                                            if let Some(active_bias) =
                                                bias.as_deref().filter(|b| b.has_ranking_bias())
                                            {
                                                if (active_bias.path_introduces_exact_context_term(
                                                    &paths[0],
                                                    &paths[rec_idx],
                                                ) || active_bias
                                                    .path_introduces_exact_context_term(
                                                        &paths[base_chosen],
                                                        &paths[rec_idx],
                                                    ))
                                                    && !stage4_bias_priority.contains(&rec_idx)
                                                {
                                                    stage4_bias_priority.push(rec_idx);
                                                }
                                            }
                                            if batch3.promoted_in_new == Some(new_i) {
                                                base_chosen = rec_idx;
                                                factorized_override = None;
                                            }
                                        }
                                        if batch3.tested_splice {
                                            factorized_override = None;
                                        }
                                        if !extra_anchors.contains(&pre_pass3_chosen) {
                                            extra_anchors.push(pre_pass3_chosen);
                                        }
                                        if let Some(pass3_strict_splice) = self
                                            .try_splice_disjoint_node_edits(
                                                &lattice,
                                                &paths,
                                                &path_nodes,
                                                &pre_lm_costs,
                                                &base_costs,
                                                scores,
                                                base_chosen,
                                                &extra_anchors,
                                                lm_left_context,
                                                -75,
                                            )
                                        {
                                            let elapsed_v_ms = stage4_t0
                                                .elapsed()
                                                .as_millis()
                                                .min(u128::from(u32::MAX))
                                                as u32;
                                            let rem_v_ms =
                                                stage4_budget_ms.saturating_sub(elapsed_v_ms);
                                            if rem_v_ms >= 20 {
                                                if let BeamRefineOutcome::ScoredBatch(v_batch) =
                                                    self.try_refine_stage4_beam(
                                                        text,
                                                        &lattice,
                                                        &paths,
                                                        &path_nodes,
                                                        &pre_lm_costs,
                                                        &base_costs,
                                                        scores,
                                                        base_chosen,
                                                        Some(&pass3_strict_splice),
                                                        None,
                                                        bias.as_deref(),
                                                        reranker,
                                                        lm_left_context,
                                                        virtual_period,
                                                        2,
                                                        rem_v_ms,
                                                    )
                                                {
                                                    for (new_i, sp) in
                                                        v_batch.newly_scored.into_iter().enumerate()
                                                    {
                                                        let surf = sp.path.surface();
                                                        let rec_idx = if let Some(existing_idx) =
                                                            paths
                                                                .iter()
                                                                .position(|p| p.surface() == surf)
                                                        {
                                                            pre_lm_costs[existing_idx] =
                                                                sp.pre_cost;
                                                            base_costs[existing_idx] = sp.eff_cost;
                                                            scores[existing_idx] = sp.score;
                                                            existing_idx
                                                        } else {
                                                            let idx = paths.len();
                                                            paths.push(sp.path);
                                                            path_nodes.push(sp.nodes);
                                                            pre_lm_costs.push(sp.pre_cost);
                                                            base_costs.push(sp.eff_cost);
                                                            scores.push(sp.score);
                                                            idx
                                                        };
                                                        if v_batch.promoted_in_new == Some(new_i) {
                                                            base_chosen = rec_idx;
                                                            factorized_override = None;
                                                        }
                                                    }
                                                }
                                            } else {
                                                let surf = pass3_strict_splice.path.surface();
                                                if let Some(existing_idx) =
                                                    paths.iter().position(|p| p.surface() == surf)
                                                {
                                                    pre_lm_costs[existing_idx] =
                                                        pass3_strict_splice.pre_cost;
                                                    base_costs[existing_idx] =
                                                        pass3_strict_splice.eff_cost;
                                                    scores[existing_idx] =
                                                        pass3_strict_splice.score;
                                                    base_chosen = existing_idx;
                                                    factorized_override = None;
                                                } else {
                                                    let idx = paths.len();
                                                    paths.push(pass3_strict_splice.path);
                                                    path_nodes.push(pass3_strict_splice.nodes);
                                                    pre_lm_costs.push(pass3_strict_splice.pre_cost);
                                                    base_costs.push(pass3_strict_splice.eff_cost);
                                                    scores.push(pass3_strict_splice.score);
                                                    base_chosen = idx;
                                                    factorized_override = None;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if !ran_beam_pass3 {
                                if let Some(sp) = pass2_strict_splice {
                                    let surf = sp.path.surface();
                                    if let Some(existing_idx) =
                                        paths.iter().position(|p| p.surface() == surf)
                                    {
                                        pre_lm_costs[existing_idx] = sp.pre_cost;
                                        base_costs[existing_idx] = sp.eff_cost;
                                        scores[existing_idx] = sp.score;
                                        base_chosen = existing_idx;
                                        factorized_override = None;
                                    } else {
                                        let idx = paths.len();
                                        paths.push(sp.path);
                                        path_nodes.push(sp.nodes);
                                        pre_lm_costs.push(sp.pre_cost);
                                        base_costs.push(sp.eff_cost);
                                        scores.push(sp.score);
                                        base_chosen = idx;
                                        factorized_override = None;
                                    }
                                }
                            }
                        }
                    }
                }
                if !ran_beam_pass2 {
                    if let Some(SplicedNodePath {
                        path: spliced_path,
                        nodes: spliced_nodes,
                        pre_cost: spliced_pre,
                        eff_cost: spliced_eff,
                        score: spliced_score,
                    }) = strict_splice
                    {
                        if let Some(existing_idx) = paths
                            .iter()
                            .position(|p| p.surface() == spliced_path.surface())
                        {
                            pre_lm_costs[existing_idx] = spliced_pre;
                            base_costs[existing_idx] = spliced_eff;
                            scores[existing_idx] = spliced_score;
                            base_chosen = existing_idx;
                            factorized_override = None;
                        } else {
                            let new_idx = paths.len();
                            paths.push(spliced_path);
                            path_nodes.push(spliced_nodes);
                            pre_lm_costs.push(spliced_pre);
                            base_costs.push(spliced_eff);
                            scores.push(spliced_score);
                            base_chosen = new_idx;
                            factorized_override = None;
                        }
                    }
                }
            }
            if let Some(active_bias) = bias.as_deref().filter(|b| b.has_ranking_bias()) {
                // Stage 5 evaluates bias overrides over the natural lattice paths,
                // `base_chosen`, and the bounded `stage4_bias_priority` paths that
                // were directly scored and vetted by `Soh-LM` in Stage 4.
                let natural_limit = natural_paths_len.min(CONTEXT_PLAN_PATHS).min(paths.len());
                let max_prio = stage4_bias_priority
                    .iter()
                    .copied()
                    .max()
                    .map_or(0, |m| m + 1);
                let stage5_len = natural_limit
                    .max(base_chosen + 1)
                    .max(max_prio)
                    .min(paths.len());
                let (best_index, eff_cost) = select_stage5_bias_winner(
                    view,
                    text,
                    &paths[..stage5_len],
                    &base_costs[..stage5_len],
                    &pre_lm_costs[..stage5_len],
                    base_chosen,
                    natural_limit,
                    &stage4_bias_priority,
                    active_bias,
                    lm,
                    lm_left_context,
                    &lm_outcome,
                    lm_deadline,
                    &mut lm_veto_checks,
                    &mut lm_veto_timed_out,
                    &mut lm_vetoed_surfaces,
                );
                chosen_effective_cost = eff_cost;
                if best_index != base_chosen {
                    factorized_override = None;
                }
                best_index
            } else {
                base_chosen
            }
        } else {
            let choice = self.ranker.choose_sentence(&SentenceRequest {
                reading: text,
                paths: &paths,
            });
            if choice < paths.len() {
                choice
            } else {
                0
            }
        };

        // Full-reading ephemeral vocabulary check.
        if let Some(active_bias) = bias.as_deref() {
            if let Some(ephemeral) = active_bias.ephemeral_for(text) {
                let eph_bonus =
                    active_bias.segment_bonus(None, text, &ephemeral.surface, &[], true);
                let eph_cost = EPHEMERAL_CANDIDATE_COST.saturating_sub(eph_bonus);
                if eph_cost < chosen_effective_cost {
                    return ConversionPlan {
                        segments: vec![SegmentPlan {
                            range: range.clone(),
                            left_context: Some(specials.bos_right),
                            right_context: Some(specials.eos_left),
                            shown: ephemeral.surface.clone(),
                            searched: true,
                            clean_reading: None,
                            raw_fallback: None,
                        }],
                        paths: Vec::new(),
                        chosen: 0,
                        bias,
                    };
                }
            }
        }

        let effective_path_idx = factorized_override
            .as_ref()
            .map_or(chosen, |ov| ov.base_path_idx);
        let best;
        let path: &[u32] = match path_nodes.get(effective_path_idx) {
            Some(path) => path,
            None => match lattice.best_path(&forward, sentence_end) {
                Some(path) => {
                    best = path;
                    &best
                }
                None => return unconverted(true, bias),
            },
        };

        let Some((mut segments, seg_lattice_costs, seg_last_right_ids)) =
            build_segments_with_metrics(&lattice, path, range.start, view)
        else {
            return unconverted(true, bias);
        };

        let used_factorized = if let Some(ref ov) = factorized_override {
            let mut applied = false;
            for (seg_idx, alt_surface) in &ov.replacements {
                if let Some(seg) = segments.get_mut(*seg_idx) {
                    seg.shown = alt_surface.clone();
                    applied = true;
                }
            }
            applied
        } else {
            false
        };

        let virtual_period = match &lm_outcome {
            LmRerankOutcome::Scored { virtual_period, .. } => *virtual_period,
            _ => None,
        };

        if let Some(active_bias) = bias.as_deref().filter(|b| b.has_ranking_bias()) {
            promote_segment_biases(
                view,
                reading,
                active_bias,
                paths.get(effective_path_idx),
                &mut segments,
                &seg_lattice_costs,
                &seg_last_right_ids,
                false,
                lm,
                lm_left_context,
                virtual_period,
                lm_deadline,
                &lm_vetoed_surfaces,
                &mut lm_veto_checks,
                &mut lm_veto_timed_out,
            );
        }

        if let Some(reranker) = lm {
            if !lm_veto_timed_out && reading.has_recoverable_stray_romaji() {
                if let Some(recovered_segments) = self.try_recover_stray_consonants(
                    reading,
                    range,
                    &segments,
                    path,
                    &lattice,
                    bias.as_deref(),
                    reranker,
                    lm_left_context,
                    virtual_period,
                    lm_deadline,
                    &lm_vetoed_surfaces,
                    &mut lm_veto_checks,
                    &mut lm_veto_timed_out,
                ) {
                    return ConversionPlan {
                        segments: recovered_segments,
                        paths: Vec::new(),
                        chosen: 0,
                        bias,
                    };
                }
            }
        }

        ConversionPlan {
            segments,
            paths: if used_factorized { Vec::new() } else { paths },
            chosen: if used_factorized { 0 } else { chosen },
            bias,
        }
    }

    /// Builds the candidate list of one segment of a plan. `None` when the
    /// plan has no such segment.
    pub fn list(
        &self,
        reading: &Reading,
        plan: &ConversionPlan,
        index: usize,
    ) -> Option<ConvertedSegment> {
        let segment = plan.segments.get(index)?;
        if !segment.searched {
            return Some(self.unsearched_segment(reading, segment.range.clone()));
        }
        let prev_surface = index
            .checked_sub(1)
            .and_then(|prev| plan.segments.get(prev))
            .map(|prev| prev.shown.as_str());
        if let Some(clean_reading) = segment.clean_reading.as_deref() {
            return Some(self.stray_recovered_segment(
                reading,
                segment,
                clean_reading,
                prev_surface,
                plan.bias.as_deref(),
            ));
        }
        let sentence = (!plan.paths.is_empty()).then_some(SentenceContext {
            paths: &plan.paths,
            chosen: plan.chosen,
            segment: index,
        });
        Some(self.segment_with(
            reading,
            segment.range.clone(),
            segment.left_context,
            segment.right_context,
            Some(&segment.shown),
            prev_surface,
            sentence,
            plan.bias.as_deref(),
        ))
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

    /// Converts a range of a reading as one segment whose extent the user
    /// fixed (contract section 4.5).
    pub fn convert_as_one(&self, reading: &Reading, range: Range<usize>) -> ConvertedSegment {
        self.convert_as_one_with(reading, range, None, None)
    }

    /// Like [`Engine::convert_as_one`], applying an optional frozen snapshot
    /// of session work context, short-term adaptation, and personal learning.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn convert_as_one_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        prev_surface: Option<&str>,
        bias: Option<Arc<ConversionBias>>,
    ) -> ConvertedSegment {
        self.convert_as_one_with_neighbors(reading, range, prev_surface, &[], &[], bias)
    }

    /// Like [`Engine::convert_as_one_with`], also preserving `PairRanker`
    /// collocation cues from surrounding `(surface, reading)` segments in the
    /// active conversion while keeping `SegmentRequest::sentence == None`.
    pub(crate) fn convert_as_one_with_neighbors(
        &self,
        reading: &Reading,
        range: Range<usize>,
        prev_surface: Option<&str>,
        left_neighbors: &[(&str, &str)],
        right_neighbors: &[(&str, &str)],
        bias: Option<Arc<ConversionBias>>,
    ) -> ConvertedSegment {
        if range.len() > MAX_READING_CHARS {
            return self.unsearched_segment(reading, range);
        }
        let left_context = Some(self.dictionary.specials().bos_right);
        let spelling = reading.spelling(range.clone(), &self.romaji);
        let request = SegmentRequest {
            reading: reading.slice(range.clone()),
            spelling: &spelling,
            left_context,
            right_context: None,
            with_words: self.ranker.needs().words || bias.is_some(),
            sentence: None,
        };
        let candidates = self.candidates_with_neighbors(
            &request,
            prev_surface,
            left_neighbors,
            right_neighbors,
            bias.as_deref(),
        );
        ConvertedSegment {
            range,
            spelling,
            candidates,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn segment_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        left_context: Option<u16>,
        right_context: Option<u16>,
        shown: Option<&str>,
        prev_surface: Option<&str>,
        sentence: Option<SentenceContext<'_>>,
        bias: Option<&ConversionBias>,
    ) -> ConvertedSegment {
        let spelling = reading.spelling(range.clone(), &self.romaji);
        let request = SegmentRequest {
            reading: reading.slice(range.clone()),
            spelling: &spelling,
            left_context,
            right_context,
            with_words: self.ranker.needs().words || bias.is_some(),
            sentence,
        };
        let mut candidates = self.candidates_with(&request, prev_surface, bias);
        if let Some(shown) = shown {
            put_first(&mut candidates, shown);
        }
        ConvertedSegment {
            range,
            spelling,
            candidates,
        }
    }

    /// A segment that is too long to search: the reading, and its katakana
    /// when that differs.
    fn unsearched_segment(&self, reading: &Reading, range: Range<usize>) -> ConvertedSegment {
        let text = reading.slice(range.clone());
        let mut candidates = vec![ListedCandidate {
            id: 1,
            surface: text.to_owned(),
            source: CandidateSource::KanaFallback,
            cost: UNRANKED_COST,
        }];
        let katakana = to_katakana(text);
        if katakana != text {
            candidates.push(ListedCandidate {
                id: 2,
                surface: katakana,
                source: CandidateSource::KatakanaFallback,
                cost: UNRANKED_COST,
            });
        }
        ConvertedSegment {
            spelling: reading.spelling(range.clone(), &self.romaji),
            range,
            candidates,
        }
    }

    /// Builds the candidate list for one segment, in display order.
    pub fn candidates(&self, request: &SegmentRequest<'_>) -> Vec<ListedCandidate> {
        self.candidates_with(request, None, None)
    }

    pub(super) fn candidates_with(
        &self,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        bias: Option<&ConversionBias>,
    ) -> Vec<ListedCandidate> {
        self.candidates_with_neighbors(request, prev_surface, &[], &[], bias)
    }

    fn candidates_with_neighbors(
        &self,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        left_neighbors: &[(&str, &str)],
        right_neighbors: &[(&str, &str)],
        bias: Option<&ConversionBias>,
    ) -> Vec<ListedCandidate> {
        let ranked = self.ranked_candidates_with_neighbors(
            request,
            prev_surface,
            left_neighbors,
            right_neighbors,
            bias,
            true,
        );
        ranked
            .into_iter()
            .map(|(orig_idx, candidate)| ListedCandidate {
                id: orig_idx as u64 + 1,
                surface: candidate.surface,
                source: candidate.source,
                cost: candidate.cost,
            })
            .collect()
    }

    fn ranked_candidates_with_neighbors(
        &self,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        left_neighbors: &[(&str, &str)],
        right_neighbors: &[(&str, &str)],
        bias: Option<&ConversionBias>,
        include_personal_oov: bool,
    ) -> Vec<(usize, Candidate)> {
        let mut generated: Vec<Candidate> = Vec::new();
        for generator in &self.generators {
            generator.generate(&self.dictionary, request, &mut generated);
        }
        if let Some(bias) = bias {
            EphemeralVocabularyGenerator::new(bias.ephemeral_entries())
                .generate(request, &mut generated);
            if include_personal_oov {
                bias.generate_personal_oov_candidates(
                    self.dictionary.view(),
                    request,
                    prev_surface,
                    &mut generated,
                );
            }
        }

        let mut unique = merge_duplicates(generated);
        if unique.is_empty() {
            unique.push(Candidate::form(
                request.reading.to_owned(),
                CandidateSource::KanaFallback,
            ));
        }

        let intra_left_owned = if self.ranker.needs().sentence_paths > 0
            && left_neighbors.is_empty()
            && request.sentence.is_none_or(|ctx| ctx.segment == 0)
        {
            let raw_ctx = bias.and_then(ConversionBias::lm_left_context);
            let clause_ctx = current_clause_left_context(raw_ctx);
            let words =
                extract_intra_clause_left_words(self.dictionary.view(), raw_ctx, clause_ctx);
            if let Some(last) = words.last() {
                if last.is_bridge {
                    let start = words.len().saturating_sub(2);
                    words[start..].to_vec()
                } else {
                    let req_starts_with_particle =
                        self.dictionary.ranking_view().is_some_and(|_| {
                            request
                                .reading
                                .starts_with(['を', 'が', 'に', 'へ', 'で', 'と', 'の', 'な', 'て'])
                        });
                    let req_has_bound_suffix = matches!(
                        last.pos_cls,
                        crate::dict::ranking::POS_NOMINAL | crate::dict::ranking::POS_PROPER_NOUN
                    ) && last.right != 0
                        && self.dictionary.ranking_view().is_some_and(|rv| {
                            let dv = self.dictionary.view();
                            unique.iter().any(|c| {
                                c.words.first().is_some_and(|w| {
                                    w.from_dictionary
                                        && rv.pos_class(w.left) == crate::dict::ranking::POS_OTHER
                                        && !dv.is_boundary(last.right, w.left)
                                })
                            })
                        });
                    if req_starts_with_particle || req_has_bound_suffix {
                        vec![last.clone()]
                    } else {
                        Vec::new()
                    }
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let intra_left_refs: Vec<(&str, &str)> = intra_left_owned
            .iter()
            .map(|w| (w.surface.as_str(), w.reading.as_str()))
            .collect();
        let effective_left = if !intra_left_refs.is_empty() {
            intra_left_refs.as_slice()
        } else {
            left_neighbors
        };
        let neighbor_bonuses =
            neighbor_pair_bonuses(&self.dictionary, &unique, effective_left, right_neighbors);
        let mut order = match (bias, neighbor_bonuses.is_empty()) {
            (Some(bias), true) => {
                let bonuses =
                    bias.candidate_bonuses(self.dictionary.view(), request, prev_surface, &unique);
                self.ranker.rank_with_bonuses(request, &unique, &bonuses)
            }
            (Some(bias), false) => {
                let mut bonuses =
                    bias.candidate_bonuses(self.dictionary.view(), request, prev_surface, &unique);
                for (slot, extra) in bonuses.iter_mut().zip(&neighbor_bonuses) {
                    *slot = slot.saturating_add(*extra);
                }
                self.ranker.rank_with_bonuses(request, &unique, &bonuses)
            }
            (None, false) => self
                .ranker
                .rank_with_bonuses(request, &unique, &neighbor_bonuses),
            (None, true) => self.ranker.rank(request, &unique),
        };
        if !is_permutation(&order, unique.len()) {
            order = (0..unique.len()).collect();
        }

        let mut slots: Vec<Option<Candidate>> = unique.into_iter().map(Some).collect();
        let mut ranked = Vec::with_capacity(slots.len());
        for index in order {
            if let Some(candidate) = slots.get_mut(index).and_then(Option::take) {
                ranked.push((index, candidate));
            }
        }
        ranked
    }

    /// Scores whole-sentence `paths` via [`Ranker::sentence_costs`] and folds in
    /// intra-clause cross-boundary `PairRanker` deltas from `lm_left_context`
    /// whenever a multi-path `PairRanker` is active (`needs.sentence_paths > 0`).
    pub(super) fn sentence_costs_with_left_context(
        &self,
        sentence: &SentenceRequest<'_>,
        lm_left_context: Option<&str>,
    ) -> Vec<i64> {
        let mut costs = self.ranker.sentence_costs(sentence);
        if self.ranker.needs().sentence_paths == 0 || costs.len() != sentence.paths.len() {
            return costs;
        }
        let clause_ctx = current_clause_left_context(lm_left_context);
        let left_words =
            extract_intra_clause_left_words(self.dictionary.view(), lm_left_context, clause_ctx);
        if left_words.is_empty() {
            return costs;
        }
        let deltas =
            intra_clause_sentence_pair_deltas(&self.dictionary, sentence.paths, &left_words);
        for (cost, delta) in costs.iter_mut().zip(deltas) {
            *cost = cost.saturating_sub(delta);
        }
        costs
    }

    /// Enriches `paths` and `path_nodes` with local 1-word, 2-word, and 3-word
    /// morpheme-window confusion-set probes around the `PairRanker`-best base path.
    ///
    /// Probing at the morpheme-window level (holding surrounding inflectional
    /// auxiliaries and particles fixed) avoids both inter-clause and intra-bunsetsu
    /// combinatorial crowding (`居る` / `為て` / `事`) so genuine content-word
    /// homophones and compound merges in every clause reach Stage 4 LM scoring.
    #[allow(clippy::too_many_arguments)]
    fn expand_local_confusion_probes(
        &self,
        reading_text: &str,
        lm_left_context: Option<&str>,
        bias: Option<&ConversionBias>,
        lattice: &Lattice<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        seen: &mut HashSet<String>,
    ) {
        let specials = *self.dictionary.specials();
        let init_req = SentenceRequest {
            reading: reading_text,
            paths,
        };
        let mut init_costs = self.sentence_costs_with_left_context(&init_req, lm_left_context);
        if init_costs.len() != paths.len() {
            init_costs = paths.iter().map(|p| p.cost).collect();
        }
        let Some((p0_idx, _)) = init_costs
            .iter()
            .enumerate()
            .min_by_key(|&(idx, &cost)| (cost, idx))
        else {
            return;
        };
        let Some(p0_nodes) = path_nodes.get(p0_idx).cloned() else {
            return;
        };
        let n_words = p0_nodes.len();
        if n_words == 0 || (n_words == 1 && paths[p0_idx].words[0].reading.chars().count() > 12) {
            return;
        }
        let bos = Some(specials.bos_right);
        let eos = Some(specials.eos_left);

        // 0. Context-term & learned-term exact lattice anchoring: guarantees that
        // any word explicitly present in `WorkContext` (`terms` / `ephemeral`),
        // session adaptation (`M3`), or personal learning (`M4`) whose reading
        // occurs inside `reading_text` is synthesized into `paths` even across
        // base-path word-boundary mismatches (`dict_reseg`) or deep homophone ranks.
        if let Some(active_bias) = bias.filter(|b| b.has_ranking_bias()) {
            let matched_terms =
                active_bias.matching_context_terms(self.dictionary.view(), reading_text);
            if !matched_terms.is_empty() {
                let mut byte_to_char = HashMap::with_capacity(reading_text.len() + 1);
                let mut c_idx = 0usize;
                for (b_idx, _) in reading_text.char_indices() {
                    byte_to_char.insert(b_idx, c_idx);
                    c_idx += 1;
                }
                byte_to_char.insert(reading_text.len(), c_idx);

                let mut ctx_term_edits: Vec<(Range<usize>, Vec<u32>)> = Vec::new();
                for (t_read, t_subs) in matched_terms {
                    for (b_start, _) in reading_text.match_indices(&t_read) {
                        let b_end = b_start + t_read.len();
                        let (Some(&c_start), Some(&c_end)) =
                            (byte_to_char.get(&b_start), byte_to_char.get(&b_end))
                        else {
                            continue;
                        };
                        if c_start >= c_end {
                            continue;
                        }
                        let Some(w_start) = (0..n_words)
                            .find(|&i| lattice.node(p0_nodes[i]).is_some_and(|n| n.end > c_start))
                        else {
                            continue;
                        };
                        let w_end = (w_start..n_words)
                            .find(|&i| lattice.node(p0_nodes[i]).is_some_and(|n| n.start >= c_end))
                            .unwrap_or(n_words);
                        if w_start >= w_end {
                            continue;
                        }
                        let (Some(first_n), Some(last_n)) = (
                            lattice.node(p0_nodes[w_start]),
                            lattice.node(p0_nodes[w_end - 1]),
                        ) else {
                            continue;
                        };
                        let outer_start = first_n.start;
                        let outer_end = last_n.end;
                        let outer_left = if w_start == 0 {
                            bos
                        } else {
                            lattice.node(p0_nodes[w_start - 1]).map(|n| n.right)
                        };
                        let outer_right = if w_end == n_words {
                            eos
                        } else {
                            lattice.node(p0_nodes[w_end]).map(|n| n.left)
                        };
                        let mut term_nodes = Vec::with_capacity(t_subs.len());
                        let mut cur_c = c_start;
                        let mut ok_subs = true;
                        for (si, (sr, ss)) in t_subs.iter().enumerate() {
                            let next_c = cur_c + sr.chars().count();
                            let h_left = if si == 0 {
                                (outer_start == c_start).then_some(outer_left).flatten()
                            } else {
                                term_nodes
                                    .last()
                                    .and_then(|&pid| lattice.node(pid))
                                    .map(|n| n.right)
                            };
                            let h_right = (si + 1 == t_subs.len() && outer_end == c_end)
                                .then_some(outer_right)
                                .flatten();
                            if let Some(nid) =
                                lattice.best_exact_surface_node(cur_c..next_c, ss, h_left, h_right)
                            {
                                term_nodes.push(nid);
                                cur_c = next_c;
                            } else {
                                ok_subs = false;
                                break;
                            }
                        }
                        if !ok_subs || term_nodes.is_empty() || cur_c != c_end {
                            continue;
                        }
                        let (Some(first_tn), Some(last_tn)) = (
                            lattice.node(*term_nodes.first().unwrap()),
                            lattice.node(*term_nodes.last().unwrap()),
                        ) else {
                            continue;
                        };
                        let prefix_nodes = if outer_start < c_start {
                            let Some(pre) = lattice.best_subspan_1best(
                                outer_start..c_start,
                                outer_left,
                                Some(first_tn.left),
                            ) else {
                                continue;
                            };
                            pre
                        } else {
                            Vec::new()
                        };
                        let mut suffix_list: Vec<Vec<u32>> = Vec::new();
                        if c_end < outer_end {
                            let Some(suf) = lattice.best_subspan_1best(
                                c_end..outer_end,
                                Some(last_tn.right),
                                outer_right,
                            ) else {
                                continue;
                            };
                            suffix_list.push(suf);
                            if outer_end - c_end == 1 {
                                for exact_suf in lattice.top_exact_span_nodes(
                                    c_end..outer_end,
                                    Some(last_tn.right),
                                    outer_right,
                                    7_000,
                                    8,
                                ) {
                                    let v = vec![exact_suf];
                                    if !suffix_list.contains(&v) {
                                        suffix_list.push(v);
                                    }
                                }
                            } else if outer_end - c_end == 2 {
                                for exact_suf in lattice.top_exact_span_nodes(
                                    c_end..outer_end,
                                    Some(last_tn.right),
                                    outer_right,
                                    6_500,
                                    4,
                                ) {
                                    let v = vec![exact_suf];
                                    if !suffix_list.contains(&v) {
                                        suffix_list.push(v);
                                    }
                                }
                            }
                        } else {
                            suffix_list.push(Vec::new());
                        }
                        let mut recorded_first_edit = false;
                        for suffix_nodes in &suffix_list {
                            let mut repl = Vec::with_capacity(
                                prefix_nodes.len() + term_nodes.len() + suffix_nodes.len(),
                            );
                            repl.extend_from_slice(&prefix_nodes);
                            repl.extend_from_slice(&term_nodes);
                            repl.extend_from_slice(suffix_nodes);
                            if repl.as_slice() != &p0_nodes[w_start..w_end] {
                                let mut spliced =
                                    Vec::with_capacity(n_words - (w_end - w_start) + repl.len());
                                spliced.extend_from_slice(&p0_nodes[..w_start]);
                                spliced.extend_from_slice(&repl);
                                spliced.extend_from_slice(&p0_nodes[w_end..]);
                                if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                                    let sentence = sentence_path(lattice, full_cost, &spliced);
                                    if seen.insert(sentence.surface()) {
                                        paths.push(sentence);
                                        path_nodes.push(spliced);
                                    }
                                    if !recorded_first_edit {
                                        ctx_term_edits.push((w_start..w_end, repl));
                                        recorded_first_edit = true;
                                    }
                                }
                            }
                        }
                    }
                }
                // Synthesize a joint multi-term `WorkContext` candidate combining
                // non-overlapping in-context term matches across separate clauses.
                if ctx_term_edits.len() >= 2 {
                    ctx_term_edits.sort_by_key(|(r, _)| (r.start, r.end));
                    let mut chosen_edits: Vec<(Range<usize>, Vec<u32>)> = Vec::new();
                    for (r, repl) in ctx_term_edits {
                        if chosen_edits
                            .last()
                            .is_none_or(|(prev_r, _)| prev_r.end <= r.start)
                        {
                            chosen_edits.push((r, repl));
                        }
                    }
                    if chosen_edits.len() >= 2 {
                        let mut joint_nodes = Vec::with_capacity(n_words);
                        let mut cur = 0usize;
                        for (r, repl) in &chosen_edits {
                            joint_nodes.extend_from_slice(&p0_nodes[cur..r.start]);
                            joint_nodes.extend_from_slice(repl);
                            cur = r.end;
                        }
                        joint_nodes.extend_from_slice(&p0_nodes[cur..]);
                        if let Some(full_cost) = lattice.path_cost(&joint_nodes, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &joint_nodes);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(joint_nodes);
                            }
                        }
                    }
                }
            }
        }

        // 1. Single-word morpheme confusion-set probes (`w_k` replaced while holding
        // all other morphemes — including trailing auxiliaries/particles — fixed).
        let view = self.dictionary.view();
        let p0_words_snapshot = paths[p0_idx].words.clone();
        let p0_char_len: usize = p0_words_snapshot
            .iter()
            .map(|w| w.reading.chars().count())
            .sum();
        let left_ctx_chars_p0 = lm_left_context
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map_or(0, |c| c.chars().count());
        let is_multi_clause_p0 = (paths[p0_idx].segments.len() >= 3 && p0_char_len >= 21)
            || (left_ctx_chars_p0 >= 15
                && p0_char_len.saturating_add(left_ctx_chars_p0.div_ceil(2)) > 20);
        let is_long_5p_p0 = paths[p0_idx].segments.len() >= 5 && p0_char_len >= 25;
        for k in 0..n_words {
            if is_interior_attached_grammatical_particle(view, &p0_words_snapshot, k) {
                continue;
            }
            let Some(word_node) = lattice.node(p0_nodes[k]) else {
                continue;
            };
            let span = word_node.start..word_node.end;
            let raw_w1_margin = if span.len() == 1 {
                LOCAL_WORD1_SINGLE_CHAR_MARGIN
            } else if is_long_5p_p0 {
                6_800
            } else if is_multi_clause_p0 {
                LOCAL_WORD1_PROBE_MARGIN
            } else {
                5_000
            };
            let word1_margin = if specials.path_cost_margin > 0 {
                raw_w1_margin.min(i64::from(specials.path_cost_margin))
            } else {
                raw_w1_margin
            };
            let left_id = if k == 0 {
                bos
            } else {
                lattice.node(p0_nodes[k - 1]).map(|n| n.right)
            };
            let right_id = if k + 1 == n_words {
                eos
            } else {
                lattice.node(p0_nodes[k + 1]).map(|n| n.left)
            };
            let allow_compound_decomp = span.len() >= 5 && word_node.cost >= 6_500;
            let exact_w1_cap = if is_long_5p_p0 { 16 } else { 12 };
            let mut exact_added = 0usize;
            for exact_nid in lattice.top_exact_span_nodes(
                span.clone(),
                left_id,
                right_id,
                word1_margin,
                exact_w1_cap,
            ) {
                if exact_nid != p0_nodes[k] {
                    let mut spliced = Vec::with_capacity(n_words);
                    spliced.extend_from_slice(&p0_nodes[..k]);
                    spliced.push(exact_nid);
                    spliced.extend_from_slice(&p0_nodes[k + 1..]);
                    if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                        let sentence = sentence_path(lattice, full_cost, &spliced);
                        if seen.insert(sentence.surface()) {
                            paths.push(sentence);
                            path_nodes.push(spliced);
                            exact_added += 1;
                        }
                    }
                }
            }
            let max_sub_probes = 8usize.saturating_sub(exact_added).max(4);
            let mut sub_added = 0usize;
            let mut visited = 0usize;
            lattice.next_best_subspan(
                span.clone(),
                left_id,
                right_id,
                Some(word1_margin),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    if sub_nodes.len() >= 2 && sub_nodes != &p0_nodes[k..=k] {
                        let mut spliced = Vec::with_capacity(n_words - 1 + sub_nodes.len());
                        spliced.extend_from_slice(&p0_nodes[..k]);
                        spliced.extend_from_slice(sub_nodes);
                        spliced.extend_from_slice(&p0_nodes[k + 1..]);
                        if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &spliced);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(spliced);
                                sub_added += 1;
                            }
                        }
                    }
                    sub_added < max_sub_probes && visited < 32
                },
            );
            if allow_compound_decomp {
                let base_sub_cost = left_id
                    .map_or(0, |r| i64::from(view.connection(r, word_node.left)))
                    .saturating_add(i64::from(word_node.cost))
                    .saturating_add(
                        right_id.map_or(0, |l| i64::from(view.connection(word_node.right, l))),
                    );
                let max_sub = base_sub_cost.saturating_add(word1_margin);
                for sub_nodes in
                    lattice.best_predicate_decomp_subspans(span, left_id, right_id, max_sub, 3)
                {
                    let mut spliced = Vec::with_capacity(n_words - 1 + sub_nodes.len());
                    spliced.extend_from_slice(&p0_nodes[..k]);
                    spliced.extend_from_slice(&sub_nodes);
                    spliced.extend_from_slice(&p0_nodes[k + 1..]);
                    if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                        let sentence = sentence_path(lattice, full_cost, &spliced);
                        if is_syntactic_compound_decomposition(view, &paths[p0_idx], &sentence)
                            && seen.insert(sentence.surface())
                        {
                            paths.push(sentence);
                            path_nodes.push(spliced);
                        }
                    }
                }
            }
        }

        // 2. Adjacent 2-word window probes (exact 1-word compound merges + boundary re-splits).
        let word2_margin_p0 = if is_long_5p_p0 {
            6_200
        } else {
            LOCAL_WORD2_PROBE_MARGIN
        };
        let exact_w2_cap_p0 = if is_long_5p_p0 { 6 } else { 4 };
        for k in 0..n_words.saturating_sub(1) {
            let (Some(n0), Some(n1)) = (lattice.node(p0_nodes[k]), lattice.node(p0_nodes[k + 1]))
            else {
                continue;
            };
            let span = n0.start..n1.end;
            if span.len() > MAX_LOCAL_WORD2_PROBE_CHARS {
                continue;
            };
            let orig_split = n0.end;
            let left_id = if k == 0 {
                bos
            } else {
                lattice.node(p0_nodes[k - 1]).map(|n| n.right)
            };
            let right_id = if k + 2 == n_words {
                eos
            } else {
                lattice.node(p0_nodes[k + 2]).map(|n| n.left)
            };
            for exact_nid in lattice.top_exact_span_nodes(
                span.clone(),
                left_id,
                right_id,
                word2_margin_p0,
                exact_w2_cap_p0,
            ) {
                let mut spliced = Vec::with_capacity(n_words - 1);
                spliced.extend_from_slice(&p0_nodes[..k]);
                spliced.push(exact_nid);
                spliced.extend_from_slice(&p0_nodes[k + 2..]);
                if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                    let sentence = sentence_path(lattice, full_cost, &spliced);
                    if seen.insert(sentence.surface()) {
                        paths.push(sentence);
                        path_nodes.push(spliced);
                    }
                }
            }
            let mut added = 0usize;
            let mut visited = 0usize;
            lattice.next_best_subspan(
                span,
                left_id,
                right_id,
                Some(word2_margin_p0),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    let changes_split = sub_nodes
                        .first()
                        .and_then(|&id| lattice.node(id))
                        .is_some_and(|first| first.end != orig_split);
                    let is_joint_two_word_change = sub_nodes.len() == 2
                        && sub_nodes[0] != p0_nodes[k]
                        && sub_nodes[1] != p0_nodes[k + 1];
                    if changes_split || is_joint_two_word_change {
                        let mut spliced = Vec::with_capacity(n_words - 2 + sub_nodes.len());
                        spliced.extend_from_slice(&p0_nodes[..k]);
                        spliced.extend_from_slice(sub_nodes);
                        spliced.extend_from_slice(&p0_nodes[k + 2..]);
                        if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &spliced);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(spliced);
                                added += 1;
                            }
                        }
                    }
                    added < MAX_LOCAL_PROBES_PER_WORD2 && visited < 16
                },
            );
        }

        // 3. Full-bunsetsu (including 1-word over-fused compound bunsetsus ->
        // multi-word `Composed`) and adjacent 2-bunsetsu boundary-crossing probes
        // so 2–5 morpheme intra-clause and cross-clause resegmentations are covered.
        let p0_segments = paths[p0_idx].segments.clone();
        let p0_bunsetsu_margin = if is_multi_clause_p0 && specials.path_cost_margin > 0 {
            i64::from(specials.path_cost_margin)
        } else {
            LOCAL_WORD2_PROBE_MARGIN
        };
        for seg_range in &p0_segments {
            let w_start = seg_range.start;
            let w_end = seg_range.end;
            let min_seg_words = if is_multi_clause_p0 { 1 } else { 2 };
            if w_end.saturating_sub(w_start) < min_seg_words || w_end > n_words {
                continue;
            }
            let (Some(first_node), Some(last_node)) = (
                lattice.node(p0_nodes[w_start]),
                lattice.node(p0_nodes[w_end - 1]),
            ) else {
                continue;
            };
            let span = first_node.start..last_node.end;
            if span.len() < 2 {
                continue;
            }
            let left_id = if w_start == 0 {
                bos
            } else {
                lattice.node(p0_nodes[w_start - 1]).map(|n| n.right)
            };
            let right_id = if w_end == n_words {
                eos
            } else {
                lattice.node(p0_nodes[w_end]).map(|n| n.left)
            };
            let mut added = 0usize;
            let mut visited = 0usize;
            let max_bunsetsu_added = if is_multi_clause_p0 { 3 } else { 2 };
            let max_bunsetsu_vis = if is_multi_clause_p0 { 24 } else { 16 };
            lattice.next_best_subspan(
                span.clone(),
                left_id,
                right_id,
                Some(p0_bunsetsu_margin),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    if sub_nodes != &p0_nodes[w_start..w_end] {
                        let mut spliced =
                            Vec::with_capacity(n_words - (w_end - w_start) + sub_nodes.len());
                        spliced.extend_from_slice(&p0_nodes[..w_start]);
                        spliced.extend_from_slice(sub_nodes);
                        spliced.extend_from_slice(&p0_nodes[w_end..]);
                        if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &spliced);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(spliced);
                                added += 1;
                            }
                        }
                    }
                    added < max_bunsetsu_added && visited < max_bunsetsu_vis
                },
            );
            // Hold trailing particle/auxiliary fixed on `>= 2`-word bunsetsus so stem
            // `Composed` alternatives are not crowded out by particle homophones.
            if is_multi_clause_p0 && w_end - w_start >= 2 {
                let tail_nid = p0_nodes[w_end - 1];
                if let Some(tail_node) = lattice.node(tail_nid) {
                    if tail_node.start > span.start {
                        let stem_span = span.start..tail_node.start;
                        let mut stem_added = 0usize;
                        let mut stem_vis = 0usize;
                        lattice.next_best_subspan(
                            stem_span,
                            left_id,
                            Some(tail_node.left),
                            Some(p0_bunsetsu_margin),
                            &mut |_sc, stem_sub| {
                                stem_vis += 1;
                                if stem_sub != &p0_nodes[w_start..w_end - 1] {
                                    let mut spliced = Vec::with_capacity(
                                        n_words - (w_end - 1 - w_start) + stem_sub.len(),
                                    );
                                    spliced.extend_from_slice(&p0_nodes[..w_start]);
                                    spliced.extend_from_slice(stem_sub);
                                    spliced.extend_from_slice(&p0_nodes[w_end - 1..]);
                                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                        let sentence = sentence_path(lattice, fc, &spliced);
                                        if seen.insert(sentence.surface()) {
                                            paths.push(sentence);
                                            path_nodes.push(spliced);
                                            stem_added += 1;
                                        }
                                    }
                                }
                                stem_added < 3 && stem_vis < 20
                            },
                        );
                    }
                }
            }
        }
        for pair in p0_segments.windows(2) {
            let w_start = pair[0].start;
            let w_mid = pair[0].end;
            let w_end = pair[1].end;
            if w_start >= w_mid || w_mid >= w_end || w_end > n_words {
                continue;
            }
            let (Some(first_node), Some(mid_prev), Some(last_node)) = (
                lattice.node(p0_nodes[w_start]),
                lattice.node(p0_nodes[w_mid - 1]),
                lattice.node(p0_nodes[w_end - 1]),
            ) else {
                continue;
            };
            let span = first_node.start..last_node.end;
            let max_pair_span = if is_long_5p_p0 {
                44
            } else if is_multi_clause_p0 {
                32
            } else {
                24
            };
            if span.len() > max_pair_span {
                continue;
            }
            let mid_pos = mid_prev.end;
            let left_id = if w_start == 0 {
                bos
            } else {
                lattice.node(p0_nodes[w_start - 1]).map(|n| n.right)
            };
            let right_id = if w_end == n_words {
                eos
            } else {
                lattice.node(p0_nodes[w_end]).map(|n| n.left)
            };
            let cross_k = if is_long_5p_p0 { 4 } else { 3 };
            let mut cross_added = 0usize;
            for sub_nodes in lattice.best_boundary_crossing_subspans(
                span.clone(),
                &[mid_pos],
                left_id,
                right_id,
                p0_bunsetsu_margin,
                cross_k,
            ) {
                let mut spliced = Vec::with_capacity(n_words - (w_end - w_start) + sub_nodes.len());
                spliced.extend_from_slice(&p0_nodes[..w_start]);
                spliced.extend_from_slice(&sub_nodes);
                spliced.extend_from_slice(&p0_nodes[w_end..]);
                if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                    let sentence = sentence_path(lattice, full_cost, &spliced);
                    if seen.insert(sentence.surface()) {
                        paths.push(sentence);
                        path_nodes.push(spliced);
                        cross_added += 1;
                    }
                }
            }
            if cross_added < 3 && p0_segments.len() >= 4 {
                let mut vis = 0usize;
                lattice.next_best_subspan(
                    span,
                    left_id,
                    right_id,
                    Some(p0_bunsetsu_margin),
                    &mut |_sc, sub_nodes| {
                        vis += 1;
                        let splits_at_mid = sub_nodes
                            .iter()
                            .filter_map(|&id| lattice.node(id))
                            .any(|n| n.end == mid_pos);
                        if !splits_at_mid && cross_added < 3 {
                            let mut spliced =
                                Vec::with_capacity(n_words - (w_end - w_start) + sub_nodes.len());
                            spliced.extend_from_slice(&p0_nodes[..w_start]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&p0_nodes[w_end..]);
                            if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                                let sentence = sentence_path(lattice, full_cost, &spliced);
                                if seen.insert(sentence.surface()) {
                                    paths.push(sentence);
                                    path_nodes.push(spliced);
                                    cross_added += 1;
                                }
                            }
                        }
                        cross_added < 3 && vis < 20
                    },
                );
            }
        }

        // 4. Adjacent 3-word window probes (merging 3 short fragments into 1–2 words).
        if n_words >= 3 {
            for k in 0..n_words - 2 {
                let (Some(n0), Some(n2)) =
                    (lattice.node(p0_nodes[k]), lattice.node(p0_nodes[k + 2]))
                else {
                    continue;
                };
                let span = n0.start..n2.end;
                if span.len() > MAX_LOCAL_WORD3_PROBE_CHARS {
                    continue;
                }
                let left_id = if k == 0 {
                    bos
                } else {
                    lattice.node(p0_nodes[k - 1]).map(|n| n.right)
                };
                let right_id = if k + 3 == n_words {
                    eos
                } else {
                    lattice.node(p0_nodes[k + 3]).map(|n| n.left)
                };
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span,
                    left_id,
                    right_id,
                    Some(LOCAL_WORD3_PROBE_MARGIN),
                    &mut |_sub_cost, sub_nodes| {
                        visited += 1;
                        if sub_nodes.len() <= 2 && sub_nodes != &p0_nodes[k..k + 3] {
                            let mut spliced = Vec::with_capacity(n_words - 3 + sub_nodes.len());
                            spliced.extend_from_slice(&p0_nodes[..k]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&p0_nodes[k + 3..]);
                            if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                                let sentence = sentence_path(lattice, full_cost, &spliced);
                                if seen.insert(sentence.surface()) {
                                    paths.push(sentence);
                                    path_nodes.push(spliced);
                                    added += 1;
                                }
                            }
                        }
                        added < MAX_LOCAL_PROBES_PER_WORD3 && visited < 16
                    },
                );
            }
        }
    }

    /// Selects up to 3 active-bias-boosted path indices across `paths` (including
    /// local morpheme confusion-set probes within a bounded base-cost margin) so
    /// `B2` work-context, `M3` session-adaptation, and `M4` personal-learning
    /// contenders are guaranteed direct LM evaluation inside Stage 4 `top_k`
    /// without widening Stage 5's `natural_limit` override surface.
    fn select_bias_priority_paths(
        view: View<'_>,
        reading_text: &str,
        paths: &[SentencePath],
        base_costs: &[i64],
        active_bias: &ConversionBias,
    ) -> (Vec<usize>, Vec<usize>) {
        let Some((p0_idx, &p0_cost)) = base_costs
            .iter()
            .enumerate()
            .min_by_key(|&(idx, &cost)| (cost, idx))
        else {
            return (Vec::new(), Vec::new());
        };
        let base_spans = segment_reading_spans(reading_text, &paths[p0_idx]);
        let base_transitions = base_right_transitions(view, reading_text, &paths[p0_idx]);
        let mut boosted: Vec<(i64, usize)> = Vec::new();
        let mut sub_boosted: Vec<(i64, usize)> = Vec::new();
        for (idx, path) in paths.iter().enumerate() {
            if idx == p0_idx {
                continue;
            }
            let raw = base_costs.get(idx).copied().unwrap_or(path.cost);
            let breakdown = active_bias.sentence_bonus_breakdown(
                view,
                reading_text,
                &paths[p0_idx],
                path,
                &base_spans,
                &base_transitions,
            );
            if breakdown.total > 0 {
                let max_passive_gap =
                    if active_bias.path_introduces_exact_context_term(&paths[p0_idx], path) {
                        7_500
                    } else {
                        4_000
                    };
                if breakdown.explicit_or_ephemeral > 0
                    || raw.saturating_sub(p0_cost) <= max_passive_gap
                {
                    boosted.push((raw.saturating_sub(breakdown.total), idx));
                    continue;
                }
            }
            if active_bias.path_introduces_context_subterm(&paths[p0_idx], path)
                && raw.saturating_sub(p0_cost) <= 9_500
            {
                sub_boosted.push((raw.saturating_sub(CONTEXT_WORD_BONUS), idx));
            }
        }
        boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        sub_boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        let has_exact_wc = boosted.iter().any(|&(_, idx)| {
            active_bias.path_introduces_exact_context_term(&paths[p0_idx], &paths[idx])
        });
        let stage5_prio: Vec<usize> = if !has_exact_wc {
            boosted.into_iter().take(3).map(|(_, idx)| idx).collect()
        } else {
            let mut selected_prio: Vec<usize> = Vec::with_capacity(8);
            let mut seen_diff_sigs: HashSet<Vec<String>> = HashSet::new();
            for &(_, idx) in &boosted {
                if selected_prio.len() >= 8 {
                    break;
                }
                let sig: Vec<String> = paths[idx]
                    .words
                    .iter()
                    .filter(|cw| !paths[p0_idx].words.iter().any(|bw| bw == *cw))
                    .map(|cw| cw.surface.clone())
                    .collect();
                if seen_diff_sigs.insert(sig) {
                    selected_prio.push(idx);
                }
            }
            for &(_, idx) in &boosted {
                if selected_prio.len() >= 8 {
                    break;
                }
                if !selected_prio.contains(&idx) {
                    selected_prio.push(idx);
                }
            }
            selected_prio
        };
        let mut shortlist_prio = stage5_prio.clone();
        if !sub_boosted.is_empty() && shortlist_prio.len() < 8 {
            let mut seen_sigs: HashSet<Vec<String>> = HashSet::new();
            let mut added = 0usize;
            for &(_, idx) in &sub_boosted {
                if shortlist_prio.len() >= 8 || added >= 5 {
                    break;
                }
                if shortlist_prio.contains(&idx) {
                    continue;
                }
                let sig: Vec<String> = paths[idx]
                    .words
                    .iter()
                    .filter(|cw| !paths[p0_idx].words.iter().any(|bw| bw == *cw))
                    .map(|cw| cw.surface.clone())
                    .collect();
                if seen_sigs.insert(sig) {
                    shortlist_prio.push(idx);
                    added += 1;
                }
            }
        }
        (shortlist_prio, stage5_prio)
    }

    /// Synthesizes an exact lattice-validated `SentencePath` by splicing
    /// mutually disjoint LM-improving node-span replacements from scored
    /// paths (across Pass 1 and Pass 2) onto `winner_idx`, covering cross-bunsetsu
    /// boundary edits and multi-pass coordinate-ascent combinations at zero extra
    /// LM passes.
    #[allow(clippy::too_many_arguments)]
    fn try_splice_disjoint_node_edits(
        &self,
        lattice: &Lattice<'_>,
        paths: &[SentencePath],
        path_nodes: &[Vec<u32>],
        pre_lm_costs: &[i64],
        post_lm_costs: &[i64],
        scores: &[Option<f64>],
        winner_idx: usize,
        extra_anchors: &[usize],
        lm_left_context: Option<&str>,
        max_net_delta: i64,
    ) -> Option<SplicedNodePath> {
        let (p0_idx, &p0_pre) = pre_lm_costs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
            .min_by_key(|&(idx, &c)| (c, idx))?;
        let winner_post = *post_lm_costs.get(winner_idx)?;
        let winner_nodes = path_nodes.get(winner_idx)?;
        if winner_nodes.len() < 2 {
            return None;
        }

        #[derive(Clone)]
        struct NodeEdit {
            w_range: Range<usize>,
            replacement: Vec<u32>,
            net_delta: i64,
        }

        let diff_against_anchor = |anchor_nodes: &[u32],
                                   cand_nodes: &[u32]|
         -> Option<Vec<(Range<usize>, Range<usize>, Vec<u32>)>> {
            let mut edits = Vec::new();
            let mut bi = 0usize;
            let mut ci = 0usize;
            while bi < anchor_nodes.len() && ci < cand_nodes.len() {
                if anchor_nodes[bi] == cand_nodes[ci] {
                    bi += 1;
                    ci += 1;
                    continue;
                }
                let b_start = bi;
                let c_start = ci;
                let mut b_end_char = lattice.node(anchor_nodes[bi])?.end;
                let mut c_end_char = lattice.node(cand_nodes[ci])?.end;
                bi += 1;
                ci += 1;
                loop {
                    while b_end_char != c_end_char {
                        if b_end_char < c_end_char && bi < anchor_nodes.len() {
                            b_end_char = lattice.node(anchor_nodes[bi])?.end;
                            bi += 1;
                        } else if c_end_char < b_end_char && ci < cand_nodes.len() {
                            c_end_char = lattice.node(cand_nodes[ci])?.end;
                            ci += 1;
                        } else {
                            return None;
                        }
                    }
                    if bi < anchor_nodes.len()
                        && ci < cand_nodes.len()
                        && anchor_nodes[bi] != cand_nodes[ci]
                    {
                        b_end_char = lattice.node(anchor_nodes[bi])?.end;
                        c_end_char = lattice.node(cand_nodes[ci])?.end;
                        bi += 1;
                        ci += 1;
                    } else {
                        break;
                    }
                }
                if b_end_char != c_end_char {
                    return None;
                }
                edits.push((b_start..bi, c_start..ci, cand_nodes[c_start..ci].to_vec()));
            }
            if bi != anchor_nodes.len() || ci != cand_nodes.len() {
                return None;
            }
            Some(edits)
        };

        let find_exact_node_subslice = |haystack: &[u32], needle: &[u32]| -> Option<Range<usize>> {
            if needle.is_empty() || needle.len() > haystack.len() {
                return None;
            }
            haystack
                .windows(needle.len())
                .position(|w| w == needle)
                .map(|pos| pos..pos + needle.len())
        };

        let mut anchors = vec![winner_idx];
        if p0_idx != winner_idx {
            anchors.push(p0_idx);
        }
        for &a in extra_anchors {
            if scores.get(a).copied().flatten().is_some() && !anchors.contains(&a) {
                anchors.push(a);
            }
        }

        let mut single_edits: Vec<NodeEdit> = Vec::new();
        for &anchor_idx in &anchors {
            let Some(&anchor_post) = post_lm_costs.get(anchor_idx) else {
                continue;
            };
            let Some(anchor_nodes) = path_nodes.get(anchor_idx) else {
                continue;
            };
            for (idx, post_cost) in post_lm_costs.iter().copied().enumerate() {
                if idx == anchor_idx
                    || idx == winner_idx
                    || scores.get(idx).copied().flatten().is_none()
                {
                    continue;
                }
                let net_delta = post_cost.saturating_sub(anchor_post);
                if net_delta > max_net_delta {
                    continue;
                }
                let Some(c_nodes) = path_nodes.get(idx) else {
                    continue;
                };
                let Some(mut diffs) = diff_against_anchor(anchor_nodes, c_nodes) else {
                    continue;
                };
                if diffs.len() == 1 {
                    let (a_range, c_range, replacement) = diffs.pop().unwrap();
                    if a_range.is_empty() || replacement.is_empty() {
                        continue;
                    }
                    if let (Some(a_path), Some(c_path)) = (paths.get(anchor_idx), paths.get(idx)) {
                        if let (Some(a_words), Some(c_words)) =
                            (a_path.words.get(a_range.clone()), c_path.words.get(c_range))
                        {
                            let r_slice: String =
                                a_words.iter().map(|w| w.reading.as_str()).collect();
                            let b_surf: String =
                                a_words.iter().map(|w| w.surface.as_str()).collect();
                            let c_surf: String =
                                c_words.iter().map(|w| w.surface.as_str()).collect();
                            let mixed_nado_dup = r_slice == "など"
                                && b_surf == "など"
                                && c_surf == "等"
                                && ((a_range.start > 0
                                    && a_path.words[a_range.start - 1].reading == "など")
                                    || a_path
                                        .words
                                        .get(a_range.end)
                                        .is_some_and(|w| w.reading == "など"));
                            if mixed_nado_dup
                                || is_auxiliary_kanji_inflation(&r_slice, &b_surf, &c_surf)
                            {
                                continue;
                            }
                        }
                    }
                    let needle = &anchor_nodes[a_range];
                    if let Some(w_range) = find_exact_node_subslice(winner_nodes, needle) {
                        if &winner_nodes[w_range.clone()] != replacement.as_slice() {
                            single_edits.push(NodeEdit {
                                w_range,
                                replacement,
                                net_delta,
                            });
                        }
                    }
                }
            }
        }
        if single_edits.is_empty() {
            return None;
        }
        single_edits.sort_by(|a, b| {
            a.net_delta
                .cmp(&b.net_delta)
                .then_with(|| a.w_range.start.cmp(&b.w_range.start))
        });

        let mut chosen: Vec<NodeEdit> = Vec::new();
        let mut total_gain = 0i64;
        for ed in single_edits {
            let overlaps = chosen
                .iter()
                .any(|c| ed.w_range.start < c.w_range.end && c.w_range.start < ed.w_range.end);
            if !overlaps {
                total_gain = total_gain.saturating_add(ed.net_delta);
                chosen.push(ed);
            }
        }
        let min_edits = if winner_idx == p0_idx { 2 } else { 1 };
        if chosen.len() < min_edits || total_gain >= 0 {
            return None;
        }

        chosen.sort_by_key(|e| e.w_range.start);
        let mut spliced: Vec<u32> = Vec::with_capacity(winner_nodes.len());
        let mut cursor = 0usize;
        for ed in &chosen {
            if ed.w_range.start < cursor || ed.w_range.end > winner_nodes.len() {
                return None;
            }
            spliced.extend_from_slice(&winner_nodes[cursor..ed.w_range.start]);
            spliced.extend_from_slice(&ed.replacement);
            cursor = ed.w_range.end;
        }
        spliced.extend_from_slice(&winner_nodes[cursor..]);

        let specials = *self.dictionary.specials();
        let full_cost =
            lattice.path_cost(&spliced, Some(specials.bos_right), Some(specials.eos_left))?;
        let sentence = sentence_path(lattice, full_cost, &spliced);
        let surf = sentence.surface();
        if paths
            .iter()
            .enumerate()
            .any(|(idx, p)| scores.get(idx).copied().flatten().is_some() && p.surface() == surf)
        {
            return None;
        }
        let view = self.dictionary.view();
        if should_clamp_to_base_score_with_context(view, &paths[p0_idx], &sentence, lm_left_context)
        {
            return None;
        }
        let eff_cost = winner_post
            .saturating_add(total_gain)
            .min(winner_post.saturating_sub(1));
        let approx_score = scores.get(winner_idx).copied().flatten();
        let pre_cost = p0_pre.max(full_cost);
        Some(SplicedNodePath {
            path: sentence,
            nodes: spliced,
            pre_cost,
            eff_cost,
            score: approx_score,
        })
    }

    /// Coordinate-ascent beam refinement (`K_2 <= max_batch_k`, Pass 2 & Pass 3)
    /// executed on multi-clause (`>= 3` segments, or `2` segments when Pass 1
    /// moved off `P_0`) sentences:
    /// 1. Directly scores multi-span spliced candidates (`strict` and `relaxed`)
    ///    with the causal LM so joint multi-clause coherence is verified exactly.
    /// 2. Probes fresh 1-word, 2-word, 3-word, and boundary-crossing bunsetsu
    ///    resegmentations around the strongest current node sequence (`strict_splice`
    ///    or `anchor`) that missed earlier passes or became reachable after
    ///    resegmentation, returning all newly scored candidates so subsequent
    ///    multi-span splicing can recombine disjoint single-clause wins.
    #[allow(clippy::too_many_arguments)]
    fn try_refine_stage4_beam(
        &self,
        reading_text: &str,
        lattice: &Lattice<'_>,
        paths: &[SentencePath],
        path_nodes: &[Vec<u32>],
        pre_lm_costs: &[i64],
        post_lm_costs: &[i64],
        scores: &[Option<f64>],
        anchor_idx: usize,
        strict_splice: Option<&SplicedNodePath>,
        relaxed_splice: Option<&SplicedNodePath>,
        bias: Option<&ConversionBias>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
        virtual_period: Option<u16>,
        max_batch_k: usize,
        rem_budget_ms: u32,
    ) -> BeamRefineOutcome {
        let scored_count = scores.iter().filter(|s| s.is_some()).count();
        if scored_count == 0 || max_batch_k <= 1 {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let Some(anchor_base_path) = paths.get(anchor_idx) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let Some(&anchor_post) = post_lm_costs.get(anchor_idx) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let Some((p0_idx, &p0_pre_raw)) = pre_lm_costs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
            .min_by_key(|&(idx, &c)| (c, idx))
        else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let view = self.dictionary.view();
        let has_left_ctx = lm_left_context.is_some_and(|c| !c.trim().is_empty());
        let allow_two_seg_refinement = anchor_base_path.segments.len() == 2
            && (anchor_idx != p0_idx || strict_splice.is_some());
        if anchor_base_path.segments.len() < 3 && !allow_two_seg_refinement {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let p0_path = &paths[p0_idx];
        let specials = *view.specials();
        let bos = Some(specials.bos_right);
        let eos = Some(specials.eos_left);

        let mut already_scored: HashSet<String> = HashSet::with_capacity(scored_count + 8);
        for (idx, sc) in scores.iter().enumerate() {
            if sc.is_some() {
                if let Some(p) = paths.get(idx) {
                    already_scored.insert(p.surface());
                }
            }
        }

        // Batch slot 0 is ALWAYS `paths[anchor_idx]` so Pass-2 / Pass-3 comparisons
        // share the exact same prefix tree and baseline cost offset `anchor_post`.
        let mut cands: Vec<(SentencePath, Vec<u32>)> = Vec::with_capacity(max_batch_k);
        let mut batch_seen: HashSet<String> = HashSet::with_capacity(max_batch_k + 4);
        let best_surf = anchor_base_path.surface();
        batch_seen.insert(best_surf);
        let Some(anchor_nodes_vec) = path_nodes.get(anchor_idx).cloned() else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        cands.push((anchor_base_path.clone(), anchor_nodes_vec));

        let mut tested_splice = false;
        for sp in [strict_splice, relaxed_splice].into_iter().flatten() {
            if cands.len() >= max_batch_k {
                break;
            }
            let s = sp.path.surface();
            if !already_scored.contains(&s) && batch_seen.insert(s) {
                cands.push((sp.path.clone(), sp.nodes.clone()));
                tested_splice = true;
            }
        }

        // Probe fresh 1-word, 2-word, 3-word, and boundary-crossing resegmentation
        // alternatives around the strongest current node sequence (`strict_splice`
        // if available, else `anchor`).
        let Some(probe_center_nodes): Option<&[u32]> = strict_splice
            .map(|sp| sp.nodes.as_slice())
            .or_else(|| path_nodes.get(anchor_idx).map(Vec::as_slice))
        else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let probe_center_path = strict_splice.map(|sp| &sp.path).unwrap_or(anchor_base_path);
        let n_w = probe_center_nodes.len();
        // `(sentence_path, path_nodes, span_bucket, is_bunsetsu_top3)`
        let mut fresh_pool: Vec<(SentencePath, Vec<u32>, usize, bool)> = Vec::new();
        let mut pool_lm_credits: HashMap<String, i64> = HashMap::new();
        let mut pool_seen = already_scored.clone();
        for (p, _) in &cands {
            pool_seen.insert(p.surface());
        }

        let is_long_multi_clause =
            probe_center_path.segments.len() >= 5 || reading_text.chars().count() >= 21;
        let is_long_5p_beam =
            probe_center_path.segments.len() >= 5 && reading_text.chars().count() >= 25;
        if n_w >= 2 && cands.len() < max_batch_k {
            // 0. Include unscored paths already collected in `paths` (from A*
            // `next_best`, `WorkContext` multi-term splices, and Pass-1 probes)
            // that did not fit inside Pass-1 `top_k`, AND when `probe_center_nodes`
            // already moved off `p0_nodes`, project both Pass-1 near-contenders
            // (`scores[p_idx].is_some()`) and unscored `P_0`-relative single-span
            // edits onto `probe_center_nodes` weighted by their Pass-1 LM credit.
            let active_proj_bias = bias.filter(|b| b.has_ranking_bias());
            let p0_nodes_ref = path_nodes.get(p0_idx).map_or(&[][..], Vec::as_slice);
            let center_moved = (is_long_multi_clause || active_proj_bias.is_some())
                && !p0_nodes_ref.is_empty()
                && probe_center_nodes != p0_nodes_ref;
            let p0_score_opt = scores.get(p0_idx).copied().flatten();
            let alpha_sort = effective_lm_alpha(lm_left_context, p0_path.segments.len());
            for (p_idx, cand_p) in paths.iter().enumerate() {
                if p_idx == p0_idx || p_idx == anchor_idx {
                    continue;
                }
                let p_score = scores.get(p_idx).copied().flatten();
                if p_score.is_some() && !center_moved {
                    continue;
                }
                let Some(c_nodes) = path_nodes.get(p_idx) else {
                    continue;
                };
                let mut projected = false;
                if center_moved {
                    let has_active_bias_signal = active_proj_bias.is_some_and(|ab| {
                        ab.path_introduces_exact_context_term(p0_path, cand_p)
                            || ab.path_introduces_context_subterm(p0_path, cand_p)
                    });
                    let max_drop = if has_active_bias_signal && has_left_ctx {
                        3.5
                    } else {
                        0.8
                    };
                    let pass1_ok = match (p_score, p0_score_opt) {
                        (Some(sp_sc), Some(p0_sc)) => sp_sc >= p0_sc - max_drop,
                        _ => is_long_multi_clause || (has_active_bias_signal && has_left_ctx),
                    };
                    if pass1_ok {
                        let mut l_c = 0usize;
                        while l_c < p0_nodes_ref.len()
                            && l_c < c_nodes.len()
                            && p0_nodes_ref[l_c] == c_nodes[l_c]
                        {
                            l_c += 1;
                        }
                        let mut r_c = 0usize;
                        while r_c < p0_nodes_ref.len().saturating_sub(l_c)
                            && r_c < c_nodes.len().saturating_sub(l_c)
                            && p0_nodes_ref[p0_nodes_ref.len() - 1 - r_c]
                                == c_nodes[c_nodes.len() - 1 - r_c]
                        {
                            r_c += 1;
                        }
                        let needle = &p0_nodes_ref[l_c..p0_nodes_ref.len() - r_c];
                        let repl = &c_nodes[l_c..c_nodes.len() - r_c];
                        if !needle.is_empty()
                            && !repl.is_empty()
                            && needle.len() <= probe_center_nodes.len()
                        {
                            if let Some(pos) = probe_center_nodes
                                .windows(needle.len())
                                .position(|w| w == needle)
                            {
                                let mut spliced = Vec::with_capacity(
                                    probe_center_nodes.len() - needle.len() + repl.len(),
                                );
                                spliced.extend_from_slice(&probe_center_nodes[..pos]);
                                spliced.extend_from_slice(repl);
                                spliced
                                    .extend_from_slice(&probe_center_nodes[pos + needle.len()..]);
                                if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                    let sp = sentence_path(lattice, fc, &spliced);
                                    let surf = sp.surface();
                                    let all_dict = sp.words.iter().all(|w| w.from_dictionary);
                                    if pool_seen.insert(surf.clone()) {
                                        if let (Some(sp_sc), Some(p0_sc)) = (p_score, p0_score_opt)
                                        {
                                            let cred = (((sp_sc - p0_sc) * alpha_sort).round()
                                                as i64)
                                                .clamp(-300, 3_500);
                                            if cred != 0 {
                                                pool_lm_credits.insert(surf, cred);
                                            }
                                        }
                                        fresh_pool.push((sp, spliced, pos, all_dict));
                                    }
                                    projected = true;
                                }
                            }
                        }
                    }
                }
                if p_score.is_none() && !projected && pool_seen.insert(cand_p.surface()) {
                    let first_diff = c_nodes
                        .iter()
                        .zip(probe_center_nodes.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    fresh_pool.push((cand_p.clone(), c_nodes.clone(), first_diff, false));
                }
            }

            // 1. Single-word morpheme confusion-set & predicate-decomposition probes.
            for k in 0..n_w {
                if is_interior_attached_grammatical_particle(view, &probe_center_path.words, k) {
                    continue;
                }
                let Some(wn) = lattice.node(probe_center_nodes[k]) else {
                    continue;
                };
                let span = wn.start..wn.end;
                let raw_margin = if span.len() == 1 {
                    LOCAL_WORD1_SINGLE_CHAR_MARGIN
                } else if is_long_5p_beam {
                    6_800
                } else if is_long_multi_clause {
                    LOCAL_WORD1_PROBE_MARGIN
                } else {
                    5_000
                };
                let margin = if specials.path_cost_margin > 0 {
                    raw_margin.min(i64::from(specials.path_cost_margin))
                } else {
                    raw_margin
                };
                let l_id = if k == 0 {
                    bos
                } else {
                    lattice.node(probe_center_nodes[k - 1]).map(|n| n.right)
                };
                let r_id = if k + 1 == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[k + 1]).map(|n| n.left)
                };
                let allow_compound_decomp = span.len() >= 5 && wn.cost >= 6_500;
                let exact_cap = if is_long_5p_beam { 12 } else { 8 };
                let mut exact_added = 0usize;
                for exact_nid in
                    lattice.top_exact_span_nodes(span.clone(), l_id, r_id, margin, exact_cap)
                {
                    if exact_nid != probe_center_nodes[k] {
                        let mut spliced = Vec::with_capacity(n_w);
                        spliced.extend_from_slice(&probe_center_nodes[..k]);
                        spliced.push(exact_nid);
                        spliced.extend_from_slice(&probe_center_nodes[k + 1..]);
                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                            let sp = sentence_path(lattice, fc, &spliced);
                            if pool_seen.insert(sp.surface()) {
                                fresh_pool.push((sp, spliced, k, false));
                                exact_added += 1;
                            }
                        }
                    }
                }
                let max_sub_probes = 8usize.saturating_sub(exact_added).max(4);
                let mut sub_added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span.clone(),
                    l_id,
                    r_id,
                    Some(margin),
                    &mut |_sc, sub_nodes| {
                        visited += 1;
                        if sub_nodes.len() >= 2 && sub_nodes != &probe_center_nodes[k..=k] {
                            let mut spliced = Vec::with_capacity(n_w - 1 + sub_nodes.len());
                            spliced.extend_from_slice(&probe_center_nodes[..k]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&probe_center_nodes[k + 1..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                if pool_seen.insert(sp.surface()) {
                                    fresh_pool.push((sp, spliced, k, false));
                                    sub_added += 1;
                                }
                            }
                        }
                        sub_added < max_sub_probes && visited < 32
                    },
                );
                if allow_compound_decomp {
                    let base_sub_cost = l_id
                        .map_or(0, |r| i64::from(view.connection(r, wn.left)))
                        .saturating_add(i64::from(wn.cost))
                        .saturating_add(
                            r_id.map_or(0, |l| i64::from(view.connection(wn.right, l))),
                        );
                    let max_sub = base_sub_cost.saturating_add(margin);
                    for sub_nodes in
                        lattice.best_predicate_decomp_subspans(span, l_id, r_id, max_sub, 3)
                    {
                        let mut spliced = Vec::with_capacity(n_w - 1 + sub_nodes.len());
                        spliced.extend_from_slice(&probe_center_nodes[..k]);
                        spliced.extend_from_slice(&sub_nodes);
                        spliced.extend_from_slice(&probe_center_nodes[k + 1..]);
                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                            let sp = sentence_path(lattice, fc, &spliced);
                            if is_syntactic_compound_decomposition(view, probe_center_path, &sp)
                                && pool_seen.insert(sp.surface())
                            {
                                fresh_pool.push((sp, spliced, k, true));
                            }
                        }
                    }
                }
            }

            // 2. Adjacent 2-word window probes.
            let word2_margin_beam = if is_long_5p_beam {
                6_200
            } else {
                LOCAL_WORD2_PROBE_MARGIN
            };
            for k in 0..n_w - 1 {
                let (Some(n0), Some(n1)) = (
                    lattice.node(probe_center_nodes[k]),
                    lattice.node(probe_center_nodes[k + 1]),
                ) else {
                    continue;
                };
                let span = n0.start..n1.end;
                if span.len() > MAX_LOCAL_WORD2_PROBE_CHARS {
                    continue;
                }
                let orig_split = n0.end;
                let l_id = if k == 0 {
                    bos
                } else {
                    lattice.node(probe_center_nodes[k - 1]).map(|n| n.right)
                };
                let r_id = if k + 2 == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[k + 2]).map(|n| n.left)
                };
                for exact_nid in lattice.top_exact_span_nodes(
                    span.clone(),
                    l_id,
                    r_id,
                    word2_margin_beam,
                    if is_long_5p_beam { 6 } else { 4 },
                ) {
                    let mut spliced = Vec::with_capacity(n_w - 1);
                    spliced.extend_from_slice(&probe_center_nodes[..k]);
                    spliced.push(exact_nid);
                    spliced.extend_from_slice(&probe_center_nodes[k + 2..]);
                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                        let sp = sentence_path(lattice, fc, &spliced);
                        if pool_seen.insert(sp.surface()) {
                            fresh_pool.push((sp, spliced, k, false));
                        }
                    }
                }
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span,
                    l_id,
                    r_id,
                    Some(word2_margin_beam),
                    &mut |_sc, sub_nodes| {
                        visited += 1;
                        let changes_split = sub_nodes
                            .first()
                            .and_then(|&id| lattice.node(id))
                            .is_some_and(|first| first.end != orig_split);
                        let is_joint_two_word_change = sub_nodes.len() == 2
                            && sub_nodes[0] != probe_center_nodes[k]
                            && sub_nodes[1] != probe_center_nodes[k + 1];
                        if changes_split || is_joint_two_word_change {
                            let mut spliced = Vec::with_capacity(n_w - 2 + sub_nodes.len());
                            spliced.extend_from_slice(&probe_center_nodes[..k]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&probe_center_nodes[k + 2..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                if pool_seen.insert(sp.surface()) {
                                    fresh_pool.push((sp, spliced, k, false));
                                    added += 1;
                                }
                            }
                        }
                        added < 3 && visited < 16
                    },
                );
            }

            // 3. Full-bunsetsu (including 1-word -> multi-word `Composed` within
            // `path_cost_margin`), 2-bunsetsu, and 3-bunsetsu boundary-crossing
            // resegmentation probes directly on the shared `lattice`.
            let bunsetsu_margin = if specials.path_cost_margin > 0 {
                i64::from(specials.path_cost_margin)
            } else {
                LOCAL_WORD2_PROBE_MARGIN
            };
            let center_segments = &probe_center_path.segments;
            for (seg_idx, seg_range) in center_segments.iter().enumerate() {
                let w_start = seg_range.start;
                let w_end = seg_range.end;
                if w_start >= w_end || w_end > n_w {
                    continue;
                }
                let (Some(first_node), Some(last_node)) = (
                    lattice.node(probe_center_nodes[w_start]),
                    lattice.node(probe_center_nodes[w_end - 1]),
                ) else {
                    continue;
                };
                let span = first_node.start..last_node.end;
                if span.len() < 2 {
                    continue;
                }
                let l_id = if w_start == 0 {
                    bos
                } else {
                    lattice
                        .node(probe_center_nodes[w_start - 1])
                        .map(|n| n.right)
                };
                let r_id = if w_end == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[w_end]).map(|n| n.left)
                };
                for exact_nid in
                    lattice.top_exact_span_nodes(span.clone(), l_id, r_id, bunsetsu_margin, 3)
                {
                    if [exact_nid] != probe_center_nodes[w_start..w_end] {
                        let mut spliced = Vec::with_capacity(n_w - (w_end - w_start) + 1);
                        spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                        spliced.push(exact_nid);
                        spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                            let sp = sentence_path(lattice, fc, &spliced);
                            if pool_seen.insert(sp.surface()) {
                                fresh_pool.push((sp, spliced, 10_000 + seg_idx, true));
                            }
                        }
                    }
                }
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span.clone(),
                    l_id,
                    r_id,
                    Some(bunsetsu_margin),
                    &mut |_sc, sub_nodes| {
                        visited += 1;
                        if sub_nodes != &probe_center_nodes[w_start..w_end] {
                            let mut spliced =
                                Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                            spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                if pool_seen.insert(sp.surface()) {
                                    fresh_pool.push((sp, spliced, 10_000 + seg_idx, true));
                                    added += 1;
                                }
                            }
                        }
                        added < 3 && visited < 24
                    },
                );
                if is_long_multi_clause && w_end - w_start >= 2 {
                    let tail_nid = probe_center_nodes[w_end - 1];
                    if let Some(tail_node) = lattice.node(tail_nid) {
                        if tail_node.start > span.start {
                            let stem_span = span.start..tail_node.start;
                            let mut stem_added = 0usize;
                            let mut stem_vis = 0usize;
                            lattice.next_best_subspan(
                                stem_span,
                                l_id,
                                Some(tail_node.left),
                                Some(bunsetsu_margin),
                                &mut |_sc, stem_sub| {
                                    stem_vis += 1;
                                    if stem_sub != &probe_center_nodes[w_start..w_end - 1] {
                                        let mut spliced = Vec::with_capacity(
                                            n_w - (w_end - 1 - w_start) + stem_sub.len(),
                                        );
                                        spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                                        spliced.extend_from_slice(stem_sub);
                                        spliced.extend_from_slice(&probe_center_nodes[w_end - 1..]);
                                        if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                            let sp = sentence_path(lattice, fc, &spliced);
                                            let all_dict =
                                                sp.words.iter().all(|w| w.from_dictionary);
                                            if pool_seen.insert(sp.surface()) {
                                                fresh_pool.push((
                                                    sp,
                                                    spliced,
                                                    10_000 + seg_idx,
                                                    all_dict,
                                                ));
                                                stem_added += 1;
                                            }
                                        }
                                    }
                                    stem_added < 3 && stem_vis < 20
                                },
                            );
                        }
                    }
                }
            }
            for pair in center_segments.windows(2) {
                let w_start = pair[0].start;
                let w_mid = pair[0].end;
                let w_end = pair[1].end;
                if w_start >= w_mid || w_mid >= w_end || w_end > n_w {
                    continue;
                }
                let (Some(first_node), Some(mid_prev), Some(last_node)) = (
                    lattice.node(probe_center_nodes[w_start]),
                    lattice.node(probe_center_nodes[w_mid - 1]),
                    lattice.node(probe_center_nodes[w_end - 1]),
                ) else {
                    continue;
                };
                let span = first_node.start..last_node.end;
                let max_c_pair_span = if is_long_5p_beam {
                    44
                } else if is_long_multi_clause {
                    32
                } else {
                    24
                };
                if span.len() > max_c_pair_span {
                    continue;
                }
                let mid_pos = mid_prev.end;
                let l_id = if w_start == 0 {
                    bos
                } else {
                    lattice
                        .node(probe_center_nodes[w_start - 1])
                        .map(|n| n.right)
                };
                let r_id = if w_end == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[w_end]).map(|n| n.left)
                };
                let mut cross_added = 0usize;
                for sub_nodes in lattice.best_boundary_crossing_subspans(
                    span.clone(),
                    &[mid_pos],
                    l_id,
                    r_id,
                    bunsetsu_margin,
                    if is_long_5p_beam { 4 } else { 3 },
                ) {
                    let mut spliced = Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                    spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                    spliced.extend_from_slice(&sub_nodes);
                    spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                        let sp = sentence_path(lattice, fc, &spliced);
                        if pool_seen.insert(sp.surface()) {
                            fresh_pool.push((sp, spliced, w_start, true));
                            cross_added += 1;
                        }
                    }
                }
                if cross_added < 3 && center_segments.len() >= 4 {
                    let mut vis = 0usize;
                    lattice.next_best_subspan(
                        span,
                        l_id,
                        r_id,
                        Some(bunsetsu_margin),
                        &mut |_sc, sub_nodes| {
                            vis += 1;
                            let splits_at_mid = sub_nodes
                                .iter()
                                .filter_map(|&id| lattice.node(id))
                                .any(|n| n.end == mid_pos);
                            if !splits_at_mid && cross_added < 3 {
                                let mut spliced =
                                    Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                                spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                                spliced.extend_from_slice(sub_nodes);
                                spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                                if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                    let sp = sentence_path(lattice, fc, &spliced);
                                    if pool_seen.insert(sp.surface()) {
                                        fresh_pool.push((sp, spliced, w_start, true));
                                        cross_added += 1;
                                    }
                                }
                            }
                            cross_added < 3 && vis < 20
                        },
                    );
                }
            }
            for triple in center_segments.windows(3) {
                let w_start = triple[0].start;
                let w_end = triple[2].end;
                if w_start >= w_end || w_end > n_w {
                    continue;
                }
                let (Some(first_node), Some(b1_last), Some(b2_last), Some(last_node)) = (
                    lattice.node(probe_center_nodes[w_start]),
                    lattice.node(probe_center_nodes[triple[0].end - 1]),
                    lattice.node(probe_center_nodes[triple[1].end - 1]),
                    lattice.node(probe_center_nodes[w_end - 1]),
                ) else {
                    continue;
                };
                let span = first_node.start..last_node.end;
                let max_triple_span = if is_long_5p_beam { 36 } else { 24 };
                if span.len() > max_triple_span {
                    continue;
                }
                let pos1 = b1_last.end;
                let pos2 = b2_last.end;
                let l_id = if w_start == 0 {
                    bos
                } else {
                    lattice
                        .node(probe_center_nodes[w_start - 1])
                        .map(|n| n.right)
                };
                let r_id = if w_end == n_w {
                    eos
                } else {
                    lattice.node(probe_center_nodes[w_end]).map(|n| n.left)
                };
                for sub_nodes in lattice.best_boundary_crossing_subspans(
                    span,
                    &[pos1, pos2],
                    l_id,
                    r_id,
                    bunsetsu_margin,
                    if is_long_5p_beam { 3 } else { 2 },
                ) {
                    let mut spliced = Vec::with_capacity(n_w - (w_end - w_start) + sub_nodes.len());
                    spliced.extend_from_slice(&probe_center_nodes[..w_start]);
                    spliced.extend_from_slice(&sub_nodes);
                    spliced.extend_from_slice(&probe_center_nodes[w_end..]);
                    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                        let sp = sentence_path(lattice, fc, &spliced);
                        if pool_seen.insert(sp.surface()) {
                            fresh_pool.push((sp, spliced, w_start, false));
                        }
                    }
                }
            }

            // 4. Adjacent 3-word window merges.
            if n_w >= 3 {
                for k in 0..n_w - 2 {
                    let (Some(n0), Some(n2)) = (
                        lattice.node(probe_center_nodes[k]),
                        lattice.node(probe_center_nodes[k + 2]),
                    ) else {
                        continue;
                    };
                    let span = n0.start..n2.end;
                    if span.len() > MAX_LOCAL_WORD3_PROBE_CHARS {
                        continue;
                    };
                    let l_id = if k == 0 {
                        bos
                    } else {
                        lattice.node(probe_center_nodes[k - 1]).map(|n| n.right)
                    };
                    let r_id = if k + 3 == n_w {
                        eos
                    } else {
                        lattice.node(probe_center_nodes[k + 3]).map(|n| n.left)
                    };
                    let mut added = 0usize;
                    let mut visited = 0usize;
                    lattice.next_best_subspan(
                        span,
                        l_id,
                        r_id,
                        Some(LOCAL_WORD3_PROBE_MARGIN),
                        &mut |_sc, sub_nodes| {
                            visited += 1;
                            if sub_nodes.len() <= 2 && sub_nodes != &probe_center_nodes[k..k + 3] {
                                let mut spliced = Vec::with_capacity(n_w - 3 + sub_nodes.len());
                                spliced.extend_from_slice(&probe_center_nodes[..k]);
                                spliced.extend_from_slice(sub_nodes);
                                spliced.extend_from_slice(&probe_center_nodes[k + 3..]);
                                if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                    let sp = sentence_path(lattice, fc, &spliced);
                                    if pool_seen.insert(sp.surface()) {
                                        fresh_pool.push((sp, spliced, k, false));
                                        added += 1;
                                    }
                                }
                            }
                            added < 2 && visited < 16
                        },
                    );
                }
            }
        }

        if !fresh_pool.is_empty() && cands.len() < max_batch_k {
            let pool_paths: Vec<SentencePath> =
                fresh_pool.iter().map(|(p, _, _, _)| p.clone()).collect();
            let req = SentenceRequest {
                reading: reading_text,
                paths: &pool_paths,
            };
            let mut pool_costs = self.sentence_costs_with_left_context(&req, lm_left_context);
            if pool_costs.len() != pool_paths.len() {
                pool_costs = pool_paths.iter().map(|p| p.cost).collect();
            }
            let center_base_cost = strict_splice
                .map(|sp| sp.pre_cost)
                .or_else(|| pre_lm_costs.get(anchor_idx).copied())
                .unwrap_or(anchor_base_path.cost);
            let active_wc_bias = bias.filter(|b| b.has_ranking_bias());
            let center_spans = active_wc_bias
                .map(|_| segment_reading_spans(reading_text, probe_center_path))
                .unwrap_or_default();
            let center_transitions = active_wc_bias
                .map(|_| base_right_transitions(view, reading_text, probe_center_path))
                .unwrap_or_default();
            let mut eff_sort_costs = pool_costs.clone();
            let mut exact_ctx_flags = vec![false; fresh_pool.len()];
            if let Some(ab) = active_wc_bias {
                for (i, pp) in pool_paths.iter().enumerate() {
                    let is_exact_ctx = ab.path_introduces_exact_context_term(probe_center_path, pp);
                    let is_sub_ctx =
                        !is_exact_ctx && ab.path_introduces_context_subterm(probe_center_path, pp);
                    exact_ctx_flags[i] = is_exact_ctx || is_sub_ctx;
                    let bd = ab.sentence_bonus_breakdown(
                        view,
                        reading_text,
                        probe_center_path,
                        pp,
                        &center_spans,
                        &center_transitions,
                    );
                    let bonus = if is_exact_ctx {
                        bd.total
                    } else if is_sub_ctx {
                        bd.b2_passive.max(CONTEXT_WORD_BONUS).min(2_500)
                    } else {
                        bd.b2_passive.min(2_500)
                    };
                    eff_sort_costs[i] = eff_sort_costs[i].saturating_sub(bonus);
                }
            }
            let post_bonus_costs = eff_sort_costs.clone();
            let p0_prior_sort = heteronym_log_reading_prior(view, p0_path);
            let p0_non_dict_sort = p0_path.words.iter().filter(|w| !w.from_dictionary).count();
            let p0_kanji_sort = p0_path
                .words
                .iter()
                .filter(|w| contains_kanji(&w.surface))
                .count();
            let mut p0_words_sort: Vec<((usize, usize), &str, &str)> =
                Vec::with_capacity(p0_path.words.len());
            let mut p0_reading_sort = String::new();
            let mut p0_pos_sort = 0usize;
            for w in &p0_path.words {
                let st = p0_pos_sort;
                p0_pos_sort += w.reading.len();
                p0_reading_sort.push_str(&w.reading);
                p0_words_sort.push(((st, p0_pos_sort), w.reading.as_str(), w.surface.as_str()));
            }
            let max_ref_words_sort = p0_path
                .words
                .len()
                .max(anchor_base_path.words.len())
                .max(probe_center_path.words.len());
            let center_eff_sort = {
                let c_splits = should_clamp_to_base_score_with_context(
                    view,
                    p0_path,
                    probe_center_path,
                    lm_left_context,
                );
                let c_prior = heteronym_log_reading_prior(view, probe_center_path);
                let c_edits = extract_disjoint_word_span_edits(&p0_words_sort, probe_center_path);
                compute_tapered_effective_base_cost(
                    view,
                    p0_path,
                    &p0_reading_sort,
                    p0_pre_raw,
                    p0_prior_sort,
                    p0_non_dict_sort,
                    p0_kanji_sort,
                    max_ref_words_sort,
                    None,
                    probe_center_path,
                    center_base_cost,
                    c_prior,
                    &c_edits,
                    c_splits,
                    lm_left_context,
                )
            };
            let center_prior_sort = heteronym_log_reading_prior(view, probe_center_path);
            let center_non_dict_sort = probe_center_path
                .words
                .iter()
                .filter(|w| !w.from_dictionary)
                .count();
            let center_kanji_sort = probe_center_path
                .words
                .iter()
                .filter(|w| contains_kanji(&w.surface))
                .count();
            let mut center_words_sort: Vec<((usize, usize), &str, &str)> =
                Vec::with_capacity(probe_center_path.words.len());
            let mut center_reading_sort = String::new();
            let mut center_pos_sort = 0usize;
            for w in &probe_center_path.words {
                let st = center_pos_sort;
                center_pos_sort += w.reading.len();
                center_reading_sort.push_str(&w.reading);
                center_words_sort.push((
                    (st, center_pos_sort),
                    w.reading.as_str(),
                    w.surface.as_str(),
                ));
            }
            for (i, pp) in pool_paths.iter().enumerate() {
                let splits =
                    should_clamp_to_base_score_with_context(view, p0_path, pp, lm_left_context)
                        || should_clamp_to_base_score_with_context(
                            view,
                            probe_center_path,
                            pp,
                            lm_left_context,
                        );
                let raw_delta_center = eff_sort_costs[i] - center_base_cost;
                let center_edits = extract_disjoint_word_span_edits(&center_words_sort, pp);
                if is_long_multi_clause && center_edits.len() == 1 && raw_delta_center <= 8_500 {
                    let cand_from_center = center_eff_sort.saturating_add(raw_delta_center);
                    if splits {
                        eff_sort_costs[i] = cand_from_center;
                    } else {
                        let prior = heteronym_log_reading_prior(view, pp);
                        eff_sort_costs[i] = compute_tapered_effective_base_cost(
                            view,
                            probe_center_path,
                            &center_reading_sort,
                            center_eff_sort,
                            center_prior_sort,
                            center_non_dict_sort,
                            center_kanji_sort,
                            max_ref_words_sort,
                            Some(probe_center_path),
                            pp,
                            cand_from_center,
                            prior,
                            &center_edits,
                            false,
                            lm_left_context,
                        );
                    }
                } else if !splits && eff_sort_costs[i].saturating_sub(p0_pre_raw) <= 8_500 {
                    let prior = heteronym_log_reading_prior(view, pp);
                    let edits = extract_disjoint_word_span_edits(&p0_words_sort, pp);
                    eff_sort_costs[i] = compute_tapered_effective_base_cost(
                        view,
                        p0_path,
                        &p0_reading_sort,
                        p0_pre_raw,
                        p0_prior_sort,
                        p0_non_dict_sort,
                        p0_kanji_sort,
                        max_ref_words_sort,
                        Some(probe_center_path),
                        pp,
                        eff_sort_costs[i],
                        prior,
                        &edits,
                        false,
                        lm_left_context,
                    );
                }
            }
            let margin_cap = if specials.path_cost_margin > 0 {
                i64::from(specials.path_cost_margin)
            } else {
                7_000
            };
            let is_long_5p =
                probe_center_path.segments.len() >= 5 && reading_text.chars().count() >= 25;
            let mut c_base_words: Vec<((usize, usize), &str, &str)> =
                Vec::with_capacity(probe_center_path.words.len());
            let mut c_reading = String::new();
            let mut c_pos = 0usize;
            let mut c_surf_by_span: HashMap<(usize, usize), String> = HashMap::new();
            if is_long_5p {
                for w in &probe_center_path.words {
                    let st = c_pos;
                    c_pos += w.reading.len();
                    c_reading.push_str(&w.reading);
                    c_base_words.push(((st, c_pos), w.reading.as_str(), w.surface.as_str()));
                }
                for wi in 0..c_base_words.len() {
                    let mut s = String::new();
                    let st = c_base_words[wi].0 .0;
                    for item in &c_base_words[wi..(wi + 3).min(c_base_words.len())] {
                        s.push_str(item.2);
                        c_surf_by_span.insert((st, item.0 .1), s.clone());
                    }
                }
            }
            let is_aux_pool: Vec<bool> = if is_long_5p {
                fresh_pool
                    .iter()
                    .map(|(pp, _, _, _)| {
                        if corrupts_interior_particle_to_content_word(view, probe_center_path, pp) {
                            return true;
                        }
                        let eds = extract_disjoint_word_span_edits(&c_base_words, pp);
                        eds.len() == 1 && {
                            let (sp_r, ref c_s) = eds[0];
                            let r_sl = c_reading.get(sp_r.0..sp_r.1).unwrap_or("");
                            let b_s = c_surf_by_span.get(&sp_r).map_or("", String::as_str);
                            is_auxiliary_kanji_inflation(r_sl, b_s, c_s)
                        }
                    })
                    .collect()
            } else {
                vec![false; fresh_pool.len()]
            };
            let mut order: Vec<usize> = (0..fresh_pool.len())
                .filter(|&i| {
                    let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                    let eff_gap = eff_sort_costs[i].saturating_sub(center_eff_sort);
                    let all_dict = fresh_pool[i].0.words.iter().all(|w| w.from_dictionary);
                    let max_raw_gap = if exact_ctx_flags[i] {
                        9_500.min(margin_cap)
                    } else if fresh_pool[i].3 && all_dict {
                        7_000.min(margin_cap)
                    } else if is_long_5p && all_dict {
                        6_800.min(margin_cap)
                    } else {
                        5_500.min(margin_cap)
                    };
                    let max_eff_gap = if exact_ctx_flags[i] || (fresh_pool[i].3 && all_dict) {
                        max_raw_gap
                    } else {
                        5_500.min(margin_cap)
                    };
                    raw_gap <= max_raw_gap && eff_gap <= max_eff_gap
                })
                .collect();
            order.sort_by_key(|&i| {
                let lm_cred = pool_lm_credits
                    .get(&fresh_pool[i].0.surface())
                    .copied()
                    .unwrap_or(0);
                (
                    !exact_ctx_flags[i],
                    is_aux_pool[i],
                    eff_sort_costs[i].saturating_sub(lm_cred),
                    !fresh_pool[i].3,
                    i,
                )
            });
            if has_left_ctx {
                // Diverse span admission under active left context: prioritize clean
                // close-cost probes (`<= 3_400`) first (1 per bucket, then up to 3 per
                // bucket for close all-dict homophones `<= 2_400`), before exploring
                // deeper resegmentations across remaining buckets.
                let mut bucket_counts: HashMap<usize, usize> = HashMap::new();
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                    if is_aux_pool[i] || (raw_gap > 3_400 && !exact_ctx_flags[i]) {
                        continue;
                    }
                    let b_key = fresh_pool[i].2;
                    if !bucket_counts.contains_key(&b_key)
                        && batch_seen.insert(fresh_pool[i].0.surface())
                    {
                        bucket_counts.insert(b_key, 1);
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                    let all_dict = fresh_pool[i].0.words.iter().all(|w| w.from_dictionary);
                    if is_aux_pool[i] || !all_dict || (raw_gap > 2_400 && !exact_ctx_flags[i]) {
                        continue;
                    }
                    let b_key = fresh_pool[i].2;
                    let cnt = bucket_counts.get(&b_key).copied().unwrap_or(0);
                    if cnt < 3 && batch_seen.insert(fresh_pool[i].0.surface()) {
                        bucket_counts.insert(b_key, cnt + 1);
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let b_key = fresh_pool[i].2;
                    if !bucket_counts.contains_key(&b_key)
                        && batch_seen.insert(fresh_pool[i].0.surface())
                    {
                        bucket_counts.insert(b_key, 1);
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
            } else {
                let mut used_k: HashSet<usize> = HashSet::new();
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    if used_k.insert(fresh_pool[i].2)
                        && batch_seen.insert(fresh_pool[i].0.surface())
                    {
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
            }
            if cands.len() < max_batch_k {
                for &i in &order {
                    if cands.len() >= max_batch_k {
                        break;
                    }
                    let s = fresh_pool[i].0.surface();
                    if batch_seen.insert(s) {
                        cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                    }
                }
            }
        }

        if cands.len() <= 1 {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }

        let cand_paths: Vec<SentencePath> = cands.iter().map(|(p, _)| p.clone()).collect();
        let cand_req = SentenceRequest {
            reading: reading_text,
            paths: &cand_paths,
        };
        let mut raw_costs = self.sentence_costs_with_left_context(&cand_req, lm_left_context);
        if raw_costs.len() != cand_paths.len() {
            raw_costs = cand_paths.iter().map(|p| p.cost).collect();
        }

        let mut eff_base = raw_costs.clone();
        let mut p0_eff = p0_pre_raw;
        if let Some(period_left) = virtual_period {
            let p0_gap = p0_path
                .words
                .last()
                .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left));
            let mut min_gap = p0_gap;
            let gaps: Vec<i64> = cand_paths
                .iter()
                .map(|p| {
                    let g = p
                        .words
                        .last()
                        .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left));
                    if g < min_gap {
                        min_gap = g;
                    }
                    g
                })
                .collect();
            p0_eff = p0_eff.saturating_add(p0_gap.saturating_sub(min_gap).max(0));
            for (c, g) in eff_base.iter_mut().zip(gaps) {
                *c = c.saturating_add(g.saturating_sub(min_gap).max(0));
            }
        }

        let p0_prior = heteronym_log_reading_prior(view, p0_path);
        let p0_non_dict_words = p0_path.words.iter().filter(|w| !w.from_dictionary).count();
        let p0_kanji_words = p0_path
            .words
            .iter()
            .filter(|w| contains_kanji(&w.surface))
            .count();
        let mut p0_base_words: Vec<((usize, usize), &str, &str)> =
            Vec::with_capacity(p0_path.words.len());
        let mut p0_reading = String::new();
        let mut p0_pos = 0usize;
        for w in &p0_path.words {
            let start = p0_pos;
            p0_pos += w.reading.len();
            p0_reading.push_str(&w.reading);
            p0_base_words.push(((start, p0_pos), w.reading.as_str(), w.surface.as_str()));
        }
        let max_ref_words = p0_path.words.len().max(anchor_base_path.words.len());
        let eff_base_untapered = eff_base.clone();
        {
            let cp0 = &cand_paths[0];
            let prior0 = heteronym_log_reading_prior(view, cp0);
            let splits0 =
                should_clamp_to_base_score_with_context(view, p0_path, cp0, lm_left_context);
            let edits0 = extract_disjoint_word_span_edits(&p0_base_words, cp0);
            eff_base[0] = compute_tapered_effective_base_cost(
                view,
                p0_path,
                &p0_reading,
                p0_eff,
                p0_prior,
                p0_non_dict_words,
                p0_kanji_words,
                max_ref_words,
                Some(probe_center_path),
                cp0,
                eff_base_untapered[0],
                prior0,
                &edits0,
                splits0,
                lm_left_context,
            );
        }
        let anchor_ref = &cand_paths[0];
        let anchor_prior_ref = heteronym_log_reading_prior(view, anchor_ref);
        let anchor_non_dict_words = anchor_ref
            .words
            .iter()
            .filter(|w| !w.from_dictionary)
            .count();
        let anchor_kanji_words = anchor_ref
            .words
            .iter()
            .filter(|w| contains_kanji(&w.surface))
            .count();
        let mut anchor_words_ref: Vec<((usize, usize), &str, &str)> =
            Vec::with_capacity(anchor_ref.words.len());
        let mut anchor_reading_ref = String::new();
        let mut a_pos = 0usize;
        for w in &anchor_ref.words {
            let st = a_pos;
            a_pos += w.reading.len();
            anchor_reading_ref.push_str(&w.reading);
            anchor_words_ref.push(((st, a_pos), w.reading.as_str(), w.surface.as_str()));
        }
        for (i, cp) in cand_paths.iter().enumerate().skip(1) {
            let prior = heteronym_log_reading_prior(view, cp);
            let splits =
                should_clamp_to_base_score_with_context(view, p0_path, cp, lm_left_context)
                    || should_clamp_to_base_score_with_context(
                        view,
                        anchor_ref,
                        cp,
                        lm_left_context,
                    );
            let anchor_edits = extract_disjoint_word_span_edits(&anchor_words_ref, cp);
            if is_long_multi_clause && anchor_idx != p0_idx && anchor_edits.len() == 1 {
                let raw_delta = eff_base_untapered[i] - eff_base_untapered[0];
                let cand_from_anchor = eff_base[0].saturating_add(raw_delta);
                eff_base[i] = compute_tapered_effective_base_cost(
                    view,
                    anchor_ref,
                    &anchor_reading_ref,
                    eff_base[0],
                    anchor_prior_ref,
                    anchor_non_dict_words,
                    anchor_kanji_words,
                    max_ref_words,
                    Some(probe_center_path),
                    cp,
                    cand_from_anchor,
                    prior,
                    &anchor_edits,
                    splits,
                    lm_left_context,
                );
            } else {
                let edits = extract_disjoint_word_span_edits(&p0_base_words, cp);
                eff_base[i] = compute_tapered_effective_base_cost(
                    view,
                    p0_path,
                    &p0_reading,
                    p0_eff,
                    p0_prior,
                    p0_non_dict_words,
                    p0_kanji_words,
                    max_ref_words,
                    Some(probe_center_path),
                    cp,
                    eff_base_untapered[i],
                    prior,
                    &edits,
                    splits,
                    lm_left_context,
                );
            }
        }

        let scoring_reading_owned = if virtual_period.is_some() {
            format!("{reading_text}。")
        } else {
            String::new()
        };
        let scoring_reading = if virtual_period.is_some() {
            scoring_reading_owned.as_str()
        } else {
            reading_text
        };
        let owned_surfaces: Vec<String> = cand_paths
            .iter()
            .map(|p| {
                if virtual_period.is_some() {
                    format!("{}。", p.surface())
                } else {
                    p.surface()
                }
            })
            .collect();
        let surf_refs: Vec<&str> = owned_surfaces.iter().map(String::as_str).collect();
        let Some(scores2) = reranker.score_candidates_with_reading(
            lm_left_context,
            scoring_reading,
            &surf_refs,
            rem_budget_ms,
        ) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        if scores2.len() != cand_paths.len() || !scores2.iter().all(|s| s.is_finite()) {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }

        let alpha = effective_lm_alpha(lm_left_context, p0_path.segments.len());
        let mut adj2: Vec<f64> = cand_paths
            .iter()
            .zip(scores2.iter())
            .map(|(cp, &s)| {
                f64::from(s) + LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior(view, cp)
            })
            .collect();
        let anchor_adj = adj2[0];
        for (i, cp) in cand_paths.iter().enumerate().skip(1) {
            if should_clamp_to_base_score_with_context(view, p0_path, cp, lm_left_context)
                || should_clamp_to_base_score_with_context(
                    view,
                    &cand_paths[0],
                    cp,
                    lm_left_context,
                )
            {
                adj2[i] = adj2[i].min(anchor_adj);
            }
        }
        let max_adj2 = adj2.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut totals2 = Vec::with_capacity(cands.len());
        let mut best_i = 0usize;
        let mut best_total = i64::MAX;
        for (i, (&eb, &a)) in eff_base.iter().zip(adj2.iter()).enumerate() {
            let total = eb.saturating_add(saturating_lm_penalty(max_adj2 - a, alpha));
            totals2.push(total);
            if total < best_total {
                best_total = total;
                best_i = i;
            }
        }
        let anchor_total = totals2[0];
        let batch_offset = scores
            .get(anchor_idx)
            .copied()
            .flatten()
            .map_or(0.0, |orig| orig - anchor_adj);
        let mut newly_scored = Vec::with_capacity(cands.len().saturating_sub(1));
        for ((path, nodes), i) in cands.into_iter().skip(1).zip(1..) {
            let delta = totals2[i].saturating_sub(anchor_total);
            let mut eff_cost = anchor_post.saturating_add(delta);
            if i == best_i && best_i > 0 {
                eff_cost = eff_cost.min(anchor_post.saturating_sub(1));
            } else if delta >= 0 {
                eff_cost = eff_cost.max(anchor_post);
            }
            newly_scored.push(SplicedNodePath {
                path,
                nodes,
                pre_cost: raw_costs[i],
                eff_cost,
                score: Some(adj2[i] + batch_offset),
            });
        }
        let promoted_in_new = (best_i > 0).then(|| best_i - 1);
        BeamRefineOutcome::ScoredBatch(BeamBatchResult {
            tested_splice,
            newly_scored,
            promoted_in_new,
        })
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

/// A path over a whole reading as a ranker sees it: its words, and where the
/// dictionary's boundary table starts a segment.
pub(super) fn sentence_path(lattice: &Lattice<'_>, cost: i64, path: &[u32]) -> SentencePath {
    let nodes: Vec<&Node> = path
        .iter()
        .filter_map(|&index| lattice.node(index))
        .collect();
    let mut segments = Vec::new();
    let mut start = 0usize;
    for (index, pair) in nodes.windows(2).enumerate() {
        if let [before, after] = pair {
            if lattice.is_boundary(before, after) {
                segments.push(start..index + 1);
                start = index + 1;
            }
        }
    }
    if start < nodes.len() {
        segments.push(start..nodes.len());
    }
    SentencePath {
        cost,
        words: nodes.iter().map(|node| word_of(lattice, node)).collect(),
        segments,
    }
}

/// Builds [`SegmentPlan`] entries together with per-segment lattice transition
/// costs and trailing word right-context IDs over `0..lattice.len()`.
pub(super) fn build_segments_with_metrics(
    lattice: &Lattice<'_>,
    path: &[u32],
    range_start: usize,
    view: View<'_>,
) -> Option<(Vec<SegmentPlan>, Vec<i64>, Vec<u16>)> {
    let specials = *view.specials();
    let mut segments = Vec::new();
    let mut seg_lattice_costs = Vec::new();
    let mut seg_last_right_ids = Vec::new();
    let mut segment_start = 0usize;
    let mut left_context = Some(specials.bos_right);
    let mut prev_right = specials.bos_right;
    let mut seg_cost = 0i64;
    let mut shown = String::new();
    let mut nodes = path
        .iter()
        .filter_map(|&index| lattice.node(index))
        .peekable();
    while let Some(node) = nodes.next() {
        seg_cost = seg_cost
            .saturating_add(i64::from(view.connection(prev_right, node.left)))
            .saturating_add(i64::from(node.cost));
        prev_right = node.right;
        lattice.write_output(node, &mut shown);
        let next = nodes.peek().copied();
        if next.is_some_and(|next| !lattice.is_boundary(node, next)) {
            continue;
        }
        let right_id = next.map_or(specials.eos_left, |next| next.left);
        let full_seg_cost =
            seg_cost.saturating_add(i64::from(view.connection(node.right, right_id)));
        segments.push(SegmentPlan {
            range: range_start + segment_start..range_start + node.end,
            left_context,
            right_context: Some(right_id),
            shown: std::mem::take(&mut shown),
            searched: true,
            clean_reading: None,
            raw_fallback: None,
        });
        seg_lattice_costs.push(full_seg_cost);
        seg_last_right_ids.push(node.right);
        segment_start = node.end;
        left_context = Some(node.right);
        seg_cost = 0;
    }
    if segment_start != lattice.len() || segments.is_empty() {
        return None;
    }
    Some((segments, seg_lattice_costs, seg_last_right_ids))
}

/// Builds plain [`SegmentPlan`] entries from a lattice path covering `0..lattice.len()`.
pub(super) fn build_plain_segments(
    lattice: &Lattice<'_>,
    path: &[u32],
    range_start: usize,
    view: View<'_>,
) -> Option<Vec<SegmentPlan>> {
    build_segments_with_metrics(lattice, path, range_start, view).map(|(segs, _, _)| segs)
}

/// Makes `shown` the first candidate of a list, keeping the order of the others.
pub(super) fn put_first(candidates: &mut Vec<ListedCandidate>, shown: &str) {
    match candidates.iter().position(|c| c.surface == shown) {
        Some(0) => {}
        Some(position) => {
            let candidate = candidates.remove(position);
            candidates.insert(0, candidate);
        }
        None => {
            let id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
            candidates.insert(
                0,
                ListedCandidate {
                    id,
                    surface: shown.to_owned(),
                    source: CandidateSource::Composed,
                    cost: UNRANKED_COST,
                },
            );
        }
    }
}

/// Moves `surface` to display index `target_idx` (or inserts it there with a
/// fresh unique candidate id), preserving the relative order of all others.
pub(super) fn put_at_index(
    candidates: &mut Vec<ListedCandidate>,
    target_idx: usize,
    surface: &str,
    source: CandidateSource,
) {
    let idx = target_idx.min(candidates.len());
    match candidates.iter().position(|c| c.surface == surface) {
        Some(pos) if pos == idx => {}
        Some(pos) => {
            let item = candidates.remove(pos);
            let insert_at = target_idx.min(candidates.len());
            candidates.insert(insert_at, item);
        }
        None => {
            let id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
            candidates.insert(
                idx,
                ListedCandidate {
                    id,
                    surface: surface.to_owned(),
                    source,
                    cost: UNRANKED_COST,
                },
            );
        }
    }
}

fn merge_duplicates(generated: Vec<Candidate>) -> Vec<Candidate> {
    let mut unique: Vec<Candidate> = Vec::with_capacity(generated.len());
    let mut position: HashMap<String, usize> = HashMap::with_capacity(generated.len());
    for candidate in generated {
        if candidate.surface.is_empty() {
            continue;
        }
        match position.get(&candidate.surface) {
            Some(&index) => {
                if let Some(kept) = unique.get_mut(index) {
                    if candidate.cost < kept.cost {
                        *kept = candidate;
                    }
                }
            }
            None => {
                position.insert(candidate.surface.clone(), unique.len());
                unique.push(candidate);
            }
        }
    }
    unique
}

fn is_permutation(order: &[usize], len: usize) -> bool {
    if order.len() != len {
        return false;
    }
    let mut seen = vec![false; len];
    for &index in order {
        match seen.get_mut(index) {
            Some(slot) if !*slot => *slot = true,
            _ => return false,
        }
    }
    true
}
