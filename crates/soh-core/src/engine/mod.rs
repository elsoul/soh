//! The engine: the dictionary, the tables and the conversion pipeline
//! shared by every session. Immutable after creation.
//!
//! Submodules:
//! - [`scoring_ctx`]: unified `ScoringContext` contract for left-context
//!   normalization, SentencePiece dummy-prefix subword-hijack neutralization,
//!   virtual trailing-period disambiguation, and LM `alpha` calibration.
//! - [`priors`]: Bayesian reading-conditioned heteronym priors (`WordPriorCache`),
//!   post-quantity approximator licensing, subword-boundary log-odds, and `TaperRefPath`.
//! - [`taper`]: static lexical-rarity tapering (`compute_tapered_effective_base_cost`)
//!   and morphosyntactic split/decomposition guards.
//! - [`shortlist`]: diverse causal-prefix-tree-budgeted Pass-1 shortlist selection.
//! - [`lm_rerank`]: Stage-4 Pass-1 LM reranking, first-order top-K segment
//!   recombination, and offline shortlist inspection.
//! - [`probes`]: Pass-1 local morpheme-window confusion-set probe synthesis and
//!   active-bias (`B2`/`M3`/`M4`) priority path selection.
//! - [`splice`]: zero-extra-LM-pass coordinate-ascent node-span splicing across
//!   scored lattice paths.
//! - [`beam`]: Pass-2 and Pass-3 multi-clause coordinate-ascent beam refinement.
//! - [`veto`]: contextual plausibility guards, clause-boundary isolation,
//!   2-candidate LM sanity vetoes, and Stage 7 per-segment bias promotion.
//! - [`stray`]: counterfactual Latin-slot stray-consonant typo recovery and
//!   staggered-QWERTY motor gating.

mod beam;
mod lm_rerank;
mod priors;
mod probes;
mod scoring_ctx;
mod shortlist;
mod splice;
mod stray;
mod taper;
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
    ConversionBias, EphemeralVocabularyGenerator, CONTEXT_PLAN_PATHS, EPHEMERAL_CANDIDATE_COST,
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

use self::beam::BeamRefineOutcome;
use self::lm_rerank::{
    apply_lm_rerank_factorized_with_bias_and_budget, build_inspected_shortlist, FactorizedOverride,
    LmRerankOutcome,
};
pub use self::lm_rerank::{InspectedShortlist, InspectedShortlistCandidate};
use self::scoring_ctx::ScoringContext;
use self::splice::SplicedNodePath;
use self::veto::{
    current_clause_left_context, promote_segment_biases, select_stage5_bias_winner,
    LM_CONVERSION_DEADLINE_MS,
};

#[cfg(test)]
use self::lm_rerank::{
    apply_lm_rerank, apply_lm_rerank_factorized, heteronym_log_reading_prior,
    splits_kana_word_into_secondary_heteronym,
};
#[cfg(test)]
use self::veto::veto_recheck_left_context;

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
pub(super) const LOCAL_WORD1_PROBE_MARGIN: i64 = 5_800;

/// Local lattice sub-span cost margin for non-particle 1-character words so
/// genuine 1-mora content words (`機`/`目`/`市`/`氏`/`木`/`気`/`店`/`点`) are probed
/// while interior attached grammatical particles are skipped explicitly.
pub(super) const LOCAL_WORD1_SINGLE_CHAR_MARGIN: i64 = 4_200;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 2-word boundary-changing / compound-merge probes around `P_0`.
pub(super) const LOCAL_WORD2_PROBE_MARGIN: i64 = 4_400;

/// Maximum combined reading length (in scalar chars) of an adjacent 2-word window.
pub(super) const MAX_LOCAL_WORD2_PROBE_CHARS: usize = 16;

/// Maximum 2-word probes synthesized per adjacent word pair.
pub(super) const MAX_LOCAL_PROBES_PER_WORD2: usize = 4;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 3-word compound-merge probes around `P_0`.
pub(super) const LOCAL_WORD3_PROBE_MARGIN: i64 = 3_600;

/// Maximum combined reading length (in scalar chars) of a 3-word window.
pub(super) const MAX_LOCAL_WORD3_PROBE_CHARS: usize = 14;

/// Maximum 3-word compound probes synthesized per 3-word window.
pub(super) const MAX_LOCAL_PROBES_PER_WORD3: usize = 3;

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
                bos_period_anchor,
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
                    let pass1_elapsed_ms =
                        stage4_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
                    let rem_ms = stage4_budget_ms.saturating_sub(pass1_elapsed_ms);
                    let reading_char_len = reading_char_count;
                    let eff_chars = reading_char_len.saturating_add(left_ctx_chars.div_ceil(2));
                    let p0_segs = pre_lm_costs
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
                        .min_by_key(|&(idx, &c)| (c, idx))
                        .and_then(|(idx, _)| paths.get(idx))
                        .map_or(1, |p| p.segments.len());
                    let n_segs = paths
                        .get(pass1_best_idx)
                        .map_or(p0_segs, |p| p.segments.len());
                    let stage4_scoring_ctx = ScoringContext::from_stage4(
                        lm_left_context,
                        p0_segs,
                        virtual_period,
                        bos_period_anchor,
                    );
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
                    // Under heavy workstation CPU contention (`rem_ms < 2 * pass1_elapsed_ms`),
                    // proportionally narrow Pass-2 batch width so splices + top local
                    // confusion probes complete cleanly inside `rem_ms` instead of
                    // timing out mid-batch, while keeping `eff_pass2_k == pass2_k`
                    // whenever headroom is uncongested.
                    let eff_pass2_k =
                        if pass1_elapsed_ms > 0 && rem_ms < pass1_elapsed_ms.saturating_mul(2) {
                            let scaled = (pass2_k as u32).saturating_mul(rem_ms)
                                / pass1_elapsed_ms.saturating_mul(2);
                            (scaled as usize).clamp(8, pass2_k)
                        } else {
                            pass2_k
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
                            stage4_scoring_ctx,
                            eff_pass2_k,
                            rem_ms.saturating_sub(2),
                        ) {
                            ran_beam_pass2 = true;
                            let mut promoted_pass2 = false;
                            for (new_i, sp) in batch2.newly_scored.into_iter().enumerate() {
                                let surf = sp.path.surface();
                                let rec_idx = if let Some(existing_idx) =
                                    paths.iter().position(|p| p.surface_eq(&surf))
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
                                if let Some(s_idx) = paths.iter().position(|p| p.surface_eq(s_surf))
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
                                let base_pass3_k = if !pass2_changed && reading_char_len > 56 {
                                    10
                                } else {
                                    pass3_k
                                };
                                let elapsed3_ms =
                                    stage4_t0.elapsed().as_millis().min(u128::from(u32::MAX))
                                        as u32;
                                let pass2_elapsed_ms = elapsed3_ms.saturating_sub(pass1_elapsed_ms);
                                let ref_pass_ms = pass1_elapsed_ms.max(pass2_elapsed_ms);
                                let rem3_ms = stage4_budget_ms.saturating_sub(elapsed3_ms);
                                let eff_pass3_k =
                                    if ref_pass_ms > 0 && rem3_ms < ref_pass_ms.saturating_mul(2) {
                                        let scaled = (base_pass3_k as u32).saturating_mul(rem3_ms)
                                            / ref_pass_ms.saturating_mul(2);
                                        (scaled as usize).clamp(6, base_pass3_k)
                                    } else {
                                        base_pass3_k
                                    };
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
                                            stage4_scoring_ctx,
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
                                                paths.iter().position(|p| p.surface_eq(&surf))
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
                                                        stage4_scoring_ctx,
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
                                                                .position(|p| p.surface_eq(&surf))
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
                                                    paths.iter().position(|p| p.surface_eq(&surf))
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
                                        paths.iter().position(|p| p.surface_eq(&surf))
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
                        let spliced_surf = spliced_path.surface();
                        if let Some(existing_idx) =
                            paths.iter().position(|p| p.surface_eq(&spliced_surf))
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
                let eph_bonus = active_bias.segment_bonus(
                    Some(view),
                    None,
                    text,
                    &ephemeral.surface,
                    &[],
                    true,
                );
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
