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
    CONTEXT_PLAN_PATHS, EPHEMERAL_CANDIDATE_COST,
};
use crate::dict::{Dictionary, IndexKind, View};
use crate::generate::{word_of, LatticeGenerator, ScriptFormGenerator, MAX_READING_CHARS};
use crate::lattice::{Lattice, Node};
use crate::ranking::{neighbor_pair_bonuses, PairRanker};
use crate::romaji::RomajiTable;
use crate::text::to_katakana;

pub use self::lm_rerank::{InspectedShortlist, InspectedShortlistCandidate};
use self::lm_rerank::{
    apply_lm_rerank_factorized_with_bias, build_inspected_shortlist, contains_kanji,
    heteronym_log_reading_prior, period_vs_eos_gap, saturating_lm_penalty,
    splits_kana_word_into_secondary_heteronym, FactorizedOverride, LmRerankOutcome,
    LM_HETERONYM_PRIOR_GAMMA,
};
use self::veto::{promote_segment_biases, select_stage5_bias_winner, LM_CONVERSION_DEADLINE_MS};

#[cfg(test)]
use self::lm_rerank::{apply_lm_rerank, apply_lm_rerank_factorized};
#[cfg(test)]
use self::veto::{current_clause_left_context, veto_recheck_left_context};

struct SplicedNodePath {
    path: SentencePath,
    nodes: Vec<u32>,
    pre_cost: i64,
    eff_cost: i64,
    score: Option<f64>,
}

enum BeamRefineOutcome {
    SkippedOrTimedOut,
    VerifiedAnchor(bool),
    Promoted(SplicedNodePath),
}

/// Number of initial global `next_best` lattice paths collected when a local
/// language model is active, before local morpheme-window probe expansion.
const LM_INITIAL_LATTICE_PATHS: usize = 128;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 1-word morpheme confusion-set probes around `P_0`.
const LOCAL_WORD1_PROBE_MARGIN: i64 = 4_200;

/// Tighter local lattice sub-span cost margin for 1-character words so genuine
/// 1-mora nouns (`目`/`市`/`氏`/`木`/`気`) are probed without pulling in `+4000`
/// particle-to-noun connection clashes.
const LOCAL_WORD1_SINGLE_CHAR_MARGIN: i64 = 2_000;

/// Maximum 1-word probes synthesized per base word node.
const MAX_LOCAL_PROBES_PER_WORD1: usize = 6;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 2-word boundary-changing / compound-merge probes around `P_0`.
const LOCAL_WORD2_PROBE_MARGIN: i64 = 3_600;

/// Maximum combined reading length (in scalar chars) of an adjacent 2-word window.
const MAX_LOCAL_WORD2_PROBE_CHARS: usize = 12;

/// Maximum 2-word probes synthesized per adjacent word pair.
const MAX_LOCAL_PROBES_PER_WORD2: usize = 3;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 3-word compound-merge probes around `P_0`.
const LOCAL_WORD3_PROBE_MARGIN: i64 = 2_800;

/// Maximum combined reading length (in scalar chars) of a 3-word window.
const MAX_LOCAL_WORD3_PROBE_CHARS: usize = 10;

/// Maximum 3-word compound probes synthesized per 3-word window.
const MAX_LOCAL_PROBES_PER_WORD3: usize = 2;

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
            .map(|b| b.personal_oov_words(view, text, false))
            .unwrap_or_default();
        let lattice = Lattice::build_with_extras(view, text, IndexKind::Reading, &extra_words);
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
        self.expand_local_confusion_probes(text, &lattice, &mut paths, &mut path_nodes, &mut seen);

        let sentence_req = SentenceRequest {
            reading: text,
            paths: &paths,
        };
        let mut base_costs = self.ranker.sentence_costs(&sentence_req);
        if base_costs.len() != paths.len() {
            base_costs = paths.iter().map(|p| p.cost).collect();
        }
        let lm_left_context = bias.as_deref().and_then(ConversionBias::lm_left_context);
        let bias_priority = bias
            .as_deref()
            .filter(|b| b.has_ranking_bias())
            .map(|active_bias| {
                Self::select_bias_priority_paths(view, text, &paths, &base_costs, active_bias)
            })
            .unwrap_or_default();

        build_inspected_shortlist(view, &base_costs, &paths, lm_left_context, true, &bias_priority)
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
            .map(|b| b.personal_oov_words(view, text, false))
            .unwrap_or_default();
        let lattice = Lattice::build_with_extras(view, text, IndexKind::Reading, &extra_words);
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
                    let mut base_costs = self.ranker.sentence_costs(&sentence_req);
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
        let mut lm_deadline =
            Instant::now() + Duration::from_millis(u64::from(LM_CONVERSION_DEADLINE_MS));

        let chosen = if paths.is_empty() {
            0
        } else if bias.is_some() || lm.is_some() {
            let sentence_req = SentenceRequest {
                reading: text,
                paths: &paths,
            };
            let mut base_costs = self.ranker.sentence_costs(&sentence_req);
            let valid_costs = base_costs.len() == paths.len();
            if !valid_costs && lm.is_some() {
                base_costs = paths.iter().map(|path| path.cost).collect();
            }
            let mut pre_lm_costs = base_costs.clone();
            let stage4_t0 = Instant::now();
            if let Some(reranker) = lm {
                lm_deadline =
                    stage4_t0 + Duration::from_millis(u64::from(LM_CONVERSION_DEADLINE_MS));
                let bias_priority = bias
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
                let (outcome, fact) = apply_lm_rerank_factorized_with_bias(
                    view,
                    &mut base_costs,
                    &paths,
                    reranker,
                    lm_left_context,
                    true,
                    &bias_priority,
                );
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
                    -75,
                );
                let relaxed_splice = self.try_splice_disjoint_node_edits(
                    &lattice,
                    &paths,
                    &path_nodes,
                    &pre_lm_costs,
                    &base_costs,
                    scores,
                    pass1_best_idx,
                    -10,
                );
                let mut ran_beam_pass2 = false;
                if let Some(reranker) = lm {
                    let elapsed_80_ms = stage4_t0
                        .elapsed()
                        .as_millis()
                        .min(u128::from(u32::MAX)) as u32;
                    let rem_80_ms = LM_RERANK_BUDGET_MS.saturating_sub(elapsed_80_ms);
                    if rem_80_ms >= 44 {
                        match self.try_refine_stage4_beam(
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
                            reranker,
                            lm_left_context,
                            virtual_period,
                            rem_80_ms.saturating_sub(6),
                        ) {
                            BeamRefineOutcome::Promoted(SplicedNodePath {
                                path: win_path,
                                nodes: win_nodes,
                                pre_cost: win_pre,
                                eff_cost: win_eff,
                                score: win_score,
                            }) => {
                                ran_beam_pass2 = true;
                                if let Some(existing_idx) =
                                    paths.iter().position(|p| p.surface() == win_path.surface())
                                {
                                    pre_lm_costs[existing_idx] = win_pre;
                                    base_costs[existing_idx] = win_eff;
                                    scores[existing_idx] = win_score;
                                    base_chosen = existing_idx;
                                    factorized_override = None;
                                } else {
                                    let new_idx = paths.len();
                                    paths.push(win_path);
                                    path_nodes.push(win_nodes);
                                    pre_lm_costs.push(win_pre);
                                    base_costs.push(win_eff);
                                    scores.push(win_score);
                                    base_chosen = new_idx;
                                    factorized_override = None;
                                }
                            }
                            BeamRefineOutcome::VerifiedAnchor(tested_splice) => {
                                ran_beam_pass2 = true;
                                if tested_splice {
                                    factorized_override = None;
                                }
                            }
                            BeamRefineOutcome::SkippedOrTimedOut => {}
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
                        if let Some(existing_idx) =
                            paths.iter().position(|p| p.surface() == spliced_path.surface())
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
                // Stage 5 evaluates bias overrides over the natural lattice paths
                // (plus `base_chosen` if Stage 4 selected a local probe) so passive
                // `B2` work-context stem matches never promote unvetted `+3600` synthetic probes.
                let natural_limit = natural_paths_len.min(CONTEXT_PLAN_PATHS).min(paths.len());
                let stage5_len = natural_limit.max(base_chosen + 1).min(paths.len());
                let (best_index, eff_cost) = select_stage5_bias_winner(
                    view,
                    text,
                    &paths[..stage5_len],
                    &base_costs[..stage5_len],
                    &pre_lm_costs[..stage5_len],
                    base_chosen,
                    natural_limit,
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
        let mut generated: Vec<Candidate> = Vec::new();
        for generator in &self.generators {
            generator.generate(&self.dictionary, request, &mut generated);
        }
        if let Some(bias) = bias {
            EphemeralVocabularyGenerator::new(bias.ephemeral_entries())
                .generate(request, &mut generated);
            bias.generate_personal_oov_candidates(
                self.dictionary.view(),
                request,
                prev_surface,
                &mut generated,
            );
        }

        let mut unique = merge_duplicates(generated);
        if unique.is_empty() {
            unique.push(Candidate::form(
                request.reading.to_owned(),
                CandidateSource::KanaFallback,
            ));
        }

        let neighbor_bonuses =
            neighbor_pair_bonuses(&self.dictionary, &unique, left_neighbors, right_neighbors);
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
        let mut listed = Vec::with_capacity(slots.len());
        for index in order {
            if let Some(candidate) = slots.get_mut(index).and_then(Option::take) {
                listed.push(ListedCandidate {
                    id: index as u64 + 1,
                    surface: candidate.surface,
                    source: candidate.source,
                    cost: candidate.cost,
                });
            }
        }
        listed
    }

    /// Enriches `paths` and `path_nodes` with local 1-word, 2-word, and 3-word
    /// morpheme-window confusion-set probes around the `PairRanker`-best base path.
    ///
    /// Probing at the morpheme-window level (holding surrounding inflectional
    /// auxiliaries and particles fixed) avoids both inter-clause and intra-bunsetsu
    /// combinatorial crowding (`居る` / `為て` / `事`) so genuine content-word
    /// homophones and compound merges in every clause reach Stage 4 LM scoring.
    fn expand_local_confusion_probes(
        &self,
        reading_text: &str,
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
        let mut init_costs = self.ranker.sentence_costs(&init_req);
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
        if n_words < 2 {
            return;
        }
        let bos = Some(specials.bos_right);
        let eos = Some(specials.eos_left);

        // 1. Single-word morpheme confusion-set probes (`w_k` replaced while holding
        // all other morphemes — including trailing auxiliaries/particles — fixed).
        for k in 0..n_words {
            let Some(word_node) = lattice.node(p0_nodes[k]) else {
                continue;
            };
            let span = word_node.start..word_node.end;
            let word1_margin = if span.len() == 1 {
                LOCAL_WORD1_SINGLE_CHAR_MARGIN
            } else {
                LOCAL_WORD1_PROBE_MARGIN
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
            let mut added = 0usize;
            let mut visited = 0usize;
            lattice.next_best_subspan(
                span,
                left_id,
                right_id,
                Some(word1_margin),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    if sub_nodes != &p0_nodes[k..=k] {
                        let mut spliced = Vec::with_capacity(n_words - 1 + sub_nodes.len());
                        spliced.extend_from_slice(&p0_nodes[..k]);
                        spliced.extend_from_slice(sub_nodes);
                        spliced.extend_from_slice(&p0_nodes[k + 1..]);
                        if let Some(full_cost) = lattice.path_cost(&spliced, bos, eos) {
                            let sentence = sentence_path(lattice, full_cost, &spliced);
                            if seen.insert(sentence.surface()) {
                                paths.push(sentence);
                                path_nodes.push(spliced);
                                added += 1;
                            }
                        }
                    }
                    added < MAX_LOCAL_PROBES_PER_WORD1 && visited < 20
                },
            );
        }

        // 2. Adjacent 2-word window probes (compound merges & boundary re-splits).
        for k in 0..n_words - 1 {
            let (Some(n0), Some(n1)) = (lattice.node(p0_nodes[k]), lattice.node(p0_nodes[k + 1]))
            else {
                continue;
            };
            let span = n0.start..n1.end;
            if span.len() > MAX_LOCAL_WORD2_PROBE_CHARS {
                continue;
            }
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
            let mut added = 0usize;
            let mut visited = 0usize;
            lattice.next_best_subspan(
                span,
                left_id,
                right_id,
                Some(LOCAL_WORD2_PROBE_MARGIN),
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

        // 3. Full-bunsetsu and adjacent 2-bunsetsu boundary-crossing probes so
        // 3–5 morpheme intra-clause and cross-clause resegmentations are also covered.
        let p0_segments = paths[p0_idx].segments.clone();
        for seg_range in &p0_segments {
            let w_start = seg_range.start;
            let w_end = seg_range.end;
            if w_end.saturating_sub(w_start) <= 1 || w_end > n_words {
                continue;
            }
            let (Some(first_node), Some(last_node)) = (
                lattice.node(p0_nodes[w_start]),
                lattice.node(p0_nodes[w_end - 1]),
            ) else {
                continue;
            };
            let span = first_node.start..last_node.end;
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
            lattice.next_best_subspan(
                span,
                left_id,
                right_id,
                Some(LOCAL_WORD2_PROBE_MARGIN),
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
                    added < 2 && visited < 16
                },
            );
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
            if span.len() > 14 {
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
            let mut added = 0usize;
            let mut visited = 0usize;
            lattice.next_best_subspan(
                span,
                left_id,
                right_id,
                Some(LOCAL_WORD3_PROBE_MARGIN),
                &mut |_sub_cost, sub_nodes| {
                    visited += 1;
                    let crosses = sub_nodes.iter().any(|&nid| {
                        lattice
                            .node(nid)
                            .is_some_and(|n| n.start < mid_pos && n.end > mid_pos)
                    });
                    if crosses {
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
                    added < 2 && visited < 16
                },
            );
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
    ) -> Vec<usize> {
        let Some((p0_idx, &p0_cost)) = base_costs
            .iter()
            .enumerate()
            .min_by_key(|&(idx, &cost)| (cost, idx))
        else {
            return Vec::new();
        };
        let base_spans = segment_reading_spans(reading_text, &paths[p0_idx]);
        let base_transitions = base_right_transitions(view, reading_text, &paths[p0_idx]);
        let mut boosted: Vec<(i64, usize)> = paths
            .iter()
            .enumerate()
            .filter_map(|(idx, path)| {
                if idx == p0_idx {
                    return None;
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
                if breakdown.total <= 0 {
                    return None;
                }
                // Guard synthetic probes: passive B2 contenders beyond +4,000 raw
                // lattice cost gap are ignored so implausible POS splits never enter.
                if breakdown.explicit_or_ephemeral == 0 && raw.saturating_sub(p0_cost) > 4_000 {
                    return None;
                }
                let eff = raw.saturating_sub(breakdown.total);
                Some((eff, idx))
            })
            .collect();
        boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        boosted.into_iter().take(3).map(|(_, idx)| idx).collect()
    }

    /// Synthesizes an exact lattice-validated `SentencePath` by splicing
    /// mutually disjoint LM-improving node-span replacements from scored `top_k`
    /// paths onto `base_chosen` (or `P_0`), covering cross-bunsetsu boundary
    /// edits and `(multi-edit winner) + (disjoint single-edit probe)` combinations
    /// at zero extra LM passes.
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
        max_net_delta: i64,
    ) -> Option<SplicedNodePath> {
        let (p0_idx, &p0_pre) = pre_lm_costs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
            .min_by_key(|&(idx, &c)| (c, idx))?;
        let p0_post = *post_lm_costs.get(p0_idx)?;
        let winner_post = *post_lm_costs.get(winner_idx)?;
        let p0_nodes = path_nodes.get(p0_idx)?;
        if p0_nodes.len() < 2 {
            return None;
        }

        #[derive(Clone)]
        struct NodeEdit {
            p0_range: Range<usize>,
            replacement: Vec<u32>,
            net_delta: i64,
        }

        let diff_against_p0 = |cand_nodes: &[u32]| -> Option<Vec<(Range<usize>, Vec<u32>)>> {
            let mut edits = Vec::new();
            let mut bi = 0usize;
            let mut ci = 0usize;
            while bi < p0_nodes.len() && ci < cand_nodes.len() {
                if p0_nodes[bi] == cand_nodes[ci] {
                    bi += 1;
                    ci += 1;
                    continue;
                }
                let b_start = bi;
                let c_start = ci;
                let mut b_end_char = lattice.node(p0_nodes[bi])?.end;
                let mut c_end_char = lattice.node(cand_nodes[ci])?.end;
                bi += 1;
                ci += 1;
                loop {
                    while b_end_char != c_end_char {
                        if b_end_char < c_end_char && bi < p0_nodes.len() {
                            b_end_char = lattice.node(p0_nodes[bi])?.end;
                            bi += 1;
                        } else if c_end_char < b_end_char && ci < cand_nodes.len() {
                            c_end_char = lattice.node(cand_nodes[ci])?.end;
                            ci += 1;
                        } else {
                            return None;
                        }
                    }
                    if bi < p0_nodes.len()
                        && ci < cand_nodes.len()
                        && p0_nodes[bi] != cand_nodes[ci]
                    {
                        b_end_char = lattice.node(p0_nodes[bi])?.end;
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
                edits.push((b_start..bi, cand_nodes[c_start..ci].to_vec()));
            }
            if bi != p0_nodes.len() || ci != cand_nodes.len() {
                return None;
            }
            Some(edits)
        };

        let mut single_edits: Vec<NodeEdit> = Vec::new();
        for (idx, post_cost) in post_lm_costs.iter().copied().enumerate() {
            if idx == p0_idx || scores.get(idx).copied().flatten().is_none() {
                continue;
            }
            let net_delta = post_cost.saturating_sub(p0_post);
            if net_delta > max_net_delta {
                continue;
            }
            let Some(c_nodes) = path_nodes.get(idx) else {
                continue;
            };
            let Some(mut diffs) = diff_against_p0(c_nodes) else {
                continue;
            };
            if diffs.len() == 1 {
                let (p0_range, replacement) = diffs.pop().unwrap();
                single_edits.push(NodeEdit {
                    p0_range,
                    replacement,
                    net_delta,
                });
            }
        }
        if single_edits.is_empty() {
            return None;
        }
        single_edits.sort_by(|a, b| {
            a.net_delta
                .cmp(&b.net_delta)
                .then_with(|| a.p0_range.start.cmp(&b.p0_range.start))
        });

        // Start from `winner_idx`'s edits (even if `winner_idx` had >= 2 edits!)
        // and splice in all non-overlapping improving single-span edits.
        let mut chosen: Vec<NodeEdit> = Vec::new();
        let mut total_delta = 0i64;
        if winner_idx != p0_idx {
            if let Some(w_nodes) = path_nodes.get(winner_idx) {
                if let Some(w_diffs) = diff_against_p0(w_nodes) {
                    let w_delta = winner_post.saturating_sub(p0_post);
                    if w_delta < 0 && !w_diffs.is_empty() {
                        for (i, (r, rep)) in w_diffs.into_iter().enumerate() {
                            chosen.push(NodeEdit {
                                p0_range: r,
                                replacement: rep,
                                net_delta: if i == 0 { w_delta } else { 0 },
                            });
                        }
                        total_delta = w_delta;
                    }
                }
            }
        }
        let anchor_count = chosen.len();
        for ed in single_edits {
            let overlaps = chosen
                .iter()
                .any(|c| ed.p0_range.start < c.p0_range.end && c.p0_range.start < ed.p0_range.end);
            if !overlaps {
                total_delta = total_delta.saturating_add(ed.net_delta);
                chosen.push(ed);
            }
        }
        if chosen.len() < 2 || chosen.len() == anchor_count {
            return None;
        }
        let winner_delta = winner_post.saturating_sub(p0_post);
        if total_delta >= winner_delta {
            return None;
        }

        chosen.sort_by_key(|e| e.p0_range.start);
        let mut spliced: Vec<u32> = Vec::with_capacity(p0_nodes.len());
        let mut cursor = 0usize;
        for ed in &chosen {
            if ed.p0_range.start < cursor || ed.p0_range.end > p0_nodes.len() {
                return None;
            }
            spliced.extend_from_slice(&p0_nodes[cursor..ed.p0_range.start]);
            spliced.extend_from_slice(&ed.replacement);
            cursor = ed.p0_range.end;
        }
        spliced.extend_from_slice(&p0_nodes[cursor..]);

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
        if splits_kana_word_into_secondary_heteronym(view, &paths[p0_idx], &sentence) {
            return None;
        }
        let eff_cost = p0_post
            .saturating_add(total_delta)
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

    /// Second-stage coordinate-ascent beam refinement (`K_2 <= 9`) executed on
    /// multi-clause (`>= 3` segments) sentences when Stage 4 finished with at
    /// least 44 ms of unused budget:
    /// 1. Directly scores multi-span spliced candidates (`strict` and `relaxed`)
    ///    with the causal LM so joint multi-clause coherence is verified exactly.
    /// 2. Probes fresh 1-word and 2-word alternatives around the best Pass-1
    ///    node sequence (`spliced` or `pass1_best`) that missed Pass 1's `K <= 16`
    ///    shortlist or became reachable after Pass-1 resegmentation.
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
        pass1_best_idx: usize,
        strict_splice: Option<&SplicedNodePath>,
        relaxed_splice: Option<&SplicedNodePath>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
        virtual_period: Option<u16>,
        rem_budget_ms: u32,
    ) -> BeamRefineOutcome {
        let scored_count = scores.iter().filter(|s| s.is_some()).count();
        if scored_count == 0 || scored_count >= paths.len() {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let Some(anchor_base_path) = paths.get(pass1_best_idx) else {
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
        let allow_two_seg_refinement = anchor_base_path.segments.len() == 2
            && (pass1_best_idx != p0_idx || strict_splice.is_some());
        if anchor_base_path.segments.len() < 3 && !allow_two_seg_refinement {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let p0_path = &paths[p0_idx];
        let view = self.dictionary.view();
        let specials = *view.specials();
        let bos = Some(specials.bos_right);
        let eos = Some(specials.eos_left);

        let mut already_scored: HashSet<String> = HashSet::with_capacity(scored_count + 4);
        for (idx, sc) in scores.iter().enumerate() {
            if sc.is_some() {
                if let Some(p) = paths.get(idx) {
                    already_scored.insert(p.surface());
                }
            }
        }

        // Batch slot 0 is ALWAYS `paths[pass1_best_idx]` so Pass-2 comparisons
        // share the exact same prefix tree and baseline.
        let mut cands: Vec<(SentencePath, Vec<u32>)> = Vec::with_capacity(9);
        let mut batch_seen: HashSet<String> = HashSet::with_capacity(12);
        let best_surf = anchor_base_path.surface();
        batch_seen.insert(best_surf);
        let Some(anchor_nodes_vec) = path_nodes.get(pass1_best_idx).cloned() else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        cands.push((anchor_base_path.clone(), anchor_nodes_vec));

        let mut tested_splice = false;
        for sp in [strict_splice, relaxed_splice].into_iter().flatten() {
            let s = sp.path.surface();
            if !already_scored.contains(&s) && batch_seen.insert(s) {
                cands.push((sp.path.clone(), sp.nodes.clone()));
                tested_splice = true;
            }
        }

        // Probe fresh 1-word and 2-word confusion alternatives around the
        // strongest Pass-1 node sequence (`strict_splice` if available, else `pass1_best`).
        let Some(probe_center_nodes): Option<&[u32]> = strict_splice
            .map(|sp| sp.nodes.as_slice())
            .or_else(|| path_nodes.get(pass1_best_idx).map(Vec::as_slice))
        else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let n_w = probe_center_nodes.len();
        let mut fresh_pool: Vec<(SentencePath, Vec<u32>, usize)> = Vec::new();
        let mut pool_seen = already_scored.clone();
        for (p, _) in &cands {
            pool_seen.insert(p.surface());
        }

        if n_w >= 2 {
            for k in 0..n_w {
                let Some(wn) = lattice.node(probe_center_nodes[k]) else {
                    continue;
                };
                let span = wn.start..wn.end;
                let margin = if span.len() == 1 {
                    LOCAL_WORD1_SINGLE_CHAR_MARGIN
                } else {
                    LOCAL_WORD1_PROBE_MARGIN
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
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span,
                    l_id,
                    r_id,
                    Some(margin),
                    &mut |_sc, sub_nodes| {
                        visited += 1;
                        if sub_nodes != &probe_center_nodes[k..=k] {
                            let mut spliced = Vec::with_capacity(n_w - 1 + sub_nodes.len());
                            spliced.extend_from_slice(&probe_center_nodes[..k]);
                            spliced.extend_from_slice(sub_nodes);
                            spliced.extend_from_slice(&probe_center_nodes[k + 1..]);
                            if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
                                let sp = sentence_path(lattice, fc, &spliced);
                                if pool_seen.insert(sp.surface()) {
                                    fresh_pool.push((sp, spliced, k));
                                    added += 1;
                                }
                            }
                        }
                        added < 3 && visited < 16
                    },
                );
            }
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
                let mut added = 0usize;
                let mut visited = 0usize;
                lattice.next_best_subspan(
                    span,
                    l_id,
                    r_id,
                    Some(LOCAL_WORD2_PROBE_MARGIN),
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
                                    fresh_pool.push((sp, spliced, k));
                                    added += 1;
                                }
                            }
                        }
                        added < 2 && visited < 12
                    },
                );
            }
        }

        if !fresh_pool.is_empty() && cands.len() < 9 {
            let pool_paths: Vec<SentencePath> =
                fresh_pool.iter().map(|(p, _, _)| p.clone()).collect();
            let req = SentenceRequest {
                reading: reading_text,
                paths: &pool_paths,
            };
            let mut pool_costs = self.ranker.sentence_costs(&req);
            if pool_costs.len() != pool_paths.len() {
                pool_costs = pool_paths.iter().map(|p| p.cost).collect();
            }
            let center_base_cost = pre_lm_costs
                .get(pass1_best_idx)
                .copied()
                .unwrap_or(anchor_base_path.cost);
            let mut order: Vec<usize> = (0..fresh_pool.len())
                .filter(|&i| pool_costs[i].saturating_sub(center_base_cost) <= 3_800)
                .collect();
            order.sort_by_key(|&i| (pool_costs[i], i));
            // Diverse span admission: 1 per word position `k` first, then fill remaining slots.
            let mut used_k: HashSet<usize> = HashSet::new();
            for &i in &order {
                if cands.len() >= 9 {
                    break;
                }
                if used_k.insert(fresh_pool[i].2) && batch_seen.insert(fresh_pool[i].0.surface()) {
                    cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                }
            }
            if cands.len() < 9 {
                for &i in &order {
                    if cands.len() >= 9 {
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

        // Include `p0_path` in `SentenceRequest` if needed? `sentence_costs` scores each path independently.
        let cand_paths: Vec<SentencePath> = cands.iter().map(|(p, _)| p.clone()).collect();
        let cand_req = SentenceRequest {
            reading: reading_text,
            paths: &cand_paths,
        };
        let mut raw_costs = self.ranker.sentence_costs(&cand_req);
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
        let p0_kanji_words = p0_path
            .words
            .iter()
            .filter(|w| contains_kanji(&w.surface))
            .count();
        for (i, cp) in cand_paths.iter().enumerate() {
            let prior = heteronym_log_reading_prior(view, cp);
            let splits = splits_kana_word_into_secondary_heteronym(view, p0_path, cp);
            let non_frag = cp.words.len() <= p0_path.words.len()
                || (cp.words.len() <= p0_path.words.len() + 1
                    && cp.segments.len() <= p0_path.segments.len()
                    && cp
                        .words
                        .iter()
                        .filter(|w| contains_kanji(&w.surface))
                        .count()
                        <= p0_kanji_words);
            if !splits && prior >= p0_prior - 0.5 && non_frag {
                // Count differing word spans relative to `p0_path` (up to 3 knees on 4+-segment inputs).
                let max_knees = if p0_path.segments.len() >= 4 { 3 } else { 2 };
                let diff_words = cp
                    .words
                    .iter()
                    .filter(|cw| !p0_path.words.iter().any(|bw| bw == *cw))
                    .count()
                    .clamp(1, max_knees) as i64;
                let base_knee = if p0_path.segments.len() >= 3 {
                    450i64
                } else if lm_left_context.is_some_and(|c| !c.trim().is_empty()) {
                    850i64
                } else {
                    600i64
                };
                let num = if p0_path.segments.len() >= 3 {
                    52i64
                } else {
                    55i64
                };
                let knee = base_knee.saturating_mul(diff_words);
                let raw_gap = eff_base[i].saturating_sub(p0_eff);
                let lattice_gap = cp.cost.saturating_sub(p0_path.cost).max(0);
                let static_part = raw_gap.min(lattice_gap);
                if static_part > knee {
                    let pair_part = raw_gap - static_part;
                    let excess = static_part - knee;
                    let tapered_static = knee + (excess * num) / 100;
                    eff_base[i] = p0_eff.saturating_add(tapered_static.saturating_add(pair_part));
                }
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

        let alpha = match lm_left_context {
            Some(ctx) if !ctx.is_empty() => LM_CTX_RERANK_ALPHA,
            _ => LM_RERANK_ALPHA,
        };
        let mut adj2: Vec<f64> = cand_paths
            .iter()
            .zip(scores2.iter())
            .map(|(cp, &s)| f64::from(s) + LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior(view, cp))
            .collect();
        let anchor_adj = adj2[0];
        for (i, cp) in cand_paths.iter().enumerate().skip(1) {
            if splits_kana_word_into_secondary_heteronym(view, p0_path, cp) {
                adj2[i] = adj2[i].min(anchor_adj);
            }
        }
        let max_adj2 = adj2.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut best_i = 0usize;
        let mut best_total = i64::MAX;
        for (i, (&eb, &a)) in eff_base.iter().zip(adj2.iter()).enumerate() {
            let total = eb.saturating_add(saturating_lm_penalty(max_adj2 - a, alpha));
            if total < best_total {
                best_total = total;
                best_i = i;
            }
        }
        if best_i == 0 {
            return BeamRefineOutcome::VerifiedAnchor(tested_splice);
        }

        let Some(&pass1_best_post) = post_lm_costs.get(pass1_best_idx) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let win_eff_post = pass1_best_post.saturating_sub(1);
        let (win_path, win_nodes) = cands.swap_remove(best_i);
        BeamRefineOutcome::Promoted(SplicedNodePath {
            path: win_path,
            nodes: win_nodes,
            pre_cost: raw_costs[best_i],
            eff_cost: win_eff_post,
            score: Some(adj2[best_i]),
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
