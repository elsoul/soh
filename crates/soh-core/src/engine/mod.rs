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

use self::lm_rerank::{apply_lm_rerank_factorized_with_bias, FactorizedOverride, LmRerankOutcome};
use self::veto::{promote_segment_biases, select_stage5_bias_winner, LM_CONVERSION_DEADLINE_MS};

#[cfg(test)]
use self::lm_rerank::{
    apply_lm_rerank, apply_lm_rerank_factorized, heteronym_log_reading_prior,
    splits_kana_word_into_secondary_heteronym,
};
#[cfg(test)]
use self::veto::{current_clause_left_context, veto_recheck_left_context};

/// Number of initial global `next_best` lattice paths collected when a local
/// language model is active, before local morpheme-window probe expansion.
const LM_INITIAL_LATTICE_PATHS: usize = 128;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 1-word morpheme confusion-set probes around `P_0`.
const LOCAL_WORD1_PROBE_MARGIN: i64 = 3_600;

/// Tighter local lattice sub-span cost margin for 1-character words so genuine
/// 1-mora nouns (`目`/`市`/`氏`/`木`/`気`) are probed without pulling in `+4000`
/// particle-to-noun connection clashes.
const LOCAL_WORD1_SINGLE_CHAR_MARGIN: i64 = 2_000;

/// Maximum 1-word probes synthesized per base word node.
const MAX_LOCAL_PROBES_PER_WORD1: usize = 4;

/// Maximum local lattice sub-span cost margin inspected when synthesizing
/// 2-word boundary-changing / compound-merge probes around `P_0`.
const LOCAL_WORD2_PROBE_MARGIN: i64 = 3_200;

/// Maximum combined reading length (in scalar chars) of an adjacent 2-word window.
const MAX_LOCAL_WORD2_PROBE_CHARS: usize = 12;

/// Maximum 2-word probes synthesized per adjacent word pair.
const MAX_LOCAL_PROBES_PER_WORD2: usize = 2;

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
            if !has_ranking_bias && reading.has_stray_romaji() && !paths.is_empty() {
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
            let pre_lm_costs = base_costs.clone();
            if let Some(reranker) = lm {
                lm_deadline =
                    Instant::now() + Duration::from_millis(u64::from(LM_CONVERSION_DEADLINE_MS));
                let bias_priority = bias
                    .as_deref()
                    .filter(|b| b.has_ranking_bias())
                    .map(|active_bias| {
                        Self::select_bias_priority_paths(
                            view,
                            text,
                            &paths[..natural_paths_len.min(CONTEXT_PLAN_PATHS)],
                            &base_costs[..natural_paths_len.min(CONTEXT_PLAN_PATHS)],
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
            let base_chosen = if base_costs.len() == paths.len() {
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
            if !lm_veto_timed_out && reading.has_stray_romaji() {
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
                    if changes_split {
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

    /// Selects up to 2 active-bias-boosted path indices so `B2` work-context,
    /// `M3` session-adaptation, and `M4` personal-learning contenders (including
    /// newly synthesized per-segment probes) are guaranteed direct LM evaluation
    /// inside Stage 4 `top_k`.
    fn select_bias_priority_paths(
        view: View<'_>,
        reading_text: &str,
        paths: &[SentencePath],
        base_costs: &[i64],
        active_bias: &ConversionBias,
    ) -> Vec<usize> {
        let Some((p0_idx, _)) = base_costs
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
                let bonus = active_bias
                    .sentence_bonus_breakdown(
                        view,
                        reading_text,
                        &paths[p0_idx],
                        path,
                        &base_spans,
                        &base_transitions,
                    )
                    .total;
                if bonus <= 0 {
                    return None;
                }
                let eff = base_costs
                    .get(idx)
                    .copied()
                    .unwrap_or(path.cost)
                    .saturating_sub(bonus);
                Some((eff, idx))
            })
            .collect();
        boosted.sort_by_key(|&(eff, idx)| (eff, idx));
        boosted.into_iter().take(2).map(|(_, idx)| idx).collect()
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
