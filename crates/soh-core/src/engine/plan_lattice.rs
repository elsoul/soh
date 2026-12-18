//! Stages 1–3 of `Engine::plan_with`: lattice construction, active-bias extra
//! vocabulary injection, N-best path extraction, `PairRanker` whole-sentence
//! scoring, single-stray fast-path dispatch, and offline shortlist inspection.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use crate::candidate::{SentencePath, SentenceRequest, SentenceReranker};
use crate::composer::Reading;
use crate::context::{ConversionBias, CONTEXT_PLAN_PATHS};
use crate::dict::IndexKind;
use crate::generate::MAX_READING_CHARS;
use crate::lattice::Lattice;
use crate::ranking::{extract_intra_clause_left_words, intra_clause_sentence_pair_deltas};

use super::lm_rerank::{build_inspected_shortlist, InspectedShortlist};
use super::segments::sentence_path;
use super::veto::current_clause_left_context;
use super::{ConversionPlan, Engine, SegmentPlan, LM_INITIAL_LATTICE_PATHS};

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

pub(super) fn unconverted_plan(
    range: Range<usize>,
    bos_right: u16,
    text: &str,
    searched: bool,
    saved_bias: Option<Arc<ConversionBias>>,
) -> ConversionPlan {
    ConversionPlan {
        segments: vec![SegmentPlan {
            range,
            left_context: Some(bos_right),
            right_context: None,
            shown: text.to_owned(),
            searched,
            clean_reading: None,
            raw_fallback: None,
        }],
        paths: Vec::new(),
        chosen: 0,
        bias: saved_bias,
    }
}

impl Engine {
    /// Captures the exact production `v0.4.0` diverse LM shortlist, active `B2`
    /// work-context priority, virtual-period disambiguation state, Bayesian
    /// heteronym reading-prior offsets, and single-span static rarity tapering
    /// without invoking an LM. Used for 1:1 decoder-matched training data mining.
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
        if range.len() > MAX_READING_CHARS {
            return unconverted_plan(range, specials.bos_right, text, false, bias);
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

        let mut paths: Vec<SentencePath> = Vec::new();
        let mut path_nodes: Vec<Vec<u32>> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        if want_paths > 0 {
            let margin = match specials.path_cost_margin {
                0 => None,
                margin => Some(i64::from(margin)),
            };
            lattice.next_best(
                &forward,
                Some(specials.eos_left),
                margin,
                &mut |cost, path| {
                    let sentence = sentence_path(&lattice, cost, path);
                    if seen.insert(sentence.surface()) {
                        paths.push(sentence);
                        path_nodes.push(path.to_vec());
                    }
                    paths.len() < want_paths
                },
            );
        }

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

        let stage4 = self.run_stage4_rerank_and_beam(
            reading,
            text,
            &lattice,
            &mut paths,
            &mut path_nodes,
            natural_paths_len,
            bias.as_deref(),
            lm,
            lm_left_context,
        );

        self.finalize_conversion_plan(
            reading, range, text, &lattice, &forward, paths, path_nodes, stage4, bias, lm,
        )
    }

    /// Scores whole-sentence `paths` via [`crate::candidate::Ranker::sentence_costs`]
    /// and folds in intra-clause cross-boundary `PairRanker` deltas from
    /// `lm_left_context` whenever a multi-path `PairRanker` is active.
    pub(in crate::engine) fn sentence_costs_with_left_context(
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
}
