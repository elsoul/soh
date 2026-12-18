//! Final tapered base-cost scoring, causal LM batch evaluation, and relative
//! score gauge anchoring for a Stage-4 beam batch.

use std::time::Instant;

use crate::candidate::{SentencePath, SentenceRequest, SentenceReranker};

use super::{BeamBatchResult, BeamRefineOutcome};
use crate::engine::priors::{
    apply_clause_final_eos_gap, saturating_lm_penalty, TaperRefPath, WordPriorCache,
    LM_HETERONYM_PRIOR_GAMMA,
};
use crate::engine::scoring_ctx::ScoringContext;
use crate::engine::splice::SplicedNodePath;
use crate::engine::taper::{
    compute_tapered_effective_base_cost, extract_disjoint_word_span_edits,
    should_clamp_to_base_score_with_context, TaperCandInput,
};
use crate::engine::Engine;

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_beam_batch(
        &self,
        beam_t0: Instant,
        reading_text: &str,
        p0_idx: usize,
        p0_path: &SentencePath,
        p0_pre_raw: i64,
        p0_ref: &TaperRefPath<'_>,
        anchor_idx: usize,
        anchor_base_path: &SentencePath,
        anchor_post: i64,
        probe_center_path: &SentencePath,
        scores: &[Option<f64>],
        is_long_multi_clause: bool,
        tested_splice: bool,
        cands: Vec<(SentencePath, Vec<u32>)>,
        prior_cache: &mut WordPriorCache,
        reranker: &dyn SentenceReranker,
        scoring_ctx: ScoringContext<'_>,
        rem_budget_ms: u32,
    ) -> BeamRefineOutcome {
        let view = self.dictionary.view();
        let lm_left_context = scoring_ctx.raw_left_context();
        let virtual_period = scoring_ctx.virtual_period();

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
        let p0_eff = apply_clause_final_eos_gap(
            view,
            p0_path,
            p0_pre_raw,
            &cand_paths,
            &cand_paths,
            &mut eff_base,
            virtual_period,
            lm_left_context,
        );

        let max_ref_words = p0_path.words.len().max(anchor_base_path.words.len());
        let eff_base_untapered = eff_base.clone();
        let anchor_ref = TaperRefPath::new(view, &cand_paths[0], lm_left_context, prior_cache);
        let mut cand_priors: Vec<f64> = Vec::with_capacity(cand_paths.len());
        let anchor_prior = if anchor_idx == p0_idx {
            anchor_ref.prior
        } else {
            prior_cache.path_prior_relative_to(view, p0_path, &cand_paths[0], lm_left_context)
        };
        cand_priors.push(anchor_prior);
        for cp in &cand_paths[1..] {
            cand_priors.push(prior_cache.path_prior_relative_to(
                view,
                p0_path,
                cp,
                lm_left_context,
            ));
        }

        {
            let cp0 = &cand_paths[0];
            let splits0 =
                should_clamp_to_base_score_with_context(view, p0_path, cp0, lm_left_context);
            let edits0 = extract_disjoint_word_span_edits(&p0_ref.words, cp0);
            eff_base[0] = compute_tapered_effective_base_cost(
                view,
                p0_ref,
                p0_eff,
                max_ref_words,
                Some(probe_center_path),
                TaperCandInput {
                    path: cp0,
                    eff_cost: eff_base_untapered[0],
                    prior: cand_priors[0],
                    edits: &edits0,
                    splits_clamped: splits0,
                },
                lm_left_context,
            );
        }

        for (i, cp) in cand_paths.iter().enumerate().skip(1) {
            let prior = cand_priors[i];
            let splits =
                should_clamp_to_base_score_with_context(view, p0_path, cp, lm_left_context)
                    || should_clamp_to_base_score_with_context(
                        view,
                        anchor_ref.path,
                        cp,
                        lm_left_context,
                    );
            let anchor_edits = extract_disjoint_word_span_edits(&anchor_ref.words, cp);
            if is_long_multi_clause && anchor_idx != p0_idx && anchor_edits.len() == 1 {
                let raw_delta = eff_base_untapered[i] - eff_base_untapered[0];
                let cand_from_anchor = eff_base[0].saturating_add(raw_delta);
                eff_base[i] = compute_tapered_effective_base_cost(
                    view,
                    &anchor_ref,
                    eff_base[0],
                    max_ref_words,
                    Some(probe_center_path),
                    TaperCandInput {
                        path: cp,
                        eff_cost: cand_from_anchor,
                        prior,
                        edits: &anchor_edits,
                        splits_clamped: splits,
                    },
                    lm_left_context,
                );
            } else {
                let edits = extract_disjoint_word_span_edits(&p0_ref.words, cp);
                eff_base[i] = compute_tapered_effective_base_cost(
                    view,
                    p0_ref,
                    p0_eff,
                    max_ref_words,
                    Some(probe_center_path),
                    TaperCandInput {
                        path: cp,
                        eff_cost: eff_base_untapered[i],
                        prior,
                        edits: &edits,
                        splits_clamped: splits,
                    },
                    lm_left_context,
                );
            }
        }

        let prep_ms = beam_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
        let score_budget_ms = rem_budget_ms.saturating_sub(prep_ms);
        if score_budget_ms < 20 {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let owned_surfaces: Vec<String> = cand_paths.iter().map(SentencePath::surface).collect();
        let Some(scores2) = scoring_ctx.score_reading_owned(
            reranker,
            reading_text,
            &owned_surfaces,
            score_budget_ms,
        ) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        if scores2.len() != cand_paths.len() || !scores2.iter().all(|s| s.is_finite()) {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }

        let alpha = scoring_ctx.alpha();
        let mut adj2: Vec<f64> = scores2
            .iter()
            .zip(cand_priors.iter())
            .map(|(&s, &prior)| f64::from(s) + LM_HETERONYM_PRIOR_GAMMA * prior)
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
}
