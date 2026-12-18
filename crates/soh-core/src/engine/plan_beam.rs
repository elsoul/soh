//! Stage-4 multi-pass coordinate-ascent splice & Pass-2 beam orchestration
//! (`Engine::refine_scored_stage4_passes`).

use std::time::Instant;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::composer::Reading;
use crate::context::ConversionBias;
use crate::lattice::Lattice;

use super::beam::BeamRefineOutcome;
use super::lm_rerank::FactorizedOverride;
use super::scoring_ctx::ScoringContext;
use super::splice::SplicedNodePath;
use super::Engine;

pub(super) fn upsert_spliced_path(
    paths: &mut Vec<SentencePath>,
    path_nodes: &mut Vec<Vec<u32>>,
    pre_lm_costs: &mut Vec<i64>,
    base_costs: &mut Vec<i64>,
    scores: &mut Vec<Option<f64>>,
    sp: SplicedNodePath,
) -> usize {
    let surf = sp.path.surface();
    if let Some(existing_idx) = paths.iter().position(|p| p.surface_eq(&surf)) {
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
    }
}

fn maybe_record_bias_priority(
    bias: Option<&ConversionBias>,
    paths: &[SentencePath],
    base_chosen: usize,
    rec_idx: usize,
    stage4_bias_priority: &mut Vec<usize>,
) {
    if let Some(active_bias) = bias.filter(|b| b.has_ranking_bias()) {
        if (active_bias.path_introduces_exact_context_term(&paths[0], &paths[rec_idx])
            || active_bias.path_introduces_exact_context_term(&paths[base_chosen], &paths[rec_idx]))
            && !stage4_bias_priority.contains(&rec_idx)
        {
            stage4_bias_priority.push(rec_idx);
        }
    }
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn refine_scored_stage4_passes(
        &self,
        reading: &Reading,
        text: &str,
        lattice: &Lattice<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        pre_lm_costs: &mut Vec<i64>,
        base_costs: &mut Vec<i64>,
        scores: &mut Vec<Option<f64>>,
        base_chosen: &mut usize,
        factorized_override: &mut Option<FactorizedOverride>,
        stage4_bias_priority: &mut Vec<usize>,
        pass1_best_idx: usize,
        reading_char_count: usize,
        left_ctx_chars: usize,
        stage4_t0: Instant,
        stage4_budget_ms: u32,
        virtual_period: Option<u16>,
        bos_period_anchor: bool,
        bias: Option<&ConversionBias>,
        lm: Option<&dyn SentenceReranker>,
        lm_left_context: Option<&str>,
    ) {
        let strict_splice = self.try_splice_disjoint_node_edits(
            lattice,
            paths,
            path_nodes,
            pre_lm_costs,
            base_costs,
            scores,
            pass1_best_idx,
            &[],
            lm_left_context,
            -75,
        );
        let mut relaxed_splice = self.try_splice_disjoint_node_edits(
            lattice,
            paths,
            path_nodes,
            pre_lm_costs,
            base_costs,
            scores,
            pass1_best_idx,
            &[],
            lm_left_context,
            -10,
        );
        if strict_splice.is_none() && relaxed_splice.is_none() && factorized_override.is_some() {
            if let Some((p0_scored_idx, _)) = pre_lm_costs
                .iter()
                .enumerate()
                .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
                .min_by_key(|&(idx, &c)| (c, idx))
            {
                if p0_scored_idx != pass1_best_idx {
                    relaxed_splice = self.try_splice_disjoint_node_edits(
                        lattice,
                        paths,
                        path_nodes,
                        pre_lm_costs,
                        base_costs,
                        scores,
                        p0_scored_idx,
                        &[],
                        lm_left_context,
                        -10,
                    );
                }
            }
        }
        let strict_splice_surf = strict_splice.as_ref().map(|s| s.path.surface());
        let mut ran_beam_pass2 = false;
        if let Some(reranker) = lm {
            let pass1_elapsed_ms = stage4_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
            let rem_ms = stage4_budget_ms.saturating_sub(pass1_elapsed_ms);
            let eff_chars = reading_char_count.saturating_add(left_ctx_chars.div_ceil(2));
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
            let eff_pass2_k = if pass1_elapsed_ms > 0 && rem_ms < pass1_elapsed_ms.saturating_mul(2)
            {
                let scaled =
                    (pass2_k as u32).saturating_mul(rem_ms) / pass1_elapsed_ms.saturating_mul(2);
                (scaled as usize).clamp(8, pass2_k)
            } else {
                pass2_k
            };
            if rem_ms >= 48 && !reading.has_recoverable_stray_romaji() {
                if let BeamRefineOutcome::ScoredBatch(batch2) = self.try_refine_stage4_beam(
                    text,
                    lattice,
                    paths,
                    path_nodes,
                    pre_lm_costs,
                    base_costs,
                    scores,
                    pass1_best_idx,
                    strict_splice.as_ref(),
                    relaxed_splice.as_ref(),
                    bias,
                    reranker,
                    stage4_scoring_ctx,
                    eff_pass2_k,
                    rem_ms.saturating_sub(2),
                ) {
                    ran_beam_pass2 = true;
                    let mut promoted_pass2 = false;
                    for (new_i, sp) in batch2.newly_scored.into_iter().enumerate() {
                        let rec_idx = upsert_spliced_path(
                            paths,
                            path_nodes,
                            pre_lm_costs,
                            base_costs,
                            scores,
                            sp,
                        );
                        maybe_record_bias_priority(
                            bias,
                            paths,
                            *base_chosen,
                            rec_idx,
                            stage4_bias_priority,
                        );
                        if batch2.promoted_in_new == Some(new_i) {
                            *base_chosen = rec_idx;
                            promoted_pass2 = true;
                        }
                    }
                    *factorized_override = None;

                    let mut extra_anchors = vec![pass1_best_idx];
                    if let Some(ref s_surf) = strict_splice_surf {
                        if let Some(s_idx) = paths.iter().position(|p| p.surface_eq(s_surf)) {
                            if !extra_anchors.contains(&s_idx) {
                                extra_anchors.push(s_idx);
                            }
                        }
                    }
                    let pass2_strict_splice = self.try_splice_disjoint_node_edits(
                        lattice,
                        paths,
                        path_nodes,
                        pre_lm_costs,
                        base_costs,
                        scores,
                        *base_chosen,
                        &extra_anchors,
                        lm_left_context,
                        -75,
                    );
                    let pass2_relaxed_splice = self.try_splice_disjoint_node_edits(
                        lattice,
                        paths,
                        path_nodes,
                        pre_lm_costs,
                        base_costs,
                        scores,
                        *base_chosen,
                        &extra_anchors,
                        lm_left_context,
                        -10,
                    );
                    let ran_beam_pass3 = self.try_run_beam_pass3(
                        text,
                        lattice,
                        paths,
                        path_nodes,
                        pre_lm_costs,
                        base_costs,
                        scores,
                        base_chosen,
                        factorized_override,
                        stage4_bias_priority,
                        &mut extra_anchors,
                        pass2_strict_splice.as_ref(),
                        pass2_relaxed_splice.as_ref(),
                        promoted_pass2,
                        n_segs,
                        reading_char_count,
                        pass3_k,
                        stage4_t0,
                        pass1_elapsed_ms,
                        stage4_budget_ms,
                        stage4_scoring_ctx,
                        bias,
                        reranker,
                        lm_left_context,
                    );
                    if !ran_beam_pass3 {
                        if let Some(sp) = pass2_strict_splice {
                            *base_chosen = upsert_spliced_path(
                                paths,
                                path_nodes,
                                pre_lm_costs,
                                base_costs,
                                scores,
                                sp,
                            );
                            *factorized_override = None;
                        }
                    }
                }
            }
        }
        if !ran_beam_pass2 {
            if let Some(sp) = strict_splice {
                *base_chosen =
                    upsert_spliced_path(paths, path_nodes, pre_lm_costs, base_costs, scores, sp);
                *factorized_override = None;
            }
        }
    }
}
