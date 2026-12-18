//! Stage-4 Pass-3 beam refinement & splice verification, full-reading ephemeral
//! promotion, Stage-6 per-segment bias promotion, and Stage-7 multi-stray
//! consonant recovery finalization.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::composer::Reading;
use crate::context::{ConversionBias, EPHEMERAL_CANDIDATE_COST};
use crate::lattice::{Forward, Lattice};

use super::beam::BeamRefineOutcome;
use super::lm_rerank::FactorizedOverride;
use super::plan_beam::upsert_spliced_path;
use super::plan_lattice::unconverted_plan;
use super::plan_stage4::Stage4And5Decision;
use super::scoring_ctx::ScoringContext;
use super::segments::build_segments_with_metrics;
use super::splice::SplicedNodePath;
use super::veto::promote_segment_biases;
use super::{ConversionPlan, Engine, SegmentPlan};

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_beam_pass3(
        &self,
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
        extra_anchors: &mut Vec<usize>,
        pass2_strict_splice: Option<&SplicedNodePath>,
        pass2_relaxed_splice: Option<&SplicedNodePath>,
        promoted_pass2: bool,
        n_segs: usize,
        reading_char_len: usize,
        pass3_k: usize,
        stage4_t0: Instant,
        pass1_elapsed_ms: u32,
        stage4_budget_ms: u32,
        stage4_scoring_ctx: ScoringContext<'_>,
        bias: Option<&ConversionBias>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
    ) -> bool {
        let pass2_changed =
            promoted_pass2 || pass2_strict_splice.is_some() || pass2_relaxed_splice.is_some();
        if !pass2_changed && !(n_segs >= 5 && (25..=76).contains(&reading_char_len)) {
            return false;
        }
        let base_pass3_k = if !pass2_changed && reading_char_len > 56 {
            10
        } else {
            pass3_k
        };
        let elapsed3_ms = stage4_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
        let pass2_elapsed_ms = elapsed3_ms.saturating_sub(pass1_elapsed_ms);
        let ref_pass_ms = pass1_elapsed_ms.max(pass2_elapsed_ms);
        let rem3_ms = stage4_budget_ms.saturating_sub(elapsed3_ms);
        let eff_pass3_k = if ref_pass_ms > 0 && rem3_ms < ref_pass_ms.saturating_mul(2) {
            let scaled =
                (base_pass3_k as u32).saturating_mul(rem3_ms) / ref_pass_ms.saturating_mul(2);
            (scaled as usize).clamp(6, base_pass3_k)
        } else {
            base_pass3_k
        };
        if rem3_ms < 45 {
            return false;
        }
        let BeamRefineOutcome::ScoredBatch(batch3) = self.try_refine_stage4_beam(
            text,
            lattice,
            paths,
            path_nodes,
            pre_lm_costs,
            base_costs,
            scores,
            *base_chosen,
            pass2_strict_splice,
            pass2_relaxed_splice,
            bias,
            reranker,
            stage4_scoring_ctx,
            eff_pass3_k,
            rem3_ms.saturating_sub(2),
        ) else {
            return false;
        };

        let pre_pass3_chosen = *base_chosen;
        for (new_i, sp) in batch3.newly_scored.into_iter().enumerate() {
            let rec_idx =
                upsert_spliced_path(paths, path_nodes, pre_lm_costs, base_costs, scores, sp);
            if let Some(active_bias) = bias.filter(|b| b.has_ranking_bias()) {
                if (active_bias.path_introduces_exact_context_term(&paths[0], &paths[rec_idx])
                    || active_bias
                        .path_introduces_exact_context_term(&paths[*base_chosen], &paths[rec_idx]))
                    && !stage4_bias_priority.contains(&rec_idx)
                {
                    stage4_bias_priority.push(rec_idx);
                }
            }
            if batch3.promoted_in_new == Some(new_i) {
                *base_chosen = rec_idx;
                *factorized_override = None;
            }
        }
        if batch3.tested_splice {
            *factorized_override = None;
        }
        if !extra_anchors.contains(&pre_pass3_chosen) {
            extra_anchors.push(pre_pass3_chosen);
        }
        if let Some(pass3_strict_splice) = self.try_splice_disjoint_node_edits(
            lattice,
            paths,
            path_nodes,
            pre_lm_costs,
            base_costs,
            scores,
            *base_chosen,
            extra_anchors,
            lm_left_context,
            -75,
        ) {
            let elapsed_v_ms = stage4_t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
            let rem_v_ms = stage4_budget_ms.saturating_sub(elapsed_v_ms);
            if rem_v_ms >= 20 {
                if let BeamRefineOutcome::ScoredBatch(v_batch) = self.try_refine_stage4_beam(
                    text,
                    lattice,
                    paths,
                    path_nodes,
                    pre_lm_costs,
                    base_costs,
                    scores,
                    *base_chosen,
                    Some(&pass3_strict_splice),
                    None,
                    bias,
                    reranker,
                    stage4_scoring_ctx,
                    2,
                    rem_v_ms,
                ) {
                    for (new_i, sp) in v_batch.newly_scored.into_iter().enumerate() {
                        let rec_idx = upsert_spliced_path(
                            paths,
                            path_nodes,
                            pre_lm_costs,
                            base_costs,
                            scores,
                            sp,
                        );
                        if v_batch.promoted_in_new == Some(new_i) {
                            *base_chosen = rec_idx;
                            *factorized_override = None;
                        }
                    }
                }
            } else {
                *base_chosen = upsert_spliced_path(
                    paths,
                    path_nodes,
                    pre_lm_costs,
                    base_costs,
                    scores,
                    pass3_strict_splice,
                );
                *factorized_override = None;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_conversion_plan(
        &self,
        reading: &Reading,
        range: Range<usize>,
        text: &str,
        lattice: &Lattice<'_>,
        forward: &Forward,
        paths: Vec<SentencePath>,
        path_nodes: Vec<Vec<u32>>,
        mut s4: Stage4And5Decision,
        bias: Option<Arc<ConversionBias>>,
        lm: Option<&dyn SentenceReranker>,
    ) -> ConversionPlan {
        let view = self.dictionary.view();
        let specials = *view.specials();
        let lm_left_context = bias.as_deref().and_then(ConversionBias::lm_left_context);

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
                if eph_cost < s4.chosen_effective_cost {
                    return ConversionPlan {
                        segments: vec![SegmentPlan {
                            range,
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

        let effective_path_idx = s4
            .factorized_override
            .as_ref()
            .map_or(s4.chosen, |ov| ov.base_path_idx);
        let best;
        let path: &[u32] = match path_nodes.get(effective_path_idx) {
            Some(path) => path,
            None => match lattice.best_path(forward, Some(specials.eos_left)) {
                Some(path) => {
                    best = path;
                    &best
                }
                None => return unconverted_plan(range, specials.bos_right, text, true, bias),
            },
        };

        let Some((mut segments, seg_lattice_costs, seg_last_right_ids)) =
            build_segments_with_metrics(lattice, path, range.start, view)
        else {
            return unconverted_plan(range, specials.bos_right, text, true, bias);
        };

        let used_factorized = if let Some(ref ov) = s4.factorized_override {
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
                s4.virtual_period,
                s4.lm_deadline,
                &s4.lm_vetoed_surfaces,
                &mut s4.lm_veto_checks,
                &mut s4.lm_veto_timed_out,
            );
        }

        if let Some(reranker) = lm {
            if !s4.lm_veto_timed_out && reading.has_recoverable_stray_romaji() {
                if let Some(recovered_segments) = self.try_recover_stray_consonants(
                    reading,
                    range.clone(),
                    &segments,
                    path,
                    lattice,
                    bias.as_deref(),
                    reranker,
                    lm_left_context,
                    s4.virtual_period,
                    s4.lm_deadline,
                    &s4.lm_vetoed_surfaces,
                    &mut s4.lm_veto_checks,
                    &mut s4.lm_veto_timed_out,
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

        if reading.has_n_omission_site() {
            if let Some(recovered_segments) = self.try_recover_n_omissions(
                reading,
                range,
                &segments,
                path,
                lattice,
                bias.as_deref(),
                lm,
                lm_left_context,
                s4.virtual_period,
                s4.lm_deadline,
                &s4.lm_vetoed_surfaces,
                &mut s4.lm_veto_checks,
                &mut s4.lm_veto_timed_out,
            ) {
                return ConversionPlan {
                    segments: recovered_segments,
                    paths: Vec::new(),
                    chosen: 0,
                    bias,
                };
            }
        }

        ConversionPlan {
            segments,
            paths: if used_factorized { Vec::new() } else { paths },
            chosen: if used_factorized { 0 } else { s4.chosen },
            bias,
        }
    }
}
