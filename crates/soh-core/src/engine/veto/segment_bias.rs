//! Stage-6 per-segment bias promotion (`M3` session adaptation, `M4` personal
//! learning, and `ephemeral` vocabulary) with right-neighbor POS clash checking
//! and 2-candidate LM sanity vetoing.

use std::time::Instant;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::composer::Reading;
use crate::context::{
    is_single_char_particle, ConversionBias, ADAPTATION_BONUS, EPHEMERAL_CANDIDATE_COST,
};
use crate::dict::View;

use super::plausibility::is_plausible_override;
use super::{
    current_clause_left_context, lm_check_override_with_threshold, remaining_secondary_budget_ms,
    LmVetoCheck, LM_UNIGRAM_OVERRIDE_VETO_NATS, MAX_LM_BIAS_VETO_CHECKS,
};
use crate::engine::priors::surface_heteronym_log_reading_prior;
use crate::engine::scoring_ctx::is_sentence_closing_punct;
use crate::engine::SegmentPlan;

#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn segment_override_vetoed_by_lm(
    veto_reranker: Option<&dyn SentenceReranker>,
    view: View<'_>,
    prev_surface: Option<&str>,
    left_context: Option<&str>,
    bias: &ConversionBias,
    segments: &[SegmentPlan],
    seg_idx: usize,
    seg_reading: &str,
    override_surface: &str,
    virtual_period: Option<u16>,
    lm_deadline: Instant,
    already_vetoed_surfaces: &[String],
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) -> bool {
    if bias.is_ephemeral(seg_reading, override_surface)
        || bias.is_personal_oov_for(view, prev_surface, seg_reading, override_surface)
    {
        return false;
    }
    let mut base_sentence = String::new();
    let mut cand_sentence = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        base_sentence.push_str(&seg.shown);
        if idx == seg_idx {
            cand_sentence.push_str(override_surface);
        } else {
            cand_sentence.push_str(&seg.shown);
        }
    }
    if already_vetoed_surfaces.iter().any(|s| s == &cand_sentence) {
        return true;
    }
    let Some(reranker) = veto_reranker else {
        return false;
    };
    if *lm_veto_timed_out {
        return false;
    }
    if *lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
        return true;
    }
    let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) else {
        *lm_veto_timed_out = true;
        return false;
    };
    *lm_veto_checks += 1;

    if virtual_period.is_some() {
        if !base_sentence
            .chars()
            .next_back()
            .is_some_and(is_sentence_closing_punct)
        {
            base_sentence.push('。');
        }
        if !cand_sentence
            .chars()
            .next_back()
            .is_some_and(is_sentence_closing_punct)
        {
            cand_sentence.push('。');
        }
    }

    let seg_left = segments[seg_idx].left_context;
    let seg_right = segments[seg_idx].right_context;
    let base_prior = surface_heteronym_log_reading_prior(
        view,
        seg_reading,
        &segments[seg_idx].shown,
        seg_left,
        seg_right,
    );
    let cand_prior = surface_heteronym_log_reading_prior(
        view,
        seg_reading,
        override_surface,
        seg_left,
        seg_right,
    );

    let clause_ctx = current_clause_left_context(left_context);
    let eval_ctx = if segments.len() >= 2
        && clause_ctx.is_some_and(|c| !override_surface.is_empty() && c.contains(override_surface))
    {
        None
    } else {
        clause_ctx
    };

    match lm_check_override_with_threshold(
        reranker,
        eval_ctx,
        &base_sentence,
        &cand_sentence,
        base_prior,
        cand_prior,
        LM_UNIGRAM_OVERRIDE_VETO_NATS,
        budget_ms,
    ) {
        LmVetoCheck::Veto => true,
        LmVetoCheck::Allow => false,
        LmVetoCheck::TimedOut => {
            *lm_veto_timed_out = true;
            false
        }
    }
}

/// Applies Stage-6 per-segment exact-reading promotions (`M3` session
/// adaptation, `M4` personal learning, and `ephemeral` vocabulary) with full
/// right-neighbor POS clash checking, single-char unigram cost-gap bounding,
/// and 2-candidate LM sanity vetoing. Shared between [`crate::engine::Engine::plan_with`]
/// and post-recovery [`crate::engine::Engine::try_recover_stray_consonants`].
#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn promote_segment_biases(
    view: View<'_>,
    reading: &Reading,
    active_bias: &ConversionBias,
    chosen_path: Option<&SentencePath>,
    segments: &mut [SegmentPlan],
    seg_lattice_costs: &[i64],
    seg_last_right_ids: &[u16],
    skip_stray_segments: bool,
    lm: Option<&dyn SentenceReranker>,
    lm_left_context: Option<&str>,
    virtual_period: Option<u16>,
    lm_deadline: Instant,
    lm_vetoed_surfaces: &[String],
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) {
    let specials = *view.specials();
    let clause_left_ctx = current_clause_left_context(lm_left_context);
    let veto_reranker = lm.filter(|_| segments.len() >= 2 || clause_left_ctx.is_some());
    let is_multi_segment = segments.len() >= 2;
    let mut prev_shown: Option<String> = None;

    for seg_idx in 0..segments.len() {
        if skip_stray_segments && segments[seg_idx].clean_reading.is_some() {
            prev_shown = Some(segments[seg_idx].shown.clone());
            continue;
        }
        let seg_range = segments[seg_idx].range.clone();
        let seg_left_ctx = segments[seg_idx].left_context;
        let seg_right_ctx = segments[seg_idx].right_context;
        let seg_reading = reading.slice(seg_range);
        let prev = prev_shown.as_deref();
        let base_right_conn = seg_right_ctx
            .filter(|&right_id| right_id != specials.eos_left)
            .and_then(|right_id| {
                seg_last_right_ids
                    .get(seg_idx)
                    .map(|&last_right| i64::from(view.connection(last_right, right_id)))
            });
        let base_particle_guard = seg_right_ctx
            .is_some_and(|right_id| right_id != specials.eos_left)
            && segments[seg_idx].shown == seg_reading
            && is_single_char_particle(seg_reading);

        if let Some(adapted) = active_bias.adapted_surface(seg_reading) {
            if segments[seg_idx].shown != adapted
                && !base_particle_guard
                && is_plausible_override(
                    view,
                    active_bias,
                    prev,
                    seg_reading,
                    adapted,
                    ADAPTATION_BONUS,
                    seg_left_ctx,
                    seg_right_ctx,
                    base_right_conn,
                    true,
                    is_multi_segment,
                )
                && !segment_override_vetoed_by_lm(
                    veto_reranker,
                    view,
                    prev,
                    lm_left_context,
                    active_bias,
                    segments,
                    seg_idx,
                    seg_reading,
                    adapted,
                    virtual_period,
                    lm_deadline,
                    lm_vetoed_surfaces,
                    lm_veto_checks,
                    lm_veto_timed_out,
                )
            {
                segments[seg_idx].shown = adapted.to_owned();
                prev_shown = Some(segments[seg_idx].shown.clone());
                continue;
            }
        }
        if let Some((preferred, max_bonus, is_pair)) =
            active_bias.personal_preferred(view, prev, seg_reading)
        {
            let preferred_str = preferred.as_ref();
            if segments[seg_idx].shown != preferred_str
                && (is_pair || !base_particle_guard)
                && active_bias.adapted_surface(seg_reading)
                    != Some(segments[seg_idx].shown.as_str())
                && is_plausible_override(
                    view,
                    active_bias,
                    prev,
                    seg_reading,
                    preferred_str,
                    max_bonus,
                    seg_left_ctx,
                    seg_right_ctx,
                    base_right_conn,
                    !is_pair,
                    is_multi_segment,
                )
                && (is_pair
                    || !segment_override_vetoed_by_lm(
                        veto_reranker,
                        view,
                        prev,
                        lm_left_context,
                        active_bias,
                        segments,
                        seg_idx,
                        seg_reading,
                        preferred_str,
                        virtual_period,
                        lm_deadline,
                        lm_vetoed_surfaces,
                        lm_veto_checks,
                        lm_veto_timed_out,
                    ))
            {
                segments[seg_idx].shown = preferred.into_owned();
                prev_shown = Some(segments[seg_idx].shown.clone());
                continue;
            }
        }
        if let Some(ephemeral) = active_bias.ephemeral_for(seg_reading) {
            if segments[seg_idx].shown != ephemeral.surface
                && !base_particle_guard
                && active_bias.adapted_surface(seg_reading)
                    != Some(segments[seg_idx].shown.as_str())
            {
                let seg_words = chosen_path
                    .and_then(|p| p.segments.get(seg_idx).and_then(|r| p.words.get(r.clone())))
                    .unwrap_or(&[]);
                let seg_bonus = active_bias.segment_bonus(
                    Some(view),
                    prev,
                    seg_reading,
                    &segments[seg_idx].shown,
                    seg_words,
                    true,
                );
                let seg_base_cost = seg_lattice_costs.get(seg_idx).copied().unwrap_or(i64::MAX);
                let seg_effective_cost = seg_base_cost.saturating_sub(seg_bonus);
                let eph_bonus = active_bias.segment_bonus(
                    Some(view),
                    prev,
                    seg_reading,
                    &ephemeral.surface,
                    &[],
                    true,
                );
                let eph_cost = EPHEMERAL_CANDIDATE_COST.saturating_sub(eph_bonus);
                if eph_cost < seg_effective_cost {
                    segments[seg_idx].shown = ephemeral.surface.clone();
                }
            }
        }
        prev_shown = Some(segments[seg_idx].shown.clone());
    }
}
