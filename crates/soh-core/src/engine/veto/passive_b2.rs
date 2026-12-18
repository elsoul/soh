//! Passive `B2` work-context override budget capping and LM sanity-veto policy
//! (cleanly separated from explicit `M3`/`M4` adaptation/learning overrides).

use std::time::Instant;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::context::ConversionBias;
use crate::dict::View;

use super::plausibility::{path_changes_segment_pos, path_has_lexical_repetition_in_clause};
use super::{
    lm_check_override_with_threshold, remaining_secondary_budget_ms,
    veto_recheck_left_context_with_words, LmVetoCheck, B2_LM_OVERRIDE_BUDGET,
    B2_PRIOR_CLAUSE_LM_OVERRIDE_BUDGET, LM_B2_CROSS_POS_CTX_SUSPECT_NATS,
    LM_B2_CROSS_POS_VETO_NATS, LM_B2_PRIOR_CLAUSE_SUSPECT_NATS, LM_B2_PRIOR_CLAUSE_VETO_NATS,
    LM_B2_SAME_POS_CTX_SUSPECT_NATS, LM_B2_SAME_POS_VETO_NATS,
    LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS, MAX_LM_BIAS_VETO_CHECKS,
};
use crate::engine::priors::heteronym_log_reading_prior;

pub(super) struct Stage5VetoEnv<'a> {
    pub(super) view: View<'a>,
    pub(super) text: &'a str,
    pub(super) paths: &'a [SentencePath],
    pub(super) base_chosen: usize,
    pub(super) base_is_single_dict_word: bool,
    pub(super) segments_len: usize,
    pub(super) base_words_len: usize,
    pub(super) active_bias: &'a ConversionBias,
    pub(super) reranker: &'a dyn SentenceReranker,
    pub(super) lm_left_context: Option<&'a str>,
    pub(super) full_trimmed: Option<&'a str>,
    pub(super) clause_left_ctx: Option<&'a str>,
    pub(super) left_ctx_active: bool,
    pub(super) scores: &'a [Option<f64>],
    pub(super) virtual_period: Option<u16>,
    pub(super) lm_deadline: Instant,
}

/// Computes the bounded passive-`B2` bonus cap on top of pre-LM Mozc rarity
/// compensation when `Soh-LM` directly scored both `base_chosen` and `index`.
pub(super) fn passive_b2_capped_bonus(
    b2_passive: i64,
    both_lm_scored: bool,
    pre_lm_costs: &[i64],
    paths: &[SentencePath],
    base_chosen: usize,
    index: usize,
    clause_left_ctx: Option<&str>,
) -> i64 {
    if !both_lm_scored {
        return b2_passive;
    }
    let pre_lm_gap = pre_lm_costs
        .get(index)
        .copied()
        .unwrap_or(paths[index].cost)
        .saturating_sub(
            pre_lm_costs
                .get(base_chosen)
                .copied()
                .unwrap_or(paths[base_chosen].cost),
        )
        .max(0);
    let in_active_clause = clause_left_ctx.is_some_and(|clause| {
        path_has_lexical_repetition_in_clause(&paths[base_chosen], &paths[index], clause)
    });
    let budget = if in_active_clause {
        B2_LM_OVERRIDE_BUDGET
    } else {
        B2_PRIOR_CLAUSE_LM_OVERRIDE_BUDGET
    };
    b2_passive.min(pre_lm_gap.saturating_add(budget))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_cached_or_secondary_lm_veto(
    env: &Stage5VetoEnv<'_>,
    idx: usize,
    cached_delta: Option<f64>,
    veto_nats: f64,
    suspect_nats: f64,
    recheck_ctx: Option<&str>,
    eval_ctx: Option<&str>,
    base_surface_cache: &mut Option<(String, f64)>,
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) -> bool {
    match cached_delta {
        Some(delta) if delta < -veto_nats => true,
        Some(delta)
            if !env.left_ctx_active
                || delta >= -suspect_nats
                || recheck_ctx == env.full_trimmed =>
        {
            false
        }
        _ => {
            if *lm_veto_timed_out {
                return false;
            }
            if *lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
                return true;
            }
            let Some(budget_ms) = remaining_secondary_budget_ms(env.lm_deadline) else {
                *lm_veto_timed_out = true;
                return false;
            };
            *lm_veto_checks += 1;
            let (base_surf, base_prior) = base_surface_cache.get_or_insert_with(|| {
                let mut s = env.paths[env.base_chosen].surface();
                if env.virtual_period.is_some() {
                    s.push('。');
                }
                (
                    s,
                    heteronym_log_reading_prior(env.view, &env.paths[env.base_chosen]),
                )
            });
            let mut cand_surf = env.paths[idx].surface();
            if env.virtual_period.is_some() {
                cand_surf.push('。');
            }
            let cand_prior = heteronym_log_reading_prior(env.view, &env.paths[idx]);
            match lm_check_override_with_threshold(
                env.reranker,
                eval_ctx,
                base_surf,
                &cand_surf,
                *base_prior,
                cand_prior,
                veto_nats,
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
    }
}

/// Evaluates Stage-5 LM sanity veto solely for a passive `B2` work-context contender.
pub(super) fn passive_b2_contender_vetoed(
    env: &Stage5VetoEnv<'_>,
    idx: usize,
    base_surface_cache: &mut Option<(String, f64)>,
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) -> bool {
    let base_path = &env.paths[env.base_chosen];
    let cand_path = &env.paths[idx];
    if env
        .active_bias
        .path_has_contextualized_override(env.view, env.text, base_path, cand_path)
    {
        return false;
    }
    let clause_repeats = env
        .clause_left_ctx
        .is_some_and(|clause| path_has_lexical_repetition_in_clause(base_path, cand_path, clause));
    let ctx_repeats = env
        .full_trimmed
        .is_some_and(|full| path_has_lexical_repetition_in_clause(base_path, cand_path, full));
    let recheck_ctx = veto_recheck_left_context_with_words(
        env.segments_len,
        env.base_words_len,
        env.lm_left_context,
        env.clause_left_ctx,
        clause_repeats,
    );
    let cross_pos = path_changes_segment_pos(base_path, cand_path);
    let is_prior_clause = !clause_repeats;
    let has_preceding_sentence = (env.clause_left_ctx.is_some()
        && env.clause_left_ctx != env.full_trimmed)
        || (env.left_ctx_active && env.clause_left_ctx.is_none() && ctx_repeats);

    let veto_nats = if is_prior_clause {
        LM_B2_PRIOR_CLAUSE_VETO_NATS
    } else if cross_pos {
        LM_B2_CROSS_POS_VETO_NATS
    } else {
        LM_B2_SAME_POS_VETO_NATS
    };
    let suspect_nats = if is_prior_clause {
        LM_B2_PRIOR_CLAUSE_SUSPECT_NATS
    } else if has_preceding_sentence {
        LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS
    } else if cross_pos {
        LM_B2_CROSS_POS_CTX_SUSPECT_NATS
    } else {
        LM_B2_SAME_POS_CTX_SUSPECT_NATS
    };
    let cached_delta = match (
        env.scores.get(env.base_chosen).copied().flatten(),
        env.scores.get(idx).copied().flatten(),
    ) {
        (Some(s_base), Some(s_cand)) => Some(s_cand - s_base),
        _ => None,
    };
    check_cached_or_secondary_lm_veto(
        env,
        idx,
        cached_delta,
        veto_nats,
        suspect_nats,
        recheck_ctx,
        recheck_ctx,
        base_surface_cache,
        lm_veto_checks,
        lm_veto_timed_out,
    )
}
