//! Stage-5 whole-sentence bias winner selection, arbitrating explicit `M3`/`M4`
//! overrides independently from passive `B2` work-context overrides
//! ([`super::passive_b2`]).

use std::time::Instant;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::context::{base_right_transitions, segment_reading_spans, ConversionBias};
use crate::dict::View;
use crate::text::is_hiragana_or_prolonged;

use super::passive_b2::{
    check_cached_or_secondary_lm_veto, passive_b2_capped_bonus, passive_b2_contender_vetoed,
    Stage5VetoEnv,
};
use super::plausibility::path_has_lexical_repetition_in_clause;
use super::{
    current_clause_left_context, veto_recheck_left_context_with_words, LM_CTX_VETO_SUSPECT_NATS,
    LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS, LM_STANDALONE_MIXED_COMPOSED_VETO_NATS,
    LM_STANDALONE_PURE_COMPOSED_VETO_NATS, LM_UNIGRAM_OVERRIDE_VETO_NATS,
};
use crate::engine::lm_rerank::LmRerankOutcome;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage5ContenderKind {
    PassiveB2Only,
    ExplicitOrEphemeral,
}

/// Evaluates Stage-5 LM sanity veto solely for an explicit `M3`/`M4`/ephemeral contender.
fn explicit_m3_m4_contender_vetoed(
    env: &Stage5VetoEnv<'_>,
    idx: usize,
    base_surface_cache: &mut Option<(String, f64)>,
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) -> bool {
    let base_path = &env.paths[env.base_chosen];
    let cand_path = &env.paths[idx];
    let is_standalone_composed_fragmentation = env.segments_len < 2
        && env.clause_left_ctx.is_none()
        && env.base_is_single_dict_word
        && cand_path.words.len() >= 2
        && cand_path.words.iter().all(|w| w.from_dictionary);
    if env.segments_len < 2
        && env.clause_left_ctx.is_none()
        && !is_standalone_composed_fragmentation
    {
        return false;
    }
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
    let veto_nats = if is_standalone_composed_fragmentation {
        let has_digit_or_hiragana = cand_path
            .words
            .iter()
            .flat_map(|w| w.surface.chars())
            .any(|c| c.is_ascii_digit() || is_hiragana_or_prolonged(c));
        if has_digit_or_hiragana {
            LM_STANDALONE_MIXED_COMPOSED_VETO_NATS
        } else {
            LM_STANDALONE_PURE_COMPOSED_VETO_NATS
        }
    } else {
        LM_UNIGRAM_OVERRIDE_VETO_NATS
    };
    let has_preceding_sentence = (env.clause_left_ctx.is_some()
        && env.clause_left_ctx != env.full_trimmed)
        || (env.left_ctx_active && env.clause_left_ctx.is_none() && ctx_repeats);
    let suspect_nats = if has_preceding_sentence {
        LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS
    } else {
        LM_CTX_VETO_SUSPECT_NATS
    };
    let cached_delta = match (
        env.scores.get(env.base_chosen).copied().flatten(),
        env.scores.get(idx).copied().flatten(),
    ) {
        (Some(s_base), Some(s_cand)) => Some(s_cand - s_base),
        _ => None,
    };
    let eval_ctx = if cached_delta.is_none() {
        if env.segments_len >= 2 && clause_repeats {
            None
        } else {
            env.clause_left_ctx
        }
    } else {
        recheck_ctx
    };
    check_cached_or_secondary_lm_veto(
        env,
        idx,
        cached_delta,
        veto_nats,
        suspect_nats,
        recheck_ctx,
        eval_ctx,
        base_surface_cache,
        lm_veto_checks,
        lm_veto_timed_out,
    )
}

/// Evaluates Stage-5 whole-sentence bias candidates (`B2`, `M3`, `M4`,
/// `ephemeral`) on top of Stage-4 `base_costs`.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn select_stage5_bias_winner(
    view: View<'_>,
    text: &str,
    paths: &[SentencePath],
    base_costs: &[i64],
    pre_lm_costs: &[i64],
    base_chosen: usize,
    natural_limit: usize,
    lm_vetted_priority: &[usize],
    active_bias: &ConversionBias,
    lm: Option<&dyn SentenceReranker>,
    lm_left_context: Option<&str>,
    lm_outcome: &LmRerankOutcome,
    lm_deadline: Instant,
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
    lm_vetoed_surfaces: &mut Vec<String>,
) -> (usize, i64) {
    let base_spans = segment_reading_spans(text, &paths[base_chosen]);
    let base_transitions = base_right_transitions(view, text, &paths[base_chosen]);
    let clause_left_ctx = current_clause_left_context(lm_left_context);
    let lm_scores_ref = match lm_outcome {
        LmRerankOutcome::Scored { scores, .. } => Some(scores.as_slice()),
        _ => None,
    };
    let mut scored: Vec<(i64, usize, Stage5ContenderKind)> = paths
        .iter()
        .enumerate()
        .filter(|&(index, path)| {
            index < natural_limit
                || index == base_chosen
                || (lm_vetted_priority.contains(&index)
                    && (active_bias.path_introduces_exact_context_term(&paths[base_chosen], path)
                        || active_bias.path_has_contextualized_override(
                            view,
                            text,
                            &paths[base_chosen],
                            path,
                        ))
                    && lm_scores_ref
                        .and_then(|sc| sc.get(index).copied().flatten())
                        .is_some())
        })
        .filter_map(|(index, path)| {
            let base = base_costs.get(index).copied().unwrap_or(path.cost);
            let breakdown = active_bias.sentence_bonus_breakdown(
                view,
                text,
                &paths[base_chosen],
                path,
                &base_spans,
                &base_transitions,
            );
            let kind = if breakdown.b2_passive > 0 && breakdown.explicit_or_ephemeral == 0 {
                Stage5ContenderKind::PassiveB2Only
            } else {
                Stage5ContenderKind::ExplicitOrEphemeral
            };
            let both_lm_scored = lm_scores_ref.is_some_and(|scores| {
                scores.get(base_chosen).copied().flatten().is_some()
                    && scores.get(index).copied().flatten().is_some()
            });
            let extra = if index != base_chosen && kind == Stage5ContenderKind::PassiveB2Only {
                passive_b2_capped_bonus(
                    breakdown.b2_passive,
                    both_lm_scored,
                    pre_lm_costs,
                    paths,
                    base_chosen,
                    index,
                    clause_left_ctx,
                )
            } else {
                breakdown.total
            };
            let eff = base.saturating_sub(extra);
            (index == base_chosen || extra > 0).then_some((eff, index, kind))
        })
        .collect();
    scored.sort_by_key(|&(effective, index, _)| (effective, index));

    let mut best_index = base_chosen;
    let mut chosen_effective_cost = i64::MAX;

    if let (
        Some(reranker),
        LmRerankOutcome::Scored {
            scores,
            virtual_period,
            ..
        },
    ) = (lm, lm_outcome)
    {
        let base_words_len = paths[base_chosen].words.len();
        let has_passive_b2_contender = scored.iter().any(|&(_, idx, kind)| {
            idx != base_chosen && kind == Stage5ContenderKind::PassiveB2Only
        });
        let base_is_single_dict_word =
            base_words_len == 1 && paths[base_chosen].words[0].from_dictionary;
        let has_standalone_composed_contender = base_is_single_dict_word
            && scored.iter().any(|&(_, idx, kind)| {
                idx != base_chosen
                    && kind == Stage5ContenderKind::ExplicitOrEphemeral
                    && paths[idx].words.len() >= 2
                    && paths[idx].words.iter().all(|w| w.from_dictionary)
            });
        if paths[base_chosen].segments.len() >= 2
            || clause_left_ctx.is_some()
            || base_words_len >= 2
            || has_passive_b2_contender
            || has_standalone_composed_contender
        {
            let full_trimmed = lm_left_context.map(str::trim);
            let env = Stage5VetoEnv {
                view,
                text,
                paths,
                base_chosen,
                base_is_single_dict_word,
                segments_len: paths[base_chosen].segments.len(),
                base_words_len,
                active_bias,
                reranker,
                lm_left_context,
                full_trimmed,
                clause_left_ctx,
                left_ctx_active: full_trimmed.is_some_and(|c| !c.is_empty()),
                scores,
                virtual_period: *virtual_period,
                lm_deadline,
            };
            let mut base_surface_cache: Option<(String, f64)> = None;
            for (effective, idx, kind) in scored {
                if idx == base_chosen {
                    chosen_effective_cost = effective;
                    best_index = idx;
                    break;
                }
                let vetoed = match kind {
                    Stage5ContenderKind::PassiveB2Only => passive_b2_contender_vetoed(
                        &env,
                        idx,
                        &mut base_surface_cache,
                        lm_veto_checks,
                        lm_veto_timed_out,
                    ),
                    Stage5ContenderKind::ExplicitOrEphemeral => explicit_m3_m4_contender_vetoed(
                        &env,
                        idx,
                        &mut base_surface_cache,
                        lm_veto_checks,
                        lm_veto_timed_out,
                    ),
                };
                if !vetoed {
                    chosen_effective_cost = effective;
                    best_index = idx;
                    break;
                }
                lm_vetoed_surfaces.push(paths[idx].surface());
            }
        } else if let Some(&(effective, idx, _)) = scored.first() {
            chosen_effective_cost = effective;
            best_index = idx;
        }
    } else if let Some(&(effective, idx, _)) = scored.first() {
        chosen_effective_cost = effective;
        best_index = idx;
    }

    (best_index, chosen_effective_cost)
}
