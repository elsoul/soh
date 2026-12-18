//! Stage-4 Pass-1 factorized LM reranking entrypoint and Stage-5 whole-sentence
//! bias arbitration (`Engine::run_stage4_rerank_and_beam`).

use std::time::{Duration, Instant};

use crate::candidate::{SentencePath, SentenceRequest, SentenceReranker};
use crate::composer::Reading;
use crate::context::{ConversionBias, CONTEXT_PLAN_PATHS};
use crate::lattice::Lattice;

use super::lm_rerank::{
    apply_lm_rerank_factorized_with_bias_and_budget, FactorizedOverride, LmRerankOutcome,
};
use super::veto::{select_stage5_bias_winner, LM_CONVERSION_DEADLINE_MS};
use super::{Engine, LM_RERANK_BUDGET_MS};

/// Computes the Stage-4 multi-pass beam-search wall-clock timeout ceiling in milliseconds.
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

pub(super) struct Stage4And5Decision {
    pub(super) chosen: usize,
    pub(super) chosen_effective_cost: i64,
    pub(super) factorized_override: Option<FactorizedOverride>,
    pub(super) virtual_period: Option<u16>,
    pub(super) lm_deadline: Instant,
    pub(super) lm_veto_checks: usize,
    pub(super) lm_veto_timed_out: bool,
    pub(super) lm_vetoed_surfaces: Vec<String>,
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_stage4_rerank_and_beam(
        &self,
        reading: &Reading,
        text: &str,
        lattice: &Lattice<'_>,
        paths: &mut Vec<SentencePath>,
        path_nodes: &mut Vec<Vec<u32>>,
        natural_paths_len: usize,
        bias: Option<&ConversionBias>,
        lm: Option<&dyn SentenceReranker>,
        lm_left_context: Option<&str>,
    ) -> Stage4And5Decision {
        let view = self.dictionary.view();
        let mut chosen_effective_cost = i64::MAX;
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
            let mut base_costs = self.sentence_costs_with_left_context(
                &SentenceRequest {
                    reading: text,
                    paths,
                },
                lm_left_context,
            );
            if base_costs.len() != paths.len() && lm.is_some() {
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
                    .filter(|b| b.has_ranking_bias())
                    .map(|active_bias| {
                        Self::select_bias_priority_paths(
                            view,
                            text,
                            paths,
                            &base_costs,
                            active_bias,
                        )
                    })
                    .unwrap_or_default();
                let (outcome, fact) = apply_lm_rerank_factorized_with_bias_and_budget(
                    view,
                    &mut base_costs,
                    paths,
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
                let choice = self.ranker.choose_sentence(&SentenceRequest {
                    reading: text,
                    paths,
                });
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
                self.refine_scored_stage4_passes(
                    reading,
                    text,
                    lattice,
                    paths,
                    path_nodes,
                    &mut pre_lm_costs,
                    &mut base_costs,
                    scores,
                    &mut base_chosen,
                    &mut factorized_override,
                    &mut stage4_bias_priority,
                    pass1_best_idx,
                    reading_char_count,
                    left_ctx_chars,
                    stage4_t0,
                    stage4_budget_ms,
                    virtual_period,
                    bos_period_anchor,
                    bias,
                    lm,
                    lm_left_context,
                );
            }
            if let Some(active_bias) = bias.filter(|b| b.has_ranking_bias()) {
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
                paths,
            });
            if choice < paths.len() {
                choice
            } else {
                0
            }
        };

        let virtual_period = match &lm_outcome {
            LmRerankOutcome::Scored { virtual_period, .. } => *virtual_period,
            _ => None,
        };

        Stage4And5Decision {
            chosen,
            chosen_effective_cost,
            factorized_override,
            virtual_period,
            lm_deadline,
            lm_veto_checks,
            lm_veto_timed_out,
            lm_vetoed_surfaces,
        }
    }
}
