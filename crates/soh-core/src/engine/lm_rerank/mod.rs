//! Stage-4 Pass-1 language-model reranking, zero-extra-latency first-order
//! top-K segment recombination, and offline shortlist inspection.
//!
//! Coordinates [`super::scoring_ctx::ScoringContext`], [`super::priors`], and
//! [`super::shortlist`] so Pass 1, Pass 2/3 ([`super::beam`]), Stage 5/6
//! ([`super::veto`]), and counterfactual typo recovery ([`super::stray`]) share
//! a single scoring and `PrefixKvCache` contract.

mod inspect;
mod recombine;

pub(in crate::engine) use inspect::build_inspected_shortlist;
pub use inspect::{InspectedShortlist, InspectedShortlistCandidate};

#[allow(unused_imports)]
pub(in crate::engine) use super::priors::*;
#[allow(unused_imports)]
pub(in crate::engine) use super::scoring_ctx::*;
#[allow(unused_imports)]
pub(in crate::engine) use super::shortlist::*;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::dict::View;
use crate::text::has_cjk_ideograph;

use self::recombine::try_recombine_shortlist_edits;
use super::LM_RERANK_BUDGET_MS;

pub(in crate::engine) enum LmRerankOutcome {
    Skipped,
    TimedOut,
    Scored {
        scores: Vec<Option<f64>>,
        virtual_period: Option<u16>,
        bos_period_anchor: bool,
    },
}

pub(in crate::engine) struct FactorizedOverride {
    pub(in crate::engine) base_path_idx: usize,
    pub(in crate::engine) replacements: Vec<(usize, String)>,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::engine) fn apply_lm_rerank(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
) -> LmRerankOutcome {
    apply_lm_rerank_factorized(view, base_costs, paths, reranker, left_context, false).0
}

#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::engine) fn apply_lm_rerank_factorized(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    apply_lm_rerank_factorized_with_bias(
        view,
        base_costs,
        paths,
        reranker,
        left_context,
        enable_recombination,
        &[],
    )
}

pub(in crate::engine) fn apply_lm_rerank_factorized_with_bias(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
    bias_priority: &[usize],
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    apply_lm_rerank_factorized_with_bias_and_budget(
        view,
        base_costs,
        paths,
        reranker,
        left_context,
        enable_recombination,
        bias_priority,
        LM_RERANK_BUDGET_MS,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn apply_lm_rerank_factorized_with_bias_and_budget(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
    bias_priority: &[usize],
    budget_ms: u32,
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    if paths.len() <= 1 || base_costs.len() != paths.len() {
        return (LmRerankOutcome::Skipped, None);
    }
    let mut prior_cache = WordPriorCache::default();
    let sort_costs = compute_shortlist_sort_costs(
        view,
        paths,
        base_costs,
        left_context,
        enable_recombination,
        &mut prior_cache,
    );
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&idx| (sort_costs[idx], idx));
    let shortlist = select_diverse_lm_shortlist(
        view,
        ShortlistSelectArgs {
            paths,
            raw_base_costs: base_costs,
            base_costs: &sort_costs,
            order: &order,
            enable_diversity: enable_recombination,
            bias_priority,
            left_context,
        },
    );
    let top_k = shortlist.as_slice();
    let k = top_k.len();
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let mut orig_base_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();
    let base_reading: String = base_path.words.iter().map(|w| w.reading.as_str()).collect();

    let scoring_ctx =
        ScoringContext::for_shortlist(view, left_context, paths, top_k, &owned_surfaces, reranker);
    let virtual_period = scoring_ctx.virtual_period();
    let bos_period_anchor = scoring_ctx.dummy_prefix_neutralized();
    let alpha = scoring_ctx.alpha();

    let scores =
        scoring_ctx.score_reading_owned(reranker, &base_reading, &owned_surfaces, budget_ms);
    let Some(scores) = scores else {
        return (LmRerankOutcome::TimedOut, None);
    };
    if scores.len() != k || !scores.iter().all(|s| s.is_finite()) {
        return (LmRerankOutcome::TimedOut, None);
    }

    let topk_refs: Vec<&SentencePath> = top_k.iter().map(|&idx| &paths[idx]).collect();
    apply_clause_final_eos_gap(
        view,
        base_path,
        base_costs[0],
        &topk_refs,
        paths,
        base_costs,
        virtual_period,
        left_context,
    );
    for (rank, &idx) in top_k.iter().enumerate() {
        orig_base_costs[rank] = base_costs[idx];
    }

    let base_ref = TaperRefPath::new(view, base_path, left_context, &mut prior_cache);
    let mut priors: Vec<f64> = Vec::with_capacity(top_k.len());
    priors.push(base_ref.prior);
    for &idx in &top_k[1..] {
        priors.push(prior_cache.path_prior_relative_to(view, base_path, &paths[idx], left_context));
    }
    let mut adjusted_scores: Vec<f64> = scores
        .iter()
        .zip(priors.iter())
        .map(|(&score, &prior)| f64::from(score) + LM_HETERONYM_PRIOR_GAMMA * prior)
        .collect();
    let base_adjusted = adjusted_scores[0];
    let p0_orig = orig_base_costs[0];
    let base_kanji_words = base_ref.kanji_words;
    let base_words = &base_ref.words;
    let topk_edits: Vec<Vec<(ReadingSpan, String)>> = if enable_recombination {
        top_k
            .iter()
            .enumerate()
            .map(|(rank, &idx)| {
                if rank == 0 {
                    Vec::new()
                } else {
                    extract_disjoint_word_span_edits(base_words, &paths[idx])
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let best_kanji_predicate_adjusted: Option<f64> = virtual_period
        .filter(|_| base_kanji_words >= 2)
        .and_then(|period_left| {
            top_k
                .iter()
                .enumerate()
                .skip(1)
                .filter(|&(_, &c_idx)| {
                    let p = &paths[c_idx];
                    p.words.iter().any(|w| has_cjk_ideograph(&w.surface))
                        && p.words.last().is_some_and(|w| {
                            period_vs_eos_gap(view, w.right, period_left)
                                <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
                        })
                })
                .map(|(r, _)| adjusted_scores[r])
                .fold(None, |acc: Option<f64>, s| {
                    Some(acc.map_or(s, |a| a.max(s)))
                })
        });

    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        if let Some(cap) = best_kanji_predicate_adjusted {
            if !paths[idx]
                .words
                .iter()
                .any(|w| has_cjk_ideograph(&w.surface))
            {
                adjusted_scores[rank] = adjusted_scores[rank].min(cap);
            }
        }
        let splits_kana =
            should_clamp_to_base_score_with_context(view, base_path, &paths[idx], left_context);
        if splits_kana {
            adjusted_scores[rank] = adjusted_scores[rank].min(base_adjusted);
        } else if enable_recombination {
            let edits_slice = topk_edits.get(rank).map_or(&[][..], Vec::as_slice);
            let tapered = compute_tapered_effective_base_cost(
                view,
                &base_ref,
                p0_orig,
                base_path.words.len(),
                None,
                TaperCandInput {
                    path: &paths[idx],
                    eff_cost: orig_base_costs[rank],
                    prior: priors[rank],
                    edits: edits_slice,
                    splits_clamped: false,
                },
                left_context,
            );
            if tapered != orig_base_costs[rank] {
                orig_base_costs[rank] = tapered;
                base_costs[idx] = tapered;
            }
        }
    }
    let max_score = adjusted_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut scored_by_path: Vec<Option<f64>> = vec![None; paths.len()];
    let mut best_topk = i64::MAX;
    let mut best_normal_rank = 0usize;
    for (rank, (&idx, &score)) in top_k.iter().zip(adjusted_scores.iter()).enumerate() {
        scored_by_path[idx] = Some(score);
        let lm_penalty = saturating_lm_penalty(max_score - score, alpha);
        base_costs[idx] = base_costs[idx].saturating_add(lm_penalty);
        if base_costs[idx] < best_topk {
            best_topk = base_costs[idx];
            best_normal_rank = rank;
        }
    }
    let winner_orig = orig_base_costs[best_normal_rank];
    let zero_point_shift = best_topk.saturating_sub(winner_orig).max(0);
    let floor = best_topk.saturating_add(1);
    for (j, cost) in base_costs.iter_mut().enumerate() {
        if scored_by_path[j].is_none() {
            *cost = cost.saturating_add(zero_point_shift).max(floor);
        }
    }

    let factorized = if enable_recombination {
        try_recombine_shortlist_edits(
            base_idx,
            base_path,
            base_words,
            topk_edits,
            &orig_base_costs,
            &adjusted_scores,
            base_adjusted,
            alpha,
            best_normal_rank,
            &owned_surfaces,
        )
    } else {
        None
    };

    (
        LmRerankOutcome::Scored {
            scores: scored_by_path,
            virtual_period,
            bos_period_anchor,
        },
        factorized,
    )
}
