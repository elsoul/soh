//! Stage-4 Pass-1 language-model reranking, zero-extra-latency first-order
//! top-K segment recombination, and offline shortlist inspection.
//!
//! Coordinates [`super::scoring_ctx::ScoringContext`], [`super::priors`], and
//! [`super::shortlist`] so Pass 1, Pass 2/3 ([`super::beam`]), Stage 5/7
//! ([`super::veto`]), and counterfactual typo recovery ([`super::stray`]) share
//! a single scoring and `PrefixKvCache` contract.

use crate::candidate::{SentencePath, SentenceReranker};
use crate::dict::View;

#[allow(unused_imports)]
pub(super) use super::priors::*;
#[allow(unused_imports)]
pub(super) use super::scoring_ctx::*;
#[allow(unused_imports)]
pub(super) use super::shortlist::*;
use super::LM_RERANK_BUDGET_MS;

/// Minimum net cost improvement (`net_delta <= -RECOMB_MIN_EDIT_GAIN`, ~0.51–0.64 nats)
/// required for an individual single-span edit to participate in unverified
/// multi-span first-order recombination.
const RECOMB_MIN_EDIT_GAIN: i64 = 75;

pub(super) enum LmRerankOutcome {
    Skipped,
    TimedOut,
    Scored {
        scores: Vec<Option<f64>>,
        virtual_period: Option<u16>,
        bos_period_anchor: bool,
    },
}

pub(super) struct FactorizedOverride {
    pub(super) base_path_idx: usize,
    pub(super) replacements: Vec<(usize, String)>,
}

/// Exact production shortlist candidate metadata exposed for offline
/// decoder-matched distillation mining (`mine-nbest --v040-shortlist`).
#[derive(Clone, Debug, PartialEq)]
pub struct InspectedShortlistCandidate {
    /// Emitted candidate surface (without virtual period).
    pub surface: String,
    /// Exact surface passed to [`SentenceReranker`] (includes trailing `。`
    /// when unpunctuated clause-final virtual-period disambiguation fires).
    pub scoring_surface: String,
    /// Raw lattice Viterbi cost before `PairRanker` adjustments.
    pub lattice_cost: i64,
    /// `PairRanker` whole-sentence base cost before virtual-period / taper.
    pub raw_base_cost: i64,
    /// Effective base cost entering LM combination (after virtual-period gap
    /// shift and single-span static rarity tapering).
    pub effective_base_cost: i64,
    /// Scaled Bayesian same-POS heteronym reading-prior offset
    /// (`LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior <= 0.0`)
    /// added directly to the LM log-likelihood score in production.
    pub prior_offset: f64,
    /// True when this candidate splits a lexicalized base kana word into a
    /// secondary kanji heteronym (clamped to `<= base_adjusted` in production).
    pub splits_kana_heteronym: bool,
    /// `Some(((byte_start, byte_end), alt_surface))` when this candidate is a
    /// single-span edit relative to `candidates[0]`.
    pub single_span_edit: Option<((usize, usize), String)>,
}

/// Exact production LM shortlist snapshot for one `(reading, left_context)` input.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectedShortlist {
    /// Normalized `lm_left_context` (`<= MAX_LM_LEFT_CONTEXT_CHARS`, empty if none).
    pub lm_left_context: String,
    /// Exact reading string passed to [`SentenceReranker::score_candidates_with_reading`].
    pub scoring_reading: String,
    /// Active production interpolation scale (`LM_RERANK_ALPHA` or `LM_CTX_RERANK_ALPHA`).
    pub alpha: f64,
    /// True when unpunctuated clause-final virtual-period disambiguation fired.
    pub virtual_period: bool,
    /// Ordered shortlist candidates (`index 0` is `P_0`).
    pub candidates: Vec<InspectedShortlistCandidate>,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn apply_lm_rerank(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
) -> LmRerankOutcome {
    apply_lm_rerank_factorized(view, base_costs, paths, reranker, left_context, false).0
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn apply_lm_rerank_factorized(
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

pub(super) fn apply_lm_rerank_factorized_with_bias(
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
pub(super) fn apply_lm_rerank_factorized_with_bias_and_budget(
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

    if let Some(period_left) = virtual_period {
        let all_gaps: Vec<i64> = paths
            .iter()
            .map(|p| {
                p.words
                    .last()
                    .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left))
            })
            .collect();
        let min_gap = top_k
            .iter()
            .filter_map(|&idx| all_gaps.get(idx).copied())
            .min()
            .unwrap_or(0);
        for (idx, &gap) in all_gaps.iter().enumerate() {
            let delta = gap.saturating_sub(min_gap).max(0);
            base_costs[idx] = base_costs[idx].saturating_add(delta);
        }
        for (rank, &idx) in top_k.iter().enumerate() {
            orig_base_costs[rank] = base_costs[idx];
        }
    }

    let base_ref = TaperRefPath::new(view, base_path, &mut prior_cache);
    let mut priors: Vec<f64> = Vec::with_capacity(top_k.len());
    priors.push(base_ref.prior);
    for &idx in &top_k[1..] {
        priors.push(prior_cache.path_prior(view, &paths[idx]));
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
                    p.words.iter().any(|w| contains_kanji(&w.surface))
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
            if !paths[idx].words.iter().any(|w| contains_kanji(&w.surface)) {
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

    if !enable_recombination {
        return (
            LmRerankOutcome::Scored {
                scores: scored_by_path,
                virtual_period,
                bos_period_anchor,
            },
            None,
        );
    }

    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, base_words);

    struct SpanEdit {
        start: usize,
        end: usize,
        seg_idx: usize,
        net_delta: i64,
        alt_surf: String,
    }

    let p0_orig_cost = orig_base_costs[0];
    let mut candidate_edits: Vec<SpanEdit> = Vec::new();
    for (rank, edits) in topk_edits.into_iter().enumerate().skip(1) {
        if edits.len() != 1 {
            continue;
        }
        let ((e_start, e_end), alt_surf) = edits.into_iter().next().unwrap();
        let Some(seg_idx) = seg_byte_ranges
            .iter()
            .position(|&(s_start, s_end)| s_start <= e_start && e_start < e_end && e_end <= s_end)
        else {
            continue;
        };
        let delta_cost = orig_base_costs[rank].saturating_sub(p0_orig_cost);
        let delta_lm = adjusted_scores[rank] - base_adjusted;
        let net_delta = delta_cost.saturating_sub((delta_lm * alpha).round() as i64);
        if net_delta <= -RECOMB_MIN_EDIT_GAIN {
            candidate_edits.push(SpanEdit {
                start: e_start,
                end: e_end,
                seg_idx,
                net_delta,
                alt_surf,
            });
        }
    }

    candidate_edits.sort_by(|a, b| {
        a.net_delta
            .cmp(&b.net_delta)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });
    let mut chosen_edits: Vec<SpanEdit> = Vec::new();
    for ed in candidate_edits {
        let overlaps = chosen_edits
            .iter()
            .any(|c| ed.start < c.end && c.start < ed.end);
        if !overlaps {
            chosen_edits.push(ed);
        }
    }

    let factorized = if chosen_edits.len() >= 2 {
        let best_normal_gain = orig_base_costs[best_normal_rank]
            .saturating_sub(p0_orig_cost)
            .saturating_sub(
                ((adjusted_scores[best_normal_rank] - base_adjusted) * alpha).round() as i64,
            );
        let recomb_gain: i64 = chosen_edits
            .iter()
            .fold(0i64, |acc, ed| acc.saturating_add(ed.net_delta));
        if recomb_gain < best_normal_gain {
            chosen_edits.sort_by_key(|ed| ed.start);
            let mut replacements: Vec<(usize, String)> = Vec::new();
            let mut recombined_surface = String::new();
            for (seg_idx, w_range) in base_path.segments.iter().enumerate() {
                let w_end_bound = w_range.end.min(base_words.len());
                if w_range.start >= w_end_bound {
                    continue;
                }
                let has_edit = chosen_edits.iter().any(|ed| ed.seg_idx == seg_idx);
                if !has_edit {
                    for &(_, _, w_surf) in &base_words[w_range.start..w_end_bound] {
                        recombined_surface.push_str(w_surf);
                    }
                    continue;
                }
                let mut seg_surf = String::new();
                let mut wi = w_range.start;
                while wi < w_end_bound {
                    let (w_start, _w_end) = base_words[wi].0;
                    if let Some(ed) = chosen_edits
                        .iter()
                        .find(|ed| ed.seg_idx == seg_idx && ed.start == w_start)
                    {
                        seg_surf.push_str(&ed.alt_surf);
                        let prev_wi = wi;
                        while wi < w_end_bound && base_words[wi].0 .1 <= ed.end {
                            wi += 1;
                        }
                        if wi == prev_wi {
                            wi += 1;
                        }
                    } else {
                        seg_surf.push_str(base_words[wi].2);
                        wi += 1;
                    }
                }
                recombined_surface.push_str(&seg_surf);
                replacements.push((seg_idx, seg_surf));
            }
            if owned_surfaces.iter().any(|s| s == &recombined_surface) {
                None
            } else {
                Some(FactorizedOverride {
                    base_path_idx: base_idx,
                    replacements,
                })
            }
        } else {
            None
        }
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

/// Builds an exact production [`InspectedShortlist`] snapshot matching
/// [`apply_lm_rerank_factorized_with_bias`] without invoking an LM.
pub(super) fn build_inspected_shortlist(
    view: View<'_>,
    base_costs: &[i64],
    paths: &[SentencePath],
    left_context: Option<&str>,
    enable_recombination: bool,
    bias_priority: &[usize],
) -> Option<InspectedShortlist> {
    if paths.len() <= 1 || base_costs.len() != paths.len() {
        return None;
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
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let raw_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let mut eff_costs = raw_costs.clone();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();
    let base_reading: String = base_path.words.iter().map(|w| w.reading.as_str()).collect();

    let virtual_period = unpunctuated_clause_final_period_id(view, paths, top_k);
    let scoring_reading = if virtual_period.is_some() {
        format!("{base_reading}。")
    } else {
        base_reading
    };
    let scoring_surfaces: Vec<String> = if virtual_period.is_some() {
        owned_surfaces.iter().map(|s| format!("{s}。")).collect()
    } else {
        owned_surfaces.clone()
    };

    if let Some(period_left) = virtual_period {
        let top_gaps: Vec<i64> = top_k
            .iter()
            .map(|&idx| {
                paths[idx]
                    .words
                    .last()
                    .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left))
            })
            .collect();
        let min_gap = top_gaps.iter().copied().min().unwrap_or(0);
        for (rank, &gap) in top_gaps.iter().enumerate() {
            let delta = gap.saturating_sub(min_gap).max(0);
            eff_costs[rank] = eff_costs[rank].saturating_add(delta);
        }
    }

    let base_ref = TaperRefPath::new(view, base_path, &mut prior_cache);
    let mut priors: Vec<f64> = Vec::with_capacity(top_k.len());
    priors.push(base_ref.prior);
    for &idx in &top_k[1..] {
        priors.push(prior_cache.path_prior(view, &paths[idx]));
    }
    let p0_orig = eff_costs[0];
    let topk_edits: Vec<Vec<(ReadingSpan, String)>> = if enable_recombination {
        top_k
            .iter()
            .enumerate()
            .map(|(rank, &idx)| {
                if rank == 0 {
                    Vec::new()
                } else {
                    extract_disjoint_word_span_edits(&base_ref.words, &paths[idx])
                }
            })
            .collect()
    } else {
        vec![Vec::new(); top_k.len()]
    };

    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let mut splits_flags = vec![false; top_k.len()];
    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        let splits_kana =
            should_clamp_to_base_score_with_context(view, base_path, &paths[idx], left_context);
        splits_flags[rank] = splits_kana;
        if !splits_kana && enable_recombination {
            let edits_slice = topk_edits.get(rank).map_or(&[][..], Vec::as_slice);
            eff_costs[rank] = compute_tapered_effective_base_cost(
                view,
                &base_ref,
                p0_orig,
                base_path.words.len(),
                None,
                TaperCandInput {
                    path: &paths[idx],
                    eff_cost: eff_costs[rank],
                    prior: priors[rank],
                    edits: edits_slice,
                    splits_clamped: false,
                },
                left_context,
            );
        }
    }

    let alpha = effective_lm_alpha(left_context, base_path.segments.len());
    let candidates = top_k
        .iter()
        .enumerate()
        .map(|(rank, &idx)| {
            let single_span_edit = topk_edits
                .get(rank)
                .filter(|e| e.len() == 1)
                .and_then(|e| e.first().cloned());
            InspectedShortlistCandidate {
                surface: owned_surfaces[rank].clone(),
                scoring_surface: scoring_surfaces[rank].clone(),
                lattice_cost: paths[idx].cost,
                raw_base_cost: raw_costs[rank],
                effective_base_cost: eff_costs[rank],
                prior_offset: LM_HETERONYM_PRIOR_GAMMA * priors[rank],
                splits_kana_heteronym: splits_flags[rank],
                single_span_edit,
            }
        })
        .collect();

    Some(InspectedShortlist {
        lm_left_context: active_ctx.unwrap_or("").to_owned(),
        scoring_reading,
        alpha,
        virtual_period: virtual_period.is_some(),
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{LM_CTX_RERANK_ALPHA, LM_RERANK_ALPHA};
    use super::*;

    #[test]
    fn weak_kana_filler_context_damps_only_single_segment_unanchored_hedges() {
        assert!(is_weak_kana_filler_only_context("ちょ、なんか"));
        assert!(is_weak_kana_filler_only_context("なんか"));
        assert!(is_weak_kana_filler_only_context("あの、なんか"));
        assert!(is_weak_kana_filler_only_context("えっと、"));

        assert!(!is_weak_kana_filler_only_context("メールの"));
        assert!(!is_weak_kana_filler_only_context("仮面ライダーに"));
        assert!(!is_weak_kana_filler_only_context("ヒーローに"));
        assert!(!is_weak_kana_filler_only_context(
            "さっき送ったんだけど。ちょ、なんか"
        ));
        assert!(!is_weak_kana_filler_only_context("きのうの"));
        assert!(!is_weak_kana_filler_only_context("これに"));
        assert!(!is_weak_kana_filler_only_context("PR123"));
        assert!(!is_weak_kana_filler_only_context("𠮷の"));
        assert!(!is_weak_kana_filler_only_context("ﾃｽﾄ"));
        assert!(!is_weak_kana_filler_only_context(""));

        assert_eq!(
            effective_lm_alpha(Some("ちょ、なんか"), 1),
            LM_WEAK_FILLER_SINGLE_SEG_ALPHA
        );
        assert_eq!(
            effective_lm_alpha(Some("ちょ、なんか"), 2),
            LM_CTX_RERANK_ALPHA
        );
        assert_eq!(effective_lm_alpha(Some("メールの"), 1), LM_CTX_RERANK_ALPHA);
        assert_eq!(effective_lm_alpha(Some("きのうの"), 1), LM_CTX_RERANK_ALPHA);
        assert_eq!(effective_lm_alpha(None, 1), LM_RERANK_ALPHA);
    }
}
