//! Whole-sentence language-model reranking, Bayesian same-POS heteronym reading
//! priors, unpunctuated clause-final virtual-period disambiguation, and
//! zero-cost first-order top-K segment recombination.

use std::collections::HashMap;

use crate::candidate::{SentencePath, SentenceReranker, Word};
use crate::dict::{IndexKind, View};

use super::{LM_CTX_RERANK_ALPHA, LM_RERANK_ALPHA, LM_RERANK_BUDGET_MS, LM_RERANK_TOP_K};

/// Natural-log cost scale of Mozc/Soh dictionary unigram costs (`-500 * ln(p)`).
pub(super) const MOZC_COST_SCALE: f64 = 500.0;

/// Damping weight on the Bayesian same-POS reading-given-surface prior
/// `log P(reading | surface, left, right)` added to surface-only LM log-scores.
/// Half-damped (`0.5`) cancels false heteronym inflation (e.g. `けがし -> 汚し`
/// boosted by `よごし` on `これけがしそう`) while preserving genuine literary
/// context wins (`名誉を汚しそう`) and avoiding CRF feature over-sharpening.
pub(super) const LM_HETERONYM_PRIOR_GAMMA: f64 = 0.5;

/// Minimum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// clause-final kanji noun (e.g. `使用` +1,791, `仕様` +1,393, `思想` +1,918,
/// `以降` +2,398) that strongly dislikes terminating a Japanese sentence before
/// `。` despite Mozc's query-biased cheap `EOS` transition (`300`).
const UNPUNCTUATED_NOUN_PERIOD_GAP_MIN: i64 = 1_300;

/// Maximum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// finite hiragana predicate/auxiliary ending (e.g. `ます` -108, `です` +30,
/// `た` +437, `う` in `しよう`/`行こう` +589, `ない` +839, `そう` +907)
/// that cleanly terminates a Japanese clause while excluding incomplete
/// particles (`に` +2,648, `は` +3,379, `を` +3,409, `の` +12,828).
const UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX: i64 = 1_000;

pub(super) enum LmRerankOutcome {
    Skipped,
    TimedOut,
    Scored {
        scores: Vec<Option<f64>>,
        virtual_period: Option<u16>,
    },
}

pub(super) struct FactorizedOverride {
    pub(super) base_path_idx: usize,
    pub(super) replacements: Vec<(usize, String)>,
}

pub(super) fn contains_kanji(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{3400}'..='\u{4DBF}'
                | '\u{4E00}'..='\u{9FFF}'
                | '\u{F900}'..='\u{FAFF}'
                | '\u{20000}'..='\u{2FA1F}'
                | '々'
        )
    })
}

pub(super) fn is_kanji_char(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

pub(super) fn is_hiragana_char(ch: char) -> bool {
    matches!(ch, '\u{3041}'..='\u{3096}' | 'ー')
}

pub(super) fn is_sentence_closing_punct(ch: char) -> bool {
    matches!(
        ch,
        '。' | '、'
            | '！'
            | '？'
            | '．'
            | '，'
            | '.'
            | ','
            | '!'
            | '?'
            | '…'
            | '」'
            | '』'
            | '）'
            | ')'
            | '】'
            | ']'
    )
}

/// Computes the same-POS relative reading log-odds
/// `log(P(w.reading | w.surface, l, r) / max_{r'} P(r' | w.surface, l, r)) <= 0`
/// for a single kanji dictionary word `word`.
pub(super) fn word_heteronym_log_reading_prior(view: View<'_>, word: &Word) -> f64 {
    if !word.from_dictionary || word.surface == word.reading || !contains_kanji(&word.surface) {
        return 0.0;
    }
    let Some(surface_key) = view.find(IndexKind::Surface, &word.surface) else {
        return 0.0;
    };
    let mut min_cost: Option<i32> = None;
    let mut target_cost: Option<i32> = None;
    view.for_each_entry(IndexKind::Surface, surface_key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        if class.left != word.left || class.right != word.right {
            return;
        }
        min_cost = Some(min_cost.map_or(class.cost, |m| m.min(class.cost)));
        if view.entry_reading(entry) == word.reading {
            target_cost = Some(target_cost.map_or(class.cost, |t| t.min(class.cost)));
        }
    });
    let Some(min_cost) = min_cost else {
        return 0.0;
    };
    let target_cost = target_cost.unwrap_or(word.cost);
    let delta = i64::from(target_cost) - i64::from(min_cost);
    if delta > 0 {
        -(delta as f64) / MOZC_COST_SCALE
    } else {
        0.0
    }
}

/// Computes the same-POS relative reading log-odds for a single-segment
/// `(reading, surface)` dictionary entry chosen under `(left_ctx, right_ctx)`.
/// Used by Stage 7 per-segment LM sanity checks when an override fell outside
/// the top-N lattice paths.
pub(super) fn surface_heteronym_log_reading_prior(
    view: View<'_>,
    reading: &str,
    surface: &str,
    left_ctx: Option<u16>,
    right_ctx: Option<u16>,
) -> f64 {
    if surface == reading || !contains_kanji(surface) {
        return 0.0;
    }
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return 0.0;
    };
    let mut best: Option<(i64, u16, u16, i32)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if view.entry_surface(entry) != surface {
            return;
        }
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        let lc = left_ctx.map_or(0, |l| i64::from(view.connection(l, class.left)));
        let rc = right_ctx.map_or(0, |r| i64::from(view.connection(class.right, r)));
        let total = lc.saturating_add(i64::from(class.cost)).saturating_add(rc);
        if best.is_none_or(|(prev_total, _, _, _)| total < prev_total) {
            best = Some((total, class.left, class.right, class.cost));
        }
    });
    let Some((_, left, right, cost)) = best else {
        return 0.0;
    };
    word_heteronym_log_reading_prior(
        view,
        &Word {
            reading: reading.to_owned(),
            surface: surface.to_owned(),
            left,
            right,
            cost,
            from_dictionary: true,
        },
    )
}

/// Computes the same-POS relative reading log-odds
/// `sum_w log(P(w.reading | w.surface, l, r) / max_{r'} P(r' | w.surface, l, r)) <= 0`
/// over all kanji dictionary words in `path`.
pub(super) fn heteronym_log_reading_prior(view: View<'_>, path: &SentencePath) -> f64 {
    path.words
        .iter()
        .map(|word| word_heteronym_log_reading_prior(view, word))
        .sum()
}

/// True when `cand` splits a multi-character lexicalized kana dictionary word
/// from `base` (e.g. `こんにちは`) across multiple words containing a
/// secondary-reading kanji heteronym (e.g. `今日(こんにち) + は`).
pub(super) fn splits_kana_word_into_secondary_heteronym(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    let mut b_pos = 0usize;
    for bw in &base.words {
        let b_start = b_pos;
        let b_end = b_pos + bw.reading.len();
        b_pos = b_end;
        if !bw.from_dictionary || bw.surface != bw.reading || bw.reading.chars().count() < 2 {
            continue;
        }
        let mut c_pos = 0usize;
        let mut exact_single = false;
        let mut has_secondary_heteronym = false;
        for cw in &cand.words {
            let c_start = c_pos;
            let c_end = c_pos + cw.reading.len();
            c_pos = c_end;
            if c_start == b_start && c_end == b_end {
                exact_single = true;
                break;
            }
            if c_end > b_start
                && c_start < b_end
                && word_heteronym_log_reading_prior(view, cw) < 0.0
            {
                has_secondary_heteronym = true;
            }
        }
        if !exact_single && has_secondary_heteronym {
            return true;
        }
    }
    false
}

/// Converts a positive LM score deficit `(max_score - score) >= 0` into a
/// saturating integer lattice cost penalty.
#[inline]
pub(super) fn saturating_lm_penalty(diff: f64, alpha: f64) -> i64 {
    let scaled = (diff.max(0.0) * alpha).round();
    if scaled >= i64::MAX as f64 {
        i64::MAX
    } else {
        scaled as i64
    }
}

/// Evaluates LM-reranked effective costs over an ordered subset of `paths`
/// (`subset_indices[0]` must be the base-cost leader of the subset), applying
/// both Bayesian heteronym reading priors and the lexicalized kana-word split
/// guard (`こんにちは` vs `今日+は`), and returns `(best_rank_in_subset, best_adjusted_score)`.
pub(super) fn score_subset_with_lm(
    view: View<'_>,
    paths: &[SentencePath],
    base_costs: &[i64],
    subset_indices: &[usize],
    batch_indices: &[usize],
    batch_scores: &[f32],
    alpha: f64,
) -> (usize, f64) {
    debug_assert!(!subset_indices.is_empty());
    debug_assert_eq!(subset_indices.len(), batch_indices.len());

    let mut adjusted: Vec<f64> = subset_indices
        .iter()
        .zip(batch_indices.iter())
        .map(|(&path_idx, &b_idx)| {
            f64::from(batch_scores[b_idx])
                + LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior(view, &paths[path_idx])
        })
        .collect();
    let base_adj = adjusted[0];
    let base_path = &paths[subset_indices[0]];
    for (rank, &path_idx) in subset_indices.iter().enumerate().skip(1) {
        if splits_kana_word_into_secondary_heteronym(view, base_path, &paths[path_idx]) {
            adjusted[rank] = adjusted[rank].min(base_adj);
        }
    }
    let max_adj = adjusted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut best_rank = 0usize;
    let mut best_cost = i64::MAX;
    for (rank, (&path_idx, &adj)) in subset_indices.iter().zip(adjusted.iter()).enumerate() {
        let penalty = saturating_lm_penalty(max_adj - adj, alpha);
        let eff = base_costs[path_idx].saturating_add(penalty);
        if eff < best_cost {
            best_cost = eff;
            best_rank = rank;
        }
    }
    (best_rank, adjusted[best_rank])
}

/// Looks up the dictionary's lowest-cost left-context ID for the Japanese
/// sentence-final period (`。`). Returns `None` on minimal synthetic
/// dictionaries that contain no `。` entry.
fn lookup_period_left_id(view: View<'_>) -> Option<u16> {
    let key = view.find(IndexKind::Reading, "。")?;
    let mut best: Option<(i32, u16)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if view.entry_surface(entry) == "。" {
            if let Some(cls) = view.entry_class(entry) {
                if best.is_none_or(|(best_cost, _)| cls.cost < best_cost) {
                    best = Some((cls.cost, cls.left));
                }
            }
        }
    });
    best.map(|(_, left)| left)
}

fn period_vs_eos_gap(view: View<'_>, right: u16, period_left: u16) -> i64 {
    let eos_left = view.specials().eos_left;
    i64::from(view.connection(right, period_left)) - i64::from(view.connection(right, eos_left))
}

/// Returns the dictionary's left-context ID for `。` when an unpunctuated
/// multi-word conversion pits a base-rank-1 non-final kanji noun (`gap >= 1_300`)
/// against a competing finite hiragana predicate/auxiliary (`gap <= 1_000`).
fn unpunctuated_clause_final_period_id(
    view: View<'_>,
    paths: &[SentencePath],
    top_k: &[usize],
) -> Option<u16> {
    let base_path = &paths[top_k[0]];
    if base_path.words.len() < 2 {
        return None;
    }
    let base_last = base_path.words.last()?;
    if !base_last.from_dictionary {
        return None;
    }
    let base_last_char = base_last.surface.chars().next_back()?;
    if is_sentence_closing_punct(base_last_char) {
        return None;
    }
    if !base_last.surface.chars().any(is_kanji_char) {
        return None;
    }

    let period_left = lookup_period_left_id(view)?;
    if period_vs_eos_gap(view, base_last.right, period_left) < UNPUNCTUATED_NOUN_PERIOD_GAP_MIN {
        return None;
    }

    let has_competing_predicate = top_k.iter().skip(1).any(|&idx| {
        let p = &paths[idx];
        if p.words.len() < 2 {
            return false;
        }
        let Some(last) = p.words.last() else {
            return false;
        };
        last.from_dictionary
            && !last.surface.is_empty()
            && last.surface.chars().all(is_hiragana_char)
            && period_vs_eos_gap(view, last.right, period_left)
                <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
    });

    has_competing_predicate.then_some(period_left)
}

/// Checks whether `cand` shares exact segment count and per-segment reading
/// boundaries with `base` and differs on strictly one segment, returning
/// `(seg_idx, cand_segment_surface)`.
fn single_segment_diff(base: &SentencePath, cand: &SentencePath) -> Option<(usize, String)> {
    if base.segments.len() != cand.segments.len() || base.segments.len() < 2 {
        return None;
    }
    let mut diff: Option<(usize, String)> = None;
    for (seg_idx, (b_range, c_range)) in base.segments.iter().zip(cand.segments.iter()).enumerate()
    {
        let b_words = base.words.get(b_range.clone())?;
        let c_words = cand.words.get(c_range.clone())?;
        let b_read: String = b_words.iter().map(|w| w.reading.as_str()).collect();
        let c_read: String = c_words.iter().map(|w| w.reading.as_str()).collect();
        if b_read != c_read {
            return None;
        }
        let b_surf: String = b_words.iter().map(|w| w.surface.as_str()).collect();
        let c_surf: String = c_words.iter().map(|w| w.surface.as_str()).collect();
        if b_surf != c_surf {
            if diff.is_some() {
                return None;
            }
            diff = Some((seg_idx, c_surf));
        }
    }
    diff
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

/// Applies local LM log-likelihood penalties (with Bayesian same-POS heteronym
/// reading-prior correction) to the top [`LM_RERANK_TOP_K`] base-ranked
/// whole-sentence paths, floors unscored paths outside top-K above the best
/// scored top-K path, and performs zero-extra-latency first-order
/// recombination over non-overlapping improving single-segment neighbors
/// already present inside top-K when their combined gain beats every flat
/// top-K whole-sentence path.
pub(super) fn apply_lm_rerank_factorized(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    if paths.len() <= 1 || base_costs.len() != paths.len() {
        return (LmRerankOutcome::Skipped, None);
    }
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&idx| (base_costs[idx], idx));
    let k = order.len().min(LM_RERANK_TOP_K);
    let top_k = &order[..k];
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let mut orig_base_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();

    let virtual_period = unpunctuated_clause_final_period_id(view, paths, top_k);
    let scoring_surfaces: Vec<String> = if virtual_period.is_some() {
        owned_surfaces.iter().map(|s| format!("{s}。")).collect()
    } else {
        Vec::new()
    };
    let surface_refs: Vec<&str> = if virtual_period.is_some() {
        scoring_surfaces.iter().map(String::as_str).collect()
    } else {
        owned_surfaces.iter().map(String::as_str).collect()
    };
    let (scores, alpha) = match left_context {
        Some(ctx) if !ctx.is_empty() => (
            reranker.score_candidates_with_context(ctx, &surface_refs, LM_RERANK_BUDGET_MS),
            LM_CTX_RERANK_ALPHA,
        ),
        _ => (
            reranker.score_candidates(&surface_refs, LM_RERANK_BUDGET_MS),
            LM_RERANK_ALPHA,
        ),
    };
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

    let mut adjusted_scores: Vec<f64> = top_k
        .iter()
        .zip(scores.iter())
        .map(|(&idx, &score)| {
            f64::from(score)
                + LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior(view, &paths[idx])
        })
        .collect();
    let base_adjusted = adjusted_scores[0];
    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        if splits_kana_word_into_secondary_heteronym(view, base_path, &paths[idx]) {
            adjusted_scores[rank] = adjusted_scores[rank].min(base_adjusted);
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
    let floor = best_topk.saturating_add(1);
    for (j, cost) in base_costs.iter_mut().enumerate() {
        if scored_by_path[j].is_none() {
            *cost = (*cost).max(floor);
        }
    }

    if !enable_recombination {
        return (
            LmRerankOutcome::Scored {
                scores: scored_by_path,
                virtual_period,
            },
            None,
        );
    }

    // Zero-cost first-order factorized recombination across non-overlapping
    // single-segment neighbors already present inside `top_k`.
    let mut best_edit_by_seg: HashMap<usize, (i64, String)> = HashMap::new();
    let p0_orig_cost = orig_base_costs[0];

    for rank in 1..k {
        if let Some((seg_idx, alt_surf)) = single_segment_diff(base_path, &paths[top_k[rank]]) {
            let delta_cost = orig_base_costs[rank].saturating_sub(p0_orig_cost);
            let delta_lm = adjusted_scores[rank] - base_adjusted;
            let net_delta = delta_cost.saturating_sub((delta_lm * alpha).round() as i64);
            if net_delta < 0 {
                let replace = best_edit_by_seg
                    .get(&seg_idx)
                    .is_none_or(|&(prev, _)| net_delta < prev);
                if replace {
                    best_edit_by_seg.insert(seg_idx, (net_delta, alt_surf));
                }
            }
        }
    }

    let factorized = if best_edit_by_seg.len() >= 2 {
        let best_normal_gain = orig_base_costs[best_normal_rank]
            .saturating_sub(p0_orig_cost)
            .saturating_sub(
                ((adjusted_scores[best_normal_rank] - base_adjusted) * alpha).round() as i64,
            );
        let recomb_gain: i64 = best_edit_by_seg
            .values()
            .fold(0i64, |acc, &(d, _)| acc.saturating_add(d));
        if recomb_gain < best_normal_gain {
            let mut recombined_surface = String::new();
            for (seg_idx, range) in base_path.segments.iter().enumerate() {
                if let Some((_, alt_surf)) = best_edit_by_seg.get(&seg_idx) {
                    recombined_surface.push_str(alt_surf);
                } else if let Some(words) = base_path.words.get(range.clone()) {
                    for w in words {
                        recombined_surface.push_str(&w.surface);
                    }
                }
            }
            if owned_surfaces.iter().any(|s| s == &recombined_surface) {
                None
            } else {
                let mut replacements: Vec<(usize, String)> = best_edit_by_seg
                    .into_iter()
                    .map(|(seg_idx, (_, surf))| (seg_idx, surf))
                    .collect();
                replacements.sort_by_key(|&(seg_idx, _)| seg_idx);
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
        },
        factorized,
    )
}
