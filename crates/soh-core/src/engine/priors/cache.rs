//! Cached path-level heteronym priors (`WordPriorCache`), `TaperRefPath`,
//! clause-final `<eos>` gap adjustment, and subset LM scoring helpers.

use std::borrow::Borrow;
use std::collections::HashMap;

use crate::candidate::{SentencePath, Word};
use crate::dict::ranking::{
    POS_ADJ, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL,
    POS_PROPER_NOUN, POS_SYMBOL, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED,
    POS_VERB_HOJO_POLITE,
};
use crate::dict::View;
use crate::text::{has_cjk_ideograph, is_hiragana_or_prolonged, single_kanji_of};

use super::counter::{
    compound_counter_hpd, ctx_hosts_suffix_word, follows_ordinal_dai,
    is_kanji_numeral_approx_compound, is_licensed_post_quantity_approximator,
    is_post_quantity_approx_word, resolve_left_context_suffix_host,
};
use super::heteronym::{
    has_sahen_subcat, subword_boundary_relative_log_prior, two_word_homograph_log_reading_prior,
    word_heteronym_log_reading_prior_in_slot,
};
use super::{ReadingSpan, LM_HETERONYM_PRIOR_GAMMA, MOZC_COST_SCALE};
use crate::engine::scoring_ctx::{
    lookup_period_left_id, period_vs_eos_gap, short_particle_bunsetsu_eos_gap,
    UNPUNCTUATED_NOUN_PERIOD_GAP_MIN, UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX,
};
use crate::engine::taper::should_clamp_to_base_score_with_context;
use crate::engine::veto::current_clause_left_context;

#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn apply_clause_final_eos_gap<M, T>(
    view: View<'_>,
    base_path: &SentencePath,
    base_cost: i64,
    min_ref_paths: &[M],
    target_paths: &[T],
    target_costs: &mut [i64],
    virtual_period: Option<u16>,
    left_context: Option<&str>,
) -> i64
where
    M: Borrow<SentencePath>,
    T: Borrow<SentencePath>,
{
    debug_assert_eq!(target_paths.len(), target_costs.len());
    let mut adj_base = base_cost;
    if let Some(period_left) = virtual_period {
        let tail_gap = |p: &SentencePath| {
            p.words
                .last()
                .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left))
        };
        let base_gap = tail_gap(base_path);
        let min_gap = min_ref_paths
            .iter()
            .map(|rp| tail_gap(rp.borrow()))
            .fold(base_gap, i64::min);
        adj_base = adj_base.saturating_add(base_gap.saturating_sub(min_gap).max(0));
        for (cost, p) in target_costs.iter_mut().zip(target_paths) {
            *cost = cost.saturating_add(tail_gap(p.borrow()).saturating_sub(min_gap).max(0));
        }
    } else if current_clause_left_context(left_context).is_none()
        || base_path
            .words
            .first()
            .is_some_and(|w| w.reading.chars().count() == 1)
    {
        let is_part = |cl: u8| matches!(cl, POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL);
        if let Some((pl, base_gap)) = short_particle_bunsetsu_eos_gap(view, base_path) {
            let ranking = view.ranking();
            for (cost, p) in target_costs.iter_mut().zip(target_paths) {
                let cg = p.borrow().words.last().map_or(base_gap, |w| {
                    if ranking
                        .as_ref()
                        .is_some_and(|r| is_part(r.pos_class(w.right)))
                    {
                        period_vs_eos_gap(view, w.right, pl)
                    } else {
                        0
                    }
                });
                *cost = cost.saturating_add(base_gap.saturating_sub(cg).max(0));
            }
        } else if let (true, [.., b_pre, b_last], Some(pl), Some(r)) = (
            base_path.segments.len() >= 2,
            base_path.words.as_slice(),
            lookup_period_left_id(view),
            view.ranking(),
        ) {
            let base_gap = period_vs_eos_gap(view, b_last.right, pl);
            let is_pred_stem = matches!(
                r.pos_class(b_pre.left),
                POS_VERB
                    | POS_VERB_HOJO
                    | POS_VERB_HOJO_CONTRACTED
                    | POS_VERB_HOJO_POLITE
                    | POS_ADJ
            );
            if b_last.from_dictionary
                && !b_last.surface.is_empty()
                && b_last.surface.chars().all(is_hiragana_or_prolonged)
                && !is_part(r.pos_class(b_last.right))
                && is_pred_stem
                && base_gap <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
            {
                let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
                for (cost, p) in target_costs.iter_mut().zip(target_paths) {
                    if let [.., cp, cl] = p.borrow().words.as_slice() {
                        let cg = period_vs_eos_gap(view, cl.right, pl);
                        if cl.from_dictionary
                            && single_kanji_of(&cl.surface).is_some()
                            && !active_ctx.is_some_and(|ctx| ctx.contains(&cl.surface))
                            && matches!(r.pos_class(cp.right), POS_NOMINAL | POS_PROPER_NOUN)
                            && cg >= UNPUNCTUATED_NOUN_PERIOD_GAP_MIN
                        {
                            *cost = cost.saturating_add(cg.saturating_sub(base_gap).max(0));
                        }
                    }
                }
            }
        }
    }
    adj_base
}

#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::engine) fn heteronym_log_reading_prior(view: View<'_>, path: &SentencePath) -> f64 {
    WordPriorCache::default().path_prior_with_context(view, path, None)
}

type WordPriorKey = (Box<str>, Box<str>, u16, u16, i32, u16, u8);

#[derive(Default)]
pub(in crate::engine) struct WordPriorCache {
    entries: HashMap<WordPriorKey, f64>,
}

impl WordPriorCache {
    #[inline]
    fn word_prior_in_slot(
        &mut self,
        view: View<'_>,
        word: &Word,
        slot_left: u16,
        is_word_zero: bool,
        is_seg_start: bool,
        is_ctx_hosted: bool,
    ) -> f64 {
        if !word.from_dictionary
            || word.surface == word.reading
            || !has_cjk_ideograph(&word.surface)
        {
            return 0.0;
        }
        let slot_bits =
            u8::from(is_word_zero) | (u8::from(is_seg_start) << 1) | (u8::from(is_ctx_hosted) << 2);
        let key: WordPriorKey = (
            word.reading.as_str().into(),
            word.surface.as_str().into(),
            word.left,
            word.right,
            word.cost,
            slot_left,
            slot_bits,
        );
        *self.entries.entry(key).or_insert_with(|| {
            word_heteronym_log_reading_prior_in_slot(
                view,
                word,
                slot_left,
                is_word_zero,
                is_seg_start,
                is_ctx_hosted,
            )
        })
    }

    #[inline]
    pub(in crate::engine) fn path_prior_with_context(
        &mut self,
        view: View<'_>,
        path: &SentencePath,
        left_context: Option<&str>,
    ) -> f64 {
        let (bos_right, unk_r, ranking) = (
            view.specials().bos_right,
            view.specials().unknown_kana.right,
            view.ranking(),
        );
        let ctx_host = resolve_left_context_suffix_host(view, left_context);
        let (mut sum, mut seg_cursor) = (0.0f64, 0usize);
        for (i, w) in path.words.iter().enumerate() {
            while seg_cursor < path.segments.len() && path.segments[seg_cursor].end <= i {
                seg_cursor += 1;
            }
            if is_licensed_post_quantity_approximator(view, &path.words, i, left_context) {
                continue;
            }
            let next_is_bare_content = path.words.get(i + 1).is_some_and(|nx| {
                let is_func = ranking.as_ref().is_some_and(|r| {
                    matches!(
                        r.pos_class(nx.left),
                        POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL | POS_AUX | POS_SYMBOL
                    )
                }) || (nx.surface == nx.reading
                    && ["の", "や", "か", "とか", "たり", "だり"].contains(&nx.surface.as_str()));
                !is_func
            });
            let post_dai = follows_ordinal_dai(&path.words, i, left_context);
            if is_kanji_numeral_approx_compound(w) && post_dai {
                sum -= 14_000.0 / MOZC_COST_SCALE;
                continue;
            }
            let unhosted_ord_counter = post_dai
                && next_is_bare_content
                && w.cost >= 3_400
                && ranking
                    .as_ref()
                    .is_some_and(|r| r.pos_class(w.right) == POS_OTHER);
            let is_ctx_hosted = !unhosted_ord_counter
                && i == 0
                && ctx_host.is_some_and(|h| ctx_hosts_suffix_word(view, h, w));
            let is_seg_start = i == 0
                || is_post_quantity_approx_word(w)
                || path
                    .segments
                    .get(seg_cursor)
                    .is_some_and(|seg| seg.start == i);
            let slot_left = ctx_host
                .filter(|_| is_ctx_hosted)
                .map(|h| h.0)
                .or_else(|| (i > 0).then(|| path.words[i - 1].right))
                .unwrap_or(bos_right);
            let wz = i == 0 || unhosted_ord_counter;
            sum += self.word_prior_in_slot(view, w, slot_left, wz, is_seg_start, is_ctx_hosted);
            if unhosted_ord_counter {
                sum -= (compound_counter_hpd(view, w).unwrap_or(0) as f64) / MOZC_COST_SCALE;
            }
        }
        for (j, pair) in path.words.windows(2).enumerate() {
            if !is_licensed_post_quantity_approximator(view, &path.words, j + 1, left_context) {
                sum += two_word_homograph_log_reading_prior(view, &pair[0], &pair[1]);
            }
            let unk_c = i64::from(view.connection(unk_r, pair[1].left));
            if j > 0
                && unk_c <= 1_500
                && pair[0].from_dictionary
                && pair[1].from_dictionary
                && (single_kanji_of(&pair[0].surface).is_some()
                    || pair[0].surface.chars().all(is_hiragana_or_prolonged))
                && !view.is_boundary(pair[0].right, pair[1].left)
                && ranking.as_ref().is_some_and(|r| {
                    !matches!(
                        r.pos_class(path.words[j - 1].right),
                        POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL
                    ) && matches!(r.pos_class(pair[0].left), POS_NOMINAL | POS_PROPER_NOUN)
                        && r.pos_class(pair[1].left) == POS_VERB
                })
            {
                let diff =
                    i64::from(view.connection(pair[0].right, pair[1].left)).saturating_sub(unk_c);
                if diff >= 2_000 && !has_sahen_subcat(view, &pair[0], &pair[1], unk_c) {
                    sum -= (2 * diff) as f64 / MOZC_COST_SCALE;
                }
            }
        }
        sum
    }

    #[inline]
    pub(in crate::engine) fn path_prior_relative_to(
        &mut self,
        view: View<'_>,
        base_path: &SentencePath,
        cand_path: &SentencePath,
        left_context: Option<&str>,
    ) -> f64 {
        self.path_prior_with_context(view, cand_path, left_context)
            + subword_boundary_relative_log_prior(view, base_path, cand_path, left_context)
    }
}

pub(in crate::engine) struct TaperRefPath<'a> {
    pub(in crate::engine) path: &'a SentencePath,
    pub(in crate::engine) reading: String,
    pub(in crate::engine) words: Vec<(ReadingSpan, &'a str, &'a str)>,
    pub(in crate::engine) prior: f64,
    pub(in crate::engine) non_dict_words: usize,
    pub(in crate::engine) kanji_words: usize,
}

impl<'a> TaperRefPath<'a> {
    pub(in crate::engine) fn new(
        view: View<'_>,
        path: &'a SentencePath,
        left_context: Option<&str>,
        prior_cache: &mut WordPriorCache,
    ) -> Self {
        let (mut words, mut reading, mut pos) =
            (Vec::with_capacity(path.words.len()), String::new(), 0);
        let (mut non_dict_words, mut kanji_words) = (0usize, 0usize);
        for w in &path.words {
            let st = pos;
            pos += w.reading.len();
            reading.push_str(&w.reading);
            words.push(((st, pos), w.reading.as_str(), w.surface.as_str()));
            non_dict_words += usize::from(!w.from_dictionary);
            kanji_words += usize::from(has_cjk_ideograph(&w.surface));
        }
        let prior = prior_cache.path_prior_with_context(view, path, left_context);
        Self {
            path,
            reading,
            words,
            prior,
            non_dict_words,
            kanji_words,
        }
    }
}

#[inline]
pub(in crate::engine) fn saturating_lm_penalty(diff: f64, alpha: f64) -> i64 {
    (diff.max(0.0) * alpha).round() as i64
}

#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn score_subset_with_lm(
    view: View<'_>,
    paths: &[SentencePath],
    base_costs: &[i64],
    subset_indices: &[usize],
    batch_indices: &[usize],
    batch_scores: &[f32],
    alpha: f64,
    left_context: Option<&str>,
) -> (usize, f64) {
    debug_assert!(!subset_indices.is_empty() && subset_indices.len() == batch_indices.len());
    let base_path = &paths[subset_indices[0]];
    let mut prior_cache = WordPriorCache::default();
    let mut adjusted: Vec<f64> = subset_indices
        .iter()
        .enumerate()
        .zip(batch_indices)
        .map(|((rank, &path_idx), &b_idx)| {
            let prior = if rank == 0 {
                prior_cache.path_prior_with_context(view, &paths[path_idx], left_context)
            } else {
                prior_cache.path_prior_relative_to(view, base_path, &paths[path_idx], left_context)
            };
            f64::from(batch_scores[b_idx]) + LM_HETERONYM_PRIOR_GAMMA * prior
        })
        .collect();
    let base_adj = adjusted[0];
    for (rank, &path_idx) in subset_indices.iter().enumerate().skip(1) {
        if should_clamp_to_base_score_with_context(view, base_path, &paths[path_idx], left_context)
        {
            adjusted[rank] = adjusted[rank].min(base_adj);
        }
    }
    let max_adj = adjusted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut best_rank, mut best_cost) = (0usize, i64::MAX);
    for (rank, (&path_idx, &adj)) in subset_indices.iter().zip(&adjusted).enumerate() {
        let eff = base_costs[path_idx].saturating_add(saturating_lm_penalty(max_adj - adj, alpha));
        if eff < best_cost {
            (best_cost, best_rank) = (eff, rank);
        }
    }
    (best_rank, adjusted[best_rank])
}
