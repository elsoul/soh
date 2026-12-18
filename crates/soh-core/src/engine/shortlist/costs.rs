//! Prefix-tree marginal character accounting, tapered shortlist pre-sorting,
//! and per-candidate span-edit classification for `Pass 1` shortlist selection.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use crate::candidate::SentencePath;
use crate::dict::View;
use crate::text::{is_kanji, is_katakana};

use crate::engine::priors::{
    corrupts_interior_particle_to_content_word, is_auxiliary_kanji_inflation, ReadingSpan,
    TaperRefPath, WordPriorCache,
};
use crate::engine::taper::{
    compute_tapered_effective_base_cost, extract_disjoint_word_span_edits,
    is_ord_num_compound_split, is_syntactic_compound_decomposition,
    should_clamp_to_base_score_with_context, shreds_kanji_compound_with_context, TaperCandInput,
};
use crate::engine::LM_RERANK_TOP_K;

pub(super) type SpanEdit = (ReadingSpan, String);
pub(super) type RankedCandEdits = (usize, Vec<SpanEdit>, bool, bool);

pub(super) struct PreparedShortlistEdits {
    pub(super) seg_byte_ranges: Vec<(usize, usize)>,
    pub(super) base_char_count: usize,
    pub(super) cand_edits: Vec<RankedCandEdits>,
    pub(super) available_intra_seg_single_edits: HashSet<SpanEdit>,
}

pub(super) fn marginal_tree_chars(admitted: &[Vec<char>], cand_chars: &[char]) -> usize {
    let mut best_lcp = 0usize;
    for prev in admitted {
        let lcp = prev
            .iter()
            .zip(cand_chars.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp > best_lcp {
            best_lcp = lcp;
        }
    }
    cand_chars.len().saturating_sub(best_lcp).max(1)
}

/// Maps each segment's word-index range on `base_path` to its reading byte span.
pub(in crate::engine) fn segment_reading_byte_ranges(
    segments: &[Range<usize>],
    base_words: &[(ReadingSpan, &str, &str)],
) -> Vec<(usize, usize)> {
    segments
        .iter()
        .map(|seg_w_range| {
            if seg_w_range.start < seg_w_range.end && seg_w_range.end <= base_words.len() {
                (
                    base_words[seg_w_range.start].0 .0,
                    base_words[seg_w_range.end - 1].0 .1,
                )
            } else {
                (0, 0)
            }
        })
        .collect()
}

pub(in crate::engine) fn compute_shortlist_sort_costs(
    view: View<'_>,
    paths: &[SentencePath],
    base_costs: &[i64],
    left_context: Option<&str>,
    enable_recombination: bool,
    prior_cache: &mut WordPriorCache,
) -> Vec<i64> {
    if !enable_recombination || paths.len() <= LM_RERANK_TOP_K || base_costs.len() != paths.len() {
        return base_costs.to_vec();
    }
    let Some((p0_idx, &p0_cost)) = base_costs
        .iter()
        .enumerate()
        .min_by_key(|&(idx, &c)| (c, idx))
    else {
        return base_costs.to_vec();
    };
    let p0_path = &paths[p0_idx];
    let p0_char_count: usize = p0_path
        .words
        .iter()
        .map(|w| w.reading.chars().count())
        .sum();
    let left_ctx_chars = left_context
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map_or(0, |c| c.chars().count());
    let allow_ctx_short_sort = left_ctx_chars >= 12 && p0_char_count >= 4;
    if !allow_ctx_short_sort && (p0_path.segments.len() < 3 || p0_char_count < 21) {
        return base_costs.to_vec();
    }
    let p0_ref = TaperRefPath::new(view, p0_path, left_context, prior_cache);
    let mut sort_costs = base_costs.to_vec();
    for (idx, cp) in paths.iter().enumerate() {
        if idx == p0_idx
            || base_costs[idx] <= p0_cost
            || base_costs[idx].saturating_sub(p0_cost) > 7_500
            || should_clamp_to_base_score_with_context(view, p0_path, cp, left_context)
        {
            continue;
        }
        let prior = prior_cache.path_prior_relative_to(view, p0_path, cp, left_context);
        let edits = extract_disjoint_word_span_edits(&p0_ref.words, cp);
        let tapered = compute_tapered_effective_base_cost(
            view,
            &p0_ref,
            p0_cost,
            p0_path.words.len(),
            None,
            TaperCandInput {
                path: cp,
                eff_cost: base_costs[idx],
                prior,
                edits: &edits,
                splits_clamped: false,
            },
            left_context,
        );
        sort_costs[idx] = tapered.max(p0_cost.saturating_add(1));
    }
    sort_costs
}

pub(super) fn is_valid_shortlist_decomp(
    view: View<'_>,
    base_path: &SentencePath,
    cp: &SentencePath,
    active_ctx: Option<&str>,
    base_char_count: usize,
) -> bool {
    is_ord_num_compound_split(base_path, cp, active_ctx)
        || (((base_path.segments.len() >= 3 && base_char_count >= 21)
            || (active_ctx.is_some_and(|c| c.chars().count() >= 15) && base_char_count >= 5))
            && cp.words.len() != base_path.words.len()
            && !shreds_kanji_compound_with_context(view, base_path, cp, active_ctx))
}

pub(super) fn prepare_shortlist_candidate_edits(
    view: View<'_>,
    paths: &[SentencePath],
    raw_base_costs: &[i64],
    base_costs: &[i64],
    order: &[usize],
    active_ctx: Option<&str>,
) -> PreparedShortlistEdits {
    let base_idx = order[0];
    let base_path = &paths[base_idx];
    let base_cost = base_costs[base_idx];
    let raw_base_cost = raw_base_costs.get(base_idx).copied().unwrap_or(base_cost);
    let base_non_dict_words = base_path
        .words
        .iter()
        .filter(|w| !w.from_dictionary)
        .count();

    let mut base_words: Vec<((usize, usize), &str, &str)> =
        Vec::with_capacity(base_path.words.len());
    let mut base_word_span_set: HashSet<ReadingSpan> =
        HashSet::with_capacity(base_path.words.len());
    let mut base_reading = String::new();
    let mut b_pos = 0usize;
    for w in &base_path.words {
        let start = b_pos;
        b_pos += w.reading.len();
        base_reading.push_str(&w.reading);
        base_words.push(((start, b_pos), w.reading.as_str(), w.surface.as_str()));
        base_word_span_set.insert((start, b_pos));
    }

    let mut base_surface_by_span: HashMap<ReadingSpan, String> = HashMap::new();
    for i in 0..base_words.len() {
        let mut s = String::new();
        let start = base_words[i].0 .0;
        for item in &base_words[i..(i + 3).min(base_words.len())] {
            s.push_str(item.2);
            base_surface_by_span.insert((start, item.0 .1), s.clone());
        }
    }

    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, &base_words);
    let base_char_count: usize = base_path
        .words
        .iter()
        .map(|w| w.reading.chars().count())
        .sum();
    let p0_full_surf = base_path.surface();

    let cand_edits: Vec<RankedCandEdits> = order[1..]
        .iter()
        .map(|&idx| {
            let cp = &paths[idx];
            let edits = extract_disjoint_word_span_edits(&base_words, cp);
            let is_particle_corrupt =
                corrupts_interior_particle_to_content_word(view, base_path, cp);
            let is_aux_only = is_particle_corrupt
                || (edits.len() == 1 && {
                    let (span, ref c_surf) = edits[0];
                    let r_slice = base_reading.get(span.0..span.1).unwrap_or("");
                    let b_surf = base_surface_by_span.get(&span).map_or("", String::as_str);
                    is_auxiliary_kanji_inflation(r_slice, b_surf, c_surf)
                });
            let merges_words = cp.words.len() < base_path.words.len();
            let cand_non_dict = cp
                .words
                .iter()
                .filter(|w| {
                    !w.from_dictionary
                        && !(merges_words
                            && w.surface.chars().count() >= 3
                            && w.surface.chars().all(is_katakana))
                })
                .count();
            let is_clean_lexical = !is_aux_only
                && edits.len() == 1
                && cand_non_dict <= base_non_dict_words
                && ((cp.words.len() == base_path.words.len()
                    && base_word_span_set.contains(&edits[0].0))
                    || merges_words
                    || is_syntactic_compound_decomposition(view, base_path, cp)
                    || is_valid_shortlist_decomp(view, base_path, cp, active_ctx, base_char_count)
                    || active_ctx.is_some_and(|ctx| {
                        cp.words.iter().any(|w| {
                            w.from_dictionary
                                && w.surface.chars().count() >= 2
                                && w.surface.chars().all(is_kanji)
                                && !p0_full_surf.contains(&w.surface)
                                && ctx.contains(&w.surface)
                        })
                    }));
            (idx, edits, is_aux_only, is_clean_lexical)
        })
        .collect();

    let mut available_intra_seg_single_edits: HashSet<SpanEdit> = HashSet::new();
    for &(idx, ref edits, is_aux_only, _) in &cand_edits {
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if !is_aux_only && edits.len() == 1 && raw_gap <= 5_800 {
            let (e_start, e_end) = edits[0].0;
            if e_start < e_end
                && seg_byte_ranges.iter().any(|&(s_start, s_end)| {
                    s_start <= e_start && e_end <= s_end && s_start < s_end
                })
            {
                available_intra_seg_single_edits.insert(edits[0].clone());
            }
        }
    }

    PreparedShortlistEdits {
        seg_byte_ranges,
        base_char_count,
        cand_edits,
        available_intra_seg_single_edits,
    }
}
