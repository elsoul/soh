//! Diverse causal-prefix-tree-budgeted LM shortlist construction (`Pass 1`).

use std::collections::{HashMap, HashSet};

use crate::candidate::SentencePath;
use crate::dict::View;

use super::priors::{
    compute_tapered_effective_base_cost, corrupts_interior_particle_to_content_word,
    extract_disjoint_word_span_edits, is_auxiliary_kanji_inflation, is_ord_num_compound_split,
    is_syntactic_compound_decomposition, should_clamp_to_base_score_with_context,
    shreds_kanji_compound_with_context, ReadingSpan, TaperCandInput, TaperRefPath, WordPriorCache,
};
use super::scoring_ctx::is_kanji_char;
use super::LM_RERANK_TOP_K;

/// Maximum candidates admitted into the diverse prefix-tree-budgeted LM shortlist:
/// `13` on 1–2 segment phrases, `24` on 3–4 segment clauses, `32` on 5+ segment
/// clauses with `eff_chars <= 20`, and `40` on 5+ segment paragraphs with `eff_chars > 20`.
const MAX_DIVERSE_SHORTLIST_K_PARAGRAPH: usize = 40;
const MAX_DIVERSE_SHORTLIST_K_LONG: usize = 32;
const MAX_DIVERSE_SHORTLIST_K: usize = 24;
const MAX_DIVERSE_SHORTLIST_K_SHORT: usize = 13;

/// Base character budget floor for extra causal prefix-tree candidates beyond
/// [`LM_RERANK_TOP_K`].
const MAX_SHORTLIST_TREE_CHARS: usize = 720;

const DIVERSE_PASS1_MAX_COST_GAP: i64 = 5_000;
const DIVERSE_EXTRA_SLOT_MAX_COST_GAP: i64 = 5_200;

fn marginal_tree_chars(admitted: &[Vec<char>], cand_chars: &[char]) -> usize {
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
pub(super) fn segment_reading_byte_ranges(
    segments: &[std::ops::Range<usize>],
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

pub(super) fn compute_shortlist_sort_costs(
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

pub(super) struct ShortlistSelectArgs<'a> {
    pub(super) paths: &'a [SentencePath],
    pub(super) raw_base_costs: &'a [i64],
    pub(super) base_costs: &'a [i64],
    pub(super) order: &'a [usize],
    pub(super) enable_diversity: bool,
    pub(super) bias_priority: &'a [usize],
    pub(super) left_context: Option<&'a str>,
}

pub(super) fn select_diverse_lm_shortlist(
    view: View<'_>,
    args: ShortlistSelectArgs<'_>,
) -> Vec<usize> {
    let ShortlistSelectArgs {
        paths,
        raw_base_costs,
        base_costs,
        order,
        enable_diversity,
        bias_priority,
        left_context,
    } = args;
    if !enable_diversity || order.len() <= LM_RERANK_TOP_K {
        return order[..order.len().min(LM_RERANK_TOP_K)].to_vec();
    }
    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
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

    type SpanEdit = (ReadingSpan, String);
    type RankedCandEdits = (usize, Vec<SpanEdit>, bool, bool);

    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, &base_words);
    let base_char_count: usize = base_path
        .words
        .iter()
        .map(|w| w.reading.chars().count())
        .sum();
    let p0_full_surf = base_path.surface();
    let is_valid_decomp = |cp: &SentencePath| -> bool {
        is_ord_num_compound_split(base_path, cp, active_ctx)
            || (((base_path.segments.len() >= 3 && base_char_count >= 21)
                || (active_ctx.is_some_and(|c| c.chars().count() >= 15) && base_char_count >= 5))
                && cp.words.len() != base_path.words.len()
                && !shreds_kanji_compound_with_context(view, base_path, cp, active_ctx))
    };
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
                            && w.surface.chars().all(crate::text::is_katakana))
                })
                .count();
            let is_clean_lexical = !is_aux_only
                && edits.len() == 1
                && cand_non_dict <= base_non_dict_words
                && ((cp.words.len() == base_path.words.len()
                    && base_word_span_set.contains(&edits[0].0))
                    || merges_words
                    || is_syntactic_compound_decomposition(view, base_path, cp)
                    || is_valid_decomp(cp)
                    || active_ctx.is_some_and(|ctx| {
                        cp.words.iter().any(|w| {
                            w.from_dictionary
                                && w.surface.chars().count() >= 2
                                && w.surface.chars().all(is_kanji_char)
                                && !p0_full_surf.contains(&w.surface)
                                && ctx.contains(&w.surface)
                        })
                    }));
            (idx, edits, is_aux_only, is_clean_lexical)
        })
        .collect();

    let mut available_intra_seg_single_edits: HashSet<(ReadingSpan, String)> = HashSet::new();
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

    let left_ctx_chars = active_ctx.map_or(0, |c| c.chars().count());
    let eff_chars = base_char_count.saturating_add(left_ctx_chars.div_ceil(2));
    let mut selected: Vec<usize> = Vec::with_capacity(MAX_DIVERSE_SHORTLIST_K_PARAGRAPH);
    selected.push(base_idx);
    let mut admitted_flag = vec![false; paths.len()];
    admitted_flag[base_idx] = true;
    let mut admitted_chars: Vec<Vec<char>> = vec![base_path.surface().chars().collect()];
    let base_char_len = admitted_chars[0].len();
    let max_k = if base_path.segments.len() >= 5 && eff_chars > 20 {
        MAX_DIVERSE_SHORTLIST_K_PARAGRAPH
    } else if base_path.segments.len() >= 5
        || (base_path.segments.len() >= 3 && eff_chars > 20 && left_ctx_chars >= 12)
    {
        MAX_DIVERSE_SHORTLIST_K_LONG
    } else if base_path.segments.len() >= 3 {
        MAX_DIVERSE_SHORTLIST_K
    } else if left_ctx_chars >= 12 && eff_chars > 20 {
        20
    } else {
        MAX_DIVERSE_SHORTLIST_K_SHORT
    };
    let max_per_span = if base_path.segments.len() >= 5 && eff_chars > 20 {
        6
    } else if eff_chars > 20 && left_ctx_chars >= 12 {
        5
    } else {
        4
    };
    let max_tree_chars = MAX_SHORTLIST_TREE_CHARS.max(base_char_len.saturating_mul(max_k * 3 / 4));
    let mut tree_chars = base_char_len;
    let mut span_counts: HashMap<ReadingSpan, usize> = HashMap::new();
    let mut decomp_span_counts: HashMap<ReadingSpan, usize> = HashMap::new();
    let mut covered_edits: HashSet<(ReadingSpan, String)> = HashSet::new();
    let is_multi_seg_span_decomp = |idx: usize, edits: &[(ReadingSpan, String)]| -> bool {
        edits.len() == 1
            && (is_syntactic_compound_decomposition(view, base_path, &paths[idx])
                || is_valid_decomp(&paths[idx]))
    };

    let admit = |idx: usize,
                 edits: &[(ReadingSpan, String)],
                 selected: &mut Vec<usize>,
                 admitted_flag: &mut [bool],
                 admitted_chars: &mut Vec<Vec<char>>,
                 tree_chars: &mut usize,
                 span_counts: &mut HashMap<ReadingSpan, usize>,
                 decomp_span_counts: &mut HashMap<ReadingSpan, usize>,
                 covered_edits: &mut HashSet<(ReadingSpan, String)>| {
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(admitted_chars, &c_chars);
        selected.push(idx);
        admitted_flag[idx] = true;
        *tree_chars += added;
        admitted_chars.push(c_chars);
        if edits.len() == 1 {
            let (e_start, e_end) = edits[0].0;
            *span_counts.entry((e_start, e_end)).or_insert(0) += 1;
            if is_multi_seg_span_decomp(idx, edits) {
                *decomp_span_counts.entry((e_start, e_end)).or_insert(0) += 1;
            }
            if e_start < e_end
                && seg_byte_ranges.iter().any(|&(s_start, s_end)| {
                    s_start <= e_start && e_end <= s_end && s_start < s_end
                })
            {
                covered_edits.insert(edits[0].clone());
            }
        }
    };

    for &b_idx in bias_priority {
        if b_idx < paths.len() && !admitted_flag[b_idx] && selected.len() < max_k {
            if let Some((_, edits, _, _)) = cand_edits.iter().find(|&&(i, _, _, _)| i == b_idx) {
                admit(
                    b_idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    for &(idx, ref edits, is_aux_only, _) in &cand_edits {
        if selected.len() >= LM_RERANK_TOP_K {
            break;
        }
        if admitted_flag[idx] || is_aux_only {
            continue;
        }
        if edits.len() >= 2
            && edits
                .iter()
                .all(|e| covered_edits.contains(e) || available_intra_seg_single_edits.contains(e))
        {
            continue;
        }
        admit(
            idx,
            edits,
            &mut selected,
            &mut admitted_flag,
            &mut admitted_chars,
            &mut tree_chars,
            &mut span_counts,
            &mut decomp_span_counts,
            &mut covered_edits,
        );
    }

    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx] || is_aux_only || !is_clean_lexical || selected.len() >= max_k {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if raw_gap > 5_800 && !is_multi_seg_span_decomp(idx, edits) {
            continue;
        }
        if base_costs[idx].saturating_sub(base_cost) > DIVERSE_PASS1_MAX_COST_GAP {
            break;
        }
        let need_ord_decomp = is_ord_num_compound_split(base_path, &paths[idx], active_ctx)
            && decomp_span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0;
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0 || need_ord_decomp {
            let c_chars: Vec<char> = paths[idx].surface().chars().collect();
            let added = marginal_tree_chars(&admitted_chars, &c_chars);
            if selected.len() < LM_RERANK_TOP_K || tree_chars + added <= max_tree_chars {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    let close_homophone_cap = max_per_span.min(5);
    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx] || is_aux_only || !is_clean_lexical || selected.len() >= max_k {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if raw_gap > 2_800 {
            continue;
        }
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) >= close_homophone_cap {
            continue;
        }
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&admitted_chars, &c_chars);
        if selected.len() < LM_RERANK_TOP_K || tree_chars + added <= max_tree_chars {
            admit(
                idx,
                edits,
                &mut selected,
                &mut admitted_flag,
                &mut admitted_chars,
                &mut tree_chars,
                &mut span_counts,
                &mut decomp_span_counts,
                &mut covered_edits,
            );
        }
    }

    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx]
            || is_aux_only
            || is_clean_lexical
            || edits.len() != 1
            || selected.len() >= max_k
        {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if raw_gap > 4_200 {
            continue;
        }
        if base_costs[idx].saturating_sub(base_cost) > DIVERSE_PASS1_MAX_COST_GAP {
            break;
        }
        let need_ord_decomp = is_ord_num_compound_split(base_path, &paths[idx], active_ctx)
            && decomp_span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0;
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0 || need_ord_decomp {
            let c_chars: Vec<char> = paths[idx].surface().chars().collect();
            let added = marginal_tree_chars(&admitted_chars, &c_chars);
            if selected.len() < LM_RERANK_TOP_K || tree_chars + added <= max_tree_chars {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx] || selected.len() >= max_k || edits.len() != 1 {
            continue;
        }
        if is_aux_only && selected.len() >= LM_RERANK_TOP_K {
            continue;
        }
        let decomp_ok = is_multi_seg_span_decomp(idx, edits)
            && decomp_span_counts.get(&edits[0].0).copied().unwrap_or(0) < 2;
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) >= max_per_span && !decomp_ok {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        let max_raw = if decomp_ok {
            6_800
        } else if is_clean_lexical {
            5_800
        } else {
            4_400
        };
        let gap = base_costs[idx].saturating_sub(base_cost);
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&admitted_chars, &c_chars);
        let allow = if selected.len() < LM_RERANK_TOP_K {
            true
        } else {
            raw_gap <= max_raw
                && gap <= DIVERSE_EXTRA_SLOT_MAX_COST_GAP
                && tree_chars + added <= max_tree_chars
        };
        if allow {
            admit(
                idx,
                edits,
                &mut selected,
                &mut admitted_flag,
                &mut admitted_chars,
                &mut tree_chars,
                &mut span_counts,
                &mut decomp_span_counts,
                &mut covered_edits,
            );
        }
    }

    for &(idx, ref edits, is_aux_only, _) in &cand_edits {
        if admitted_flag[idx] || selected.len() >= max_k || edits.len() == 1 {
            continue;
        }
        if is_aux_only && selected.len() >= LM_RERANK_TOP_K {
            continue;
        }
        if edits.len() >= 2 && edits.iter().all(|e| covered_edits.contains(e)) {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        let gap = base_costs[idx].saturating_sub(base_cost);
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&admitted_chars, &c_chars);
        let allow = if selected.len() < LM_RERANK_TOP_K {
            true
        } else {
            raw_gap <= 5_200
                && gap <= DIVERSE_EXTRA_SLOT_MAX_COST_GAP
                && tree_chars + added <= max_tree_chars
        };
        if allow {
            admit(
                idx,
                edits,
                &mut selected,
                &mut admitted_flag,
                &mut admitted_chars,
                &mut tree_chars,
                &mut span_counts,
                &mut decomp_span_counts,
                &mut covered_edits,
            );
        }
    }

    if selected.len() < max_k {
        let pass2c_max_raw_gap = if base_path.segments.len() >= 5 || left_ctx_chars >= 15 {
            4_800
        } else {
            3_000
        };
        let pass2c_span_cap = if left_ctx_chars >= 15 && base_path.segments.len() <= 2 {
            10
        } else {
            9
        };
        for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
            if admitted_flag[idx]
                || is_aux_only
                || !is_clean_lexical
                || selected.len() >= max_k
                || edits.len() != 1
            {
                continue;
            }
            if span_counts.get(&edits[0].0).copied().unwrap_or(0) >= pass2c_span_cap {
                continue;
            }
            let raw_gap = raw_base_costs
                .get(idx)
                .copied()
                .unwrap_or(base_costs[idx])
                .saturating_sub(raw_base_cost);
            let c_chars: Vec<char> = paths[idx].surface().chars().collect();
            let added = marginal_tree_chars(&admitted_chars, &c_chars);
            if raw_gap <= pass2c_max_raw_gap && tree_chars + added <= max_tree_chars {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    if selected.len() < LM_RERANK_TOP_K {
        for &(idx, ref edits, _, _) in &cand_edits {
            if selected.len() >= LM_RERANK_TOP_K {
                break;
            }
            if !admitted_flag[idx] {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    selected[1..].sort_by_key(|&idx| (base_costs[idx], idx));
    selected
}
