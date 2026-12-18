//! Diverse causal-prefix-tree-budgeted LM shortlist construction (`Pass 1`).

mod costs;

pub(in crate::engine) use costs::{compute_shortlist_sort_costs, segment_reading_byte_ranges};

use std::collections::{HashMap, HashSet};

use crate::candidate::SentencePath;
use crate::dict::View;

use self::costs::{
    is_valid_shortlist_decomp, marginal_tree_chars, prepare_shortlist_candidate_edits, SpanEdit,
};
use crate::engine::priors::ReadingSpan;
use crate::engine::taper::{is_ord_num_compound_split, is_syntactic_compound_decomposition};
use crate::engine::LM_RERANK_TOP_K;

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

pub(in crate::engine) struct ShortlistSelectArgs<'a> {
    pub(in crate::engine) paths: &'a [SentencePath],
    pub(in crate::engine) raw_base_costs: &'a [i64],
    pub(in crate::engine) base_costs: &'a [i64],
    pub(in crate::engine) order: &'a [usize],
    pub(in crate::engine) enable_diversity: bool,
    pub(in crate::engine) bias_priority: &'a [usize],
    pub(in crate::engine) left_context: Option<&'a str>,
}

struct ShortlistState {
    selected: Vec<usize>,
    admitted_flag: Vec<bool>,
    admitted_chars: Vec<Vec<char>>,
    tree_chars: usize,
    span_counts: HashMap<ReadingSpan, usize>,
    decomp_span_counts: HashMap<ReadingSpan, usize>,
    covered_edits: HashSet<SpanEdit>,
}

impl ShortlistState {
    fn new(paths_len: usize, base_idx: usize, base_surface: &str) -> Self {
        let mut selected = Vec::with_capacity(MAX_DIVERSE_SHORTLIST_K_PARAGRAPH);
        selected.push(base_idx);
        let mut admitted_flag = vec![false; paths_len];
        admitted_flag[base_idx] = true;
        let base_chars: Vec<char> = base_surface.chars().collect();
        let tree_chars = base_chars.len();
        Self {
            selected,
            admitted_flag,
            admitted_chars: vec![base_chars],
            tree_chars,
            span_counts: HashMap::new(),
            decomp_span_counts: HashMap::new(),
            covered_edits: HashSet::new(),
        }
    }

    fn marginal_chars(&self, surface: &str) -> usize {
        let c_chars: Vec<char> = surface.chars().collect();
        marginal_tree_chars(&self.admitted_chars, &c_chars)
    }

    fn admit(
        &mut self,
        paths: &[SentencePath],
        seg_byte_ranges: &[(usize, usize)],
        idx: usize,
        edits: &[SpanEdit],
        is_multi_seg_decomp: bool,
    ) {
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&self.admitted_chars, &c_chars);
        self.selected.push(idx);
        self.admitted_flag[idx] = true;
        self.tree_chars += added;
        self.admitted_chars.push(c_chars);
        if edits.len() == 1 {
            let (e_start, e_end) = edits[0].0;
            *self.span_counts.entry((e_start, e_end)).or_insert(0) += 1;
            if is_multi_seg_decomp {
                *self.decomp_span_counts.entry((e_start, e_end)).or_insert(0) += 1;
            }
            if e_start < e_end
                && seg_byte_ranges.iter().any(|&(s_start, s_end)| {
                    s_start <= e_start && e_end <= s_end && s_start < s_end
                })
            {
                self.covered_edits.insert(edits[0].clone());
            }
        }
    }
}

pub(in crate::engine) fn select_diverse_lm_shortlist(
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

    let prepared = prepare_shortlist_candidate_edits(
        view,
        paths,
        raw_base_costs,
        base_costs,
        order,
        active_ctx,
    );
    let seg_byte_ranges = &prepared.seg_byte_ranges;
    let base_char_count = prepared.base_char_count;
    let cand_edits = &prepared.cand_edits;
    let available_intra_seg_single_edits = &prepared.available_intra_seg_single_edits;

    let left_ctx_chars = active_ctx.map_or(0, |c| c.chars().count());
    let eff_chars = base_char_count.saturating_add(left_ctx_chars.div_ceil(2));
    let mut st = ShortlistState::new(paths.len(), base_idx, &base_path.surface());
    let base_char_len = st.tree_chars;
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
    let is_multi_seg_span_decomp = |idx: usize, edits: &[SpanEdit]| -> bool {
        edits.len() == 1
            && (is_syntactic_compound_decomposition(view, base_path, &paths[idx])
                || is_valid_shortlist_decomp(
                    view,
                    base_path,
                    &paths[idx],
                    active_ctx,
                    base_char_count,
                ))
    };
    let raw_gap_of = |idx: usize| -> i64 {
        raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost)
    };

    for &b_idx in bias_priority {
        if b_idx < paths.len() && !st.admitted_flag[b_idx] && st.selected.len() < max_k {
            if let Some((_, edits, _, _)) = cand_edits.iter().find(|&&(i, _, _, _)| i == b_idx) {
                let decomp = is_multi_seg_span_decomp(b_idx, edits);
                st.admit(paths, seg_byte_ranges, b_idx, edits, decomp);
            }
        }
    }

    for &(idx, ref edits, is_aux_only, _) in cand_edits {
        if st.selected.len() >= LM_RERANK_TOP_K {
            break;
        }
        if st.admitted_flag[idx] || is_aux_only {
            continue;
        }
        if edits.len() >= 2
            && edits.iter().all(|e| {
                st.covered_edits.contains(e) || available_intra_seg_single_edits.contains(e)
            })
        {
            continue;
        }
        let decomp = is_multi_seg_span_decomp(idx, edits);
        st.admit(paths, seg_byte_ranges, idx, edits, decomp);
    }

    for &(idx, ref edits, is_aux_only, is_clean_lexical) in cand_edits {
        if st.admitted_flag[idx] || is_aux_only || !is_clean_lexical || st.selected.len() >= max_k {
            continue;
        }
        let decomp = is_multi_seg_span_decomp(idx, edits);
        if raw_gap_of(idx) > 5_800 && !decomp {
            continue;
        }
        if base_costs[idx].saturating_sub(base_cost) > DIVERSE_PASS1_MAX_COST_GAP {
            break;
        }
        let need_ord_decomp = is_ord_num_compound_split(base_path, &paths[idx], active_ctx)
            && st.decomp_span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0;
        if st.span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0 || need_ord_decomp {
            let added = st.marginal_chars(&paths[idx].surface());
            if st.selected.len() < LM_RERANK_TOP_K || st.tree_chars + added <= max_tree_chars {
                st.admit(paths, seg_byte_ranges, idx, edits, decomp);
            }
        }
    }

    let close_homophone_cap = max_per_span.min(5);
    for &(idx, ref edits, is_aux_only, is_clean_lexical) in cand_edits {
        if st.admitted_flag[idx] || is_aux_only || !is_clean_lexical || st.selected.len() >= max_k {
            continue;
        }
        if raw_gap_of(idx) > 2_800
            || st.span_counts.get(&edits[0].0).copied().unwrap_or(0) >= close_homophone_cap
        {
            continue;
        }
        let added = st.marginal_chars(&paths[idx].surface());
        if st.selected.len() < LM_RERANK_TOP_K || st.tree_chars + added <= max_tree_chars {
            let decomp = is_multi_seg_span_decomp(idx, edits);
            st.admit(paths, seg_byte_ranges, idx, edits, decomp);
        }
    }

    for &(idx, ref edits, is_aux_only, is_clean_lexical) in cand_edits {
        if st.admitted_flag[idx]
            || is_aux_only
            || is_clean_lexical
            || edits.len() != 1
            || st.selected.len() >= max_k
        {
            continue;
        }
        if raw_gap_of(idx) > 4_200 {
            continue;
        }
        if base_costs[idx].saturating_sub(base_cost) > DIVERSE_PASS1_MAX_COST_GAP {
            break;
        }
        let need_ord_decomp = is_ord_num_compound_split(base_path, &paths[idx], active_ctx)
            && st.decomp_span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0;
        if st.span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0 || need_ord_decomp {
            let added = st.marginal_chars(&paths[idx].surface());
            if st.selected.len() < LM_RERANK_TOP_K || st.tree_chars + added <= max_tree_chars {
                let decomp = is_multi_seg_span_decomp(idx, edits);
                st.admit(paths, seg_byte_ranges, idx, edits, decomp);
            }
        }
    }

    for &(idx, ref edits, is_aux_only, is_clean_lexical) in cand_edits {
        if st.admitted_flag[idx] || st.selected.len() >= max_k || edits.len() != 1 {
            continue;
        }
        if is_aux_only && st.selected.len() >= LM_RERANK_TOP_K {
            continue;
        }
        let decomp = is_multi_seg_span_decomp(idx, edits);
        let decomp_ok = decomp && st.decomp_span_counts.get(&edits[0].0).copied().unwrap_or(0) < 2;
        if st.span_counts.get(&edits[0].0).copied().unwrap_or(0) >= max_per_span && !decomp_ok {
            continue;
        }
        let max_raw = if decomp_ok {
            6_800
        } else if is_clean_lexical {
            5_800
        } else {
            4_400
        };
        let gap = base_costs[idx].saturating_sub(base_cost);
        let added = st.marginal_chars(&paths[idx].surface());
        let allow = st.selected.len() < LM_RERANK_TOP_K
            || (raw_gap_of(idx) <= max_raw
                && gap <= DIVERSE_EXTRA_SLOT_MAX_COST_GAP
                && st.tree_chars + added <= max_tree_chars);
        if allow {
            st.admit(paths, seg_byte_ranges, idx, edits, decomp);
        }
    }

    for &(idx, ref edits, is_aux_only, _) in cand_edits {
        if st.admitted_flag[idx] || st.selected.len() >= max_k || edits.len() == 1 {
            continue;
        }
        if is_aux_only && st.selected.len() >= LM_RERANK_TOP_K {
            continue;
        }
        if edits.len() >= 2 && edits.iter().all(|e| st.covered_edits.contains(e)) {
            continue;
        }
        let gap = base_costs[idx].saturating_sub(base_cost);
        let added = st.marginal_chars(&paths[idx].surface());
        let allow = st.selected.len() < LM_RERANK_TOP_K
            || (raw_gap_of(idx) <= 5_200
                && gap <= DIVERSE_EXTRA_SLOT_MAX_COST_GAP
                && st.tree_chars + added <= max_tree_chars);
        if allow {
            let decomp = is_multi_seg_span_decomp(idx, edits);
            st.admit(paths, seg_byte_ranges, idx, edits, decomp);
        }
    }

    if st.selected.len() < max_k {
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
        for &(idx, ref edits, is_aux_only, is_clean_lexical) in cand_edits {
            if st.admitted_flag[idx]
                || is_aux_only
                || !is_clean_lexical
                || st.selected.len() >= max_k
                || edits.len() != 1
            {
                continue;
            }
            if st.span_counts.get(&edits[0].0).copied().unwrap_or(0) >= pass2c_span_cap {
                continue;
            }
            let added = st.marginal_chars(&paths[idx].surface());
            if raw_gap_of(idx) <= pass2c_max_raw_gap && st.tree_chars + added <= max_tree_chars {
                let decomp = is_multi_seg_span_decomp(idx, edits);
                st.admit(paths, seg_byte_ranges, idx, edits, decomp);
            }
        }
    }

    if st.selected.len() < LM_RERANK_TOP_K {
        for &(idx, ref edits, _, _) in cand_edits {
            if st.selected.len() >= LM_RERANK_TOP_K {
                break;
            }
            if !st.admitted_flag[idx] {
                let decomp = is_multi_seg_span_decomp(idx, edits);
                st.admit(paths, seg_byte_ranges, idx, edits, decomp);
            }
        }
    }

    st.selected[1..].sort_by_key(|&idx| (base_costs[idx], idx));
    st.selected
}
