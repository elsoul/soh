//! Offline decoder-matched shortlist inspection (`Engine::inspect_lm_shortlist`)
//! for distillation training data mining (`mine-nbest --v040-shortlist`).

use crate::candidate::SentencePath;
use crate::dict::View;

use crate::engine::priors::{
    apply_clause_final_eos_gap, ReadingSpan, TaperRefPath, WordPriorCache, LM_HETERONYM_PRIOR_GAMMA,
};
use crate::engine::scoring_ctx::{effective_lm_alpha, unpunctuated_clause_final_period_id};
use crate::engine::shortlist::{
    compute_shortlist_sort_costs, select_diverse_lm_shortlist, ShortlistSelectArgs,
};
use crate::engine::taper::{
    compute_tapered_effective_base_cost, extract_disjoint_word_span_edits,
    should_clamp_to_base_score_with_context, TaperCandInput,
};

/// Exact production shortlist candidate metadata exposed for offline
/// decoder-matched distillation mining (`mine-nbest --v040-shortlist`).
#[derive(Clone, Debug, PartialEq)]
pub struct InspectedShortlistCandidate {
    /// Emitted candidate surface (without virtual period).
    pub surface: String,
    /// Exact surface passed to [`crate::candidate::SentenceReranker`] (includes
    /// trailing `。` when unpunctuated clause-final virtual-period disambiguation fires).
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
    /// Exact reading string passed to [`crate::candidate::SentenceReranker::score_candidates_with_reading`].
    pub scoring_reading: String,
    /// Active production interpolation scale (`LM_RERANK_ALPHA` or `LM_CTX_RERANK_ALPHA`).
    pub alpha: f64,
    /// True when unpunctuated clause-final virtual-period disambiguation fired.
    pub virtual_period: bool,
    /// Ordered shortlist candidates (`index 0` is `P_0`).
    pub candidates: Vec<InspectedShortlistCandidate>,
}

/// Builds an exact production [`InspectedShortlist`] snapshot matching
/// [`super::apply_lm_rerank_factorized_with_bias`] without invoking an LM.
pub(in crate::engine) fn build_inspected_shortlist(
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

    let topk_refs: Vec<&SentencePath> = top_k.iter().map(|&idx| &paths[idx]).collect();
    apply_clause_final_eos_gap(
        view,
        base_path,
        eff_costs[0],
        &topk_refs,
        &topk_refs,
        &mut eff_costs,
        virtual_period,
        left_context,
    );

    let base_ref = TaperRefPath::new(view, base_path, left_context, &mut prior_cache);
    let mut priors: Vec<f64> = Vec::with_capacity(top_k.len());
    priors.push(base_ref.prior);
    for &idx in &top_k[1..] {
        priors.push(prior_cache.path_prior_relative_to(view, base_path, &paths[idx], left_context));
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
