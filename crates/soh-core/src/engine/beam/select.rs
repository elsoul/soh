//! Tapered base-cost ranking and bucket-diversified batch admission for
//! harvested Stage-4 beam candidates.

use std::collections::{HashMap, HashSet};

use crate::candidate::{SentencePath, SentenceRequest};
use crate::context::{
    base_right_transitions, segment_reading_spans, ConversionBias, CONTEXT_WORD_BONUS,
};

use super::FreshPoolItem;
use crate::engine::priors::{
    corrupts_interior_particle_to_content_word, is_auxiliary_kanji_inflation, TaperRefPath,
    WordPriorCache,
};
use crate::engine::splice::SplicedNodePath;
use crate::engine::taper::{
    compute_tapered_effective_base_cost, extract_disjoint_word_span_edits,
    should_clamp_to_base_score_with_context, TaperCandInput,
};
use crate::engine::Engine;

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn admit_beam_pool_candidates(
        &self,
        reading_text: &str,
        p0_path: &SentencePath,
        p0_pre_raw: i64,
        p0_ref: &TaperRefPath<'_>,
        anchor_base_path: &SentencePath,
        anchor_idx: usize,
        pre_lm_costs: &[i64],
        strict_splice: Option<&SplicedNodePath>,
        probe_center_path: &SentencePath,
        bias: Option<&ConversionBias>,
        lm_left_context: Option<&str>,
        has_left_ctx: bool,
        is_long_multi_clause: bool,
        is_long_5p_beam: bool,
        max_batch_k: usize,
        fresh_pool: &[FreshPoolItem],
        pool_lm_credits: &HashMap<String, i64>,
        prior_cache: &mut WordPriorCache,
        cands: &mut Vec<(SentencePath, Vec<u32>)>,
        batch_seen: &mut HashSet<String>,
    ) {
        let view = self.dictionary.view();
        let specials = *view.specials();
        let pool_paths: Vec<SentencePath> =
            fresh_pool.iter().map(|(p, _, _, _)| p.clone()).collect();
        let req = SentenceRequest {
            reading: reading_text,
            paths: &pool_paths,
        };
        let mut pool_costs = self.sentence_costs_with_left_context(&req, lm_left_context);
        if pool_costs.len() != pool_paths.len() {
            pool_costs = pool_paths.iter().map(|p| p.cost).collect();
        }
        let center_base_cost = strict_splice
            .map(|sp| sp.pre_cost)
            .or_else(|| pre_lm_costs.get(anchor_idx).copied())
            .unwrap_or(anchor_base_path.cost);
        let active_wc_bias = bias.filter(|b| b.has_ranking_bias());
        let center_spans = active_wc_bias
            .map(|_| segment_reading_spans(reading_text, probe_center_path))
            .unwrap_or_default();
        let center_transitions = active_wc_bias
            .map(|_| base_right_transitions(view, reading_text, probe_center_path))
            .unwrap_or_default();
        let mut eff_sort_costs = pool_costs;
        let mut exact_ctx_flags = vec![false; fresh_pool.len()];
        if let Some(ab) = active_wc_bias {
            for (i, pp) in pool_paths.iter().enumerate() {
                let is_exact_ctx = ab.path_introduces_exact_context_term(probe_center_path, pp);
                let is_sub_ctx =
                    !is_exact_ctx && ab.path_introduces_context_subterm(probe_center_path, pp);
                exact_ctx_flags[i] = is_exact_ctx || is_sub_ctx;
                let bd = ab.sentence_bonus_breakdown(
                    view,
                    reading_text,
                    probe_center_path,
                    pp,
                    &center_spans,
                    &center_transitions,
                );
                let bonus = if is_exact_ctx {
                    bd.total
                } else if is_sub_ctx {
                    bd.b2_passive.clamp(CONTEXT_WORD_BONUS, 2_500)
                } else {
                    bd.b2_passive.min(2_500)
                };
                eff_sort_costs[i] = eff_sort_costs[i].saturating_sub(bonus);
            }
        }
        let post_bonus_costs = eff_sort_costs.clone();
        let center_ref = TaperRefPath::new(view, probe_center_path, lm_left_context, prior_cache);
        let max_ref_words_sort = p0_path
            .words
            .len()
            .max(anchor_base_path.words.len())
            .max(probe_center_path.words.len());
        let center_eff_sort = {
            let c_splits = should_clamp_to_base_score_with_context(
                view,
                p0_path,
                probe_center_path,
                lm_left_context,
            );
            let c_edits = extract_disjoint_word_span_edits(&p0_ref.words, probe_center_path);
            compute_tapered_effective_base_cost(
                view,
                p0_ref,
                p0_pre_raw,
                max_ref_words_sort,
                None,
                TaperCandInput {
                    path: probe_center_path,
                    eff_cost: center_base_cost,
                    prior: center_ref.prior,
                    edits: &c_edits,
                    splits_clamped: c_splits,
                },
                lm_left_context,
            )
        };
        for (i, pp) in pool_paths.iter().enumerate() {
            let splits =
                should_clamp_to_base_score_with_context(view, p0_path, pp, lm_left_context)
                    || should_clamp_to_base_score_with_context(
                        view,
                        probe_center_path,
                        pp,
                        lm_left_context,
                    );
            let raw_delta_center = eff_sort_costs[i] - center_base_cost;
            let center_edits = extract_disjoint_word_span_edits(&center_ref.words, pp);
            if is_long_multi_clause && center_edits.len() == 1 && raw_delta_center <= 8_500 {
                let cand_from_center = center_eff_sort.saturating_add(raw_delta_center);
                if splits {
                    eff_sort_costs[i] = cand_from_center;
                } else {
                    let prior =
                        prior_cache.path_prior_relative_to(view, p0_path, pp, lm_left_context);
                    eff_sort_costs[i] = compute_tapered_effective_base_cost(
                        view,
                        &center_ref,
                        center_eff_sort,
                        max_ref_words_sort,
                        Some(probe_center_path),
                        TaperCandInput {
                            path: pp,
                            eff_cost: cand_from_center,
                            prior,
                            edits: &center_edits,
                            splits_clamped: false,
                        },
                        lm_left_context,
                    );
                }
            } else if !splits && eff_sort_costs[i].saturating_sub(p0_pre_raw) <= 8_500 {
                let prior = prior_cache.path_prior_relative_to(view, p0_path, pp, lm_left_context);
                let edits = extract_disjoint_word_span_edits(&p0_ref.words, pp);
                eff_sort_costs[i] = compute_tapered_effective_base_cost(
                    view,
                    p0_ref,
                    p0_pre_raw,
                    max_ref_words_sort,
                    Some(probe_center_path),
                    TaperCandInput {
                        path: pp,
                        eff_cost: eff_sort_costs[i],
                        prior,
                        edits: &edits,
                        splits_clamped: false,
                    },
                    lm_left_context,
                );
            }
        }
        let margin_cap = if specials.path_cost_margin > 0 {
            i64::from(specials.path_cost_margin)
        } else {
            7_000
        };
        let is_long_5p = is_long_5p_beam;
        let mut c_surf_by_span: HashMap<(usize, usize), String> = HashMap::new();
        if is_long_5p {
            for wi in 0..center_ref.words.len() {
                let mut s = String::new();
                let st = center_ref.words[wi].0 .0;
                for item in &center_ref.words[wi..(wi + 3).min(center_ref.words.len())] {
                    s.push_str(item.2);
                    c_surf_by_span.insert((st, item.0 .1), s.clone());
                }
            }
        }
        let is_aux_pool: Vec<bool> = if is_long_5p {
            fresh_pool
                .iter()
                .map(|(pp, _, _, _)| {
                    if corrupts_interior_particle_to_content_word(view, probe_center_path, pp) {
                        return true;
                    }
                    let eds = extract_disjoint_word_span_edits(&center_ref.words, pp);
                    eds.len() == 1 && {
                        let (sp_r, ref c_s) = eds[0];
                        let r_sl = center_ref.reading.get(sp_r.0..sp_r.1).unwrap_or("");
                        let b_s = c_surf_by_span.get(&sp_r).map_or("", String::as_str);
                        is_auxiliary_kanji_inflation(r_sl, b_s, c_s)
                    }
                })
                .collect()
        } else {
            vec![false; fresh_pool.len()]
        };
        let mut order: Vec<usize> = (0..fresh_pool.len())
            .filter(|&i| {
                let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                let eff_gap = eff_sort_costs[i].saturating_sub(center_eff_sort);
                let all_dict = fresh_pool[i].0.words.iter().all(|w| w.from_dictionary);
                let max_raw_gap = if exact_ctx_flags[i] {
                    9_500.min(margin_cap)
                } else if fresh_pool[i].3 && all_dict {
                    7_000.min(margin_cap)
                } else if is_long_5p && all_dict {
                    6_800.min(margin_cap)
                } else {
                    5_500.min(margin_cap)
                };
                let max_eff_gap = if exact_ctx_flags[i] || (fresh_pool[i].3 && all_dict) {
                    max_raw_gap
                } else {
                    5_500.min(margin_cap)
                };
                raw_gap <= max_raw_gap && eff_gap <= max_eff_gap
            })
            .collect();
        order.sort_by_key(|&i| {
            let lm_cred = pool_lm_credits
                .get(&fresh_pool[i].0.surface())
                .copied()
                .unwrap_or(0);
            (
                !exact_ctx_flags[i],
                is_aux_pool[i],
                eff_sort_costs[i].saturating_sub(lm_cred),
                !fresh_pool[i].3,
                i,
            )
        });
        if has_left_ctx {
            let mut bucket_counts: HashMap<usize, usize> = HashMap::new();
            for &i in &order {
                if cands.len() >= max_batch_k {
                    break;
                }
                let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                if is_aux_pool[i] || (raw_gap > 3_400 && !exact_ctx_flags[i]) {
                    continue;
                }
                let b_key = fresh_pool[i].2;
                if !bucket_counts.contains_key(&b_key)
                    && batch_seen.insert(fresh_pool[i].0.surface())
                {
                    bucket_counts.insert(b_key, 1);
                    cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                }
            }
            for &i in &order {
                if cands.len() >= max_batch_k {
                    break;
                }
                let raw_gap = post_bonus_costs[i].saturating_sub(center_base_cost);
                let all_dict = fresh_pool[i].0.words.iter().all(|w| w.from_dictionary);
                if is_aux_pool[i] || !all_dict || (raw_gap > 2_400 && !exact_ctx_flags[i]) {
                    continue;
                }
                let b_key = fresh_pool[i].2;
                let cnt = bucket_counts.get(&b_key).copied().unwrap_or(0);
                if cnt < 3 && batch_seen.insert(fresh_pool[i].0.surface()) {
                    bucket_counts.insert(b_key, cnt + 1);
                    cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                }
            }
            for &i in &order {
                if cands.len() >= max_batch_k {
                    break;
                }
                let b_key = fresh_pool[i].2;
                if !bucket_counts.contains_key(&b_key)
                    && batch_seen.insert(fresh_pool[i].0.surface())
                {
                    bucket_counts.insert(b_key, 1);
                    cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                }
            }
        } else {
            let mut used_k: HashSet<usize> = HashSet::new();
            for &i in &order {
                if cands.len() >= max_batch_k {
                    break;
                }
                if used_k.insert(fresh_pool[i].2) && batch_seen.insert(fresh_pool[i].0.surface()) {
                    cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                }
            }
        }
        if cands.len() < max_batch_k {
            for &i in &order {
                if cands.len() >= max_batch_k {
                    break;
                }
                let s = fresh_pool[i].0.surface();
                if batch_seen.insert(s) {
                    cands.push((fresh_pool[i].0.clone(), fresh_pool[i].1.clone()));
                }
            }
        }
    }
}
