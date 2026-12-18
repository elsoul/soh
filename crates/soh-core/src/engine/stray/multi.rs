//! Multi-slot (and bias-active) counterfactual Latin-slot stray-consonant
//! recovery pass (`Engine::try_recover_stray_consonants`).

use std::collections::HashMap;
use std::ops::Range;
use std::time::Instant;

use crate::candidate::SentenceReranker;
use crate::composer::Reading;
use crate::context::ConversionBias;
use crate::dict::IndexKind;
use crate::lattice::Lattice;

use super::mapping::CleanHypothesis;
use super::{
    find_literal_stray_byte_offset, is_post_noun_case_slot, stray_neighbor_distances,
    MAX_STRAY_RECOVERIES, STRAY_ADJACENT_MAX_DIST, STRAY_ADJACENT_MIN_NATS,
    STRAY_NON_ADJACENT_MIN_NATS, STRAY_TRANSPOSITION_MIN_NATS,
};
use crate::engine::priors::score_subset_with_lm;
use crate::engine::scoring_ctx::ScoringContext;
use crate::engine::segments::build_segments_with_metrics;
use crate::engine::veto::{promote_segment_biases, remaining_secondary_budget_ms};
use crate::engine::{Engine, SegmentPlan, LM_CTX_RERANK_ALPHA, LM_RERANK_ALPHA, LM_RERANK_TOP_K};

impl Engine {
    /// Evaluates isolated orphaned Hiragana romaji consonants inside `range`
    /// using a counterfactual Latin-slot likelihood test against the local LM.
    ///
    /// Returns `Some(segments)` covering `range` without gaps when at least one
    /// stray consonant passes the two-tier QWERTY-motor + LM gate; returns
    /// `None` (zero mutation) otherwise or on timeout.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn try_recover_stray_consonants(
        &self,
        reading: &Reading,
        range: Range<usize>,
        raw_segments: &[SegmentPlan],
        raw_path: &[u32],
        raw_lattice: &Lattice<'_>,
        bias: Option<&ConversionBias>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
        virtual_period: Option<u16>,
        lm_deadline: Instant,
        lm_vetoed_surfaces: &[String],
        lm_veto_checks: &mut usize,
        lm_veto_timed_out: &mut bool,
    ) -> Option<Vec<SegmentPlan>> {
        let stray_list = reading.stray_romaji_in(range.clone());
        if stray_list.is_empty() || stray_list.len() > MAX_STRAY_RECOVERIES {
            return None;
        }
        let view = self.dictionary.view();
        let raw_text = reading.slice(range.clone());
        let raw_len = range.len();
        let active_bias = bias.filter(|b| b.has_ranking_bias());

        let mut working_chars: Vec<(usize, char)> = raw_text.chars().enumerate().collect();
        if working_chars.len() != raw_len {
            return None;
        }
        let mut working_surface: String =
            raw_segments.iter().map(|seg| seg.shown.as_str()).collect();
        type CleanState = (String, Vec<u32>, Vec<SegmentPlan>, Vec<i64>, Vec<u16>);
        let mut working_clean_state: Option<CleanState> = None;
        let mut approved: Vec<(usize, bool)> = Vec::new();
        let alpha = if lm_left_context.is_some_and(|c| !c.is_empty()) {
            LM_CTX_RERANK_ALPHA
        } else {
            LM_RERANK_ALPHA
        };

        for stray in stray_list.into_iter().rev() {
            let Some(working_pos) = working_chars
                .iter()
                .position(|&(raw_i, _)| raw_i == stray.local_idx)
            else {
                continue;
            };
            let stray_byte_offset = match &working_clean_state {
                None => find_literal_stray_byte_offset(
                    raw_segments,
                    raw_path,
                    raw_lattice,
                    range.start,
                    working_pos,
                    stray.ch,
                ),
                Some((w_text, w_path, w_segs, _, _)) => {
                    let w_extras = active_bias
                        .map(|b| b.personal_oov_words(view, w_text, false))
                        .unwrap_or_default();
                    let w_lattice =
                        Lattice::build_with_extras(view, w_text, IndexKind::Reading, &w_extras);
                    find_literal_stray_byte_offset(
                        w_segs,
                        w_path,
                        &w_lattice,
                        0,
                        working_pos,
                        stray.ch,
                    )
                }
            };
            let Some(byte_offset) = stray_byte_offset else {
                continue;
            };
            let (d_prev, d_next) = stray_neighbor_distances(&stray);
            let d_min = d_prev.min(d_next);
            let del_threshold = if d_min <= STRAY_ADJACENT_MAX_DIST
                && !is_post_noun_case_slot(
                    &working_surface[..byte_offset],
                    &working_surface[byte_offset + 1..],
                ) {
                STRAY_ADJACENT_MIN_NATS
            } else {
                STRAY_NON_ADJACENT_MIN_NATS
            };

            let mut candidate_variants: Vec<(String, f64, Option<char>)> = Vec::new();
            if stray.allow_deletion {
                let del_text: String = working_chars
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != working_pos)
                    .map(|(_, &(_, c))| c)
                    .collect();
                if !del_text.is_empty() {
                    candidate_variants.push((del_text, del_threshold, None));
                }
            }
            if working_pos >= 1 {
                if let Some(kana_ch) = self.transposed_vc_kana(stray.ch, stray.prev_pure_vowel) {
                    let mut trans_text = String::with_capacity(raw_text.len());
                    for (i, &(_, c)) in working_chars.iter().enumerate() {
                        if i == working_pos - 1 {
                            trans_text.push(kana_ch);
                        } else if i != working_pos {
                            trans_text.push(c);
                        }
                    }
                    if !trans_text.is_empty() {
                        candidate_variants.push((
                            trans_text,
                            STRAY_TRANSPOSITION_MIN_NATS,
                            Some(kana_ch),
                        ));
                    }
                }
            }
            if candidate_variants.is_empty() {
                continue;
            }

            let mut batch: Vec<String> = Vec::with_capacity(LM_RERANK_TOP_K + 2);
            let mut push_unique = |s: String| -> usize {
                if let Some(pos) = batch.iter().position(|existing| existing == &s) {
                    pos
                } else {
                    batch.push(s);
                    batch.len() - 1
                }
            };

            let mut hyps: Vec<CleanHypothesis> = Vec::with_capacity(candidate_variants.len());
            for (cand_text, threshold, transposed_char) in candidate_variants {
                if let Some(mut hyp) = self.prepare_clean_hypothesis(
                    cand_text,
                    active_bias,
                    lm_left_context,
                    threshold,
                    transposed_char,
                ) {
                    hyp.batch_indices = hyp
                        .top_clean
                        .iter()
                        .map(|&idx| push_unique(hyp.cand_lattice_paths[idx].surface()))
                        .collect();
                    hyps.push(hyp);
                }
            }
            if hyps.is_empty() {
                continue;
            }

            let raw_batch_idx = push_unique(working_surface.clone());
            let mut keep_batch_indices = vec![raw_batch_idx];
            for probe_char in [stray.ch.to_ascii_uppercase(), 'A', 'X'] {
                let mut probe = String::with_capacity(working_surface.len());
                probe.push_str(&working_surface[..byte_offset]);
                probe.push(probe_char);
                probe.push_str(&working_surface[byte_offset + 1..]);
                let idx = push_unique(probe);
                if !keep_batch_indices.contains(&idx) {
                    keep_batch_indices.push(idx);
                }
            }

            let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) else {
                break;
            };
            let batch_refs: Vec<&str> = batch.iter().map(String::as_str).collect();
            let scoring_ctx =
                ScoringContext::for_surfaces(lm_left_context, 2, &batch_refs, reranker);
            let scores = scoring_ctx.score_surface_batch(reranker, &batch_refs, budget_ms);
            let Some(scores) = scores else {
                break;
            };
            if scores.len() != batch.len() || !scores.iter().all(|s| s.is_finite()) {
                break;
            }

            let best_keep = keep_batch_indices
                .iter()
                .map(|&b_idx| f64::from(scores[b_idx]))
                .fold(f64::NEG_INFINITY, f64::max);

            let mut best_choice: Option<(usize, usize, f64, f64)> = None;
            for (h_idx, hyp) in hyps.iter().enumerate() {
                let (best_rank, s_clean) = score_subset_with_lm(
                    view,
                    &hyp.cand_lattice_paths,
                    &hyp.cand_base_costs,
                    &hyp.top_clean,
                    &hyp.batch_indices,
                    &scores,
                    alpha,
                    lm_left_context,
                );
                let delta_slot = s_clean - best_keep;
                if delta_slot < hyp.threshold {
                    continue;
                }
                let win_idx = hyp.top_clean[best_rank];
                let hybrid_utility = s_clean - (hyp.cand_base_costs[win_idx] as f64) / alpha;
                if best_choice.is_none_or(|(_, _, _, prev_u)| hybrid_utility > prev_u) {
                    best_choice = Some((h_idx, best_rank, s_clean, hybrid_utility));
                }
            }
            let Some((win_h_idx, best_clean_rank, _, _)) = best_choice else {
                continue;
            };
            let win_hyp = &hyps[win_h_idx];
            let winning_path_idx = win_hyp.top_clean[best_clean_rank];
            let winning_nodes = win_hyp.cand_path_nodes[winning_path_idx].clone();
            let cand_extras = active_bias
                .map(|b| b.personal_oov_words(view, &win_hyp.cand_text, false))
                .unwrap_or_default();
            let cand_lattice = Lattice::build_with_extras(
                view,
                &win_hyp.cand_text,
                IndexKind::Reading,
                &cand_extras,
            );
            let Some((clean_segs, clean_costs, clean_right_ids)) =
                build_segments_with_metrics(&cand_lattice, &winning_nodes, 0, view)
            else {
                continue;
            };
            let attach_left = if let Some(kana_ch) = win_hyp.transposed_char {
                working_chars[working_pos - 1].1 = kana_ch;
                true
            } else {
                d_prev <= d_next
            };
            approved.push((stray.local_idx, attach_left));
            working_chars.remove(working_pos);
            working_surface = clean_segs.iter().map(|s| s.shown.as_str()).collect();
            working_clean_state = Some((
                win_hyp.cand_text.clone(),
                winning_nodes,
                clean_segs,
                clean_costs,
                clean_right_ids,
            ));
        }

        if approved.is_empty() {
            return None;
        }
        let (final_clean_text, _final_nodes, clean_segments, clean_costs, clean_right_ids) =
            working_clean_state?;
        if clean_segments.is_empty() {
            return None;
        }
        let clean_to_raw: Vec<usize> = working_chars.iter().map(|&(raw_i, _)| raw_i).collect();
        let attach_left_by_raw: HashMap<usize, bool> = approved.into_iter().collect();

        let mut mapped_segments = self.map_clean_segments_to_raw(
            reading,
            range,
            &final_clean_text,
            clean_segments,
            &clean_to_raw,
            |left_raw_end| {
                attach_left_by_raw
                    .get(&left_raw_end)
                    .copied()
                    .unwrap_or(true)
            },
        )?;

        if let Some(active_bias) = active_bias {
            promote_segment_biases(
                view,
                reading,
                active_bias,
                None,
                &mut mapped_segments,
                &clean_costs,
                &clean_right_ids,
                true,
                Some(reranker),
                lm_left_context,
                virtual_period,
                lm_deadline,
                lm_vetoed_surfaces,
                lm_veto_checks,
                lm_veto_timed_out,
            );
        }

        Some(mapped_segments)
    }
}
