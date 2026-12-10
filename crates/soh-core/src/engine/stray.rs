//! Counterfactual Latin-slot stray-consonant recovery (`v0.3.3`+), staggered-QWERTY
//! motor-distance gating, and candidate-list fallback synthesis.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::candidate::{
    CandidateSource, ScriptForm, SegmentRequest, SentencePath, SentenceRequest, SentenceReranker,
    UNRANKED_COST,
};
use crate::composer::{Reading, StrayRomaji};
use crate::context::{
    base_right_transitions, segment_reading_spans, ConversionBias, CONTEXT_PLAN_PATHS,
};
use crate::dict::IndexKind;
use crate::lattice::{Lattice, Node, NodeKind};

use super::lm_rerank::{
    heteronym_log_reading_prior, score_subset_with_lm, LM_HETERONYM_PRIOR_GAMMA,
};
use super::veto::{
    promote_segment_biases, remaining_secondary_budget_ms, LM_CONVERSION_DEADLINE_MS,
};
use super::{
    build_plain_segments, build_segments_with_metrics, put_at_index, put_first, sentence_path,
    ConversionPlan, ConvertedSegment, Engine, ListedCandidate, SegmentPlan, LM_CTX_RERANK_ALPHA,
    LM_RERANK_ALPHA, LM_RERANK_BUDGET_MS, LM_RERANK_TOP_K,
};

/// Maximum number of isolated orphaned Hiragana romaji consonants inspected
/// per conversion range by the noisy-channel stray-consonant recovery pass.
pub(super) const MAX_STRAY_RECOVERIES: usize = 2;

/// Number of top base-ranked clean lattice paths scored alongside the raw
/// surface and counterfactual Latin-slot probes inside a single `K <= 8` LM
/// batch (`up to 3 raw + 2 clean + 3 probes <= 8`).
pub(super) const STRAY_CLEAN_PATHS: usize = 2;

/// Number of top base-ranked raw lattice paths scored alongside clean paths and
/// counterfactual probes in the single-pass 1-stray fast path (`3 + 2 + 3 = 8`).
pub(super) const STRAY_RAW_FAST_PATHS: usize = 3;

/// Maximum staggered-QWERTY Euclidean key distance (in key pitches) treated as
/// an accidental adjacent-key motor slip (e.g. `a<->s = 1.00`, `r<->t = 1.00`,
/// `j<->k = 1.00`, `e<->d = 1.03`, `i<->k = 1.03`, `o<->k = 1.25`).
pub(super) const STRAY_ADJACENT_MAX_DIST: f64 = 1.35;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a stray-consonant deletion when `d_min <= 1.35`.
pub(super) const STRAY_ADJACENT_MIN_NATS: f64 = 13.0;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a stray-consonant deletion when `d_min > 1.35`.
pub(super) const STRAY_NON_ADJACENT_MIN_NATS: f64 = 18.0;

/// Minimum counterfactual Latin-slot log-likelihood margin (`Δ_slot`, nats)
/// required to promote a 2-key vowel-consonant (V-C) transposition (`あk -> か`).
/// Cross-hand timing inversions (`a` + `k`) are motor-adjacent in time regardless
/// of Euclidean key pitch distance, while counterfactual `'A'`/`'X'` slot probes
/// collapse `Δ_slot` on genuine vowel-ending noun labels (`資料k`, `変数k`).
pub(super) const STRAY_TRANSPOSITION_MIN_NATS: f64 = 13.0;

struct CleanHypothesis {
    cand_text: String,
    cand_lattice_paths: Vec<SentencePath>,
    cand_path_nodes: Vec<Vec<u32>>,
    cand_base_costs: Vec<i64>,
    top_clean: Vec<usize>,
    batch_indices: Vec<usize>,
    threshold: f64,
    transposed_char: Option<char>,
}

impl Engine {
    /// Evaluates isolated orphaned Hiragana romaji consonants inside `range`
    /// using a counterfactual Latin-slot likelihood test against the local LM.
    ///
    /// Returns `Some(segments)` covering `range` without gaps when at least one
    /// stray consonant passes the two-tier QWERTY-motor + LM gate; returns
    /// `None` (zero mutation) otherwise or on timeout.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_recover_stray_consonants(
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
            let scores = match lm_left_context {
                Some(ctx) if !ctx.is_empty() => {
                    reranker.score_candidates_with_context(ctx, &batch_refs, budget_ms)
                }
                _ => reranker.score_candidates(&batch_refs, budget_ms),
            };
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

        // Preserve any non-stray ephemeral / adaptation / personal-learning
        // exact-reading preference on unaffected segments of the same sentence,
        // enforcing the same right-neighbor POS clash and 5.5-nat LM sanity
        // veto invariants as Stage 7.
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

    /// Single-pass `K <= 8` fast path for the common 1-stray-consonant case
    /// without ranking bias: scores up to 3 raw paths, 2 clean paths, and 3
    /// counterfactual Latin-slot probes (`upper`, `'A'`, `'X'`) in ONE single
    /// `score_candidates` call (~20 ms).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_single_stray_single_pass(
        &self,
        reading: &Reading,
        range: Range<usize>,
        raw_paths: &[SentencePath],
        raw_path_nodes: &[Vec<u32>],
        raw_base_costs: &[i64],
        raw_lattice: &Lattice<'_>,
        stray: StrayRomaji,
        bias: Option<Arc<ConversionBias>>,
        reranker: &dyn SentenceReranker,
        lm_left_context: Option<&str>,
    ) -> Option<ConversionPlan> {
        let view = self.dictionary.view();
        let raw_text = reading.slice(range.clone());
        let raw_len = range.len();

        let mut raw_order: Vec<usize> = (0..raw_paths.len()).collect();
        raw_order.sort_by_key(|&idx| (raw_base_costs[idx], idx));
        let n_raw = raw_order.len().min(STRAY_RAW_FAST_PATHS);
        let top_raw = &raw_order[..n_raw];
        let raw0_idx = top_raw[0];
        let raw0_nodes = raw_path_nodes.get(raw0_idx)?;
        let raw0_segs = build_plain_segments(raw_lattice, raw0_nodes, range.start, view)?;
        let raw0_surface: String = raw0_segs.iter().map(|s| s.shown.as_str()).collect();
        let raw0_byte_offset = find_literal_stray_byte_offset(
            &raw0_segs,
            raw0_nodes,
            raw_lattice,
            range.start,
            stray.local_idx,
            stray.ch,
        )?;

        let (d_prev, d_next) = stray_neighbor_distances(&stray);
        let d_min = d_prev.min(d_next);
        let del_threshold = if d_min <= STRAY_ADJACENT_MAX_DIST
            && !is_post_noun_case_slot(
                &raw0_surface[..raw0_byte_offset],
                &raw0_surface[raw0_byte_offset + 1..],
            ) {
            STRAY_ADJACENT_MIN_NATS
        } else {
            STRAY_NON_ADJACENT_MIN_NATS
        };

        let mut candidate_variants: Vec<(String, f64, Option<char>)> = Vec::new();
        if stray.allow_deletion {
            let del_text: String = raw_text
                .chars()
                .enumerate()
                .filter(|&(i, _)| i != stray.local_idx)
                .map(|(_, c)| c)
                .collect();
            if !del_text.is_empty() {
                candidate_variants.push((del_text, del_threshold, None));
            }
        }
        if stray.local_idx >= 1 {
            if let Some(kana_ch) = self.transposed_vc_kana(stray.ch, stray.prev_pure_vowel) {
                let mut trans_text = String::with_capacity(raw_text.len());
                for (i, c) in raw_text.chars().enumerate() {
                    if i == stray.local_idx - 1 {
                        trans_text.push(kana_ch);
                    } else if i != stray.local_idx {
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
            return None;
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
        let raw_batch_indices: Vec<usize> = top_raw
            .iter()
            .map(|&idx| push_unique(raw_paths[idx].surface()))
            .collect();
        let mut hyps: Vec<CleanHypothesis> = Vec::with_capacity(candidate_variants.len());
        for (cand_text, threshold, transposed_char) in candidate_variants {
            if let Some(mut hyp) = self.prepare_clean_hypothesis(
                cand_text,
                None,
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
            return None;
        }
        let mut probe_batch_indices: Vec<usize> = vec![raw_batch_indices[0]];
        for probe_char in [stray.ch.to_ascii_uppercase(), 'A', 'X'] {
            let mut probe = String::with_capacity(raw0_surface.len());
            probe.push_str(&raw0_surface[..raw0_byte_offset]);
            probe.push(probe_char);
            probe.push_str(&raw0_surface[raw0_byte_offset + 1..]);
            let idx = push_unique(probe);
            if !probe_batch_indices.contains(&idx) {
                probe_batch_indices.push(idx);
            }
        }

        let deadline_ms = reranker
            .conversion_deadline_override_ms()
            .unwrap_or(LM_CONVERSION_DEADLINE_MS);
        let lm_deadline = Instant::now() + Duration::from_millis(u64::from(deadline_ms));
        let batch_refs: Vec<&str> = batch.iter().map(String::as_str).collect();
        let (scores, alpha) = match lm_left_context {
            Some(ctx) if !ctx.is_empty() => (
                reranker.score_candidates_with_context(ctx, &batch_refs, LM_RERANK_BUDGET_MS),
                LM_CTX_RERANK_ALPHA,
            ),
            _ => (
                reranker.score_candidates(&batch_refs, LM_RERANK_BUDGET_MS),
                LM_RERANK_ALPHA,
            ),
        };
        let Some(scores) = scores else {
            return Some(ConversionPlan {
                segments: raw0_segs,
                paths: raw_paths.to_vec(),
                chosen: raw0_idx,
                bias,
            });
        };
        if scores.len() != batch.len() || !scores.iter().all(|s| s.is_finite()) {
            return Some(ConversionPlan {
                segments: raw0_segs,
                paths: raw_paths.to_vec(),
                chosen: raw0_idx,
                bias,
            });
        }

        // 1. Pick best LM-reranked raw path among `top_raw`.
        let (best_raw_rank, _) = score_subset_with_lm(
            view,
            raw_paths,
            raw_base_costs,
            top_raw,
            &raw_batch_indices,
            &scores,
            alpha,
            lm_left_context,
        );
        let best_raw_idx = top_raw[best_raw_rank];
        let best_raw_score = f64::from(scores[raw_batch_indices[best_raw_rank]]);

        // 2. Pick best qualifying clean hypothesis (deletion or V-C transposition)
        // against counterfactual Latin-slot probes.
        let mut best_keep = probe_batch_indices
            .iter()
            .map(|&b_idx| f64::from(scores[b_idx]))
            .fold(best_raw_score, f64::max);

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
            if (s_clean - best_keep) < hyp.threshold {
                continue;
            }
            let win_idx = hyp.top_clean[best_rank];
            let hybrid_utility = s_clean - (hyp.cand_base_costs[win_idx] as f64) / alpha;
            if best_choice.is_none_or(|(_, _, _, prev_u)| hybrid_utility > prev_u) {
                best_choice = Some((h_idx, best_rank, s_clean, hybrid_utility));
            }
        }

        let mut approved_choice = best_choice;
        if let Some((win_h_idx, best_clean_rank, _, _)) = approved_choice {
            if best_raw_idx != raw0_idx {
                approved_choice = None;
                let win_hyp = &hyps[win_h_idx];
                if let Some(best_raw_nodes) = raw_path_nodes.get(best_raw_idx) {
                    if let Some(best_raw_segs) =
                        build_plain_segments(raw_lattice, best_raw_nodes, range.start, view)
                    {
                        if let Some(off) = find_literal_stray_byte_offset(
                            &best_raw_segs,
                            best_raw_nodes,
                            raw_lattice,
                            range.start,
                            stray.local_idx,
                            stray.ch,
                        ) {
                            let best_raw_surf: String =
                                best_raw_segs.iter().map(|s| s.shown.as_str()).collect();
                            let win_path =
                                &win_hyp.cand_lattice_paths[win_hyp.top_clean[best_clean_rank]];
                            let clean_surf = win_path.surface();
                            let mut confirm: Vec<String> = vec![clean_surf, best_raw_surf.clone()];
                            for probe_char in [stray.ch.to_ascii_uppercase(), 'A', 'X'] {
                                let mut probe = String::with_capacity(best_raw_surf.len());
                                probe.push_str(&best_raw_surf[..off]);
                                probe.push(probe_char);
                                probe.push_str(&best_raw_surf[off + 1..]);
                                if !confirm.contains(&probe) {
                                    confirm.push(probe);
                                }
                            }
                            let refs: Vec<&str> = confirm.iter().map(String::as_str).collect();
                            let confirm_scores = if let Some(budget_ms) =
                                remaining_secondary_budget_ms(lm_deadline)
                            {
                                match lm_left_context {
                                    Some(ctx) if !ctx.is_empty() => reranker
                                        .score_candidates_with_context(ctx, &refs, budget_ms),
                                    _ => reranker.score_candidates(&refs, budget_ms),
                                }
                            } else {
                                None
                            };
                            if let Some(cs) = confirm_scores {
                                if cs.len() == confirm.len() && cs.iter().all(|s| s.is_finite()) {
                                    let c_prior = heteronym_log_reading_prior(view, win_path);
                                    let sc = f64::from(cs[0]) + LM_HETERONYM_PRIOR_GAMMA * c_prior;
                                    best_keep = cs[1..]
                                        .iter()
                                        .map(|&s| f64::from(s))
                                        .fold(f64::NEG_INFINITY, f64::max);
                                    if (sc - best_keep) >= win_hyp.threshold {
                                        approved_choice =
                                            Some((win_h_idx, best_clean_rank, sc, sc));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let Some((win_h_idx, best_clean_rank, _, _)) = approved_choice else {
            let best_raw_segs = if best_raw_idx == raw0_idx {
                raw0_segs
            } else {
                build_plain_segments(
                    raw_lattice,
                    raw_path_nodes.get(best_raw_idx)?,
                    range.start,
                    view,
                )?
            };
            return Some(ConversionPlan {
                segments: best_raw_segs,
                paths: raw_paths.to_vec(),
                chosen: best_raw_idx,
                bias,
            });
        };

        let win_hyp = &hyps[win_h_idx];
        let winning_clean_nodes = &win_hyp.cand_path_nodes[win_hyp.top_clean[best_clean_rank]];
        let cand_lattice = Lattice::build(view, &win_hyp.cand_text, IndexKind::Reading);
        let clean_segments = build_plain_segments(&cand_lattice, winning_clean_nodes, 0, view)?;
        let clean_to_raw: Vec<usize> = (0..raw_len).filter(|&i| i != stray.local_idx).collect();
        let attach_left = if win_hyp.transposed_char.is_some() {
            true
        } else {
            d_prev <= d_next
        };
        let mapped_segments = self.map_clean_segments_to_raw(
            reading,
            range,
            &win_hyp.cand_text,
            clean_segments,
            &clean_to_raw,
            |_| attach_left,
        )?;

        Some(ConversionPlan {
            segments: mapped_segments,
            paths: Vec::new(),
            chosen: 0,
            bias,
        })
    }

    /// Maps clean segment spans back onto `range` (`0..=raw_len`) without gaps
    /// and attaches the raw stray-preserving fallback surface (`#2`) for any
    /// segment that absorbed an approved stray consonant.
    fn map_clean_segments_to_raw<F>(
        &self,
        reading: &Reading,
        range: Range<usize>,
        clean_text: &str,
        clean_segments: Vec<SegmentPlan>,
        clean_to_raw: &[usize],
        attach_left_at: F,
    ) -> Option<Vec<SegmentPlan>>
    where
        F: Fn(usize) -> bool,
    {
        let raw_len = range.len();
        let m = clean_segments.len();
        let mut boundaries: Vec<usize> = Vec::with_capacity(m + 1);
        boundaries.push(0);
        for k in 1..m {
            let prev_end = clean_segments[k - 1].range.end;
            let next_start = clean_segments[k].range.start;
            if prev_end == 0 || prev_end != next_start || next_start >= clean_to_raw.len() {
                return None;
            }
            let left_raw_end = clean_to_raw[prev_end - 1] + 1;
            let right_raw_start = clean_to_raw[next_start];
            let boundary = if left_raw_end == right_raw_start {
                left_raw_end
            } else if attach_left_at(left_raw_end) {
                right_raw_start
            } else {
                left_raw_end
            };
            boundaries.push(boundary);
        }
        boundaries.push(raw_len);

        let clean_char_offsets: Vec<usize> = clean_text
            .char_indices()
            .map(|(byte_idx, _)| byte_idx)
            .chain(std::iter::once(clean_text.len()))
            .collect();

        let mut mapped_segments: Vec<SegmentPlan> = Vec::with_capacity(m);
        for (k, clean_seg) in clean_segments.into_iter().enumerate() {
            let raw_start = boundaries[k];
            let raw_end = boundaries[k + 1];
            if raw_start >= raw_end {
                return None;
            }
            let raw_seg_range = (range.start + raw_start)..(range.start + raw_end);
            let absorbed_stray = (raw_end - raw_start) > clean_seg.range.len();
            let (clean_reading, raw_fallback) = if absorbed_stray {
                let c_from = *clean_char_offsets.get(clean_seg.range.start)?;
                let c_to = *clean_char_offsets.get(clean_seg.range.end)?;
                let clean_slice = clean_text.get(c_from..c_to)?.to_owned();
                let raw_slice = reading.slice(raw_seg_range.clone());
                let fallback = self.best_surface_for_span(
                    raw_slice,
                    clean_seg.left_context,
                    clean_seg.right_context,
                );
                (Some(clean_slice), Some(fallback))
            } else {
                (None, None)
            };
            mapped_segments.push(SegmentPlan {
                range: raw_seg_range,
                left_context: clean_seg.left_context,
                right_context: clean_seg.right_context,
                shown: clean_seg.shown,
                searched: true,
                clean_reading,
                raw_fallback,
            });
        }
        Some(mapped_segments)
    }

    /// Computes the lowest-cost dictionary/lattice surface for a single segment
    /// reading span, used as the raw stray-preserving fallback candidate (#2).
    fn best_surface_for_span(
        &self,
        text: &str,
        left_context: Option<u16>,
        right_context: Option<u16>,
    ) -> String {
        let view = self.dictionary.view();
        let lattice = Lattice::build(view, text, IndexKind::Reading);
        let forward = lattice.forward(left_context);
        let Some(path) = lattice.best_path(&forward, right_context) else {
            return text.to_owned();
        };
        let mut out = String::new();
        for node in path.iter().filter_map(|&idx| lattice.node(idx)) {
            lattice.write_output(node, &mut out);
        }
        if out.is_empty() {
            text.to_owned()
        } else {
            out
        }
    }

    /// Builds the candidate list for a segment that absorbed an approved stray
    /// romaji consonant: clean conversion candidates lead (with `segment.shown`
    /// at index 0), the raw stray-preserving surface is guaranteed right at
    /// index 1 (one Space tap away), and all raw script forms remain available.
    pub(super) fn stray_recovered_segment(
        &self,
        reading: &Reading,
        segment: &SegmentPlan,
        clean_reading: &str,
        prev_surface: Option<&str>,
        bias: Option<&ConversionBias>,
    ) -> ConvertedSegment {
        let raw_reading = reading.slice(segment.range.clone());
        let raw_spelling = reading.spelling(segment.range.clone(), &self.romaji);
        let clean_spelling = self.romaji.romanize(clean_reading);
        let clean_request = SegmentRequest {
            reading: clean_reading,
            spelling: &clean_spelling,
            left_context: segment.left_context,
            right_context: segment.right_context,
            with_words: self.ranker.needs().words || bias.is_some(),
            sentence: None,
        };
        let mut candidates = self.candidates_with(&clean_request, prev_surface, bias);
        // Contract C07: `KanaFallback` must strictly match `segment.reading` (`raw_reading`).
        for cand in &mut candidates {
            if cand.source == CandidateSource::KanaFallback && cand.surface != raw_reading {
                cand.source = CandidateSource::Composed;
            }
        }
        put_first(&mut candidates, &segment.shown);
        if let Some(raw_fb) = segment.raw_fallback.as_deref() {
            if !raw_fb.is_empty() && raw_fb != segment.shown {
                put_at_index(&mut candidates, 1, raw_fb, CandidateSource::Composed);
            }
        }
        let mut next_id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
        for form in ScriptForm::ALL {
            if let Some(surface) = form.for_reading(raw_reading, &raw_spelling) {
                if !surface.is_empty() && !candidates.iter().any(|c| c.surface == surface) {
                    candidates.push(ListedCandidate {
                        id: next_id,
                        surface,
                        source: form.source(),
                        cost: UNRANKED_COST,
                    });
                    next_id += 1;
                }
            }
        }
        ConvertedSegment {
            range: segment.range.clone(),
            spelling: raw_spelling,
            candidates,
        }
    }

    /// Looks up the single-character hiragana produced by transposing a preceding
    /// standalone vowel keystroke (`'a'|'i'|'u'|'e'|'o'`) with an orphaned
    /// lowercase consonant `ch` (`[ch, vowel]`, e.g. `('k', Some('a')) -> Some('か')`).
    fn transposed_vc_kana(&self, ch: char, prev_pure_vowel: Option<char>) -> Option<char> {
        let vowel = prev_pure_vowel?;
        let mut buf = [0u8; 2];
        if !ch.is_ascii_lowercase() || !vowel.is_ascii_lowercase() {
            return None;
        }
        buf[0] = ch as u8;
        buf[1] = vowel as u8;
        let spelling = std::str::from_utf8(&buf).ok()?;
        let kana = self.romaji.lookup(spelling)?;
        let mut chars = kana.chars();
        let first = chars.next()?;
        if chars.next().is_none() {
            Some(first)
        } else {
            None
        }
    }

    fn prepare_clean_hypothesis(
        &self,
        cand_text: String,
        active_bias: Option<&ConversionBias>,
        lm_left_context: Option<&str>,
        threshold: f64,
        transposed_char: Option<char>,
    ) -> Option<CleanHypothesis> {
        let view = self.dictionary.view();
        let specials = *view.specials();
        let cand_extras = active_bias
            .map(|b| b.personal_oov_words(view, &cand_text, false))
            .unwrap_or_default();
        let cand_lattice =
            Lattice::build_with_extras(view, &cand_text, IndexKind::Reading, &cand_extras);
        let cand_forward = cand_lattice.forward(Some(specials.bos_right));
        let sentence_end = Some(specials.eos_left);
        let want_clean = if active_bias.is_some() {
            self.ranker.needs().sentence_paths.max(CONTEXT_PLAN_PATHS)
        } else {
            self.ranker.needs().sentence_paths.max(STRAY_CLEAN_PATHS)
        };
        let mut cand_paths: Vec<SentencePath> = Vec::new();
        let mut cand_path_nodes: Vec<Vec<u32>> = Vec::new();
        let margin = match specials.path_cost_margin {
            0 => None,
            m => Some(i64::from(m)),
        };
        let mut seen: HashSet<String> = HashSet::new();
        cand_lattice.next_best(&cand_forward, sentence_end, margin, &mut |cost, path| {
            let sentence = sentence_path(&cand_lattice, cost, path);
            if seen.insert(sentence.surface()) {
                cand_paths.push(sentence);
                cand_path_nodes.push(path.to_vec());
            }
            cand_paths.len() < want_clean
        });
        if cand_paths.is_empty() {
            return None;
        }
        let cand_req = SentenceRequest {
            reading: &cand_text,
            paths: &cand_paths,
        };
        let mut cand_base_costs = self.sentence_costs_with_left_context(&cand_req, lm_left_context);
        if cand_base_costs.len() != cand_paths.len() {
            cand_base_costs = cand_paths.iter().map(|p| p.cost).collect();
        }
        if let Some(b) = active_bias {
            let base_cand_idx = cand_base_costs
                .iter()
                .enumerate()
                .min_by_key(|&(idx, &c)| (c, idx))
                .map_or(0, |(idx, _)| idx);
            let base_spans = segment_reading_spans(&cand_text, &cand_paths[base_cand_idx]);
            let base_trans = base_right_transitions(view, &cand_text, &cand_paths[base_cand_idx]);
            for (idx, path) in cand_paths.iter().enumerate() {
                if idx != base_cand_idx
                    && b.path_has_contextualized_override(
                        view,
                        &cand_text,
                        &cand_paths[base_cand_idx],
                        path,
                    )
                {
                    let bonus = b
                        .sentence_bonus_breakdown(
                            view,
                            &cand_text,
                            &cand_paths[base_cand_idx],
                            path,
                            &base_spans,
                            &base_trans,
                        )
                        .total;
                    cand_base_costs[idx] = cand_base_costs[idx].saturating_sub(bonus);
                }
            }
        }
        let mut cand_order: Vec<usize> = (0..cand_paths.len()).collect();
        cand_order.sort_by_key(|&idx| (cand_base_costs[idx], idx));
        let n_clean = cand_order.len().min(STRAY_CLEAN_PATHS);
        let top_clean = cand_order[..n_clean].to_vec();
        Some(CleanHypothesis {
            cand_text,
            cand_lattice_paths: cand_paths,
            cand_path_nodes,
            cand_base_costs,
            top_clean,
            batch_indices: Vec::new(),
            threshold,
            transposed_char,
        })
    }
}

/// Staggered-QWERTY `(row, col)` coordinates in key pitches for ASCII letters.
fn qwerty_key_pos(c: char) -> Option<(f64, f64)> {
    let c = c.to_ascii_lowercase();
    if let Some(col) = "qwertyuiop".find(c) {
        return Some((0.0, col as f64));
    }
    if let Some(col) = "asdfghjkl".find(c) {
        return Some((1.0, col as f64 + 0.25));
    }
    if let Some(col) = "zxcvbnm".find(c) {
        return Some((2.0, col as f64 + 0.75));
    }
    None
}

/// Euclidean distance in key pitches between two ASCII letters on standard
/// staggered QWERTY, or `f64::INFINITY` when either key is outside `a..=z`.
fn qwerty_key_distance(a: char, b: char) -> f64 {
    match (qwerty_key_pos(a), qwerty_key_pos(b)) {
        (Some((r1, c1)), Some((r2, c2))) => ((r1 - r2).powi(2) + (c1 - c2).powi(2)).sqrt(),
        _ => f64::INFINITY,
    }
}

fn stray_neighbor_distances(stray: &StrayRomaji) -> (f64, f64) {
    let d_prev = stray
        .prev_key
        .map_or(f64::INFINITY, |k| qwerty_key_distance(k, stray.ch));
    let d_next = stray
        .next_key
        .map_or(f64::INFINITY, |k| qwerty_key_distance(stray.ch, k));
    (d_prev, d_next)
}

/// True when the stray consonant sits directly in the canonical `<Noun><x><を/の/が>`
/// identifier frame (preceded by >= 2 kanji/katakana characters and followed by
/// case particle `を`, `の`, or `が`), requiring the stricter 18-nat tier for deletion.
fn is_post_noun_case_slot(prefix_before_stray: &str, tail_after_stray: &str) -> bool {
    let noun_tail_len = prefix_before_stray
        .chars()
        .rev()
        .take_while(|&c| super::lm_rerank::is_kanji_char(c) || crate::text::is_katakana(c))
        .count();
    noun_tail_len >= 2 && matches!(tail_after_stray.chars().next(), Some('を' | 'の' | 'が'))
}

/// Locates the exact byte offset of an unconsumed 1-character stray consonant
/// node at `local_idx` inside the concatenated `segments` surface.
fn find_literal_stray_byte_offset(
    segments: &[SegmentPlan],
    path: &[u32],
    lattice: &Lattice<'_>,
    range_start: usize,
    local_idx: usize,
    ch: char,
) -> Option<usize> {
    let is_stray_node = |node: &Node| -> bool {
        if node.start != local_idx || node.end != local_idx + 1 {
            return false;
        }
        if node.kind == NodeKind::Literal {
            return true;
        }
        let mut out = String::new();
        lattice.write_output(node, &mut out);
        out.len() == 1 && out.as_bytes()[0] == ch as u8
    };
    let has_stray_node = path
        .iter()
        .filter_map(|&idx| lattice.node(idx))
        .any(is_stray_node);
    if !has_stray_node {
        return None;
    }
    let abs_idx = range_start + local_idx;
    let mut byte_offset = 0usize;
    for seg in segments {
        if seg.range.start <= abs_idx && abs_idx < seg.range.end {
            if seg.range.start == abs_idx && seg.range.end == abs_idx + 1 {
                if seg.shown.len() == 1 && seg.shown.as_bytes()[0] == ch as u8 {
                    return Some(byte_offset);
                }
                return None;
            }
            let seg_local_start = seg.range.start.saturating_sub(range_start);
            let seg_local_end = seg.range.end.saturating_sub(range_start);
            let mut reconstructed = String::new();
            let mut literal_offset_in_seg: Option<usize> = None;
            for node in path.iter().filter_map(|&idx| lattice.node(idx)) {
                if node.start >= seg_local_start && node.end <= seg_local_end {
                    if is_stray_node(node) {
                        literal_offset_in_seg = Some(reconstructed.len());
                    }
                    lattice.write_output(node, &mut reconstructed);
                }
            }
            if reconstructed == seg.shown {
                return literal_offset_in_seg.map(|off| byte_offset + off);
            }
            let mut matches = seg.shown.match_indices(ch);
            if let (Some((first, _)), None) = (matches.next(), matches.next()) {
                return Some(byte_offset + first);
            }
            return None;
        }
        byte_offset += seg.shown.len();
    }
    None
}
