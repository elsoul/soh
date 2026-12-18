//! Single-pass `K <= 8` fast path for the common 1-stray-consonant case
//! without ranking bias (`Engine::plan_single_stray_single_pass`).

use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::candidate::{SentencePath, SentenceReranker};
use crate::composer::{Reading, StrayRomaji};
use crate::context::ConversionBias;
use crate::dict::IndexKind;
use crate::lattice::Lattice;

use super::mapping::CleanHypothesis;
use super::{
    find_literal_stray_byte_offset, is_post_noun_case_slot, stray_neighbor_distances,
    STRAY_ADJACENT_MAX_DIST, STRAY_ADJACENT_MIN_NATS, STRAY_NON_ADJACENT_MIN_NATS,
    STRAY_RAW_FAST_PATHS, STRAY_TRANSPOSITION_MIN_NATS,
};
use crate::engine::priors::{
    heteronym_log_reading_prior, score_subset_with_lm, LM_HETERONYM_PRIOR_GAMMA,
};
use crate::engine::scoring_ctx::ScoringContext;
use crate::engine::segments::build_plain_segments;
use crate::engine::veto::{remaining_secondary_budget_ms, LM_CONVERSION_DEADLINE_MS};
use crate::engine::{ConversionPlan, Engine, LM_RERANK_BUDGET_MS, LM_RERANK_TOP_K};

impl Engine {
    /// Single-pass `K <= 8` fast path for the common 1-stray-consonant case
    /// without ranking bias: scores up to 3 raw paths, 2 clean paths, and 3
    /// counterfactual Latin-slot probes (`upper`, `'A'`, `'X'`) in ONE single
    /// `score_candidates` call (~20 ms).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn plan_single_stray_single_pass(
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
        let scoring_ctx = ScoringContext::for_surfaces(lm_left_context, 2, &batch_refs, reranker);
        let alpha = scoring_ctx.alpha();
        let scores = scoring_ctx.score_surface_batch(reranker, &batch_refs, LM_RERANK_BUDGET_MS);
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
                                let confirm_ctx = ScoringContext::for_surfaces(
                                    lm_left_context,
                                    2,
                                    &refs,
                                    reranker,
                                );
                                confirm_ctx.score_surface_batch(reranker, &refs, budget_ms)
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
}
