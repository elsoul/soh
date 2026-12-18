//! Whole-sentence continuous noisy-channel recovery for omitted romaji `'n'`
//! keystrokes (`n^k + V -> n^(k+1) + V`, `k in {1, 2}`: `unyou -> 運用`,
//! `annai -> 案内`, `shikenunyou -> 試験運用`, `gamenni -> 画面に`,
//! `kakuninonegaishimasu -> 確認お願いします`).

use std::ops::Range;
use std::time::Instant;

use crate::candidate::{SentenceRequest, SentenceReranker};
use crate::composer::{apply_n_omission_sites, has_lexical_anchor_at_site, NOmissionSite, Reading};
use crate::context::ConversionBias;
use crate::dict::{IndexKind, View};
use crate::generate::N_OMISSION_PRIOR_COST;
use crate::lattice::{Lattice, NodeKind};

use super::mapping::CleanHypothesis;
use super::push_unique_surface;
use crate::engine::priors::{score_subset_with_lm, WordPriorCache, LM_HETERONYM_PRIOR_GAMMA};
use crate::engine::scoring_ctx::{is_sentence_closing_punct, ScoringContext};
use crate::engine::segments::{build_segments_with_metrics, sentence_path};
use crate::engine::veto::{promote_segment_biases, remaining_secondary_budget_ms};
use crate::engine::{Engine, SegmentPlan, LM_RERANK_TOP_K};

const N_OMISSION_PREFILTER_GAIN: i64 = 1_200;
const N_OMISSION_NO_LM_MIN_GAIN: i64 = N_OMISSION_PRIOR_COST;
const N_OMISSION_SHREDDED_UTILITY_MIN: f64 = 4_400.0;
const N_OMISSION_SHREDDED_MIN_LM_NATS: f64 = 1.5;
const N_OMISSION_INTACT_UTILITY_MIN: f64 = 6_000.0;
const N_OMISSION_INTACT_MIN_LM_NATS: f64 = 5.5;
const ESTABLISHED_SINGLE_WORD_MAX_BASE_COST: i64 = 8_500;
const MAX_N_OMISSION_LM_HYPS: usize = 3;

fn site_protected_by_explicit_bias(
    view: View<'_>,
    reading: &Reading,
    range_start: usize,
    raw_segments: &[SegmentPlan],
    bias: &ConversionBias,
    site: &NOmissionSite,
) -> bool {
    let abs_host = range_start + site.local_start.saturating_sub(1);
    let abs_end = range_start + site.local_start + site.local_len;
    for a in 0..raw_segments.len() {
        if raw_segments[a].range.start >= abs_end {
            break;
        }
        let prev = (a > 0).then(|| raw_segments[a - 1].shown.as_str());
        let mut span_s = String::new();
        for b_idx in a..(a + 4).min(raw_segments.len()) {
            span_s.push_str(&raw_segments[b_idx].shown);
            let seg_end = raw_segments[b_idx].range.end;
            if seg_end <= abs_host {
                continue;
            }
            let span_r = reading.slice(raw_segments[a].range.start..seg_end);
            if bias.adapted_surface(span_r) == Some(span_s.as_str())
                || bias
                    .personal_preferred(view, prev, span_r)
                    .is_some_and(|(p, _, _)| p.as_ref() == span_s.as_str())
                || bias
                    .ephemeral_for(span_r)
                    .is_some_and(|e| e.surface == span_s)
            {
                return true;
            }
        }
    }
    false
}

struct NOmissionCandidate {
    sites: Vec<NOmissionSite>,
    clean_to_raw: Vec<usize>,
    hyp: CleanHypothesis,
    delta_base: i64,
}

impl Engine {
    /// Evaluates keystroke-proven romaji `n`/`nn` omission hypotheses over `range`
    /// using a single unified noisy-channel score combining lattice/`PairRanker`
    /// cost, reading-conditioned `Soh-LM` log-likelihood, and `N_OMISSION_PRIOR_COST`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn try_recover_n_omissions(
        &self,
        reading: &Reading,
        range: Range<usize>,
        raw_segments: &[SegmentPlan],
        raw_path: &[u32],
        raw_lattice: &Lattice<'_>,
        bias: Option<&ConversionBias>,
        lm: Option<&dyn SentenceReranker>,
        lm_left_context: Option<&str>,
        virtual_period: Option<u16>,
        lm_deadline: Instant,
        lm_vetoed_surfaces: &[String],
        lm_veto_checks: &mut usize,
        lm_veto_timed_out: &mut bool,
    ) -> Option<Vec<SegmentPlan>> {
        let mut sites = reading.n_omission_sites_in(range.clone());
        if sites.is_empty() || sites.len() > 16 {
            return None;
        }
        let view = self.dictionary.view();
        let raw_text = reading.slice(range.clone());
        let active_bias = bias.filter(|b| b.has_ranking_bias());
        if let Some(b) = active_bias {
            sites.retain(|s| {
                !site_protected_by_explicit_bias(view, reading, range.start, raw_segments, b, s)
            });
            if sites.is_empty() {
                return None;
            }
        }

        let raw_lat_cost = raw_lattice.sentence_path_cost(raw_path);
        let raw_sentence = sentence_path(raw_lattice, raw_lat_cost, raw_path);
        let raw_req = SentenceRequest {
            reading: raw_text,
            paths: std::slice::from_ref(&raw_sentence),
        };
        let raw_unbiased_cost = self
            .sentence_costs_with_left_context(&raw_req, lm_left_context)
            .first()
            .copied()
            .unwrap_or(raw_lat_cost);
        let raw_surface: String = raw_segments.iter().map(|s| s.shown.as_str()).collect();
        let raw_matches_lattice = raw_sentence.surface_eq(&raw_surface);
        let raw_bias_bonus = active_bias.map_or(0, |b| {
            raw_segments
                .iter()
                .enumerate()
                .map(|(i, seg)| {
                    let prev = (i > 0).then(|| raw_segments[i - 1].shown.as_str());
                    let sr = reading.slice(seg.range.clone());
                    let words = raw_matches_lattice
                        .then(|| {
                            raw_sentence
                                .segments
                                .get(i)
                                .and_then(|r| raw_sentence.words.get(r.clone()))
                        })
                        .flatten()
                        .unwrap_or(&[]);
                    b.segment_bonus(Some(view), prev, sr, &seg.shown, words, true)
                })
                .fold(0i64, i64::saturating_add)
        });
        let raw_base_cost = raw_unbiased_cost.saturating_sub(raw_bias_bonus);
        let raw_is_single_dict_word = raw_path.len() == 1
            && raw_lattice
                .node(raw_path[0])
                .is_some_and(|n| matches!(n.kind, NodeKind::Entry(_)));

        let mut subsets: Vec<Vec<NOmissionSite>> = sites.iter().map(|&s| vec![s]).collect();
        for pair in sites.windows(2) {
            if let [a, b] = *pair {
                if b.local_start <= a.local_start + a.local_len + 2 {
                    subsets.push(vec![a, b]);
                }
            }
        }

        let eval_subset = |sub: Vec<NOmissionSite>| -> Option<NOmissionCandidate> {
            let m = sub.len() as i64;
            let (cand_text, clean_to_raw, anchors) = apply_n_omission_sites(raw_text, &sub);
            if !sub.iter().zip(anchors.iter()).all(|(s, &(n_c, v_c, v_e))| {
                has_lexical_anchor_at_site(view, &cand_text, s.kind, n_c, v_c, v_e)
            }) {
                return None;
            }
            let hyp =
                self.prepare_clean_hypothesis(cand_text, active_bias, lm_left_context, 0.0, None)?;
            let &best_idx = hyp.top_clean.first()?;
            let delta_base = raw_base_cost.saturating_sub(hyp.cand_base_costs[best_idx]);
            if delta_base < N_OMISSION_PREFILTER_GAIN * m {
                return None;
            }
            Some(NOmissionCandidate {
                sites: sub,
                clean_to_raw,
                hyp,
                delta_base,
            })
        };

        let mut candidates: Vec<NOmissionCandidate> = Vec::new();
        let mut strong_singles: Vec<(NOmissionSite, i64)> = Vec::new();
        for sub in subsets {
            if let Some(cand) = eval_subset(sub) {
                if cand.sites.len() == 1 && cand.delta_base >= 2_400 {
                    strong_singles.push((cand.sites[0], cand.delta_base));
                }
                candidates.push(cand);
            }
        }
        if strong_singles.len() >= 2 {
            strong_singles.sort_by_key(|a| std::cmp::Reverse(a.1));
            let (mut a, mut b) = (strong_singles[0].0, strong_singles[1].0);
            if a.local_start > b.local_start {
                std::mem::swap(&mut a, &mut b);
            }
            if b.local_start > a.local_start + a.local_len + 2 {
                if let Some(cand) = eval_subset(vec![a, b]) {
                    candidates.push(cand);
                }
            }
        }
        if candidates.is_empty() {
            return None;
        }

        candidates.sort_by_key(|c| {
            std::cmp::Reverse(c.delta_base - N_OMISSION_PRIOR_COST * (c.sites.len() as i64))
        });
        candidates.truncate(MAX_N_OMISSION_LM_HYPS);

        let chosen_pair = if let Some(reranker) = lm {
            if *lm_veto_timed_out {
                return None;
            }
            let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) else {
                *lm_veto_timed_out = true;
                return None;
            };
            let with_clause_end = |mut s: String| -> String {
                if !s.chars().next_back().is_some_and(is_sentence_closing_punct) {
                    s.push('。');
                }
                s
            };
            let mut batch: Vec<String> = Vec::with_capacity(LM_RERANK_TOP_K);
            let raw_batch_idx = push_unique_surface(&mut batch, with_clause_end(raw_surface));
            for c in &mut candidates {
                c.hyp.batch_indices = c
                    .hyp
                    .top_clean
                    .iter()
                    .map(|&idx| {
                        push_unique_surface(
                            &mut batch,
                            with_clause_end(c.hyp.cand_lattice_paths[idx].surface()),
                        )
                    })
                    .collect();
            }
            let batch_refs: Vec<&str> = batch.iter().map(String::as_str).collect();
            let scoring_ctx =
                ScoringContext::for_surfaces(lm_left_context, 2, &batch_refs, reranker);
            let scores = scoring_ctx.score_surface_batch(reranker, &batch_refs, budget_ms)?;
            if scores.len() != batch.len() || !scores.iter().all(|s| s.is_finite()) {
                return None;
            }
            let alpha = scoring_ctx.alpha();
            let raw_prior = if raw_matches_lattice {
                WordPriorCache::default().path_prior_with_context(
                    view,
                    &raw_sentence,
                    lm_left_context,
                )
            } else {
                0.0
            };
            let s_raw = f64::from(scores[raw_batch_idx]) + LM_HETERONYM_PRIOR_GAMMA * raw_prior;
            let has_syntagmatic_ctx =
                lm_left_context.is_some_and(|c| !c.trim().is_empty()) || !raw_is_single_dict_word;

            let mut best: Option<(usize, usize, f64)> = None;
            for (c_idx, c) in candidates.iter().enumerate() {
                let (best_rank, s_clean) = score_subset_with_lm(
                    view,
                    &c.hyp.cand_lattice_paths,
                    &c.hyp.cand_base_costs,
                    &c.hyp.top_clean,
                    &c.hyp.batch_indices,
                    &scores,
                    alpha,
                    lm_left_context,
                );
                let win_idx = c.hyp.top_clean[best_rank];
                let cand_cost = c.hyp.cand_base_costs[win_idx];
                let delta_base = raw_base_cost.saturating_sub(cand_cost);
                let delta_lm = s_clean - s_raw;
                let m_f64 = c.sites.len() as f64;
                let util = delta_base as f64 + alpha * delta_lm;
                let any_intact = c.sites.iter().any(|s| {
                    raw_lattice.path_has_converted_entry_covering(
                        raw_path,
                        s.local_start,
                        s.local_start + s.local_len,
                    )
                });

                let approved = if !any_intact {
                    delta_lm >= N_OMISSION_SHREDDED_MIN_LM_NATS * m_f64
                        && util >= N_OMISSION_SHREDDED_UTILITY_MIN * m_f64
                } else {
                    (has_syntagmatic_ctx || raw_base_cost >= ESTABLISHED_SINGLE_WORD_MAX_BASE_COST)
                        && delta_lm >= N_OMISSION_INTACT_MIN_LM_NATS * m_f64
                        && util >= N_OMISSION_INTACT_UTILITY_MIN * m_f64
                };
                if !approved {
                    continue;
                }
                let prior_pen = if any_intact {
                    N_OMISSION_INTACT_UTILITY_MIN
                } else {
                    N_OMISSION_SHREDDED_UTILITY_MIN
                };
                let score_u = s_clean - (cand_cost as f64 + prior_pen * m_f64) / alpha;
                if best.is_none_or(|(_, _, prev_u)| score_u > prev_u) {
                    best = Some((c_idx, win_idx, score_u));
                }
            }
            best.map(|(c_idx, win_idx, _)| (c_idx, win_idx))
        } else {
            if !raw_matches_lattice {
                return None;
            }
            let mut best: Option<(usize, usize, i64)> = None;
            for (c_idx, c) in candidates.iter().enumerate() {
                if c.sites.iter().any(|s| {
                    raw_lattice.path_has_converted_entry_covering(
                        raw_path,
                        s.local_start,
                        s.local_start + s.local_len,
                    )
                }) {
                    continue;
                }
                let win_idx = c.hyp.top_clean[0];
                let margin = raw_base_cost
                    .saturating_sub(c.hyp.cand_base_costs[win_idx])
                    .saturating_sub(N_OMISSION_NO_LM_MIN_GAIN * (c.sites.len() as i64));
                if margin >= 0 && best.is_none_or(|(_, _, prev_m)| margin > prev_m) {
                    best = Some((c_idx, win_idx, margin));
                }
            }
            best.map(|(c_idx, win_idx, _)| (c_idx, win_idx))
        };

        let (win_c_idx, win_path_idx) = chosen_pair?;
        let win_cand = &candidates[win_c_idx];
        let winning_nodes = &win_cand.hyp.cand_path_nodes[win_path_idx];
        let cand_extras = active_bias
            .map(|b| b.personal_oov_words(view, &win_cand.hyp.cand_text, false))
            .unwrap_or_default();
        let cand_lattice = Lattice::build_with_extras(
            view,
            &win_cand.hyp.cand_text,
            IndexKind::Reading,
            &cand_extras,
        );
        let (clean_segs, clean_costs, clean_right_ids) =
            build_segments_with_metrics(&cand_lattice, winning_nodes, 0, view)?;
        let mut mapped_segments = self.map_clean_segments_to_raw(
            reading,
            range,
            &win_cand.hyp.cand_text,
            clean_segs,
            &win_cand.clean_to_raw,
            |_| true,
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
                lm,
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
