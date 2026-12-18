//! Unified `ScoringContext` contract for all language-model scoring passes
//! across Stage-4 Pass 1 ([`super::lm_rerank`]), Pass 2/3 ([`super::beam`]),
//! Stage 5/6 sanity vetoes ([`super::veto`]), counterfactual typo recovery
//! ([`super::stray`]), and offline shortlist inspection.
//!
//! Centralizes:
//! 1. Left-context normalization and SentencePiece dummy-prefix (`"▁"`)
//!    subword-heteronym hijack neutralization across BOS and trailing whitespace
//!    (`"旧SWQoS "`, `"- "`, `"1. "`).
//! 2. Unpunctuated clause-final virtual-period (`"。"`) disambiguation (`しよう`
//!    vs. `使用`).
//! 3. Length- and filler-calibrated LM interpolation scale (`alpha`).
//!
//! Sharing a single [`ScoringContext`] guarantees `100%` `PrefixKvCache` prefix
//! token coherence and log-likelihood gauge consistency across every LM pass
//! within a conversion scope.

mod left_ctx;

pub(in crate::engine) use left_ctx::*;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::dict::View;

/// Conversion-wide LM scoring contract shared across Pass 1, Pass 2/3 beam
/// refinement, Stage 5/6 sanity vetoes, and counterfactual stray-typo recovery.
#[derive(Clone, Copy, Debug)]
pub(in crate::engine) struct ScoringContext<'a> {
    raw_left_context: Option<&'a str>,
    scoring_left_context: Option<&'a str>,
    virtual_period: Option<u16>,
    dummy_prefix_neutralized: bool,
    alpha: f64,
}

impl<'a> ScoringContext<'a> {
    /// Builds the Stage-4 Pass-1 [`ScoringContext`] from the shortlisted lattice
    /// paths (`top_k[0]` is `P_0`), computing virtual-period disambiguation,
    /// dummy-prefix hijack neutralization, and calibrated `alpha` in one place.
    pub(in crate::engine) fn for_shortlist(
        view: View<'_>,
        raw_left_context: Option<&'a str>,
        paths: &[SentencePath],
        top_k: &[usize],
        owned_surfaces: &[String],
        reranker: &dyn SentenceReranker,
    ) -> Self {
        let base_segments = paths.get(top_k[0]).map_or(1, |p| p.segments.len());
        let virtual_period = unpunctuated_clause_final_period_id(view, paths, top_k);
        let dummy_prefix_neutralized = if needs_dummy_prefix_hijack_check(raw_left_context) {
            let mut probe_items: Vec<(&str, bool)> = Vec::with_capacity(owned_surfaces.len());
            let mut w0_mismatch_cache: Vec<(&str, &str, bool)> = Vec::with_capacity(12);
            let mut check_path_w0 = |idx: usize| -> bool {
                let Some(w0) = paths[idx].words.first() else {
                    return false;
                };
                if let Some(&(_, _, res)) = w0_mismatch_cache
                    .iter()
                    .find(|&&(r, s, _)| r == w0.reading && s == w0.surface)
                {
                    return res;
                }
                let res = is_leading_kanji_heteronym_mismatch(view, w0);
                w0_mismatch_cache.push((w0.reading.as_str(), w0.surface.as_str(), res));
                res
            };
            for (s, &idx) in owned_surfaces.iter().zip(top_k.iter()) {
                probe_items.push((s.as_str(), check_path_w0(idx)));
            }
            has_bos_subword_dummy_prefix_hijack(probe_items, reranker)
        } else {
            false
        };
        let scoring_left_context =
            resolve_dummy_prefix_left_context(raw_left_context, dummy_prefix_neutralized);
        let alpha = effective_lm_alpha(raw_left_context, base_segments);
        Self {
            raw_left_context,
            scoring_left_context,
            virtual_period,
            dummy_prefix_neutralized,
            alpha,
        }
    }

    /// Reconstructs the exact Stage-4 [`ScoringContext`] for Pass-2 / Pass-3
    /// beam refinement (`beam`) from Pass-1 outcome metadata.
    #[inline]
    pub(in crate::engine) fn from_stage4(
        raw_left_context: Option<&'a str>,
        base_segments: usize,
        virtual_period: Option<u16>,
        dummy_prefix_neutralized: bool,
    ) -> Self {
        let scoring_left_context =
            resolve_dummy_prefix_left_context(raw_left_context, dummy_prefix_neutralized);
        let alpha = effective_lm_alpha(raw_left_context, base_segments);
        Self {
            raw_left_context,
            scoring_left_context,
            virtual_period,
            dummy_prefix_neutralized,
            alpha,
        }
    }

    /// Builds a surface-batch [`ScoringContext`] for 2-way Stage-5/6 sanity
    /// vetoes (`veto`) and counterfactual stray-consonant batches (`stray`).
    #[inline]
    pub(in crate::engine) fn for_surfaces(
        raw_left_context: Option<&'a str>,
        base_segments: usize,
        surfaces: &[&str],
        reranker: &dyn SentenceReranker,
    ) -> Self {
        let scoring_left_context =
            effective_scoring_left_context(raw_left_context, surfaces, reranker);
        let dummy_prefix_neutralized = scoring_left_context != raw_left_context;
        let alpha = effective_lm_alpha(raw_left_context, base_segments);
        Self {
            raw_left_context,
            scoring_left_context,
            virtual_period: None,
            dummy_prefix_neutralized,
            alpha,
        }
    }

    #[inline]
    pub(in crate::engine) fn raw_left_context(&self) -> Option<&'a str> {
        self.raw_left_context
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(in crate::engine) fn scoring_left_context(&self) -> Option<&'a str> {
        self.scoring_left_context
    }

    #[inline]
    pub(in crate::engine) fn virtual_period(&self) -> Option<u16> {
        self.virtual_period
    }

    #[inline]
    pub(in crate::engine) fn dummy_prefix_neutralized(&self) -> bool {
        self.dummy_prefix_neutralized
    }

    #[inline]
    pub(in crate::engine) fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Scores `owned_surfaces` conditioned on `reading_text` (automatically
    /// appending virtual `"。"` when active) under `self.scoring_left_context`.
    pub(in crate::engine) fn score_reading_owned(
        &self,
        reranker: &dyn SentenceReranker,
        reading_text: &str,
        owned_surfaces: &[String],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        if self.virtual_period.is_some() {
            let scoring_reading = format!("{reading_text}。");
            let scoring_surfaces: Vec<String> =
                owned_surfaces.iter().map(|s| format!("{s}。")).collect();
            let refs: Vec<&str> = scoring_surfaces.iter().map(String::as_str).collect();
            reranker.score_candidates_with_reading(
                self.scoring_left_context,
                &scoring_reading,
                &refs,
                budget_ms,
            )
        } else {
            let refs: Vec<&str> = owned_surfaces.iter().map(String::as_str).collect();
            reranker.score_candidates_with_reading(
                self.scoring_left_context,
                reading_text,
                &refs,
                budget_ms,
            )
        }
    }

    /// Scores pre-built surface slices (`veto`, `stray`) via
    /// [`SentenceReranker::score_candidates_with_reading`] (`reading = ""`),
    /// preserving `PrefixKvCache` prefix coherence and shared-prefix `lm_head`
    /// skipping (`score_candidates_relative`) on context-free batches.
    #[inline]
    pub(in crate::engine) fn score_surface_batch(
        &self,
        reranker: &dyn SentenceReranker,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        reranker.score_candidates_with_reading(self.scoring_left_context, "", surfaces, budget_ms)
    }
}
