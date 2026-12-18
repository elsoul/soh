//! Stage-4 Pass-2 and Pass-3 coordinate-ascent beam refinement around the
//! strongest current node sequence (`strict_splice` or `anchor`), sharing
//! [`TaperRefPath`] and [`WordPriorCache`] with Pass-1 reranking.

mod bunsetsu;
mod evaluate;
mod select;
mod subspans;

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::time::Instant;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::context::ConversionBias;
use crate::lattice::Lattice;

use crate::engine::priors::{TaperRefPath, WordPriorCache};
use crate::engine::scoring_ctx::ScoringContext;
use crate::engine::segments::sentence_path;
use crate::engine::splice::SplicedNodePath;
use crate::engine::Engine;

pub(in crate::engine) struct BeamBatchResult {
    pub(in crate::engine) tested_splice: bool,
    pub(in crate::engine) newly_scored: Vec<SplicedNodePath>,
    pub(in crate::engine) promoted_in_new: Option<usize>,
}

pub(in crate::engine) enum BeamRefineOutcome {
    SkippedOrTimedOut,
    ScoredBatch(BeamBatchResult),
}

/// `(sentence_path, path_nodes, span_bucket, is_bunsetsu_top3)`
pub(super) type FreshPoolItem = (SentencePath, Vec<u32>, usize, bool);

pub(super) struct BeamHarvestCtx<'a> {
    pub(super) lattice: &'a Lattice<'a>,
    pub(super) paths: &'a [SentencePath],
    pub(super) path_nodes: &'a [Vec<u32>],
    pub(super) scores: &'a [Option<f64>],
    pub(super) p0_idx: usize,
    pub(super) anchor_idx: usize,
    pub(super) probe_center_nodes: &'a [u32],
    pub(super) probe_center_path: &'a SentencePath,
    pub(super) bos: Option<u16>,
    pub(super) eos: Option<u16>,
    pub(super) has_left_ctx: bool,
    pub(super) is_long_multi_clause: bool,
    pub(super) is_long_5p_beam: bool,
    pub(super) lm_left_context: Option<&'a str>,
    pub(super) bias: Option<&'a ConversionBias>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_beam_spliced(
    lattice: &Lattice<'_>,
    center_nodes: &[u32],
    replace_range: Range<usize>,
    sub_nodes: &[u32],
    bos: Option<u16>,
    eos: Option<u16>,
    bucket: usize,
    is_top3: bool,
    fresh_pool: &mut Vec<FreshPoolItem>,
    pool_seen: &mut HashSet<String>,
) -> bool {
    let n_w = center_nodes.len();
    let mut spliced = Vec::with_capacity(n_w - replace_range.len() + sub_nodes.len());
    spliced.extend_from_slice(&center_nodes[..replace_range.start]);
    spliced.extend_from_slice(sub_nodes);
    spliced.extend_from_slice(&center_nodes[replace_range.end..]);
    if let Some(fc) = lattice.path_cost(&spliced, bos, eos) {
        let sp = sentence_path(lattice, fc, &spliced);
        if pool_seen.insert(sp.surface()) {
            fresh_pool.push((sp, spliced, bucket, is_top3));
            return true;
        }
    }
    false
}

impl Engine {
    /// Coordinate-ascent beam refinement (`K_2 <= max_batch_k`, Pass 2 & Pass 3)
    /// executed on multi-clause (`>= 3` segments, or `2` segments when Pass 1
    /// moved off `P_0`) sentences.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn try_refine_stage4_beam(
        &self,
        reading_text: &str,
        lattice: &Lattice<'_>,
        paths: &[SentencePath],
        path_nodes: &[Vec<u32>],
        pre_lm_costs: &[i64],
        post_lm_costs: &[i64],
        scores: &[Option<f64>],
        anchor_idx: usize,
        strict_splice: Option<&SplicedNodePath>,
        relaxed_splice: Option<&SplicedNodePath>,
        bias: Option<&ConversionBias>,
        reranker: &dyn SentenceReranker,
        scoring_ctx: ScoringContext<'_>,
        max_batch_k: usize,
        rem_budget_ms: u32,
    ) -> BeamRefineOutcome {
        let beam_t0 = Instant::now();
        let lm_left_context = scoring_ctx.raw_left_context();
        let scored_count = scores.iter().filter(|s| s.is_some()).count();
        if scored_count == 0 || max_batch_k <= 1 {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let Some(anchor_base_path) = paths.get(anchor_idx) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let Some(&anchor_post) = post_lm_costs.get(anchor_idx) else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let Some((p0_idx, &p0_pre_raw)) = pre_lm_costs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| scores.get(idx).copied().flatten().is_some())
            .min_by_key(|&(idx, &c)| (c, idx))
        else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let view = self.dictionary.view();
        let has_left_ctx = lm_left_context.is_some_and(|c| !c.trim().is_empty());
        let allow_two_seg_refinement = anchor_base_path.segments.len() == 2
            && (anchor_idx != p0_idx || strict_splice.is_some());
        if anchor_base_path.segments.len() < 3 && !allow_two_seg_refinement {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }
        let p0_path = &paths[p0_idx];
        let specials = *view.specials();

        let mut prior_cache = WordPriorCache::default();
        let p0_ref = TaperRefPath::new(view, p0_path, lm_left_context, &mut prior_cache);

        let mut already_scored: HashSet<String> = HashSet::with_capacity(scored_count + 8);
        for (idx, sc) in scores.iter().enumerate() {
            if sc.is_some() {
                if let Some(p) = paths.get(idx) {
                    already_scored.insert(p.surface());
                }
            }
        }

        // Batch slot 0 is ALWAYS `paths[anchor_idx]` so Pass-2 / Pass-3 comparisons
        // share the exact same prefix tree and baseline cost offset `anchor_post`.
        let mut cands: Vec<(SentencePath, Vec<u32>)> = Vec::with_capacity(max_batch_k);
        let mut batch_seen: HashSet<String> = HashSet::with_capacity(max_batch_k + 4);
        batch_seen.insert(anchor_base_path.surface());
        let Some(anchor_nodes_vec) = path_nodes.get(anchor_idx).cloned() else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        cands.push((anchor_base_path.clone(), anchor_nodes_vec));

        let mut tested_splice = false;
        for sp in [strict_splice, relaxed_splice].into_iter().flatten() {
            if cands.len() >= max_batch_k {
                break;
            }
            let s = sp.path.surface();
            if !already_scored.contains(&s) && batch_seen.insert(s) {
                cands.push((sp.path.clone(), sp.nodes.clone()));
                tested_splice = true;
            }
        }

        let Some(probe_center_nodes): Option<&[u32]> = strict_splice
            .map(|sp| sp.nodes.as_slice())
            .or_else(|| path_nodes.get(anchor_idx).map(Vec::as_slice))
        else {
            return BeamRefineOutcome::SkippedOrTimedOut;
        };
        let probe_center_path = strict_splice.map(|sp| &sp.path).unwrap_or(anchor_base_path);
        let n_w = probe_center_nodes.len();
        let mut fresh_pool: Vec<FreshPoolItem> = Vec::new();
        let mut pool_lm_credits: HashMap<String, i64> = HashMap::new();
        let mut pool_seen = already_scored;
        for (p, _) in &cands {
            pool_seen.insert(p.surface());
        }

        let reading_chars = reading_text.chars().count();
        let is_long_multi_clause = probe_center_path.segments.len() >= 5 || reading_chars >= 21;
        let is_long_5p_beam = probe_center_path.segments.len() >= 5 && reading_chars >= 25;
        if n_w >= 2 && cands.len() < max_batch_k {
            let hctx = BeamHarvestCtx {
                lattice,
                paths,
                path_nodes,
                scores,
                p0_idx,
                anchor_idx,
                probe_center_nodes,
                probe_center_path,
                bos: Some(specials.bos_right),
                eos: Some(specials.eos_left),
                has_left_ctx,
                is_long_multi_clause,
                is_long_5p_beam,
                lm_left_context,
                bias,
            };
            self.harvest_beam_word_subspans(
                &hctx,
                &mut fresh_pool,
                &mut pool_lm_credits,
                &mut pool_seen,
            );
            self.harvest_beam_bunsetsu_and_word3_subspans(&hctx, &mut fresh_pool, &mut pool_seen);
        }

        if !fresh_pool.is_empty() && cands.len() < max_batch_k {
            self.admit_beam_pool_candidates(
                reading_text,
                p0_path,
                p0_pre_raw,
                &p0_ref,
                anchor_base_path,
                anchor_idx,
                pre_lm_costs,
                strict_splice,
                probe_center_path,
                bias,
                lm_left_context,
                has_left_ctx,
                is_long_multi_clause,
                is_long_5p_beam,
                max_batch_k,
                &fresh_pool,
                &pool_lm_credits,
                &mut prior_cache,
                &mut cands,
                &mut batch_seen,
            );
        }

        if cands.len() <= 1 {
            return BeamRefineOutcome::SkippedOrTimedOut;
        }

        self.evaluate_beam_batch(
            beam_t0,
            reading_text,
            p0_idx,
            p0_path,
            p0_pre_raw,
            &p0_ref,
            anchor_idx,
            anchor_base_path,
            anchor_post,
            probe_center_path,
            scores,
            is_long_multi_clause,
            tested_splice,
            cands,
            &mut prior_cache,
            reranker,
            scoring_ctx,
            rem_budget_ms,
        )
    }
}
