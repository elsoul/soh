//! Zero-extra-latency first-order multi-span segment recombination across
//! shortlisted `Pass 1` LM-scored candidates.

use crate::candidate::SentencePath;

use super::FactorizedOverride;
use crate::engine::priors::ReadingSpan;
use crate::engine::shortlist::segment_reading_byte_ranges;

/// Minimum net cost improvement (`net_delta <= -RECOMB_MIN_EDIT_GAIN`, ~0.51–0.64 nats)
/// required for an individual single-span edit to participate in unverified
/// multi-span first-order recombination.
const RECOMB_MIN_EDIT_GAIN: i64 = 75;

#[allow(clippy::too_many_arguments)]
pub(super) fn try_recombine_shortlist_edits(
    base_idx: usize,
    base_path: &SentencePath,
    base_words: &[(ReadingSpan, &str, &str)],
    topk_edits: Vec<Vec<(ReadingSpan, String)>>,
    orig_base_costs: &[i64],
    adjusted_scores: &[f64],
    base_adjusted: f64,
    alpha: f64,
    best_normal_rank: usize,
    owned_surfaces: &[String],
) -> Option<FactorizedOverride> {
    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, base_words);

    struct SpanEdit {
        start: usize,
        end: usize,
        seg_idx: usize,
        net_delta: i64,
        alt_surf: String,
    }

    let p0_orig_cost = orig_base_costs[0];
    let mut candidate_edits: Vec<SpanEdit> = Vec::new();
    for (rank, edits) in topk_edits.into_iter().enumerate().skip(1) {
        if edits.len() != 1 {
            continue;
        }
        let ((e_start, e_end), alt_surf) = edits.into_iter().next().unwrap();
        let Some(seg_idx) = seg_byte_ranges
            .iter()
            .position(|&(s_start, s_end)| s_start <= e_start && e_start < e_end && e_end <= s_end)
        else {
            continue;
        };
        let delta_cost = orig_base_costs[rank].saturating_sub(p0_orig_cost);
        let delta_lm = adjusted_scores[rank] - base_adjusted;
        let net_delta = delta_cost.saturating_sub((delta_lm * alpha).round() as i64);
        if net_delta <= -RECOMB_MIN_EDIT_GAIN {
            candidate_edits.push(SpanEdit {
                start: e_start,
                end: e_end,
                seg_idx,
                net_delta,
                alt_surf,
            });
        }
    }

    candidate_edits.sort_by(|a, b| {
        a.net_delta
            .cmp(&b.net_delta)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });
    let mut chosen_edits: Vec<SpanEdit> = Vec::new();
    for ed in candidate_edits {
        let overlaps = chosen_edits
            .iter()
            .any(|c| ed.start < c.end && c.start < ed.end);
        if !overlaps {
            chosen_edits.push(ed);
        }
    }

    if chosen_edits.len() < 2 {
        return None;
    }
    let best_normal_gain = orig_base_costs[best_normal_rank]
        .saturating_sub(p0_orig_cost)
        .saturating_sub(
            ((adjusted_scores[best_normal_rank] - base_adjusted) * alpha).round() as i64,
        );
    let recomb_gain: i64 = chosen_edits
        .iter()
        .fold(0i64, |acc, ed| acc.saturating_add(ed.net_delta));
    if recomb_gain >= best_normal_gain {
        return None;
    }

    chosen_edits.sort_by_key(|ed| ed.start);
    let mut replacements: Vec<(usize, String)> = Vec::new();
    let mut recombined_surface = String::new();
    for (seg_idx, w_range) in base_path.segments.iter().enumerate() {
        let w_end_bound = w_range.end.min(base_words.len());
        if w_range.start >= w_end_bound {
            continue;
        }
        let has_edit = chosen_edits.iter().any(|ed| ed.seg_idx == seg_idx);
        if !has_edit {
            for &(_, _, w_surf) in &base_words[w_range.start..w_end_bound] {
                recombined_surface.push_str(w_surf);
            }
            continue;
        }
        let mut seg_surf = String::new();
        let mut wi = w_range.start;
        while wi < w_end_bound {
            let (w_start, _w_end) = base_words[wi].0;
            if let Some(ed) = chosen_edits
                .iter()
                .find(|ed| ed.seg_idx == seg_idx && ed.start == w_start)
            {
                seg_surf.push_str(&ed.alt_surf);
                let prev_wi = wi;
                while wi < w_end_bound && base_words[wi].0 .1 <= ed.end {
                    wi += 1;
                }
                if wi == prev_wi {
                    wi += 1;
                }
            } else {
                seg_surf.push_str(base_words[wi].2);
                wi += 1;
            }
        }
        recombined_surface.push_str(&seg_surf);
        replacements.push((seg_idx, seg_surf));
    }
    if owned_surfaces.iter().any(|s| s == &recombined_surface) {
        None
    } else {
        Some(FactorizedOverride {
            base_path_idx: base_idx,
            replacements,
        })
    }
}
