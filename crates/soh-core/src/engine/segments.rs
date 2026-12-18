//! Lattice path-to-segment construction and candidate-list ordering utilities.

use std::collections::HashMap;

use crate::candidate::{Candidate, CandidateSource, SentencePath, UNRANKED_COST};
use crate::dict::View;
use crate::generate::word_of;
use crate::lattice::{Lattice, Node};

use super::{ListedCandidate, SegmentPlan};

/// A path over a whole reading as a ranker sees it: its words, and where the
/// dictionary's boundary table starts a segment.
pub(in crate::engine) fn sentence_path(
    lattice: &Lattice<'_>,
    cost: i64,
    path: &[u32],
) -> SentencePath {
    let nodes: Vec<&Node> = path
        .iter()
        .filter_map(|&index| lattice.node(index))
        .collect();
    let mut segments = Vec::new();
    let mut start = 0usize;
    for (index, pair) in nodes.windows(2).enumerate() {
        if let [before, after] = pair {
            if lattice.is_boundary(before, after) {
                segments.push(start..index + 1);
                start = index + 1;
            }
        }
    }
    if start < nodes.len() {
        segments.push(start..nodes.len());
    }
    SentencePath {
        cost,
        words: nodes.iter().map(|node| word_of(lattice, node)).collect(),
        segments,
    }
}

/// Builds [`SegmentPlan`] entries together with per-segment lattice transition
/// costs and trailing word right-context IDs over `0..lattice.len()`.
pub(in crate::engine) fn build_segments_with_metrics(
    lattice: &Lattice<'_>,
    path: &[u32],
    range_start: usize,
    view: View<'_>,
) -> Option<(Vec<SegmentPlan>, Vec<i64>, Vec<u16>)> {
    let specials = *view.specials();
    let mut segments = Vec::new();
    let mut seg_lattice_costs = Vec::new();
    let mut seg_last_right_ids = Vec::new();
    let mut segment_start = 0usize;
    let mut left_context = Some(specials.bos_right);
    let mut prev_right = specials.bos_right;
    let mut seg_cost = 0i64;
    let mut shown = String::new();
    let mut nodes = path
        .iter()
        .filter_map(|&index| lattice.node(index))
        .peekable();
    while let Some(node) = nodes.next() {
        seg_cost = seg_cost
            .saturating_add(i64::from(view.connection(prev_right, node.left)))
            .saturating_add(i64::from(node.cost));
        prev_right = node.right;
        lattice.write_output(node, &mut shown);
        let next = nodes.peek().copied();
        if next.is_some_and(|next| !lattice.is_boundary(node, next)) {
            continue;
        }
        let right_id = next.map_or(specials.eos_left, |next| next.left);
        let full_seg_cost =
            seg_cost.saturating_add(i64::from(view.connection(node.right, right_id)));
        segments.push(SegmentPlan {
            range: range_start + segment_start..range_start + node.end,
            left_context,
            right_context: Some(right_id),
            shown: std::mem::take(&mut shown),
            searched: true,
            clean_reading: None,
            raw_fallback: None,
        });
        seg_lattice_costs.push(full_seg_cost);
        seg_last_right_ids.push(node.right);
        segment_start = node.end;
        left_context = Some(node.right);
        seg_cost = 0;
    }
    if segment_start != lattice.len() || segments.is_empty() {
        return None;
    }
    Some((segments, seg_lattice_costs, seg_last_right_ids))
}

/// Builds plain [`SegmentPlan`] entries from a lattice path covering `0..lattice.len()`.
pub(in crate::engine) fn build_plain_segments(
    lattice: &Lattice<'_>,
    path: &[u32],
    range_start: usize,
    view: View<'_>,
) -> Option<Vec<SegmentPlan>> {
    build_segments_with_metrics(lattice, path, range_start, view).map(|(segs, _, _)| segs)
}

/// Makes `shown` the first candidate of a list, keeping the order of the others.
pub(in crate::engine) fn put_first(candidates: &mut Vec<ListedCandidate>, shown: &str) {
    match candidates.iter().position(|c| c.surface == shown) {
        Some(0) => {}
        Some(position) => {
            let candidate = candidates.remove(position);
            candidates.insert(0, candidate);
        }
        None => {
            let id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
            candidates.insert(
                0,
                ListedCandidate {
                    id,
                    surface: shown.to_owned(),
                    source: CandidateSource::Composed,
                    cost: UNRANKED_COST,
                    typo_recovered: false,
                },
            );
        }
    }
}

/// Moves `surface` to display index `target_idx` (or inserts it there with a
/// fresh unique candidate id), preserving the relative order of all others.
pub(in crate::engine) fn put_at_index(
    candidates: &mut Vec<ListedCandidate>,
    target_idx: usize,
    surface: &str,
    source: CandidateSource,
) {
    let idx = target_idx.min(candidates.len());
    match candidates.iter().position(|c| c.surface == surface) {
        Some(pos) if pos == idx => {}
        Some(pos) => {
            let item = candidates.remove(pos);
            let insert_at = target_idx.min(candidates.len());
            candidates.insert(insert_at, item);
        }
        None => {
            let id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
            candidates.insert(
                idx,
                ListedCandidate {
                    id,
                    surface: surface.to_owned(),
                    source,
                    cost: UNRANKED_COST,
                    typo_recovered: false,
                },
            );
        }
    }
}

pub(in crate::engine) fn merge_duplicates(generated: Vec<Candidate>) -> Vec<Candidate> {
    let mut unique: Vec<Candidate> = Vec::with_capacity(generated.len());
    let mut position: HashMap<String, usize> = HashMap::with_capacity(generated.len());
    for candidate in generated {
        if candidate.surface.is_empty() {
            continue;
        }
        match position.get(&candidate.surface) {
            Some(&index) => {
                if let Some(kept) = unique.get_mut(index) {
                    if candidate.cost < kept.cost {
                        *kept = candidate;
                    }
                }
            }
            None => {
                position.insert(candidate.surface.clone(), unique.len());
                unique.push(candidate);
            }
        }
    }
    unique
}

pub(in crate::engine) fn is_permutation(order: &[usize], len: usize) -> bool {
    if order.len() != len {
        return false;
    }
    let mut seen = vec![false; len];
    for &index in order {
        match seen.get_mut(index) {
            Some(slot) if !*slot => *slot = true,
            _ => return false,
        }
    }
    true
}

/// Inserts penalized, `typo_recovered = true` single-word dictionary candidates
/// generated from keystroke-proven `n`/`nn` omission sites in cost order ahead
/// of trailing script-form fallbacks without displacing a leading `KanaFallback`.
pub(in crate::engine) fn insert_n_omission_candidates(
    candidates: &mut Vec<ListedCandidate>,
    extras: Vec<Candidate>,
) {
    if extras.is_empty() {
        return;
    }
    let keep_first_kana = candidates
        .first()
        .is_some_and(|c| c.source == CandidateSource::KanaFallback);
    let mut next_id = candidates.iter().map(|c| c.id).max().unwrap_or(0) + 1;
    for cand in extras {
        if candidates
            .iter()
            .any(|existing| existing.surface == cand.surface)
        {
            continue;
        }
        let mut pos = candidates
            .iter()
            .position(|existing| existing.source.is_script_form() || existing.cost > cand.cost)
            .unwrap_or(candidates.len());
        if keep_first_kana {
            pos = pos.max(1);
        }
        candidates.insert(
            pos,
            ListedCandidate {
                id: next_id,
                surface: cand.surface,
                source: cand.source,
                cost: cand.cost,
                typo_recovered: true,
            },
        );
        next_id += 1;
    }
}
