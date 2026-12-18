//! Clean-hypothesis lattice preparation, clean-to-raw segment span mapping,
//! V-C transposition lookup, and recovered-segment candidate-list synthesis.

use std::collections::HashSet;
use std::ops::Range;

use crate::candidate::{
    CandidateSource, ScriptForm, SegmentRequest, SentencePath, SentenceRequest, UNRANKED_COST,
};
use crate::composer::Reading;
use crate::context::{
    base_right_transitions, segment_reading_spans, ConversionBias, CONTEXT_PLAN_PATHS,
};
use crate::dict::IndexKind;
use crate::lattice::Lattice;

use super::STRAY_CLEAN_PATHS;
use crate::engine::segments::{put_at_index, put_first, sentence_path};
use crate::engine::{ConvertedSegment, Engine, ListedCandidate, SegmentPlan};

pub(super) struct CleanHypothesis {
    pub(super) cand_text: String,
    pub(super) cand_lattice_paths: Vec<SentencePath>,
    pub(super) cand_path_nodes: Vec<Vec<u32>>,
    pub(super) cand_base_costs: Vec<i64>,
    pub(super) top_clean: Vec<usize>,
    pub(super) batch_indices: Vec<usize>,
    pub(super) threshold: f64,
    pub(super) transposed_char: Option<char>,
}

impl Engine {
    /// Maps clean segment spans back onto `range` (`0..=raw_len`) without gaps
    /// and attaches the raw stray-preserving fallback surface (`#2`) for any
    /// segment that absorbed an approved stray consonant.
    pub(super) fn map_clean_segments_to_raw<F>(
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
    pub(in crate::engine) fn stray_recovered_segment(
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
    pub(super) fn transposed_vc_kana(
        &self,
        ch: char,
        prev_pure_vowel: Option<char>,
    ) -> Option<char> {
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

    pub(super) fn prepare_clean_hypothesis(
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
