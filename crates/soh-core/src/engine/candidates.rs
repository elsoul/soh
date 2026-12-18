//! Per-segment lazy candidate listing, fixed-extent single-segment conversion,
//! and neighbor-aware `PairRanker` + `ConversionBias` candidate ranking.

use std::ops::Range;
use std::sync::Arc;

use crate::candidate::{
    Candidate, CandidateSource, SegmentRequest, SentenceContext, UNRANKED_COST,
};
use crate::composer::Reading;
use crate::context::{ConversionBias, EphemeralVocabularyGenerator};
use crate::generate::{generate_n_omission_candidates, MAX_READING_CHARS};
use crate::ranking::{extract_intra_clause_left_words, neighbor_pair_bonuses};
use crate::text::to_katakana;

use super::segments::{insert_n_omission_candidates, is_permutation, merge_duplicates, put_first};
use super::veto::current_clause_left_context;
use super::{ConversionPlan, ConvertedSegment, Engine, ListedCandidate};

impl Engine {
    /// Builds the candidate list of one segment of a plan. `None` when the
    /// plan has no such segment.
    pub fn list(
        &self,
        reading: &Reading,
        plan: &ConversionPlan,
        index: usize,
    ) -> Option<ConvertedSegment> {
        let segment = plan.segments.get(index)?;
        if !segment.searched {
            return Some(self.unsearched_segment(reading, segment.range.clone()));
        }
        let prev_surface = index
            .checked_sub(1)
            .and_then(|prev| plan.segments.get(prev))
            .map(|prev| prev.shown.as_str());
        if let Some(clean_reading) = segment.clean_reading.as_deref() {
            return Some(self.stray_recovered_segment(
                reading,
                segment,
                clean_reading,
                prev_surface,
                plan.bias.as_deref(),
            ));
        }
        let sentence = (!plan.paths.is_empty()).then_some(SentenceContext {
            paths: &plan.paths,
            chosen: plan.chosen,
            segment: index,
        });
        Some(self.segment_with(
            reading,
            segment.range.clone(),
            segment.left_context,
            segment.right_context,
            Some(&segment.shown),
            prev_surface,
            sentence,
            plan.bias.as_deref(),
        ))
    }

    /// Converts a range of a reading as one segment whose extent the user
    /// fixed (contract section 4.5).
    pub fn convert_as_one(&self, reading: &Reading, range: Range<usize>) -> ConvertedSegment {
        self.convert_as_one_with(reading, range, None, None)
    }

    /// Like [`Engine::convert_as_one`], applying an optional frozen snapshot
    /// of session work context, short-term adaptation, and personal learning.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn convert_as_one_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        prev_surface: Option<&str>,
        bias: Option<Arc<ConversionBias>>,
    ) -> ConvertedSegment {
        self.convert_as_one_with_neighbors(reading, range, prev_surface, &[], &[], bias)
    }

    /// Like [`Engine::convert_as_one_with`], also preserving `PairRanker`
    /// collocation cues from surrounding `(surface, reading)` segments in the
    /// active conversion while keeping `SegmentRequest::sentence == None`.
    pub(crate) fn convert_as_one_with_neighbors(
        &self,
        reading: &Reading,
        range: Range<usize>,
        prev_surface: Option<&str>,
        left_neighbors: &[(&str, &str)],
        right_neighbors: &[(&str, &str)],
        bias: Option<Arc<ConversionBias>>,
    ) -> ConvertedSegment {
        if range.len() > MAX_READING_CHARS {
            return self.unsearched_segment(reading, range);
        }
        let left_context = Some(self.dictionary.specials().bos_right);
        let spelling = reading.spelling(range.clone(), &self.romaji);
        let request = SegmentRequest {
            reading: reading.slice(range.clone()),
            spelling: &spelling,
            left_context,
            right_context: None,
            with_words: self.ranker.needs().words || bias.is_some(),
            sentence: None,
        };
        let mut candidates = self.candidates_with_neighbors(
            &request,
            prev_surface,
            left_neighbors,
            right_neighbors,
            bias.as_deref(),
        );
        insert_n_omission_candidates(
            &mut candidates,
            generate_n_omission_candidates(
                &self.dictionary,
                reading,
                range.clone(),
                left_context,
                None,
            ),
        );
        ConvertedSegment {
            range,
            spelling,
            candidates,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn segment_with(
        &self,
        reading: &Reading,
        range: Range<usize>,
        left_context: Option<u16>,
        right_context: Option<u16>,
        shown: Option<&str>,
        prev_surface: Option<&str>,
        sentence: Option<SentenceContext<'_>>,
        bias: Option<&ConversionBias>,
    ) -> ConvertedSegment {
        let spelling = reading.spelling(range.clone(), &self.romaji);
        let request = SegmentRequest {
            reading: reading.slice(range.clone()),
            spelling: &spelling,
            left_context,
            right_context,
            with_words: self.ranker.needs().words || bias.is_some(),
            sentence,
        };
        let mut candidates = self.candidates_with(&request, prev_surface, bias);
        insert_n_omission_candidates(
            &mut candidates,
            generate_n_omission_candidates(
                &self.dictionary,
                reading,
                range.clone(),
                left_context,
                right_context,
            ),
        );
        if let Some(shown) = shown {
            put_first(&mut candidates, shown);
        }
        ConvertedSegment {
            range,
            spelling,
            candidates,
        }
    }

    /// A segment that is too long to search: the reading, and its katakana
    /// when that differs.
    fn unsearched_segment(&self, reading: &Reading, range: Range<usize>) -> ConvertedSegment {
        let text = reading.slice(range.clone());
        let mut candidates = vec![ListedCandidate {
            id: 1,
            surface: text.to_owned(),
            source: CandidateSource::KanaFallback,
            cost: UNRANKED_COST,
            typo_recovered: false,
        }];
        let katakana = to_katakana(text);
        if katakana != text {
            candidates.push(ListedCandidate {
                id: 2,
                surface: katakana,
                source: CandidateSource::KatakanaFallback,
                cost: UNRANKED_COST,
                typo_recovered: false,
            });
        }
        ConvertedSegment {
            spelling: reading.spelling(range.clone(), &self.romaji),
            range,
            candidates,
        }
    }

    /// Builds the candidate list for one segment, in display order.
    pub fn candidates(&self, request: &SegmentRequest<'_>) -> Vec<ListedCandidate> {
        self.candidates_with(request, None, None)
    }

    pub(in crate::engine) fn candidates_with(
        &self,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        bias: Option<&ConversionBias>,
    ) -> Vec<ListedCandidate> {
        self.candidates_with_neighbors(request, prev_surface, &[], &[], bias)
    }

    fn candidates_with_neighbors(
        &self,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        left_neighbors: &[(&str, &str)],
        right_neighbors: &[(&str, &str)],
        bias: Option<&ConversionBias>,
    ) -> Vec<ListedCandidate> {
        let ranked = self.ranked_candidates_with_neighbors(
            request,
            prev_surface,
            left_neighbors,
            right_neighbors,
            bias,
            true,
        );
        ranked
            .into_iter()
            .map(|(orig_idx, candidate)| ListedCandidate {
                id: orig_idx as u64 + 1,
                surface: candidate.surface,
                source: candidate.source,
                cost: candidate.cost,
                typo_recovered: false,
            })
            .collect()
    }

    fn ranked_candidates_with_neighbors(
        &self,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        left_neighbors: &[(&str, &str)],
        right_neighbors: &[(&str, &str)],
        bias: Option<&ConversionBias>,
        include_personal_oov: bool,
    ) -> Vec<(usize, Candidate)> {
        let mut generated: Vec<Candidate> = Vec::new();
        for generator in &self.generators {
            generator.generate(&self.dictionary, request, &mut generated);
        }
        if let Some(bias) = bias {
            EphemeralVocabularyGenerator::new(bias.ephemeral_entries())
                .generate(request, &mut generated);
            if include_personal_oov {
                bias.generate_personal_oov_candidates(
                    self.dictionary.view(),
                    request,
                    prev_surface,
                    &mut generated,
                );
            }
        }

        let mut unique = merge_duplicates(generated);
        if unique.is_empty() {
            unique.push(Candidate::form(
                request.reading.to_owned(),
                CandidateSource::KanaFallback,
            ));
        }

        let intra_left_owned = if self.ranker.needs().sentence_paths > 0
            && left_neighbors.is_empty()
            && request.sentence.is_none_or(|ctx| ctx.segment == 0)
        {
            let raw_ctx = bias.and_then(ConversionBias::lm_left_context);
            let clause_ctx = current_clause_left_context(raw_ctx);
            let words =
                extract_intra_clause_left_words(self.dictionary.view(), raw_ctx, clause_ctx);
            if let Some(last) = words.last() {
                if last.is_bridge {
                    let start = words.len().saturating_sub(2);
                    words[start..].to_vec()
                } else {
                    let req_starts_with_particle =
                        self.dictionary.ranking_view().is_some_and(|_| {
                            request
                                .reading
                                .starts_with(['を', 'が', 'に', 'へ', 'で', 'と', 'の', 'な', 'て'])
                        });
                    let req_has_bound_suffix = matches!(
                        last.pos_cls,
                        crate::dict::ranking::POS_NOMINAL | crate::dict::ranking::POS_PROPER_NOUN
                    ) && last.right != 0
                        && self.dictionary.ranking_view().is_some_and(|rv| {
                            let dv = self.dictionary.view();
                            unique.iter().any(|c| {
                                c.words.first().is_some_and(|w| {
                                    w.from_dictionary
                                        && rv.pos_class(w.left) == crate::dict::ranking::POS_OTHER
                                        && !dv.is_boundary(last.right, w.left)
                                })
                            })
                        });
                    if req_starts_with_particle || req_has_bound_suffix {
                        vec![last.clone()]
                    } else {
                        Vec::new()
                    }
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let intra_left_refs: Vec<(&str, &str)> = intra_left_owned
            .iter()
            .map(|w| (w.surface.as_str(), w.reading.as_str()))
            .collect();
        let effective_left = if !intra_left_refs.is_empty() {
            intra_left_refs.as_slice()
        } else {
            left_neighbors
        };
        let neighbor_bonuses =
            neighbor_pair_bonuses(&self.dictionary, &unique, effective_left, right_neighbors);
        let mut order = match (bias, neighbor_bonuses.is_empty()) {
            (Some(bias), true) => {
                let bonuses =
                    bias.candidate_bonuses(self.dictionary.view(), request, prev_surface, &unique);
                self.ranker.rank_with_bonuses(request, &unique, &bonuses)
            }
            (Some(bias), false) => {
                let mut bonuses =
                    bias.candidate_bonuses(self.dictionary.view(), request, prev_surface, &unique);
                for (slot, extra) in bonuses.iter_mut().zip(&neighbor_bonuses) {
                    *slot = slot.saturating_add(*extra);
                }
                self.ranker.rank_with_bonuses(request, &unique, &bonuses)
            }
            (None, false) => self
                .ranker
                .rank_with_bonuses(request, &unique, &neighbor_bonuses),
            (None, true) => self.ranker.rank(request, &unique),
        };
        if !is_permutation(&order, unique.len()) {
            order = (0..unique.len()).collect();
        }

        let mut slots: Vec<Option<Candidate>> = unique.into_iter().map(Some).collect();
        let mut ranked = Vec::with_capacity(slots.len());
        for index in order {
            if let Some(candidate) = slots.get_mut(index).and_then(Option::take) {
                ranked.push((index, candidate));
            }
        }
        ranked
    }
}
