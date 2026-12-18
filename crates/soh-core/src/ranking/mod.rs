//! Context-aware word-pair and word-preference ranker ([`PairRanker`]).
//!
//! Reads `section::RANKING` of a v2 [`Dictionary`] with zero startup allocation,
//! scores paths in [`Ranker::choose_sentence`], and ranks segment candidates in
//! [`Ranker::rank`] while preserving every [`DictionaryFirstRanker`] invariant.

mod cross_boundary;
mod decompose;
mod intra_clause;
mod morphosyntax;
mod score;

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use crate::candidate::{
    best_non_emoji_dictionary, rank_candidates, Candidate, CandidateSource, DictionaryFirstRanker,
    Ranker, RankerNeeds, SegmentRequest, SentenceRequest, Word, UNRANKED_COST,
};
use crate::dict::Dictionary;

pub(crate) use cross_boundary::{intra_clause_sentence_pair_deltas, neighbor_pair_bonuses};
pub(crate) use decompose::is_decomposable_in_dictionary;
pub(crate) use intra_clause::extract_intra_clause_left_words;
pub(crate) use morphosyntax::morphosyntax_penalty;

use morphosyntax::{
    detached_kana_digit_path_penalty, is_high_cost_multi_word_digit_composed,
    is_unnatural_digit_composed,
};
use score::{score_span, MatchCache};

#[cfg(test)]
use crate::candidate::SentencePath;
#[cfg(test)]
use crate::dict::ranking::{
    POS_ADJ_GARU, POS_AUX, POS_NOMINAL, POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL,
    POS_SYMBOL, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED, POS_VERB_HOJO_POLITE,
};
#[cfg(test)]
use decompose::decompose_word;
#[cfg(test)]
use score::is_te_aux_verb;

/// Hard cap on the number of whole-reading paths requested by [`PairRanker`].
pub const MAX_RERANK_N: usize = 64;

/// Longest compound surface (in Unicode scalar values) decomposed into
/// dictionary words when `FLAG_DECOMPOSE` is enabled.
pub const MAX_DECOMPOSE_CHARS: usize = 16;

/// Maximum dictionary entry inspections per compound-word decomposition DFS.
pub const MAX_DECOMPOSE_STEPS: usize = 512;

/// Ranks whole-reading paths and segment candidates using the word-pair and
/// word-preference table embedded in a format version 2 [`Dictionary`].
///
/// Cloning or creating `PairRanker` is O(1) (`Dictionary` is `Arc`-backed)
/// and performs no heap allocation or table construction.
#[derive(Clone)]
pub struct PairRanker {
    dictionary: Dictionary,
}

impl PairRanker {
    /// Creates a ranker backed by `dictionary`. When `dictionary` carries no
    /// ranking section, ranking falls back to [`DictionaryFirstRanker`].
    pub fn new(dictionary: Dictionary) -> PairRanker {
        PairRanker { dictionary }
    }
}

impl Ranker for PairRanker {
    fn needs(&self) -> RankerNeeds {
        let sentence_paths = self
            .dictionary
            .ranking_view()
            .map_or(0, |r| (r.rerank_n() as usize).min(MAX_RERANK_N));
        RankerNeeds {
            sentence_paths,
            words: true,
        }
    }

    fn sentence_costs(&self, sentence: &SentenceRequest<'_>) -> Vec<i64> {
        let Some(ranking) = self.dictionary.ranking_view() else {
            return sentence.paths.iter().map(|path| path.cost).collect();
        };
        if sentence.paths.is_empty() {
            return Vec::new();
        }
        let dict_view = self.dictionary.view();
        let mut cache: MatchCache<'_> = HashMap::new();
        let mut word_pairs: Vec<(&str, &str)> = Vec::new();
        let mut costs = Vec::with_capacity(sentence.paths.len());

        for path in sentence.paths {
            let bonus = if ranking.word_count() > 0 {
                word_pairs.clear();
                word_pairs.extend(
                    path.words
                        .iter()
                        .map(|w| (w.surface.as_str(), w.reading.as_str())),
                );
                score_span(
                    dict_view,
                    ranking,
                    &word_pairs,
                    0..word_pairs.len(),
                    None,
                    &mut cache,
                )
            } else {
                0
            };
            let penalty = morphosyntax_penalty(ranking, path)
                .saturating_add(detached_kana_digit_path_penalty(dict_view, ranking, path));
            costs.push(path.cost.saturating_sub(bonus).saturating_add(penalty));
        }
        costs
    }

    fn choose_sentence(&self, sentence: &SentenceRequest<'_>) -> usize {
        if self.dictionary.ranking_view().is_none() || sentence.paths.is_empty() {
            return 0;
        }
        let costs = self.sentence_costs(sentence);
        let mut best_index = 0usize;
        let mut best_effective = i64::MAX;
        for (index, effective) in costs.into_iter().enumerate() {
            if effective < best_effective {
                best_effective = effective;
                best_index = index;
            }
        }
        best_index
    }

    fn rank(&self, request: &SegmentRequest<'_>, candidates: &[Candidate]) -> Vec<usize> {
        self.rank_with_bonuses(request, candidates, &[])
    }

    fn rank_with_bonuses(
        &self,
        request: &SegmentRequest<'_>,
        candidates: &[Candidate],
        bonuses: &[i64],
    ) -> Vec<usize> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let Some(ranking) = self.dictionary.ranking_view() else {
            return DictionaryFirstRanker.rank_with_bonuses(request, candidates, bonuses);
        };
        let dict_view = self.dictionary.view();
        let window = usize::from(ranking.window());

        let (left_before, left_ctx, right_ctx): (Option<(&str, &str)>, &[Word], &[Word]) = request
            .sentence
            .and_then(|ctx| {
                let path = ctx.paths.get(ctx.chosen)?;
                let seg = path.segments.get(ctx.segment)?;
                let left_start = seg.start.saturating_sub(window);
                let right_end = seg.end.saturating_add(window).min(path.words.len());
                let before = (left_start > 0)
                    .then(|| path.words.get(left_start - 1))
                    .flatten()
                    .map(|w| (w.surface.as_str(), w.reading.as_str()));
                Some((
                    before,
                    path.words.get(left_start..seg.start)?,
                    path.words.get(seg.end..right_end)?,
                ))
            })
            .unwrap_or((None, &[], &[]));

        let mut cache: MatchCache<'_> = HashMap::new();
        let mut local: Vec<(&str, &str)> = Vec::new();
        let mut eff_costs: Vec<i64> = Vec::with_capacity(candidates.len());

        for (index, candidate) in candidates.iter().enumerate() {
            let extra = bonuses.get(index).copied().unwrap_or(0);
            if candidate.cost == UNRANKED_COST {
                eff_costs.push(UNRANKED_COST);
                continue;
            }
            if candidate.words.is_empty() {
                eff_costs.push(candidate.cost.saturating_sub(extra));
                continue;
            }
            local.clear();
            local.extend(
                left_ctx
                    .iter()
                    .map(|w| (w.surface.as_str(), w.reading.as_str())),
            );
            let cand_start = local.len();
            local.extend(
                candidate
                    .words
                    .iter()
                    .map(|w| (w.surface.as_str(), w.reading.as_str())),
            );
            let cand_end = local.len();
            local.extend(
                right_ctx
                    .iter()
                    .map(|w| (w.surface.as_str(), w.reading.as_str())),
            );

            let bonus = score_span(
                dict_view,
                ranking,
                &local,
                cand_start..cand_end,
                left_before,
                &mut cache,
            );
            eff_costs.push(candidate.cost.saturating_sub(bonus).saturating_sub(extra));
        }

        let demoted = (!request.reading.bytes().any(|b| b.is_ascii_digit())).then(|| {
            let non_digit_base_best = best_non_emoji_dictionary(candidates, &eff_costs)
                .filter(|&i| {
                    candidates[i].source == CandidateSource::BaseVocabulary
                        && !candidates[i].surface.bytes().any(|b| b.is_ascii_digit())
                })
                .map(|i| (i, eff_costs[i]));
            candidates
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if non_digit_base_best.is_some_and(|(best_i, _)| best_i == i) {
                        return false;
                    }
                    is_unnatural_digit_composed(dict_view, ranking, c)
                        || non_digit_base_best.is_some_and(|(_, best_cost)| {
                            is_high_cost_multi_word_digit_composed(
                                dict_view,
                                c,
                                eff_costs[i],
                                best_cost,
                            )
                        })
                })
                .collect::<Vec<bool>>()
        });
        rank_candidates(candidates, &eff_costs, demoted.as_deref())
    }
}
