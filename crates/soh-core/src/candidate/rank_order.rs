use crate::text::is_emoji_surface;

use super::{Candidate, CandidateSource, Ranker, SegmentRequest, UNRANKED_COST};

/// Non-emoji `BaseVocabulary` candidates within this effective-cost margin of
/// the best non-emoji dictionary candidate stay ahead of exact-match symbols
/// and emoji. Provisional.
pub(crate) const BASE_BEFORE_EMOJI_MARGIN: i64 = 3_500;

/// Non-emoji `Composed` candidates within this effective-cost margin of the
/// best non-emoji dictionary candidate stay ahead of exact-match symbols and
/// emoji. Provisional.
pub(crate) const COMPOSED_BEFORE_EMOJI_MARGIN: i64 = 2_500;

/// Raw lattice cost floor identifying exact-reading `symbol.tsv` entries
/// (`SYMBOL_DICT_PRIMARY_COST = 30_600`, `SYMBOL_DICT_COST = 30_800`), strictly
/// above the maximum single-word cost (`18_271` + BOS/EOS `<= 23_500`) in the
/// lexical dictionary.
const SYMBOL_DICT_RAW_COST_FLOOR: i64 = 30_000;

fn is_exact_symbol_candidate(c: &Candidate) -> bool {
    c.source == CandidateSource::BaseVocabulary
        && c.cost >= SYMBOL_DICT_RAW_COST_FLOOR
        && c.cost < UNRANKED_COST
        && !is_emoji_surface(&c.surface)
}

/// Returns the index of the best (lowest effective cost, breaking ties by
/// generation order) non-emoji/non-symbol dictionary candidate with
/// `inner_boundaries <= usual_boundaries`, falling back to any non-emoji/non-symbol
/// dictionary candidate. Matches the anchor chosen by [`rank_candidates`].
pub(crate) fn best_non_emoji_dictionary(
    candidates: &[Candidate],
    eff_costs: &[i64],
) -> Option<usize> {
    let cost_of = |index: usize| eff_costs.get(index).copied().unwrap_or(UNRANKED_COST);
    let is_special = |index: usize| {
        candidates.get(index).is_some_and(|c| {
            (c.source == CandidateSource::BaseVocabulary && is_emoji_surface(&c.surface))
                || is_exact_symbol_candidate(c)
        })
    };
    let cheapest = (0..candidates.len())
        .filter(|&i| !candidates[i].source.is_script_form())
        .min_by_key(|&i| cost_of(i))?;
    let usual_boundaries = candidates[cheapest].inner_boundaries;
    (0..candidates.len())
        .filter(|&i| {
            !candidates[i].source.is_script_form()
                && !is_special(i)
                && candidates[i].inner_boundaries <= usual_boundaries
        })
        .min_by_key(|&i| cost_of(i))
        .or_else(|| {
            (0..candidates.len())
                .filter(|&i| !candidates[i].source.is_script_form() && !is_special(i))
                .min_by_key(|&i| cost_of(i))
        })
}

/// Shared segment-candidate ordering for [`DictionaryFirstRanker`] and
/// [`crate::ranking::PairRanker`].
///
/// Preserves every contract section 4.2 invariant:
/// - Returns a permutation of `0..candidates.len()`.
/// - Dictionary candidates precede script forms, except `KanaFallback` leads
///   when it is cheaper than the best dictionary candidate (or when no
///   dictionary candidate exists).
/// - When exact-match symbols (`symbol.tsv`) or emoji (`BaseVocabulary` +
///   [`is_emoji_surface`]) exist in the segment, they never take index 0 if any
///   normal dictionary candidate exists; exact-match symbols are placed right
///   after common dictionary candidates (`BaseVocabulary` within
///   [`BASE_BEFORE_EMOJI_MARGIN`] and `Composed` within
///   [`COMPOSED_BEFORE_EMOJI_MARGIN`] of the best normal candidate), followed by
///   exact-match emoji, and ahead of tail non-split paths and split paths. When
///   neither exists, non-split ordering is pure effective-cost order.
/// - Candidates marked in `demoted` (except the cheapest / anchor candidate)
///   are placed at the end of the dictionary bucket, after normal split paths
///   and before script forms.
pub(crate) fn rank_candidates(
    candidates: &[Candidate],
    eff_costs: &[i64],
    demoted: Option<&[bool]>,
) -> Vec<usize> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let cost_of = |index: usize| eff_costs.get(index).copied().unwrap_or(UNRANKED_COST);
    let boundaries_of = |index: usize| candidates.get(index).map_or(0, |c| c.inner_boundaries);
    let is_form = |index: &usize| {
        candidates
            .get(*index)
            .is_some_and(|c| c.source.is_script_form())
    };
    let is_exact_emoji = |index: usize| {
        candidates.get(index).is_some_and(|c| {
            c.source == CandidateSource::BaseVocabulary && is_emoji_surface(&c.surface)
        })
    };
    let is_exact_symbol =
        |index: usize| candidates.get(index).is_some_and(is_exact_symbol_candidate);
    let is_special = |index: usize| is_exact_emoji(index) || is_exact_symbol(index);
    let is_demoted = |index: usize| {
        demoted
            .and_then(|flags| flags.get(index).copied())
            .unwrap_or(false)
    };

    let (forms, mut dictionary): (Vec<usize>, Vec<usize>) =
        (0..candidates.len()).partition(is_form);
    // Stable sort by effective cost: ties stay in generation order.
    dictionary.sort_by_key(|&index| cost_of(index));

    let cheapest = dictionary.first().copied();
    let best_dictionary_cost = cheapest.map(cost_of);
    let usual_boundaries = cheapest.map_or(0, boundaries_of);

    let intrinsic_cost_of = |index: usize| {
        candidates
            .get(index)
            .map(|c| c.cost)
            .filter(|&c| c < UNRANKED_COST)
            .unwrap_or_else(|| cost_of(index))
    };
    let has_special = dictionary.iter().any(|&index| is_special(index));
    let best_non_special = dictionary
        .iter()
        .copied()
        .find(|&index| !is_special(index) && boundaries_of(index) <= usual_boundaries)
        .or_else(|| dictionary.iter().copied().find(|&index| !is_special(index)));
    // Keep the Tier-0 vs Tier-3 common-word cutoff anchored at least as high as
    // the segment's intrinsic static dictionary floor so context/learning bonuses
    // on `#1` never demote unboosted common homophones behind symbols/emoji.
    let is_ephemeral = |index: usize| {
        candidates
            .get(index)
            .is_some_and(|c| c.source == CandidateSource::EphemeralVocabulary)
    };
    let raw_best_non_special_cost = dictionary
        .iter()
        .copied()
        .filter(|&index| {
            !is_special(index) && !is_ephemeral(index) && boundaries_of(index) <= usual_boundaries
        })
        .map(intrinsic_cost_of)
        .min()
        .or_else(|| {
            dictionary
                .iter()
                .copied()
                .filter(|&index| !is_special(index) && boundaries_of(index) <= usual_boundaries)
                .map(intrinsic_cost_of)
                .min()
        })
        .or_else(|| {
            dictionary
                .iter()
                .copied()
                .filter(|&index| !is_special(index))
                .map(intrinsic_cost_of)
                .min()
        });
    let non_special_anchor = match (best_non_special.map(cost_of), raw_best_non_special_cost) {
        (Some(eff), Some(raw)) => Some(eff.max(raw)),
        (eff, raw) => eff.or(raw),
    };

    // Stable tier sort keeps ascending effective-cost order inside each tier:
    //   0: common non-split normal words (or all non-split when no symbols/emoji exist)
    //   1: exact-match `symbol.tsv` symbols (non-split, ahead of emoji)
    //   2: exact-match emoji (non-split)
    //   3: tail non-split normal words (only separated when symbols/emoji exist)
    //   4: split candidates (inner_boundaries > usual_boundaries)
    //   5: demoted unnatural kana-to-digit Composed candidates
    let tier_of = |index: usize| -> u8 {
        let protected = Some(index) == cheapest || Some(index) == best_non_special;
        if !protected && is_demoted(index) {
            return 5;
        }
        if Some(index) == best_non_special {
            return 0;
        }
        if boundaries_of(index) > usual_boundaries {
            return 4;
        }
        if !has_special {
            return 0;
        }
        if is_exact_symbol(index) {
            return 1;
        }
        if is_exact_emoji(index) {
            return 2;
        }
        let Some(anchor) = non_special_anchor else {
            return 0;
        };
        let margin = match candidates.get(index).map(|c| c.source) {
            Some(CandidateSource::BaseVocabulary) => BASE_BEFORE_EMOJI_MARGIN,
            _ => COMPOSED_BEFORE_EMOJI_MARGIN,
        };
        if cost_of(index) <= anchor.saturating_add(margin) {
            0
        } else {
            3
        }
    };
    dictionary.sort_by_key(|&index| tier_of(index));

    let lead = forms.iter().copied().find(|&index| {
        candidates
            .get(index)
            .is_some_and(|c| c.source == CandidateSource::KanaFallback)
            && best_dictionary_cost.is_none_or(|best| cost_of(index) < best)
    });
    let mut order = Vec::with_capacity(candidates.len());
    order.extend(lead);
    order.extend(dictionary);
    order.extend(forms.into_iter().filter(|&index| Some(index) != lead));
    order
}

/// The M2 reference ranker (contract section 4.2). It uses no context and
/// no history.
///
/// - What the dictionary gave comes first, lowest cost first. Candidates
///   that the dictionary's rules would split into more segments than the
///   cheapest one come after the others: a segment is offered whole words
///   and phrases before strings of unrelated words. Equal costs keep their
///   generation order.
/// - Exact-match emoji candidates appear after common non-emoji dictionary
///   candidates and before tail/split combinations, never taking index 0 when
///   a non-emoji dictionary candidate exists.
/// - The script forms of the reading follow, in generation order.
/// - Except that the reading itself leads when the path that leaves it
///   unconverted is cheaper than everything the dictionary gave, which
///   includes the case that the dictionary gave nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct DictionaryFirstRanker;

impl Ranker for DictionaryFirstRanker {
    fn rank(&self, request: &SegmentRequest<'_>, candidates: &[Candidate]) -> Vec<usize> {
        self.rank_with_bonuses(request, candidates, &[])
    }

    fn rank_with_bonuses(
        &self,
        _request: &SegmentRequest<'_>,
        candidates: &[Candidate],
        bonuses: &[i64],
    ) -> Vec<usize> {
        let costs: Vec<i64> = candidates
            .iter()
            .enumerate()
            .map(|(index, c)| {
                if c.cost == UNRANKED_COST {
                    UNRANKED_COST
                } else {
                    c.cost
                        .saturating_sub(bonuses.get(index).copied().unwrap_or(0))
                }
            })
            .collect();
        rank_candidates(candidates, &costs, None)
    }
}
