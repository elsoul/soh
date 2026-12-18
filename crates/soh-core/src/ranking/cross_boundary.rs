//! Grammatically-bridged cross-boundary and neighbor-segment `PairRanker` bonus deltas.

use std::collections::HashMap;

use crate::candidate::{Candidate, SentencePath, UNRANKED_COST};
use crate::dict::ranking::{POS_NOMINAL, POS_OTHER, POS_PART_CONJ, POS_PROPER_NOUN};
use crate::dict::Dictionary;

use super::intra_clause::{is_bridging_particle_surface, IntraClauseLeftWord};
use super::score::{is_te_aux_verb, is_te_particle, score_span, MatchCache};

/// Computes grammatically-bridged cross-boundary `PairRanker` score deltas
/// (`contextual - isolated`) for whole-sentence `paths`:
/// - Bridge 1 (`left` ends with particle/conjunctive `て`/`で`): pairs up to last 2 left tokens against `path.words[0]`.
/// - Bridge 2 (`path.words[0]` is a bridging particle): pairs final left word against `path.words[0..2]`.
/// - Bridge 3 (`left` ends with nominal/proper-noun): pairs final left word against an attached bound suffix or directly juxtaposed non-hiragana compound-noun head (`path.words[0]`).
/// - Unbridged boundaries receive `0` delta so `PairRanker` never overrides `Soh-LM` across phrases.
pub(crate) fn intra_clause_sentence_pair_deltas(
    dictionary: &Dictionary,
    paths: &[SentencePath],
    left_words: &[IntraClauseLeftWord],
) -> Vec<i64> {
    if paths.is_empty() || left_words.is_empty() {
        return Vec::new();
    }
    let Some(ranking) = dictionary.ranking_view() else {
        return Vec::new();
    };
    let window = usize::from(ranking.window());
    if window == 0 || ranking.pair_bonus() == 0 || ranking.word_count() == 0 {
        return Vec::new();
    }
    let Some(last_left) = left_words.last() else {
        return Vec::new();
    };
    if last_left.surface.is_empty() {
        return Vec::new();
    }

    let dict_view = dictionary.view();
    let n_left = left_words.len();
    let left_ends_with_bridge = last_left.is_bridge;
    let is_bound_prefix_token = |tok: &IntraClauseLeftWord| -> bool {
        !tok.is_ascii_id
            && !tok.is_bridge
            && !tok.surface.is_empty()
            && tok.right != 0
            && tok.pos_cls == POS_OTHER
    };

    // Detect `[bound_prefix, inline_ascii_id, bridge_particle]` (e.g. `旧 API v2 の | 退役`)
    // and `[bound_prefix, inline_ascii_id]` (e.g. `旧SWQoS | 退役だけ`, `旧SWQoS | の退役`).
    let bridged_prefix_before_ascii_and_particle = left_ends_with_bridge
        && n_left >= 3
        && left_words[n_left - 2].is_ascii_id
        && is_bound_prefix_token(&left_words[n_left - 3])
        && !dict_view.is_boundary(
            left_words[n_left - 3].right,
            dict_view.specials().literal.left,
        );
    let prefix_before_trailing_ascii = !left_ends_with_bridge
        && last_left.is_ascii_id
        && n_left >= 2
        && is_bound_prefix_token(&left_words[n_left - 2]);

    let mut default_left_ctx: Vec<(&str, &str)> = Vec::with_capacity(3);
    let default_left_before: Option<(&str, &str)>;
    if bridged_prefix_before_ascii_and_particle {
        let pfx = &left_words[n_left - 3];
        default_left_ctx.push((pfx.surface.as_str(), pfx.reading.as_str()));
        default_left_ctx.push((last_left.surface.as_str(), last_left.reading.as_str()));
        default_left_before = (n_left > 3).then(|| {
            let prev = &left_words[n_left - 4];
            (prev.surface.as_str(), prev.reading.as_str())
        });
    } else {
        let left_take = if left_ends_with_bridge {
            2usize.min(window).min(n_left)
        } else {
            1usize
        };
        let left_start = n_left - left_take;
        default_left_before = (left_start > 0).then(|| {
            let prev = &left_words[left_start - 1];
            (prev.surface.as_str(), prev.reading.as_str())
        });
        for w in &left_words[left_start..] {
            default_left_ctx.push((w.surface.as_str(), w.reading.as_str()));
        }
    }

    let mut cache: MatchCache<'_> = HashMap::new();
    let mut head_words: Vec<(&str, &str)> = Vec::with_capacity(3);
    let mut local: Vec<(&str, &str)> = Vec::with_capacity(5);
    let mut out = Vec::with_capacity(paths.len());

    for path in paths {
        let Some(w0) = path.words.first() else {
            out.push(0);
            continue;
        };
        let mut active_prefix_override: Option<usize> = None;
        let head_len = if left_ends_with_bridge {
            // Include `window + 1` only if `TE_AUX` guard could affect `w0` pairs;
            // otherwise strictly govern `w0` (1 word).
            if is_te_particle(&last_left.surface, &last_left.reading)
                && is_te_aux_verb(&w0.surface, &w0.reading)
            {
                path.words.len().min(window.saturating_add(1))
            } else {
                1usize
            }
        } else {
            let cls0 = ranking.pos_class(w0.left);
            let right_starts_with_bridge = cls0 == POS_PART_CONJ
                || is_bridging_particle_surface(&w0.surface, &w0.reading, cls0);
            if right_starts_with_bridge && path.words.len() >= 2 {
                if prefix_before_trailing_ascii {
                    let w1 = &path.words[1];
                    let cls1 = ranking.pos_class(w1.left);
                    if w1.from_dictionary
                        && matches!(cls1, POS_NOMINAL | POS_PROPER_NOUN)
                        && !dict_view.is_boundary(left_words[n_left - 2].right, w1.left)
                    {
                        active_prefix_override = Some(n_left - 2);
                    }
                }
                2usize.min(window + 1)
            } else if !last_left.is_ascii_id
                && matches!(last_left.pos_cls, POS_NOMINAL | POS_PROPER_NOUN)
                && last_left.right != 0
                && w0.from_dictionary
                && ((cls0 == POS_OTHER && !dict_view.is_boundary(last_left.right, w0.left))
                    || (matches!(cls0, POS_NOMINAL | POS_PROPER_NOUN)
                        && !last_left.surface.chars().all(crate::text::is_hiragana)
                        && !w0.surface.chars().all(crate::text::is_hiragana)))
            {
                // Bridge 3: intra-bunsetsu bound suffix (`プレスリリース | 調の方を採用`)
                // or direct non-hiragana compound-noun join (`フランクフルトリージョン | 増台`).
                1usize
            } else if is_bound_prefix_token(last_left)
                && w0.from_dictionary
                && matches!(cls0, POS_NOMINAL | POS_PROPER_NOUN)
                && !dict_view.is_boundary(last_left.right, w0.left)
            {
                // Bridge 4a: bound Japanese noun-prefix split directly across a
                // commit boundary (`旧 | 退役だけ`).
                1usize
            } else if prefix_before_trailing_ascii
                && w0.from_dictionary
                && matches!(cls0, POS_NOMINAL | POS_PROPER_NOUN)
                && !dict_view.is_boundary(left_words[n_left - 2].right, w0.left)
            {
                // Bridge 4b: bound Japanese noun-prefix forwarding across a single
                // inline ASCII/alphanumeric identifier span (`旧SWQoS | 退役だけ`,
                // `旧 API v2 | 退役スケジュール`).
                active_prefix_override = Some(n_left - 2);
                1usize
            } else {
                out.push(0);
                continue;
            }
        };
        head_words.clear();
        head_words.extend(
            path.words
                .iter()
                .take(head_len)
                .map(|w| (w.surface.as_str(), w.reading.as_str())),
        );
        let isolated = score_span(
            dict_view,
            ranking,
            &head_words,
            0..head_words.len(),
            None,
            &mut cache,
        );
        local.clear();
        let eff_left_before = if let Some(pfx_idx) = active_prefix_override {
            let pfx = &left_words[pfx_idx];
            local.push((pfx.surface.as_str(), pfx.reading.as_str()));
            (pfx_idx > 0).then(|| {
                let prev = &left_words[pfx_idx - 1];
                (prev.surface.as_str(), prev.reading.as_str())
            })
        } else {
            local.extend_from_slice(&default_left_ctx);
            default_left_before
        };
        let cand_start = local.len();
        local.extend_from_slice(&head_words);
        let cand_end = local.len();
        let contextual = score_span(
            dict_view,
            ranking,
            &local,
            cand_start..cand_end,
            eff_left_before,
            &mut cache,
        );
        out.push(contextual - isolated);
    }
    out
}

/// Computes cross-segment `PairRanker` pair bonuses for a user-resized segment
/// (`SegmentRequest::sentence == None`) given surrounding `(surface, reading)`
/// neighbor segments from the active conversion. Returns `contextual - isolated`
/// per candidate so standalone preferences and intra-segment pairs are never
/// double-counted when combined with [`super::PairRanker::rank_with_bonuses`].
pub(crate) fn neighbor_pair_bonuses(
    dictionary: &Dictionary,
    candidates: &[Candidate],
    left_neighbors: &[(&str, &str)],
    right_neighbors: &[(&str, &str)],
) -> Vec<i64> {
    if candidates.is_empty() || (left_neighbors.is_empty() && right_neighbors.is_empty()) {
        return Vec::new();
    }
    let Some(ranking) = dictionary.ranking_view() else {
        return Vec::new();
    };
    let window = usize::from(ranking.window());
    if window == 0 || ranking.pair_bonus() == 0 || ranking.word_count() == 0 {
        return Vec::new();
    }
    let left_start = left_neighbors.len().saturating_sub(window);
    let left_before = (left_start > 0)
        .then(|| left_neighbors.get(left_start - 1))
        .flatten()
        .copied();
    let left_ctx = &left_neighbors[left_start..];
    let right_end = right_neighbors.len().min(window);
    let right_ctx = &right_neighbors[..right_end];

    let dict_view = dictionary.view();
    let mut cache: MatchCache<'_> = HashMap::new();
    let mut local: Vec<(&str, &str)> = Vec::new();
    let mut isolated_words: Vec<(&str, &str)> = Vec::new();
    let mut out = Vec::with_capacity(candidates.len());

    for cand in candidates {
        if cand.cost == UNRANKED_COST || cand.words.is_empty() {
            out.push(0);
            continue;
        }
        isolated_words.clear();
        isolated_words.extend(
            cand.words
                .iter()
                .map(|w| (w.surface.as_str(), w.reading.as_str())),
        );
        let isolated = score_span(
            dict_view,
            ranking,
            &isolated_words,
            0..isolated_words.len(),
            None,
            &mut cache,
        );

        local.clear();
        local.extend_from_slice(left_ctx);
        let cand_start = local.len();
        local.extend_from_slice(&isolated_words);
        let cand_end = local.len();
        local.extend_from_slice(right_ctx);
        let contextual = score_span(
            dict_view,
            ranking,
            &local,
            cand_start..cand_end,
            left_before,
            &mut cache,
        );
        out.push(contextual - isolated);
    }
    out
}
