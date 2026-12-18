//! Morphosyntactic structural penalties (System A) and detached kana-digit guards.

use crate::candidate::{Candidate, CandidateSource, SentencePath, Word};
use crate::dict::ranking::{
    RankingView, POS_ADJ, POS_ADJ_GARU, POS_AUX, POS_PART_CASE_TOPIC, POS_PART_CONJ,
    POS_PART_FINAL, POS_SYMBOL, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED,
    POS_VERB_HOJO_POLITE,
};
use crate::dict::{View, WordClass};

#[inline]
fn is_valid_hojo_host(cls: u8) -> bool {
    matches!(
        cls,
        POS_VERB
            | POS_VERB_HOJO
            | POS_VERB_HOJO_CONTRACTED
            | POS_VERB_HOJO_POLITE
            | POS_ADJ
            | POS_AUX
            | POS_PART_CONJ
    )
}

/// Morphosyntactic structural penalty (System A) for a whole-reading path.
///
/// Uses only the compact per-POS-id class table embedded in `section::RANKING`
/// (v2) and `path.segments` for segment boundaries. Never bans or removes any
/// candidate; returns `0` for v1 ranking sections or when morphosyntax is
/// disabled.
pub(crate) fn morphosyntax_penalty(ranking: RankingView<'_>, path: &SentencePath) -> i64 {
    if !ranking.morphosyntax() {
        return 0;
    }
    let words = &path.words;
    let n = words.len();
    if n == 0 {
        return 0;
    }
    let w_invalid_hojo = i64::from(ranking.w_invalid_hojo());
    let w_bos_func = i64::from(ranking.w_bos_func());
    let w_dangling_garu = i64::from(ranking.w_dangling_garu());
    let w_mid_shujoshi = i64::from(ranking.w_mid_shujoshi());

    let mut penalty = 0i64;
    let mut seg_cursor = 0usize;

    for (i, w) in words.iter().enumerate() {
        while seg_cursor < path.segments.len() && path.segments[seg_cursor].end <= i {
            seg_cursor += 1;
        }
        let is_seg_start = i == 0
            || path
                .segments
                .get(seg_cursor)
                .is_some_and(|seg| seg.start == i);

        let cl = ranking.pos_class(w.left);
        let prev_cr = if i == 0 {
            u8::MAX
        } else {
            ranking.pos_class(words[i - 1].right)
        };

        // 1. Invalid non-independent verb (`動詞,非自立`) placement.
        let invalid_hojo = match cl {
            POS_VERB_HOJO_CONTRACTED => i == 0 || is_seg_start || !is_valid_hojo_host(prev_cr),
            POS_VERB_HOJO => i == 0 || (is_seg_start && !is_valid_hojo_host(prev_cr)),
            POS_VERB_HOJO_POLITE => {
                i == 0
                    || (is_seg_start
                        && !is_valid_hojo_host(prev_cr)
                        && prev_cr != POS_PART_CASE_TOPIC)
            }
            _ => false,
        };
        if invalid_hojo {
            penalty = penalty.saturating_add(w_invalid_hojo);
        }

        // 2. Sentence starts with an auxiliary verb or non-initial particle.
        if i == 0 && matches!(cl, POS_AUX | POS_PART_CONJ | POS_PART_FINAL) {
            penalty = penalty.saturating_add(w_bos_func);
        }

        // 3. Dangling `ガル接続` adjective not followed by `が*`.
        if cl == POS_ADJ_GARU {
            let followed_by_ga = words
                .get(i + 1)
                .is_some_and(|next| next.reading.starts_with('が'));
            if !followed_by_ga {
                penalty = penalty.saturating_add(w_dangling_garu);
            }
        }

        // 4. Mid-sentence final particle (`終助詞`) before non-symbol / non-final / non-quotative.
        if cl == POS_PART_FINAL && i + 1 < n {
            let next = &words[i + 1];
            let next_cl = ranking.pos_class(next.left);
            if !matches!(next_cl, POS_SYMBOL | POS_PART_FINAL)
                && !matches!(next.reading.as_str(), "と" | "って" | "なんて")
            {
                penalty = penalty.saturating_add(w_mid_shujoshi);
            }
        }
    }

    penalty
}

/// Minimum effective-cost margin above a non-digit `BaseVocabulary` best
/// candidate before a 3+-word kana-to-ASCII-digit `Composed` candidate is
/// demoted. Keeps genuine close-cost numeral compounds (`2千年`, `1万円`,
/// `2本目`) intact while demoting unnatural 3-word parses (`2本語`, `2本後`,
/// `2本人`, `2戦年`) when an exact non-digit word is much cheaper. Provisional.
const HIGH_COST_DIGIT_COMPOSED_MARGIN: i64 = 3_000;

/// True when `next` is a particle, auxiliary verb, or punctuation symbol that
/// attaches to a preceding noun without a bunsetsu boundary in `segmenter.def`
/// (`2は`, `2が`, `2の`, `2です`) yet is never a counter suffix or numeral.
#[inline]
fn is_function_or_symbol_right_neighbor(ranking: RankingView<'_>, next: &Word) -> bool {
    matches!(
        ranking.pos_class(next.left),
        POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL | POS_AUX | POS_SYMBOL
    ) || (next.surface == next.reading
        && matches!(
            next.surface.as_str(),
            "の" | "や" | "か" | "とか" | "たり" | "だり"
        ))
}

/// Penalizes whole-sentence paths where a digit-free kana reading (`に`, `し`, `く`)
/// converts to a standalone ASCII digit (`specials.number`) detached on both sides
/// (not attached to any counter, numeral, or prefix). Never bans candidates and
/// leaves typed digits (`3nin`) and counter compounds (`2人`, `1万円`) untouched.
pub(super) fn detached_kana_digit_path_penalty(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    path: &SentencePath,
) -> i64 {
    let words = &path.words;
    if words.len() < 2 {
        return 0;
    }
    let number = dict_view.specials().number;
    let mut penalty = 0i64;
    for (i, word) in words.iter().enumerate() {
        if !is_kana_to_number_word(word, number) {
            continue;
        }
        let detached_left = i == 0 || dict_view.is_boundary(words[i - 1].right, word.left);
        let detached_right = i + 1 == words.len()
            || dict_view.is_boundary(word.right, words[i + 1].left)
            || is_function_or_symbol_right_neighbor(ranking, &words[i + 1]);
        if detached_left && detached_right {
            penalty = penalty.saturating_add(HIGH_COST_DIGIT_COMPOSED_MARGIN);
        }
    }
    penalty
}

/// True when `word` converts a digit-free reading into pure ASCII digits with
/// the dictionary's number part-of-speech (`specials.number`).
fn is_kana_to_number_word(word: &Word, number: WordClass) -> bool {
    !word.reading.bytes().any(|b| b.is_ascii_digit())
        && !word.surface.is_empty()
        && word.surface.bytes().all(|b| b.is_ascii_digit())
        && (word.left == number.left || word.right == number.right)
}

/// True when a multi-word `Composed` candidate (for a reading containing no
/// ASCII digits) includes a kana-to-ASCII-digit number word (`specials.number`)
/// that has a segment boundary on both sides — i.e., is not attached to any
/// counter, prefix, or numeral without a boundary (e.g. `日本5`, `にほん5`,
/// `2本5`, `3忍`). Such candidates are demoted rather than removed.
pub(super) fn is_unnatural_digit_composed(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    candidate: &Candidate,
) -> bool {
    if candidate.source != CandidateSource::Composed || candidate.words.len() < 2 {
        return false;
    }
    let number = dict_view.specials().number;
    let words = &candidate.words;
    for (i, word) in words.iter().enumerate() {
        if !is_kana_to_number_word(word, number) {
            continue;
        }
        let detached_left = i == 0 || dict_view.is_boundary(words[i - 1].right, word.left);
        let detached_right = i + 1 == words.len()
            || dict_view.is_boundary(word.right, words[i + 1].left)
            || is_function_or_symbol_right_neighbor(ranking, &words[i + 1]);
        if detached_left && detached_right {
            return true;
        }
    }
    false
}

/// True when a 3+-word `Composed` candidate (for a digit-free reading whose
/// best non-emoji dictionary candidate is a non-digit `BaseVocabulary` word)
/// contains a kana-to-ASCII-digit number word (`specials.number`) and costs
/// more than `best_cost + HIGH_COST_DIGIT_COMPOSED_MARGIN` (e.g. `2本語`,
/// `2本後` when `日本語` is the exact word). Demoted rather than removed.
pub(super) fn is_high_cost_multi_word_digit_composed(
    dict_view: View<'_>,
    candidate: &Candidate,
    eff_cost: i64,
    best_cost: i64,
) -> bool {
    if candidate.source != CandidateSource::Composed
        || candidate.words.len() < 3
        || eff_cost <= best_cost.saturating_add(HIGH_COST_DIGIT_COMPOSED_MARGIN)
    {
        return false;
    }
    let number = dict_view.specials().number;
    candidate
        .words
        .iter()
        .any(|word| is_kana_to_number_word(word, number))
}
