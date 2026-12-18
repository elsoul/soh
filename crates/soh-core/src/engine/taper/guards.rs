//! Morphosyntactic clamp-to-base-score guards preventing surface-only LM
//! promotions that split lexicalized kana entries into secondary heteronyms,
//! shred proper kana entities, or flip standalone predicates into relational nouns.

use crate::candidate::{SentencePath, Word};
use crate::dict::ranking::{POS_ADJ, POS_NOMINAL, POS_PROPER_NOUN, POS_VERB};
use crate::dict::View;
use crate::text::has_cjk_ideograph;

use crate::engine::priors::word_heteronym_log_reading_prior;
use crate::engine::scoring_ctx::{
    lookup_period_left_id, period_vs_eos_gap, UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX,
};
use crate::engine::veto::current_clause_left_context;

const STANDALONE_RELATIONAL_NOUN_PERIOD_GAP_MIN: i64 = 2_100;

pub(in crate::engine) fn replaces_exact_base_word_span(
    base: &SentencePath,
    cand: &SentencePath,
    mut f: impl FnMut(usize, &Word, &Word) -> bool,
) -> bool {
    let mut b_pos = 0usize;
    for (i, bw) in base.words.iter().enumerate() {
        let (bs, be) = (b_pos, b_pos + bw.reading.len());
        b_pos = be;
        let mut c_pos = 0usize;
        for cw in &cand.words {
            let (cs, ce) = (c_pos, c_pos + cw.reading.len());
            c_pos = ce;
            if cs == bs && ce == be && f(i, bw, cw) {
                return true;
            }
            if cs > bs {
                break;
            }
        }
    }
    false
}

fn splits_base_word_with(
    base: &SentencePath,
    cand: &SentencePath,
    mut base_ok: impl FnMut(&Word) -> bool,
    mut cand_bad: impl FnMut(&Word) -> bool,
) -> bool {
    let mut b_pos = 0usize;
    for bw in &base.words {
        let (b_start, b_end) = (b_pos, b_pos + bw.reading.len());
        b_pos = b_end;
        if !base_ok(bw) {
            continue;
        }
        let (mut c_pos, mut exact_single, mut bad) = (0usize, false, false);
        for cw in &cand.words {
            let (c_start, c_end) = (c_pos, c_pos + cw.reading.len());
            c_pos = c_end;
            if c_start <= b_start && b_end <= c_end {
                exact_single = true;
                break;
            }
            if c_end > b_start && c_start < b_end && cand_bad(cw) {
                bad = true;
            }
        }
        if !exact_single && bad {
            return true;
        }
    }
    false
}

pub(in crate::engine) fn splits_kana_word_into_secondary_heteronym(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    splits_base_word_with(
        base,
        cand,
        |bw| bw.from_dictionary && bw.surface == bw.reading && bw.reading.chars().count() >= 2,
        |cw| word_heteronym_log_reading_prior(view, cw) < -0.5,
    )
}

fn splits_proper_kana_entity_into_kanji(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    let Some(ranking) = view.ranking() else {
        return false;
    };
    splits_base_word_with(
        base,
        cand,
        |bw| {
            bw.from_dictionary
                && bw.left == bw.right
                && ranking.pos_class(bw.left) == POS_PROPER_NOUN
                && bw.reading.chars().count() >= 4
                && bw.surface != bw.reading
                && !has_cjk_ideograph(&bw.surface)
                && !bw.surface.ends_with("づくり")
                && !bw
                    .surface
                    .chars()
                    .next_back()
                    .is_some_and(|ch| "はがをにへでとものやか".contains(ch))
        },
        |cw| has_cjk_ideograph(&cw.surface),
    )
}

fn flips_truncated_compound_particle_to_noun(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    let ([.., b_prev, b_last], [.., c_last]) = (base.words.as_slice(), cand.words.as_slice())
    else {
        return false;
    };
    if !b_last.from_dictionary || b_last.surface != b_last.reading {
        return false;
    }
    let stem = match b_last.reading.as_str() {
        "につい" => "つい",
        s @ ("つい" | "おい") if b_prev.reading == "に" && b_prev.surface == "に" => s,
        _ => return false,
    };
    c_last.reading == stem
        && has_cjk_ideograph(&c_last.surface)
        && !view
            .ranking()
            .is_some_and(|r| r.pos_class(c_last.left) == POS_VERB)
}

fn flips_standalone_predicate_sentence_to_relational_noun(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    let ([b_first, .., b_last], [c_word, c_last]) = (base.words.as_slice(), cand.words.as_slice())
    else {
        return false;
    };
    let (Some(ranking), Some(period_left)) = (view.ranking(), lookup_period_left_id(view)) else {
        return false;
    };
    let b_pre = &base.words[base.words.len() - 2];
    current_clause_left_context(left_context).is_none()
        && base
            .segments
            .first()
            .is_some_and(|seg| seg.end + 1 == base.words.len())
        && b_last.surface == "。"
        && c_last.surface == "。"
        && b_first.from_dictionary
        && b_pre.from_dictionary
        && c_word.from_dictionary
        && matches!(ranking.pos_class(b_first.left), POS_VERB | POS_ADJ)
        && ranking.pos_class(c_word.left) == POS_NOMINAL
        && period_vs_eos_gap(view, b_pre.right, period_left)
            <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
        && period_vs_eos_gap(view, c_word.right, period_left)
            >= STANDALONE_RELATIONAL_NOUN_PERIOD_GAP_MIN
}

fn inflates_colloquial_no_nan_copula(base: &SentencePath, cand: &SentencePath) -> bool {
    replaces_exact_base_word_span(base, cand, |i, bw, cw| {
        i > 0
            && i + 1 < base.words.len()
            && bw.reading == "なん"
            && bw.surface == "なん"
            && cw.reading == "なん"
            && cw.surface == "何"
            && (base.words[i - 1].surface.ends_with('の') || base.words[i - 1].surface == "ん")
            && base.words[i + 1].surface.starts_with('だ')
    })
}

pub(in crate::engine) fn should_clamp_to_base_score(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    splits_kana_word_into_secondary_heteronym(view, base, cand)
        || splits_proper_kana_entity_into_kanji(view, base, cand)
        || flips_truncated_compound_particle_to_noun(view, base, cand)
        || inflates_colloquial_no_nan_copula(base, cand)
}

pub(in crate::engine) fn should_clamp_to_base_score_with_context(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    should_clamp_to_base_score(view, base, cand)
        || flips_standalone_predicate_sentence_to_relational_noun(view, base, cand, left_context)
}
