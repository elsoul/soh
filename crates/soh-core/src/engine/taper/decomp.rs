//! Disjoint word-span diff extraction and compound decomposition / shredding
//! predicates for static lexical-rarity tapering and shortlist diversity.

use std::ops::Range;

use crate::candidate::SentencePath;
use crate::dict::ranking::{
    POS_ADJ, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PROPER_NOUN, POS_VERB, POS_VERB_HOJO,
    POS_VERB_HOJO_CONTRACTED, POS_VERB_HOJO_POLITE,
};
use crate::dict::View;
use crate::text::{has_cjk_ideograph, is_kanji, is_kanji_numeral};

use crate::engine::priors::{
    follows_ordinal_dai, is_licensed_post_quantity_approximator, word_heteronym_log_reading_prior,
    ReadingSpan,
};

pub(in crate::engine) fn is_syntactic_compound_decomposition(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    if cand.words.len() <= base.words.len() || cand.segments.len() < base.segments.len() {
        return false;
    }
    let Some(ranking) = view.ranking() else {
        return false;
    };
    let l_common = base
        .words
        .iter()
        .zip(&cand.words)
        .take_while(|(a, b)| a == b)
        .count();
    let r_common = base.words[l_common..]
        .iter()
        .rev()
        .zip(cand.words[l_common..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let b_slice = &base.words[l_common..base.words.len() - r_common];
    let c_slice = &cand.words[l_common..cand.words.len() - r_common];
    if b_slice.len() != 1 || !(2..=3).contains(&c_slice.len()) {
        return false;
    }
    let bw = &b_slice[0];

    if l_common >= 1
        && c_slice.len() == 2
        && bw.from_dictionary
        && bw.reading.chars().count() >= 4
        && ranking.pos_class(bw.left) == POS_ADJ
        && matches!(
            ranking.pos_class(base.words[l_common - 1].right),
            POS_VERB | POS_VERB_HOJO | POS_VERB_HOJO_CONTRACTED | POS_VERB_HOJO_POLITE | POS_AUX
        )
        && c_slice[0].from_dictionary
        && has_cjk_ideograph(&c_slice[0].surface)
        && c_slice[0].cost <= 7_200
        && matches!(ranking.pos_class(c_slice[0].left), POS_NOMINAL | POS_OTHER)
        && word_heteronym_log_reading_prior(view, &c_slice[0]) >= -0.2
        && c_slice[1].from_dictionary
        && !has_cjk_ideograph(&c_slice[1].surface)
        && matches!(ranking.pos_class(c_slice[1].left), POS_ADJ | POS_AUX)
    {
        return true;
    }

    if cand.segments.len() <= base.segments.len()
        || !bw.from_dictionary
        || !has_cjk_ideograph(&bw.surface)
        || bw.reading.chars().count() < 5
        || bw.cost < 6_500
    {
        return false;
    }
    let Some(head) = c_slice.last() else {
        return false;
    };
    let is_formal_head = (head.reading == "ほう" && head.surface == "方")
        || (head.reading == head.surface
            && matches!(
                head.reading.as_str(),
                "ほう" | "よう" | "こと" | "もの" | "ため" | "わけ" | "はず" | "とき" | "ところ"
            ));
    if !is_formal_head {
        return false;
    }
    let pre = &c_slice[..c_slice.len() - 1];
    pre.iter().all(|w| {
        w.from_dictionary && w.cost <= 4_800 && ranking.pos_class(w.left) != POS_PROPER_NOUN
    }) && pre.iter().any(|w| {
        matches!(ranking.pos_class(w.left), POS_VERB | POS_ADJ) && w.reading.chars().count() >= 2
    }) && c_slice
        .iter()
        .filter(|w| has_cjk_ideograph(&w.surface))
        .count()
        <= 2
}

pub(in crate::engine) fn extract_disjoint_word_span_edits(
    base_words: &[((usize, usize), &str, &str)],
    cand: &SentencePath,
) -> Vec<(ReadingSpan, String)> {
    let (mut cand_words, mut pos) = (Vec::with_capacity(cand.words.len()), 0usize);
    for w in &cand.words {
        let start = pos;
        pos += w.reading.len();
        cand_words.push(((start, pos), w.reading.as_str(), w.surface.as_str()));
    }
    let (mut edits, mut bi, mut ci) = (Vec::new(), 0usize, 0usize);
    while bi < base_words.len() && ci < cand_words.len() {
        if base_words[bi] == cand_words[ci] {
            (bi, ci) = (bi + 1, ci + 1);
            continue;
        }
        let span_start = base_words[bi].0 .0.min(cand_words[ci].0 .0);
        let (mut b_end, mut c_end) = (base_words[bi].0 .1, cand_words[ci].0 .1);
        let mut surf = String::from(cand_words[ci].2);
        (bi, ci) = (bi + 1, ci + 1);
        loop {
            while b_end != c_end {
                if b_end < c_end && bi < base_words.len() {
                    b_end = base_words[bi].0 .1;
                    bi += 1;
                } else if c_end < b_end && ci < cand_words.len() {
                    surf.push_str(cand_words[ci].2);
                    c_end = cand_words[ci].0 .1;
                    ci += 1;
                } else {
                    break;
                }
            }
            if bi < base_words.len() && ci < cand_words.len() && base_words[bi] != cand_words[ci] {
                b_end = base_words[bi].0 .1;
                surf.push_str(cand_words[ci].2);
                c_end = cand_words[ci].0 .1;
                (bi, ci) = (bi + 1, ci + 1);
            } else {
                break;
            }
        }
        edits.push(((span_start, c_end.max(b_end)), surf));
    }
    if bi < base_words.len() || ci < cand_words.len() {
        let span_start = base_words
            .get(bi)
            .or_else(|| cand_words.get(ci))
            .map_or(pos, |w| w.0 .0);
        let surf: String = cand_words[ci..].iter().map(|w| w.2).collect();
        let end = cand_words[ci..]
            .iter()
            .chain(&base_words[bi..])
            .fold(pos, |m, w| m.max(w.0 .1));
        edits.push(((span_start, end), surf));
    }
    edits
}

pub(super) fn any_aligned_diff_span(
    base: &SentencePath,
    cand: &SentencePath,
    unaligned: bool,
    mut f: impl FnMut(Range<usize>, Range<usize>) -> bool,
) -> bool {
    let (mut bi, mut ci) = (0usize, 0usize);
    while bi < base.words.len() && ci < cand.words.len() {
        if base.words[bi] == cand.words[ci] {
            bi += 1;
            ci += 1;
            continue;
        }
        let (b0, c0) = (bi, ci);
        let (mut bl, mut cl) = (base.words[bi].reading.len(), cand.words[ci].reading.len());
        bi += 1;
        ci += 1;
        while bl != cl {
            if bl < cl && bi < base.words.len() {
                bl += base.words[bi].reading.len();
                bi += 1;
            } else if cl < bl && ci < cand.words.len() {
                cl += cand.words[ci].reading.len();
                ci += 1;
            } else {
                return unaligned;
            }
        }
        if f(b0..bi, c0..ci) {
            return true;
        }
    }
    false
}

pub(in crate::engine) fn is_ord_num_compound_split(
    base: &SentencePath,
    cand: &SentencePath,
    active_ctx: Option<&str>,
) -> bool {
    cand.words.len() > base.words.len()
        && any_aligned_diff_span(base, cand, true, |br, cr| {
            cr.len() >= 2
                && br.len() == 1
                && follows_ordinal_dai(&base.words, br.start, active_ctx)
                && cand.words[cr.start..cr.end - 1]
                    .iter()
                    .all(|w| w.surface.chars().all(is_kanji_numeral))
                && cand.words[cr.end - 1].surface.chars().count() >= 2
        })
}

pub(in crate::engine) fn shreds_kanji_compound_with_context(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    active_ctx: Option<&str>,
) -> bool {
    if is_ord_num_compound_split(base, cand, active_ctx) {
        return false;
    }
    let ranking = view.ranking();
    let base_total_chars: usize = base.words.iter().map(|w| w.reading.chars().count()).sum();
    any_aligned_diff_span(base, cand, true, |br, cr| {
        let (b_start, bi, c_start, ci) = (br.start, br.end, cr.start, cr.end);
        let (bw_span, cw_span) = (&base.words[b_start..bi], &cand.words[c_start..ci]);
        let b_kanji = bw_span
            .iter()
            .filter(|w| has_cjk_ideograph(&w.surface))
            .count();
        let c_kanji = (c_start..ci)
            .filter(|&k| {
                has_cjk_ideograph(&cand.words[k].surface)
                    && !is_licensed_post_quantity_approximator(view, &cand.words, k, active_ctx)
            })
            .count();
        if b_kanji == 0 || c_kanji <= b_kanji || cw_span.len() <= bw_span.len() {
            return false;
        }
        let prompted = active_ctx.is_some_and(|ctx| {
            let span_s: String = cw_span.iter().map(|w| w.surface.as_str()).collect();
            (span_s.chars().count() >= 2 && ctx.contains(&span_s))
                || cw_span.iter().any(|w| {
                    w.from_dictionary
                        && w.surface.chars().count() >= 2
                        && w.surface.chars().all(is_kanji)
                        && ctx.contains(&w.surface)
                })
        });
        let b_span_chars: usize = bw_span.iter().map(|w| w.surface.chars().count()).sum();
        let all_multi_k = b_span_chars >= 6
            && cw_span.iter().all(|w| {
                w.from_dictionary
                    && (!has_cjk_ideograph(&w.surface) || w.surface.chars().count() >= 2)
            });
        let non_shredding_composed = ((base.segments.len() >= 3 && base_total_chars >= 21)
            || (active_ctx.is_some_and(|c| c.chars().count() >= 15) && base_total_chars >= 5))
            && b_span_chars >= 3
            && cand.segments.len() <= base.segments.len() + usize::from(all_multi_k)
            && cw_span.iter().all(|w| w.from_dictionary)
            && cw_span
                .iter()
                .any(|w| has_cjk_ideograph(&w.surface) && w.surface.chars().count() >= 2)
            && cw_span.iter().all(|w| {
                !has_cjk_ideograph(&w.surface)
                    || w.surface.chars().count() >= 2
                    || (ranking.as_ref().is_some_and(|r| {
                        !matches!(r.pos_class(w.left), POS_NOMINAL | POS_PROPER_NOUN)
                    }) && word_heteronym_log_reading_prior(view, w) >= -0.4)
            });
        !prompted && !non_shredding_composed
    })
}
