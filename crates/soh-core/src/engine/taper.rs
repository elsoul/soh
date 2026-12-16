//! Static lexical-rarity tapering and structural split/decomposition guards.

use crate::candidate::SentencePath;
use crate::dict::ranking::{
    POS_ADJ, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL,
    POS_PROPER_NOUN, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED, POS_VERB_HOJO_POLITE,
};
use crate::dict::{IndexKind, View};

use super::priors::{
    corrupts_interior_particle_to_content_word, follows_ordinal_dai, is_kanji_numeral_char,
    is_licensed_post_quantity_approximator, word_heteronym_log_reading_prior, ReadingSpan,
    TaperRefPath,
};
use super::scoring_ctx::{
    contains_kanji, is_hiragana_char, is_kanji_char, is_weak_kana_filler_only_context,
    lookup_period_left_id, period_vs_eos_gap, short_particle_bunsetsu_eos_gap,
    UNPUNCTUATED_NOUN_PERIOD_GAP_MIN, UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX,
};

const TAPER_SHORT: (i64, i64) = (750, 60);
const TAPER_MULTI_CLAUSE: (i64, i64) = (450, 52);
const TAPER_SYN_DECOMP: (i64, i64) = (80, 22);
const TAPER_CTX: (i64, i64) = (650, 50);
const TAPER_TAIL: (i64, i64) = (1_400, 22);
const TAPER_DEN: i64 = 100;
const STANDALONE_RELATIONAL_NOUN_PERIOD_GAP_MIN: i64 = 2_100;
const PROMPTED_PROPER_MAX_PREF_GAP: i64 = 450;

pub(super) struct TaperCandInput<'a> {
    pub(super) path: &'a SentencePath,
    pub(super) eff_cost: i64,
    pub(super) prior: f64,
    pub(super) edits: &'a [(ReadingSpan, String)],
    pub(super) splits_clamped: bool,
}

pub(super) fn replaces_exact_base_word_span(
    base: &SentencePath,
    cand: &SentencePath,
    mut f: impl FnMut(usize, &crate::candidate::Word, &crate::candidate::Word) -> bool,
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
    mut base_ok: impl FnMut(&crate::candidate::Word) -> bool,
    mut cand_bad: impl FnMut(&crate::candidate::Word) -> bool,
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

pub(super) fn splits_kana_word_into_secondary_heteronym(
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
                && !contains_kanji(&bw.surface)
                && !bw.surface.ends_with("づくり")
                && !bw
                    .surface
                    .chars()
                    .next_back()
                    .is_some_and(|ch| "はがをにへでとものやか".contains(ch))
        },
        |cw| contains_kanji(&cw.surface),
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
        && contains_kanji(&c_last.surface)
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
    super::veto::current_clause_left_context(left_context).is_none()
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

pub(super) fn should_clamp_to_base_score(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    splits_kana_word_into_secondary_heteronym(view, base, cand)
        || splits_proper_kana_entity_into_kanji(view, base, cand)
        || flips_truncated_compound_particle_to_noun(view, base, cand)
        || inflates_colloquial_no_nan_copula(base, cand)
}

pub(super) fn should_clamp_to_base_score_with_context(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    should_clamp_to_base_score(view, base, cand)
        || flips_standalone_predicate_sentence_to_relational_noun(view, base, cand, left_context)
}

pub(super) fn is_syntactic_compound_decomposition(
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
        && contains_kanji(&c_slice[0].surface)
        && c_slice[0].cost <= 7_200
        && matches!(ranking.pos_class(c_slice[0].left), POS_NOMINAL | POS_OTHER)
        && word_heteronym_log_reading_prior(view, &c_slice[0]) >= -0.2
        && c_slice[1].from_dictionary
        && !contains_kanji(&c_slice[1].surface)
        && matches!(ranking.pos_class(c_slice[1].left), POS_ADJ | POS_AUX)
    {
        return true;
    }

    if cand.segments.len() <= base.segments.len()
        || !bw.from_dictionary
        || !contains_kanji(&bw.surface)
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
        .filter(|w| contains_kanji(&w.surface))
        .count()
        <= 2
}

pub(super) fn extract_disjoint_word_span_edits(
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

fn introduces_unprompted_lowercase_ascii_word(
    base: &SentencePath,
    cand: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    let ctx_lc = left_context.map(str::to_ascii_lowercase);
    let mut c_pos = 0usize;
    cand.words.iter().any(|cw| {
        let (cs, ce) = (c_pos, c_pos + cw.reading.len());
        c_pos = ce;
        if !cw.surface.chars().any(|c| c.is_ascii_lowercase())
            || ctx_lc
                .as_deref()
                .is_some_and(|cl| cl.contains(&cw.surface.to_ascii_lowercase()))
        {
            return false;
        }
        let mut b_pos = 0usize;
        !base.words.iter().any(|bw| {
            let (bs, be) = (b_pos, b_pos + bw.reading.len());
            b_pos = be;
            cs < be && bs < ce && bw.surface.chars().any(|c| c.is_ascii_alphabetic())
        })
    })
}

fn any_aligned_diff_span(
    base: &SentencePath,
    cand: &SentencePath,
    unaligned: bool,
    mut f: impl FnMut(std::ops::Range<usize>, std::ops::Range<usize>) -> bool,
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

fn blocks_taper_against_ref(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    active_ctx: Option<&str>,
) -> bool {
    let ranking = view.ranking();
    if base.words.len() >= 2 && cand.words.len() >= 2 {
        if let (Some(b_last), Some(c_last), Some(r), Some(pl)) = (
            base.words.last(),
            cand.words.last(),
            ranking.as_ref(),
            lookup_period_left_id(view),
        ) {
            let c_prev = &cand.words[cand.words.len() - 2];
            let prev_is_part = matches!(
                r.pos_class(c_prev.right),
                POS_PART_CASE_TOPIC | POS_PART_CONJ
            ) || (c_prev.surface == "の" && c_prev.reading == "の");
            if !prev_is_part
                && b_last.from_dictionary
                && !b_last.surface.is_empty()
                && b_last.surface.chars().all(is_hiragana_char)
                && !matches!(
                    r.pos_class(b_last.right),
                    POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL
                )
                && c_last.from_dictionary
                && c_last.surface != b_last.surface
                && !active_ctx.is_some_and(|ctx| ctx.contains(&c_last.surface))
                && period_vs_eos_gap(view, b_last.right, pl)
                    <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
                && period_vs_eos_gap(view, c_last.right, pl) >= UNPUNCTUATED_NOUN_PERIOD_GAP_MIN
            {
                return true;
            }
        }
    }
    let is_pred = |w: &crate::candidate::Word| {
        ranking
            .as_ref()
            .is_some_and(|r| matches!(r.pos_class(w.left), POS_VERB | POS_ADJ))
    };
    let kc = |w: &crate::candidate::Word| w.surface.chars().filter(|&c| is_kanji_char(c)).count();
    any_aligned_diff_span(base, cand, false, |br, cr| {
        let (bs, cs) = (&base.words[br.clone()], &cand.words[cr.clone()]);
        let flips_dai = bs[0].surface.starts_with('第')
            && !cs[0].surface.starts_with('第')
            && (follows_ordinal_dai(&base.words, br.start + 1, active_ctx)
                || follows_ordinal_dai(&base.words, br.start + 2, active_ctx));
        let contracts_kanji = bs.iter().any(|w| w.from_dictionary && kc(w) >= 2)
            && !(cs.iter().any(is_pred) && !bs.iter().any(is_pred))
            && cs.iter().map(kc).sum::<usize>() < bs.iter().map(kc).sum::<usize>();
        (flips_dai || contracts_kanji)
            && !cr.into_iter().any(|k| {
                let w = &cand.words[k];
                is_licensed_post_quantity_approximator(view, &cand.words, k, active_ctx)
                    || w.surface
                        .chars()
                        .any(|c| crate::text::is_katakana(c) || c.is_ascii_alphanumeric())
                    || (kc(w) > 0 && active_ctx.is_some_and(|ctx| ctx.contains(&w.surface)))
            })
    })
}

pub(super) fn compute_tapered_effective_base_cost(
    view: View<'_>,
    ref_path: &TaperRefPath<'_>,
    p0_eff_cost: i64,
    max_ref_words: usize,
    probe_center_opt: Option<&SentencePath>,
    cand: TaperCandInput<'_>,
    left_context: Option<&str>,
) -> i64 {
    let (p0_path, cand_path, edit_count) = (ref_path.path, cand.path, cand.edits.len());
    if cand.splits_clamped || edit_count == 0 {
        return cand.eff_cost;
    }
    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let multi_clause = p0_path.segments.len() >= 3;
    let max_taper_edits = if multi_clause {
        (p0_path.segments.len() - 1).clamp(2, 4)
    } else {
        1
    };
    if edit_count > max_taper_edits
        || (active_ctx.is_none() && p0_path.words.len() < 2)
        || cand.prior < ref_path.prior - 0.5
        || (p0_path
            .words
            .first()
            .is_some_and(|w| w.reading.chars().count() == 1)
            && short_particle_bunsetsu_eos_gap(view, p0_path).is_some())
        || corrupts_interior_particle_to_content_word(view, p0_path, cand_path)
        || blocks_taper_against_ref(view, p0_path, cand_path, active_ctx)
        || probe_center_opt
            .is_some_and(|pc| blocks_taper_against_ref(view, pc, cand_path, active_ctx))
    {
        return cand.eff_cost;
    }
    let syn_decomp = (edit_count == 1
        && is_syntactic_compound_decomposition(view, p0_path, cand_path))
        || probe_center_opt
            .is_some_and(|pc| is_syntactic_compound_decomposition(view, pc, cand_path));
    let prompted_ctx_compound = active_ctx.is_some_and(|ctx| {
        let p0_full = p0_path.surface();
        cand.edits.iter().any(|(_, s)| {
            s.chars().count() >= 2
                && s.chars().any(is_kanji_char)
                && !p0_full.contains(s)
                && ctx.contains(s)
        }) || cand_path.words.iter().any(|w| {
            w.from_dictionary
                && w.surface.chars().count() >= 2
                && w.surface.chars().all(is_kanji_char)
                && !p0_full.contains(&w.surface)
                && ctx.contains(&w.surface)
        })
    });
    let single_edit_four_mora = edit_count == 1
        && cand.edits.first().is_some_and(|((s, e), _)| {
            ref_path
                .reading
                .get(*s..*e)
                .is_some_and(|sl| sl.chars().count() >= 4)
        });
    let max_decomp_segs = p0_path.segments.len()
        + usize::from(
            (multi_clause || prompted_ctx_compound || ref_path.prior <= -10.0)
                && (single_edit_four_mora || probe_center_opt.is_some()),
        );
    let ord_split = is_ord_num_compound_split(p0_path, cand_path, active_ctx);
    let max_extra_words = if ord_split {
        2
    } else {
        1 + usize::from(probe_center_opt.is_some() && multi_clause)
    };
    let merges_into_oov_katakana = cand_path.words.len() < max_ref_words;
    let cand_non_dict_words = cand_path
        .words
        .iter()
        .filter(|w| {
            !w.from_dictionary
                && !(merges_into_oov_katakana
                    && w.surface.chars().count() >= 3
                    && w.surface.chars().all(crate::text::is_katakana))
                && !active_ctx.is_some_and(|ctx| {
                    w.surface.chars().count() >= 2
                        && w.surface.chars().any(is_kanji_char)
                        && ctx.contains(&w.surface)
                })
        })
        .count();
    let cand_kanji_words = cand_path
        .words
        .iter()
        .filter(|w| contains_kanji(&w.surface))
        .count();
    let non_fragmenting = cand_non_dict_words <= ref_path.non_dict_words
        && (cand_path.words.len() <= max_ref_words
            || syn_decomp
            || (cand_path.words.len() <= max_ref_words + max_extra_words
                && cand_path.segments.len() <= max_decomp_segs
                && (cand_kanji_words <= ref_path.kanji_words
                    || !shreds_kanji_compound_with_context(view, p0_path, cand_path, active_ctx))));
    if !non_fragmenting {
        return cand.eff_cost;
    }
    let eff_multi_clause = multi_clause || (syn_decomp && cand_path.segments.len() >= 3);
    let has_substantive_ctx = active_ctx
        .is_some_and(|ctx| p0_path.segments.len() >= 2 || !is_weak_kana_filler_only_context(ctx));
    let prompted_ctx_proper = edit_count == 1
        && active_ctx.is_some_and(|ctx| {
            let p0_full = p0_path.surface();
            view.ranking().is_some_and(|r| {
                cand_path.words.iter().any(|w| {
                    w.from_dictionary
                        && r.pos_class(w.left) == POS_PROPER_NOUN
                        && w.reading.chars().count() >= 2
                        && w.surface.chars().any(is_kanji_char)
                        && !p0_full.contains(&w.surface)
                        && ctx.contains(&w.surface)
                })
            })
        });
    let (base_knee, num) = if syn_decomp || prompted_ctx_proper {
        TAPER_SYN_DECOMP
    } else if eff_multi_clause {
        TAPER_MULTI_CLAUSE
    } else if has_substantive_ctx {
        TAPER_CTX
    } else {
        TAPER_SHORT
    };
    let eff_edits = if syn_decomp { 1i64 } else { edit_count as i64 };
    let knee = base_knee.saturating_mul(eff_edits);
    let raw_gap = cand.eff_cost.saturating_sub(p0_eff_cost);
    let lattice_gap = cand_path.cost.saturating_sub(p0_path.cost).max(0);
    let mut hira_demote = 0i64;
    let _ = replaces_exact_base_word_span(p0_path, cand_path, |_, bw, cw| {
        if bw.from_dictionary
            && contains_kanji(&bw.surface)
            && cw.surface == cw.reading
            && cw.cost > bw.cost
            && !reading_has_hojo_verb(view, &bw.reading)
        {
            hira_demote += i64::from(cw.cost) - i64::from(bw.cost) + 150;
        }
        false
    });
    let static_part = if prompted_ctx_proper
        && raw_gap.saturating_sub(lattice_gap) <= PROMPTED_PROPER_MAX_PREF_GAP
    {
        raw_gap
    } else {
        raw_gap.min(lattice_gap).saturating_sub(hira_demote)
    };
    if static_part <= knee {
        return cand.eff_cost;
    }
    let pair_part = raw_gap - static_part;
    let allow_deep_tail = (eff_multi_clause || has_substantive_ctx)
        && (cand_kanji_words >= ref_path.kanji_words
            || cand
                .edits
                .iter()
                .any(|(_, s)| s.chars().any(crate::text::is_katakana)))
        && !introduces_unprompted_lowercase_ascii_word(p0_path, cand_path, left_context);
    let tail_knee = TAPER_TAIL.0.saturating_mul(eff_edits);
    let tapered_static = if allow_deep_tail && static_part > tail_knee && tail_knee > knee {
        knee + ((tail_knee - knee) * num) / TAPER_DEN
            + ((static_part - tail_knee) * TAPER_TAIL.1) / TAPER_DEN
    } else {
        knee + ((static_part - knee) * num) / TAPER_DEN
    };
    p0_eff_cost.saturating_add(tapered_static.saturating_add(pair_part))
}

fn reading_has_hojo_verb(view: View<'_>, reading: &str) -> bool {
    view.ranking()
        .zip(view.find(IndexKind::Reading, reading))
        .is_some_and(|(r, rk)| {
            let mut ok = false;
            view.for_each_entry(IndexKind::Reading, rk, &mut |eid| {
                ok |= view.entry_class(eid).is_some_and(|c| {
                    matches!(
                        r.pos_class(c.left),
                        POS_VERB_HOJO | POS_VERB_HOJO_CONTRACTED | POS_VERB_HOJO_POLITE
                    )
                });
            });
            ok
        })
}

pub(super) fn is_ord_num_compound_split(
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
                    .all(|w| w.surface.chars().all(is_kanji_numeral_char))
                && cand.words[cr.end - 1].surface.chars().count() >= 2
        })
}

pub(super) fn shreds_kanji_compound_with_context(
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
            .filter(|w| contains_kanji(&w.surface))
            .count();
        let c_kanji = (c_start..ci)
            .filter(|&k| {
                contains_kanji(&cand.words[k].surface)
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
                        && w.surface.chars().all(is_kanji_char)
                        && ctx.contains(&w.surface)
                })
        });
        let b_span_chars: usize = bw_span.iter().map(|w| w.surface.chars().count()).sum();
        let all_multi_k = b_span_chars >= 6
            && cw_span.iter().all(|w| {
                w.from_dictionary && (!contains_kanji(&w.surface) || w.surface.chars().count() >= 2)
            });
        let non_shredding_composed = ((base.segments.len() >= 3 && base_total_chars >= 21)
            || (active_ctx.is_some_and(|c| c.chars().count() >= 15) && base_total_chars >= 5))
            && b_span_chars >= 3
            && cand.segments.len() <= base.segments.len() + usize::from(all_multi_k)
            && cw_span.iter().all(|w| w.from_dictionary)
            && cw_span
                .iter()
                .any(|w| contains_kanji(&w.surface) && w.surface.chars().count() >= 2)
            && cw_span.iter().all(|w| {
                !contains_kanji(&w.surface)
                    || w.surface.chars().count() >= 2
                    || (ranking.as_ref().is_some_and(|r| {
                        !matches!(r.pos_class(w.left), POS_NOMINAL | POS_PROPER_NOUN)
                    }) && word_heteronym_log_reading_prior(view, w) >= -0.4)
            });
        !prompted && !non_shredding_composed
    })
}
