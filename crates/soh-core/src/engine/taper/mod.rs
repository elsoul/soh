//! Static lexical-rarity tapering (`compute_tapered_effective_base_cost`) and
//! structural split/decomposition guards.

mod decomp;
mod guards;

pub(in crate::engine) use decomp::{
    extract_disjoint_word_span_edits, is_ord_num_compound_split,
    is_syntactic_compound_decomposition, shreds_kanji_compound_with_context,
};
#[cfg(test)]
pub(in crate::engine) use guards::splits_kana_word_into_secondary_heteronym;
pub(in crate::engine) use guards::{
    replaces_exact_base_word_span, should_clamp_to_base_score_with_context,
};

use crate::candidate::{SentencePath, Word};
use crate::dict::ranking::{
    POS_ADJ, POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL, POS_PROPER_NOUN, POS_VERB,
    POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED, POS_VERB_HOJO_POLITE,
};
use crate::dict::{IndexKind, View};
use crate::text::{has_cjk_ideograph, is_hiragana_or_prolonged, is_kanji, is_katakana};

use self::decomp::any_aligned_diff_span;
use crate::engine::priors::{
    corrupts_interior_particle_to_content_word, follows_ordinal_dai,
    is_licensed_post_quantity_approximator, ReadingSpan, TaperRefPath,
};
use crate::engine::scoring_ctx::{
    is_weak_kana_filler_only_context, lookup_period_left_id, period_vs_eos_gap,
    short_particle_bunsetsu_eos_gap, UNPUNCTUATED_NOUN_PERIOD_GAP_MIN,
    UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX,
};

const TAPER_SHORT: (i64, i64) = (750, 60);
const TAPER_MULTI_CLAUSE: (i64, i64) = (450, 52);
const TAPER_SYN_DECOMP: (i64, i64) = (80, 22);
const TAPER_CTX: (i64, i64) = (650, 50);
const TAPER_TAIL: (i64, i64) = (1_400, 22);
const TAPER_DEN: i64 = 100;
const PROMPTED_PROPER_MAX_PREF_GAP: i64 = 450;

pub(in crate::engine) struct TaperCandInput<'a> {
    pub(in crate::engine) path: &'a SentencePath,
    pub(in crate::engine) eff_cost: i64,
    pub(in crate::engine) prior: f64,
    pub(in crate::engine) edits: &'a [(ReadingSpan, String)],
    pub(in crate::engine) splits_clamped: bool,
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
                && b_last.surface.chars().all(is_hiragana_or_prolonged)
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
    let is_pred = |w: &Word| {
        ranking
            .as_ref()
            .is_some_and(|r| matches!(r.pos_class(w.left), POS_VERB | POS_ADJ))
    };
    let kc = |w: &Word| w.surface.chars().filter(|&c| is_kanji(c)).count();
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
                        .any(|c| is_katakana(c) || c.is_ascii_alphanumeric())
                    || (kc(w) > 0 && active_ctx.is_some_and(|ctx| ctx.contains(&w.surface)))
            })
    })
}

pub(in crate::engine) fn compute_tapered_effective_base_cost(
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
                && s.chars().any(is_kanji)
                && !p0_full.contains(s)
                && ctx.contains(s)
        }) || cand_path.words.iter().any(|w| {
            w.from_dictionary
                && w.surface.chars().count() >= 2
                && w.surface.chars().all(is_kanji)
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
                    && w.surface.chars().all(is_katakana))
                && !active_ctx.is_some_and(|ctx| {
                    w.surface.chars().count() >= 2
                        && w.surface.chars().any(is_kanji)
                        && ctx.contains(&w.surface)
                })
        })
        .count();
    let cand_kanji_words = cand_path
        .words
        .iter()
        .filter(|w| has_cjk_ideograph(&w.surface))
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
                        && w.surface.chars().any(is_kanji)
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
            && has_cjk_ideograph(&bw.surface)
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
            || cand.edits.iter().any(|(_, s)| s.chars().any(is_katakana)))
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
