//! Slot-conditioned heteronym log-reading priors, two-word homograph priors,
//! and subword-boundary relative log-prior adjustments.

use crate::candidate::{SentencePath, Word};
use crate::dict::ranking::{
    POS_ADJ, POS_ADJ_GARU, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ,
    POS_PART_FINAL, POS_PROPER_NOUN, POS_VERB,
};
use crate::dict::{IndexKind, View};
use crate::text::{
    has_cjk_ideograph, is_hiragana_or_prolonged, is_kanji_numeral, is_katakana, single_kanji_of,
};

use super::counter::{
    bos_eos_energy, ctx_hosts_suffix_word, follows_ordinal_dai,
    is_licensed_post_quantity_approximator, is_post_quantity_approx_word,
    resolve_left_context_suffix_host,
};
use super::{LM_HETERONYM_PRIOR_GAMMA, MOZC_COST_SCALE};
use crate::engine::scoring_ctx::{is_sentence_closing_punct, short_particle_bunsetsu_eos_gap};

pub(in crate::engine) fn word_heteronym_log_reading_prior(view: View<'_>, word: &Word) -> f64 {
    let bos_right = view.specials().bos_right;
    word_heteronym_log_reading_prior_in_slot(view, word, bos_right, false, false, false)
}

pub(super) fn word_heteronym_log_reading_prior_in_slot(
    view: View<'_>,
    word: &Word,
    slot_left: u16,
    is_word_zero: bool,
    is_seg_start: bool,
    is_ctx_hosted: bool,
) -> f64 {
    const SUFFIX_HOST_CONN_GAP_MIN: i64 = 1_200;
    const BOUND_ONLY_SUFFIX_GAUGE_OFFSET: i64 = 10_800;
    const BOUND_ONLY_SUFFIX_MAX_DELTA: i64 = 18_000;

    if !word.from_dictionary || word.surface == word.reading || !has_cjk_ideograph(&word.surface) {
        return 0.0;
    }
    let Some(surface_key) = view.find(IndexKind::Surface, &word.surface) else {
        return 0.0;
    };
    let (specials, ranking) = (view.specials(), view.ranking());
    let (bos_right, single_kanji) = (specials.bos_right, single_kanji_of(&word.surface));
    let word_pos = ranking.as_ref().map(|r| r.pos_class(word.left));
    let word_is_nominal = word_pos == Some(POS_NOMINAL);
    let word_is_1char_proper = single_kanji.is_some() && word_pos == Some(POS_PROPER_NOUN);
    let short_kanji_other = word_pos == Some(POS_OTHER)
        && word.surface.chars().count() <= 2
        && !single_kanji.is_some_and(|c| is_kanji_numeral(c) || c == '京');
    let probe_1char_other = single_kanji.is_some()
        && word_pos == Some(POS_OTHER)
        && !is_ctx_hosted
        && (is_word_zero || is_seg_start);

    let (mut same_min, mut same_target) = (None::<i64>, None::<i64>);
    let (mut nom_min, mut nom_target, mut saw_pred_stem) = (None::<i64>, None::<i64>, false);
    let (nr, ur, wl) = (
        specials.number.right,
        specials.unknown_kana.right,
        word.left,
    );
    let mut min_host_conn = i64::from(view.connection(nr, wl).min(view.connection(ur, wl)));
    view.for_each_entry(IndexKind::Surface, surface_key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        let entry_reading = view.entry_reading(entry);
        if class.left == word.left && class.right == word.right {
            let c = i64::from(class.cost);
            same_min = Some(same_min.map_or(c, |m| m.min(c)));
            if entry_reading == word.reading {
                same_target = Some(same_target.map_or(c, |t| t.min(c)));
            }
        }
        if word_is_nominal || word_is_1char_proper || probe_1char_other || short_kanji_other {
            let entry_pos = ranking.as_ref().map(|r| r.pos_class(class.left));
            if short_kanji_other && matches!(entry_pos, Some(POS_NOMINAL | POS_PROPER_NOUN)) {
                min_host_conn =
                    min_host_conn.min(i64::from(view.connection(class.right, word.left)));
            }
            let is_standalone_ref = entry_pos == Some(POS_NOMINAL)
                || (word_is_1char_proper && entry_pos == Some(POS_PROPER_NOUN));
            let is_1char_pred_stem = single_kanji.is_some()
                && entry_pos == Some(POS_ADJ_GARU)
                && i64::from(class.cost) <= 2_500;
            if is_standalone_ref || is_1char_pred_stem {
                saw_pred_stem |= is_1char_pred_stem;
                let energy = if is_1char_pred_stem {
                    1_200i64.saturating_add(i64::from(class.cost))
                } else {
                    bos_eos_energy(view, class.left, class.right, class.cost)
                };
                nom_min = Some(nom_min.map_or(energy, |m| m.min(energy)));
                if entry_reading == word.reading {
                    nom_target = Some(nom_target.map_or(energy, |t| t.min(energy)));
                }
            }
        }
    });

    let unlicensed_bound_approx = !is_ctx_hosted
        && (word_pos == Some(POS_OTHER) || !is_word_zero)
        && is_post_quantity_approx_word(word);
    let is_unhosted_suffix = unlicensed_bound_approx
        || (short_kanji_other
            && word.left == word.right
            && nom_min.is_some()
            && !is_ctx_hosted
            && i64::from(view.connection(bos_right, word.left)).saturating_sub(min_host_conn)
                >= SUFFIX_HOST_CONN_GAP_MIN
            && i64::from(view.connection(slot_left, word.left)).saturating_sub(min_host_conn)
                >= SUFFIX_HOST_CONN_GAP_MIN);

    let use_cross_pos = word_is_nominal
        || word_is_1char_proper
        || is_unhosted_suffix
        || (short_kanji_other && !is_ctx_hosted && is_word_zero)
        || (probe_1char_other && saw_pred_stem);
    let wc = i64::from(word.cost);
    let same_delta = same_min.map_or(0, |m| same_target.unwrap_or(wc).saturating_sub(m));
    let mut delta = nom_min
        .filter(|_| use_cross_pos)
        .map_or(same_delta, |min_e| {
            let fb = bos_eos_energy(view, word.left, word.right, word.cost);
            if !is_unhosted_suffix {
                return nom_target.unwrap_or(fb).saturating_sub(min_e);
            }
            let raw = match nom_target.filter(|_| !unlicensed_bound_approx) {
                Some(nt) => nt.saturating_sub(min_e) + 4 * nt.saturating_sub(fb).max(0),
                None => (fb + BOUND_ONLY_SUFFIX_GAUGE_OFFSET).saturating_sub(min_e),
            };
            raw.min(BOUND_ONLY_SUFFIX_MAX_DELTA)
        });
    if let Some((ch, r)) = single_kanji
        .zip(ranking.as_ref())
        .filter(|_| word_is_nominal || is_unhosted_suffix || (probe_1char_other && is_word_zero))
    {
        delta = delta.max(i64::from(r.heteronym_prior_delta(ch, &word.reading)));
    }
    if delta > 0 {
        -(delta as f64) / MOZC_COST_SCALE
    } else {
        0.0
    }
}

pub(super) fn two_word_homograph_log_reading_prior(view: View<'_>, w0: &Word, w1: &Word) -> f64 {
    if !w0.from_dictionary
        || !w1.from_dictionary
        || (!has_cjk_ideograph(&w0.surface) && !has_cjk_ideograph(&w1.surface))
        || (w0.surface.chars().all(is_kanji_numeral) && w1.surface.chars().all(is_kanji_numeral))
        || w0.surface.chars().count() + w1.surface.chars().count() > 5
    {
        return 0.0;
    }
    let s12 = format!("{}{}", w0.surface, w1.surface);
    let Some(s_key) = view.find(IndexKind::Surface, &s12) else {
        return 0.0;
    };
    let r12 = format!("{}{}", w0.reading, w1.reading);
    let specials = view.specials();
    let (mut min_1w, mut same_r_1w) = (None::<i64>, None::<i64>);
    view.for_each_entry(IndexKind::Surface, s_key, &mut |entry| {
        let Some(c) = view.entry_class(entry).filter(|c| c.cost < 30_000) else {
            return;
        };
        let e = bos_eos_energy(view, c.left, c.right, c.cost);
        min_1w = Some(min_1w.map_or(e, |m| m.min(e)));
        if view.entry_reading(entry) == r12 {
            same_r_1w = Some(same_r_1w.map_or(e, |s| s.min(e)));
        }
    });
    let Some(min_1w) = min_1w else {
        return 0.0;
    };
    let e2 = i64::from(view.connection(specials.bos_right, w0.left))
        .saturating_add(i64::from(w0.cost))
        .saturating_add(i64::from(view.connection(w0.right, w1.left)))
        .saturating_add(i64::from(w1.cost))
        .saturating_add(i64::from(view.connection(w1.right, specials.eos_left)));
    let delta = same_r_1w.map_or(e2, |se| se.min(e2)).saturating_sub(min_1w);
    if delta >= 750 {
        -(delta as f64) / MOZC_COST_SCALE
    } else {
        0.0
    }
}

fn any_surface_entry(view: View<'_>, surf: &str, mut f: impl FnMut(u32) -> bool) -> bool {
    view.find(IndexKind::Surface, surf).is_some_and(|sk| {
        let mut ok = false;
        view.for_each_entry(IndexKind::Surface, sk, &mut |eid| ok |= f(eid));
        ok
    })
}

pub(super) fn has_sahen_subcat(view: View<'_>, w0: &Word, w1: &Word, unk_c: i64) -> bool {
    any_surface_entry(view, &w0.surface, |eid| {
        view.entry_reading(eid) == w0.reading
            && view.entry_class(eid).is_some_and(|c| {
                i64::from(view.connection(c.right, w1.left)).saturating_sub(unk_c) < 2_000
            })
    }) || any_surface_entry(view, &format!("{}{}", w0.surface, w1.surface), |eid| {
        view.entry_reading(eid) == format!("{}{}", w0.reading, w1.reading)
    })
}

pub(super) fn subword_boundary_relative_log_prior(
    view: View<'_>,
    base_path: &SentencePath,
    cand_path: &SentencePath,
    left_context: Option<&str>,
) -> f64 {
    let Some(ranking) = view.ranking() else {
        return 0.0;
    };
    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let ctx_joins_without_break = active_ctx.is_some_and(|c| {
        !c.ends_with(char::is_whitespace)
            && !c.chars().next_back().is_some_and(is_sentence_closing_punct)
    });
    let mut adj = 0.0f64;

    if let Some((_, base_gap)) = short_particle_bunsetsu_eos_gap(view, base_path) {
        let (bw0, cw0) = (&base_path.words[0], &cand_path.words[0]);
        let in_ctx = active_ctx.is_some_and(|ctx| ctx.contains(&cw0.surface));
        if cw0.from_dictionary
            && cw0.surface.chars().all(is_katakana)
            && !bw0.surface.chars().all(is_katakana)
            && !in_ctx
        {
            let excess = (i64::from(cw0.cost) - i64::from(bw0.cost).min(4_800)).clamp(0, 4_000);
            adj -= (excess as f64) / (MOZC_COST_SCALE * LM_HETERONYM_PRIOR_GAMMA);
        } else if bw0.reading.chars().count() == 1
            && single_kanji_of(&bw0.surface).is_some()
            && cand_path.words.len() == 2
            && cw0.reading == bw0.reading
            && !in_ctx
            && resolve_left_context_suffix_host(view, left_context)
                .is_none_or(|h| !ctx_hosts_suffix_word(view, h, cw0))
        {
            let cw0_pos = ranking.pos_class(cw0.left);
            let cw0_is_func = matches!(
                cw0_pos,
                POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL | POS_AUX
            );
            if ctx_joins_without_break
                && !cw0_is_func
                && (cw0.surface == cw0.reading || cw0_pos == POS_VERB)
            {
                adj -= (base_gap as f64) / (MOZC_COST_SCALE * LM_HETERONYM_PRIOR_GAMMA);
            } else if active_ctx
                .is_some_and(|c| !c.chars().next_back().is_some_and(is_hiragana_or_prolonged))
                && two_word_homograph_log_reading_prior(view, bw0, &base_path.words[1]) == 0.0
            {
                adj += two_word_homograph_log_reading_prior(view, cw0, &cand_path.words[1]);
            }
        }
    }
    let (mut base_spans, mut b_off) = (Vec::with_capacity(base_path.words.len()), 0usize);
    for bw in &base_path.words {
        let st = b_off;
        b_off += bw.reading.len();
        base_spans.push((st, b_off, bw.surface.as_str()));
    }
    let (mut seg_cursor, mut c_off) = (0usize, 0usize);
    for (i, cw) in cand_path.words.iter().enumerate() {
        let st = c_off;
        c_off += cw.reading.len();
        while seg_cursor < cand_path.segments.len() && cand_path.segments[seg_cursor].end <= i {
            seg_cursor += 1;
        }
        let seg_opt = cand_path.segments.get(seg_cursor);
        let is_seg_start = i == 0 || seg_opt.is_some_and(|s| s.start == i);
        let is_bare_single_word_seg =
            is_seg_start && seg_opt.is_some_and(|s| s.start == i && s.end == i + 1);
        let mid_clause_no_sp_prefix = i > 0 || ctx_joins_without_break;
        let unlicensed_suffix = ranking.pos_class(cw.left) == POS_OTHER
            && cw.left == cw.right
            && cw.cost >= 3_500
            && !is_licensed_post_quantity_approximator(view, &cand_path.words, i, left_context);
        let post_dai = follows_ordinal_dai(&cand_path.words, i, left_context);
        let ord_rare_2k = post_dai && cw.cost >= 6_800 && cw.surface.chars().count() == 2;
        if !mid_clause_no_sp_prefix
            || i + 1 >= cand_path.words.len()
            || !cw.from_dictionary
            || (single_kanji_of(&cw.surface).is_none() && !ord_rare_2k)
        {
            continue;
        }
        let next = &cand_path.words[i + 1];
        let next_pos = ranking.pos_class(next.left);
        if !matches!(next_pos, POS_VERB | POS_ADJ) {
            continue;
        }
        let min_conn =
            if next_pos == POS_VERB || post_dai || ranking.pos_class(cw.left) == POS_PROPER_NOUN {
                3_000
            } else {
                6_200
            };
        let bare_nom = (is_bare_single_word_seg || post_dai)
            && cw.cost >= 4_600
            && matches!(ranking.pos_class(cw.left), POS_NOMINAL | POS_PROPER_NOUN)
            && (i == 0 || cand_path.words[i - 1].surface != "の")
            && i64::from(view.connection(cw.right, next.left)) >= min_conn;
        if !bare_nom && !unlicensed_suffix {
            continue;
        }
        let in_base = base_spans
            .iter()
            .any(|&(bs, be, bsurf)| bs == st && be == c_off && bsurf == cw.surface);
        if !in_base && !active_ctx.is_some_and(|ctx| ctx.contains(&cw.surface)) {
            let cost_floor = if unlicensed_suffix { 6_800 } else { 0 };
            let excess = (i64::from(cw.cost).max(cost_floor) - 3_800).clamp(0, 3_000);
            let g = if unlicensed_suffix || min_conn == 3_000 {
                LM_HETERONYM_PRIOR_GAMMA
            } else {
                1.0
            };
            adj -= (excess as f64) / (MOZC_COST_SCALE * g);
        }
    }
    adj
}
