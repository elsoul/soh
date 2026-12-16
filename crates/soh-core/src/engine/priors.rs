//! Bayesian reading-conditioned heteronym priors, post-quantity approximator
//! licensing, subword-boundary log-odds calibration, and `TaperRefPath`.

use std::collections::HashMap;

use crate::candidate::{SentencePath, Word};
use crate::dict::ranking::{
    POS_ADJ, POS_ADJ_GARU, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ,
    POS_PART_FINAL, POS_PROPER_NOUN, POS_SYMBOL, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED,
    POS_VERB_HOJO_POLITE,
};
use crate::dict::{IndexKind, View, WordClass};

use super::scoring_ctx::{
    contains_kanji, is_hiragana_char, is_kanji_char, is_sentence_closing_punct,
    lookup_period_left_id, period_vs_eos_gap, short_particle_bunsetsu_eos_gap,
    UNPUNCTUATED_NOUN_PERIOD_GAP_MIN, UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX,
};
#[allow(unused_imports)]
pub(super) use super::taper::*;

pub(super) const MOZC_COST_SCALE: f64 = 500.0;
pub(super) const LM_HETERONYM_PRIOR_GAMMA: f64 = 0.5;
pub(super) type ReadingSpan = (usize, usize);

#[inline]
pub(super) fn single_kanji_of(surface: &str) -> Option<char> {
    let mut it = surface.chars();
    match (it.next(), it.next()) {
        (Some(ch), None) if is_kanji_char(ch) => Some(ch),
        _ => None,
    }
}

#[inline]
pub(super) fn is_kanji_numeral_char(c: char) -> bool {
    "〇一二三四五六七八九十百千万億兆".contains(c)
}

#[inline]
fn is_post_quantity_approx_word(w: &Word) -> bool {
    (w.surface == "強" && w.reading == "きょう") || (w.surface == "弱" && w.reading == "じゃく")
}

fn compound_counter_hpd(view: View<'_>, w: &Word) -> Option<i64> {
    if !w.from_dictionary || single_kanji_of(&w.surface).is_some() {
        return None;
    }
    let (r, mut cs) = (view.ranking()?, w.surface.chars());
    let ch = cs
        .next_back()
        .filter(|&c| is_kanji_char(c) && !is_kanji_numeral_char(c))?;
    if cs.clone().count() == 0 || !cs.all(is_kanji_numeral_char) {
        return None;
    }
    let (mut buf, mut hpd, mut saw) = ([0u8; 4], 0i64, false);
    let (mut nom_min, mut nom_target) = (None::<i64>, None::<i64>);
    let sk = view.find(IndexKind::Surface, ch.encode_utf8(&mut buf))?;
    view.for_each_entry(IndexKind::Surface, sk, &mut |eid| {
        let Some(c) = view.entry_class(eid) else {
            return;
        };
        let er = view.entry_reading(eid);
        let matches_r = !er.is_empty() && w.reading.ends_with(er);
        if r.pos_class(c.left) == POS_NOMINAL {
            let e = bos_eos_energy(view, c.left, c.right, c.cost);
            nom_min = Some(nom_min.map_or(e, |m| m.min(e)));
            if matches_r {
                nom_target = Some(nom_target.map_or(e, |m| m.min(e)));
            }
        }
        if matches_r {
            saw = true;
            hpd = hpd.max(i64::from(r.heteronym_prior_delta(ch, er)));
        }
    });
    if !saw {
        return None;
    }
    let nom_gap = match (nom_min, nom_target) {
        (_, None) => 12_000,
        (Some(mn), Some(tg)) => tg.saturating_sub(mn),
        _ => 0,
    };
    Some(if hpd > 0 && nom_target.is_none() {
        hpd + 6_000
    } else {
        hpd.max(nom_gap)
    })
}

fn is_kanji_numeral_approx_compound(w: &Word) -> bool {
    let mut chars = w.surface.chars();
    let (Some(first), Some(last)) = (chars.next(), chars.next_back()) else {
        return false;
    };
    w.from_dictionary
        && is_kanji_numeral_char(first)
        && chars.all(is_kanji_numeral_char)
        && ((last == '強' && w.reading.ends_with("きょう"))
            || (last == '弱' && w.reading.ends_with("じゃく")))
}

pub(super) fn follows_ordinal_dai(words: &[Word], i: usize, left_context: Option<&str>) -> bool {
    if i > words.len() {
        return false;
    }
    let is_num_ch =
        |c: char| c.is_ascii_digit() || matches!(c, '０'..='９') || is_kanji_numeral_char(c);
    let is_num = |r: &str| !r.is_empty() && r.chars().all(is_num_ch);
    let mut j = i;
    while j > 0 && is_num(&words[j - 1].surface) {
        j -= 1;
    }
    if j >= 2
        && words[j - 1].surface.chars().next().is_some_and(is_num_ch)
        && matches!(words[j - 2].surface.as_str(), "第" | "大")
        && words[j - 2].reading == "だい"
    {
        return true;
    }
    let has_num = j < i
        || words
            .get(i)
            .is_some_and(|cw| cw.surface.chars().next().is_some_and(is_num_ch));
    if j > 0 {
        let w = &words[j - 1];
        w.reading.starts_with("だい")
            && w.surface
                .strip_prefix(['第', '大'])
                .is_some_and(|r| (r.is_empty() && has_num) || is_num(r))
    } else {
        left_context.is_some_and(|ctx| {
            let pre = ctx.trim_end_matches(is_num_ch);
            pre.ends_with('第') && (has_num || pre.len() < ctx.len())
        })
    }
}

fn is_quantity_prefix_word(w: &Word, number_class: WordClass) -> bool {
    w.left == number_class.left
        || w.right == number_class.right
        || matches!(
            (w.surface.as_str(), w.reading.as_str()),
            ("数", "すう") | ("半", "はん")
        )
        || (!w.surface.is_empty()
            && w.surface.chars().all(|c| {
                c.is_ascii_digit()
                    || "０１２３４５６７８９.．，,".contains(c)
                    || is_kanji_numeral_char(c)
            }))
}

pub(super) fn is_licensed_post_quantity_approximator(
    view: View<'_>,
    words: &[Word],
    idx: usize,
    left_context: Option<&str>,
) -> bool {
    if idx == 0
        || idx >= words.len()
        || !is_post_quantity_approx_word(&words[idx])
        || follows_ordinal_dai(words, idx, left_context)
    {
        return false;
    }
    let prev = &words[idx - 1];
    if prev
        .surface
        .chars()
        .next_back()
        .is_some_and(|c| "番目め位等級回階次人晩版泊".contains(c))
        || matches!(prev.reading.as_str(), "ひとり" | "ふたり")
    {
        return false;
    }
    if prev.surface == "十分" {
        return matches!(prev.reading.as_str(), "じゅっぷん" | "じっぷん");
    }
    let number_class = view.specials().number;
    let is_counter_right =
        |rid: u16| rid != 0 && i64::from(view.connection(number_class.right, rid)) <= 600;
    let has_counter_entry = || {
        is_counter_right(prev.right)
            || view
                .find(IndexKind::Surface, &prev.surface)
                .is_some_and(|sk| {
                    let mut ok = false;
                    view.for_each_entry(IndexKind::Surface, sk, &mut |eid| {
                        ok |= view.entry_reading(eid) == prev.reading
                            && view
                                .entry_class(eid)
                                .is_some_and(|c| is_counter_right(c.right));
                    });
                    ok
                })
    };
    if idx >= 2
        && is_quantity_prefix_word(&words[idx - 2], number_class)
        && (has_counter_entry() || prev.surface == "時間")
    {
        return true;
    }
    prev.surface.chars().next().is_some_and(|fc| {
        let kq = is_kanji_numeral_char(fc)
            || (fc == '数' && prev.reading.starts_with("すう"))
            || (fc == '半' && prev.reading.starts_with("はん"));
        fc.is_ascii_digit()
            || ('０'..='９').contains(&fc)
            || (kq && prev.surface.chars().count() >= 2 && has_counter_entry())
            || (prev.reading.starts_with("はん")
                && ["半分", "半年", "半月", "半日", "半世紀"].contains(&prev.surface.as_str()))
    })
}

fn min_surface_class(view: View<'_>, surface: &str) -> Option<WordClass> {
    let sk = view.find(IndexKind::Surface, surface)?;
    let mut best: Option<WordClass> = None;
    view.for_each_entry(IndexKind::Surface, sk, &mut |eid| {
        if let Some(c) = view
            .entry_class(eid)
            .filter(|c| best.is_none_or(|b| c.cost < b.cost))
        {
            best = Some(c);
        }
    });
    best
}

fn resolve_left_context_suffix_host(
    view: View<'_>,
    left_context: Option<&str>,
) -> Option<(u16, char, bool)> {
    let ctx = left_context?;
    let last_ch = ctx.chars().next_back()?;
    let num_r = view.specials().number.right;
    if last_ch.is_ascii_digit() || matches!(last_ch, '０'..='９') {
        let pre = ctx.trim_end_matches(|c: char| c.is_ascii_digit() || matches!(c, '０'..='９'));
        let trail = if pre.ends_with('第') { '第' } else { last_ch };
        return Some((num_r, trail, true));
    }
    if is_kanji_numeral_char(last_ch) {
        let num_start = ctx.trim_end_matches(is_kanji_numeral_char).len();
        let prev_ch = ctx[..num_start].chars().next_back();
        if prev_ch.is_none_or(|c| c == '第' || !is_kanji_char(c)) {
            let num_span = &ctx[num_start..];
            let is_non_num = num_span.chars().count() >= 2
                && min_surface_class(view, num_span)
                    .is_some_and(|c| i64::from(view.connection(num_r, c.left)) > 1_800);
            if !is_non_num {
                let trail = prev_ch.filter(|&c| c == '第').unwrap_or(last_ch);
                return Some((num_r, trail, true));
            }
        }
    }
    if !is_kanji_char(last_ch) && !crate::text::is_katakana(last_ch) {
        return None;
    }
    let ranking = view.ranking()?;
    let mut best_proper: Option<(usize, i32, u16)> = None;
    for (n, (off, ch)) in ctx.char_indices().rev().enumerate() {
        if n >= 8 || (!is_kanji_char(ch) && !crate::text::is_katakana(ch)) {
            break;
        }
        if let Some(cls) = min_surface_class(view, &ctx[off..]) {
            let span_chars = n + 1;
            if ranking.pos_class(cls.left) == POS_PROPER_NOUN
                && best_proper.is_none_or(|(bl, bc, _)| {
                    span_chars > bl || (span_chars == bl && cls.cost < bc)
                })
            {
                best_proper = Some((span_chars, cls.cost, cls.right));
            } else if span_chars >= best_proper.map_or(0, |(bl, _, _)| bl) {
                best_proper = None;
            }
        }
    }
    best_proper.map(|(_, _, r)| (r, last_ch, false))
}

fn ctx_hosts_suffix_word(view: View<'_>, host: (u16, char, bool), word: &Word) -> bool {
    let Some(ranking) = view.ranking() else {
        return false;
    };
    let (host_right, last_ch, is_num_host) = host;
    if !word.from_dictionary
        || (is_num_host
            && word.reading.starts_with(['ぱ', 'ぴ', 'ぷ', 'ぺ', 'ぽ'])
            && (!"0０1１3３4４6６8８一三四六八十百千万".contains(last_ch)
                || (word.reading == "ぴ" && word.surface == "日")))
    {
        return false;
    }
    let sp = view.specials();
    let min_bos_gap = if is_num_host { 2_500 } else { 2_000 };
    let min_unk_gap = if is_num_host { 2_500 } else { 8_000 };
    let matches_lid = |lid: u16| {
        ranking.pos_class(lid) == POS_OTHER && {
            let hc = i64::from(view.connection(host_right, lid));
            i64::from(view.connection(sp.bos_right, lid)).saturating_sub(hc) >= min_bos_gap
                && i64::from(view.connection(sp.unknown_kana.right, lid)).saturating_sub(hc)
                    >= min_unk_gap
        }
    };
    (word.left == word.right && matches_lid(word.left))
        || view
            .find(IndexKind::Reading, &word.reading)
            .is_some_and(|rk| {
                let mut ok = false;
                view.for_each_entry(IndexKind::Reading, rk, &mut |eid| {
                    ok |= view.entry_surface(eid) == word.surface
                        && view
                            .entry_class(eid)
                            .is_some_and(|c| c.left == c.right && matches_lid(c.left));
                });
                ok
            })
}

pub(super) fn word_heteronym_log_reading_prior(view: View<'_>, word: &Word) -> f64 {
    let bos_right = view.specials().bos_right;
    word_heteronym_log_reading_prior_in_slot(view, word, bos_right, false, false, false)
}

fn bos_eos_energy(view: View<'_>, left: u16, right: u16, cost: i32) -> i64 {
    let sp = view.specials();
    i64::from(view.connection(sp.bos_right, left))
        .saturating_add(i64::from(cost))
        .saturating_add(i64::from(view.connection(right, sp.eos_left)))
}

fn word_heteronym_log_reading_prior_in_slot(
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

    if !word.from_dictionary || word.surface == word.reading || !contains_kanji(&word.surface) {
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
        && !single_kanji.is_some_and(|c| is_kanji_numeral_char(c) || c == '京');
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

fn two_word_homograph_log_reading_prior(view: View<'_>, w0: &Word, w1: &Word) -> f64 {
    if !w0.from_dictionary
        || !w1.from_dictionary
        || (!contains_kanji(&w0.surface) && !contains_kanji(&w1.surface))
        || (w0.surface.chars().all(is_kanji_numeral_char)
            && w1.surface.chars().all(is_kanji_numeral_char))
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

fn has_sahen_subcat(view: View<'_>, w0: &Word, w1: &Word, unk_c: i64) -> bool {
    any_surface_entry(view, &w0.surface, |eid| {
        view.entry_reading(eid) == w0.reading
            && view.entry_class(eid).is_some_and(|c| {
                i64::from(view.connection(c.right, w1.left)).saturating_sub(unk_c) < 2_000
            })
    }) || any_surface_entry(view, &format!("{}{}", w0.surface, w1.surface), |eid| {
        view.entry_reading(eid) == format!("{}{}", w0.reading, w1.reading)
    })
}
fn subword_boundary_relative_log_prior(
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
            && cw0.surface.chars().all(crate::text::is_katakana)
            && !bw0.surface.chars().all(crate::text::is_katakana)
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
                .is_some_and(|c| !c.chars().next_back().is_some_and(is_hiragana_char))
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

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_clause_final_eos_gap<M, T>(
    view: View<'_>,
    base_path: &SentencePath,
    base_cost: i64,
    min_ref_paths: &[M],
    target_paths: &[T],
    target_costs: &mut [i64],
    virtual_period: Option<u16>,
    left_context: Option<&str>,
) -> i64
where
    M: std::borrow::Borrow<SentencePath>,
    T: std::borrow::Borrow<SentencePath>,
{
    debug_assert_eq!(target_paths.len(), target_costs.len());
    let mut adj_base = base_cost;
    if let Some(period_left) = virtual_period {
        let tail_gap = |p: &SentencePath| {
            p.words
                .last()
                .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left))
        };
        let base_gap = tail_gap(base_path);
        let min_gap = min_ref_paths
            .iter()
            .map(|rp| tail_gap(rp.borrow()))
            .fold(base_gap, i64::min);
        adj_base = adj_base.saturating_add(base_gap.saturating_sub(min_gap).max(0));
        for (cost, p) in target_costs.iter_mut().zip(target_paths) {
            *cost = cost.saturating_add(tail_gap(p.borrow()).saturating_sub(min_gap).max(0));
        }
    } else if super::veto::current_clause_left_context(left_context).is_none()
        || base_path
            .words
            .first()
            .is_some_and(|w| w.reading.chars().count() == 1)
    {
        let is_part = |cl: u8| matches!(cl, POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL);
        if let Some((pl, base_gap)) = short_particle_bunsetsu_eos_gap(view, base_path) {
            let ranking = view.ranking();
            for (cost, p) in target_costs.iter_mut().zip(target_paths) {
                let cg = p.borrow().words.last().map_or(base_gap, |w| {
                    if ranking
                        .as_ref()
                        .is_some_and(|r| is_part(r.pos_class(w.right)))
                    {
                        period_vs_eos_gap(view, w.right, pl)
                    } else {
                        0
                    }
                });
                *cost = cost.saturating_add(base_gap.saturating_sub(cg).max(0));
            }
        } else if let (true, [.., b_pre, b_last], Some(pl), Some(r)) = (
            base_path.segments.len() >= 2,
            base_path.words.as_slice(),
            lookup_period_left_id(view),
            view.ranking(),
        ) {
            let base_gap = period_vs_eos_gap(view, b_last.right, pl);
            let is_pred_stem = matches!(
                r.pos_class(b_pre.left),
                POS_VERB
                    | POS_VERB_HOJO
                    | POS_VERB_HOJO_CONTRACTED
                    | POS_VERB_HOJO_POLITE
                    | POS_ADJ
            );
            if b_last.from_dictionary
                && !b_last.surface.is_empty()
                && b_last.surface.chars().all(is_hiragana_char)
                && !is_part(r.pos_class(b_last.right))
                && is_pred_stem
                && base_gap <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
            {
                let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
                for (cost, p) in target_costs.iter_mut().zip(target_paths) {
                    if let [.., cp, cl] = p.borrow().words.as_slice() {
                        let cg = period_vs_eos_gap(view, cl.right, pl);
                        if cl.from_dictionary
                            && single_kanji_of(&cl.surface).is_some()
                            && !active_ctx.is_some_and(|ctx| ctx.contains(&cl.surface))
                            && matches!(r.pos_class(cp.right), POS_NOMINAL | POS_PROPER_NOUN)
                            && cg >= UNPUNCTUATED_NOUN_PERIOD_GAP_MIN
                        {
                            *cost = cost.saturating_add(cg.saturating_sub(base_gap).max(0));
                        }
                    }
                }
            }
        }
    }
    adj_base
}

pub(super) fn surface_heteronym_log_reading_prior(
    view: View<'_>,
    reading: &str,
    surface: &str,
    left_ctx: Option<u16>,
    right_ctx: Option<u16>,
) -> f64 {
    let Some(key) = (surface != reading && contains_kanji(surface))
        .then(|| view.find(IndexKind::Reading, reading))
        .flatten()
    else {
        return 0.0;
    };
    let mut best: Option<(i64, WordClass)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if let Some(c) = view
            .entry_class(entry)
            .filter(|_| view.entry_surface(entry) == surface)
        {
            let lc = left_ctx.map_or(0, |l| i64::from(view.connection(l, c.left)));
            let rc = right_ctx.map_or(0, |r| i64::from(view.connection(c.right, r)));
            let total = lc.saturating_add(i64::from(c.cost)).saturating_add(rc);
            if best.is_none_or(|(pt, _)| total < pt) {
                best = Some((total, c));
            }
        }
    });
    let Some((_, c)) = best else { return 0.0 };
    let (bos_r, slot_l) = (
        view.specials().bos_right,
        left_ctx.unwrap_or(view.specials().bos_right),
    );
    let w = Word {
        reading: reading.to_owned(),
        surface: surface.to_owned(),
        left: c.left,
        right: c.right,
        cost: c.cost,
        from_dictionary: true,
    };
    word_heteronym_log_reading_prior_in_slot(view, &w, slot_l, slot_l == bos_r, true, false)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn heteronym_log_reading_prior(view: View<'_>, path: &SentencePath) -> f64 {
    WordPriorCache::default().path_prior_with_context(view, path, None)
}

type WordPriorKey = (Box<str>, Box<str>, u16, u16, i32, u16, u8);

#[derive(Default)]
pub(super) struct WordPriorCache {
    entries: HashMap<WordPriorKey, f64>,
}

impl WordPriorCache {
    #[inline]
    fn word_prior_in_slot(
        &mut self,
        view: View<'_>,
        word: &Word,
        slot_left: u16,
        is_word_zero: bool,
        is_seg_start: bool,
        is_ctx_hosted: bool,
    ) -> f64 {
        if !word.from_dictionary || word.surface == word.reading || !contains_kanji(&word.surface) {
            return 0.0;
        }
        let slot_bits =
            u8::from(is_word_zero) | (u8::from(is_seg_start) << 1) | (u8::from(is_ctx_hosted) << 2);
        let key: WordPriorKey = (
            word.reading.as_str().into(),
            word.surface.as_str().into(),
            word.left,
            word.right,
            word.cost,
            slot_left,
            slot_bits,
        );
        *self.entries.entry(key).or_insert_with(|| {
            word_heteronym_log_reading_prior_in_slot(
                view,
                word,
                slot_left,
                is_word_zero,
                is_seg_start,
                is_ctx_hosted,
            )
        })
    }

    #[inline]
    pub(super) fn path_prior_with_context(
        &mut self,
        view: View<'_>,
        path: &SentencePath,
        left_context: Option<&str>,
    ) -> f64 {
        let (bos_right, unk_r, ranking) = (
            view.specials().bos_right,
            view.specials().unknown_kana.right,
            view.ranking(),
        );
        let ctx_host = resolve_left_context_suffix_host(view, left_context);
        let (mut sum, mut seg_cursor) = (0.0f64, 0usize);
        for (i, w) in path.words.iter().enumerate() {
            while seg_cursor < path.segments.len() && path.segments[seg_cursor].end <= i {
                seg_cursor += 1;
            }
            if is_licensed_post_quantity_approximator(view, &path.words, i, left_context) {
                continue;
            }
            let next_is_bare_content = path.words.get(i + 1).is_some_and(|nx| {
                let is_func = ranking.as_ref().is_some_and(|r| {
                    matches!(
                        r.pos_class(nx.left),
                        POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL | POS_AUX | POS_SYMBOL
                    )
                }) || (nx.surface == nx.reading
                    && ["の", "や", "か", "とか", "たり", "だり"].contains(&nx.surface.as_str()));
                !is_func
            });
            let post_dai = follows_ordinal_dai(&path.words, i, left_context);
            if is_kanji_numeral_approx_compound(w) && post_dai {
                sum -= 14_000.0 / MOZC_COST_SCALE;
                continue;
            }
            let unhosted_ord_counter = post_dai
                && next_is_bare_content
                && w.cost >= 3_400
                && ranking
                    .as_ref()
                    .is_some_and(|r| r.pos_class(w.right) == POS_OTHER);
            let is_ctx_hosted = !unhosted_ord_counter
                && i == 0
                && ctx_host.is_some_and(|h| ctx_hosts_suffix_word(view, h, w));
            let is_seg_start = i == 0
                || is_post_quantity_approx_word(w)
                || path
                    .segments
                    .get(seg_cursor)
                    .is_some_and(|seg| seg.start == i);
            let slot_left = ctx_host
                .filter(|_| is_ctx_hosted)
                .map(|h| h.0)
                .or_else(|| (i > 0).then(|| path.words[i - 1].right))
                .unwrap_or(bos_right);
            let wz = i == 0 || unhosted_ord_counter;
            sum += self.word_prior_in_slot(view, w, slot_left, wz, is_seg_start, is_ctx_hosted);
            if unhosted_ord_counter {
                sum -= (compound_counter_hpd(view, w).unwrap_or(0) as f64) / MOZC_COST_SCALE;
            }
        }
        for (j, pair) in path.words.windows(2).enumerate() {
            if !is_licensed_post_quantity_approximator(view, &path.words, j + 1, left_context) {
                sum += two_word_homograph_log_reading_prior(view, &pair[0], &pair[1]);
            }
            let unk_c = i64::from(view.connection(unk_r, pair[1].left));
            if j > 0
                && unk_c <= 1_500
                && pair[0].from_dictionary
                && pair[1].from_dictionary
                && (single_kanji_of(&pair[0].surface).is_some()
                    || pair[0].surface.chars().all(is_hiragana_char))
                && !view.is_boundary(pair[0].right, pair[1].left)
                && ranking.as_ref().is_some_and(|r| {
                    !matches!(
                        r.pos_class(path.words[j - 1].right),
                        POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL
                    ) && matches!(r.pos_class(pair[0].left), POS_NOMINAL | POS_PROPER_NOUN)
                        && r.pos_class(pair[1].left) == POS_VERB
                })
            {
                let diff =
                    i64::from(view.connection(pair[0].right, pair[1].left)).saturating_sub(unk_c);
                if diff >= 2_000 && !has_sahen_subcat(view, &pair[0], &pair[1], unk_c) {
                    sum -= (2 * diff) as f64 / MOZC_COST_SCALE;
                }
            }
        }
        sum
    }

    #[inline]
    pub(super) fn path_prior_relative_to(
        &mut self,
        view: View<'_>,
        base_path: &SentencePath,
        cand_path: &SentencePath,
        left_context: Option<&str>,
    ) -> f64 {
        self.path_prior_with_context(view, cand_path, left_context)
            + subword_boundary_relative_log_prior(view, base_path, cand_path, left_context)
    }
}

pub(super) struct TaperRefPath<'a> {
    pub(super) path: &'a SentencePath,
    pub(super) reading: String,
    pub(super) words: Vec<(ReadingSpan, &'a str, &'a str)>,
    pub(super) prior: f64,
    pub(super) non_dict_words: usize,
    pub(super) kanji_words: usize,
}

impl<'a> TaperRefPath<'a> {
    pub(super) fn new(
        view: View<'_>,
        path: &'a SentencePath,
        left_context: Option<&str>,
        prior_cache: &mut WordPriorCache,
    ) -> Self {
        let (mut words, mut reading, mut pos) =
            (Vec::with_capacity(path.words.len()), String::new(), 0);
        let (mut non_dict_words, mut kanji_words) = (0usize, 0usize);
        for w in &path.words {
            let st = pos;
            pos += w.reading.len();
            reading.push_str(&w.reading);
            words.push(((st, pos), w.reading.as_str(), w.surface.as_str()));
            non_dict_words += usize::from(!w.from_dictionary);
            kanji_words += usize::from(contains_kanji(&w.surface));
        }
        let prior = prior_cache.path_prior_with_context(view, path, left_context);
        Self {
            path,
            reading,
            words,
            prior,
            non_dict_words,
            kanji_words,
        }
    }
}

#[inline]
pub(super) fn saturating_lm_penalty(diff: f64, alpha: f64) -> i64 {
    (diff.max(0.0) * alpha).round() as i64
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_subset_with_lm(
    view: View<'_>,
    paths: &[SentencePath],
    base_costs: &[i64],
    subset_indices: &[usize],
    batch_indices: &[usize],
    batch_scores: &[f32],
    alpha: f64,
    left_context: Option<&str>,
) -> (usize, f64) {
    debug_assert!(!subset_indices.is_empty() && subset_indices.len() == batch_indices.len());
    let base_path = &paths[subset_indices[0]];
    let mut prior_cache = WordPriorCache::default();
    let mut adjusted: Vec<f64> = subset_indices
        .iter()
        .enumerate()
        .zip(batch_indices)
        .map(|((rank, &path_idx), &b_idx)| {
            let prior = if rank == 0 {
                prior_cache.path_prior_with_context(view, &paths[path_idx], left_context)
            } else {
                prior_cache.path_prior_relative_to(view, base_path, &paths[path_idx], left_context)
            };
            f64::from(batch_scores[b_idx]) + LM_HETERONYM_PRIOR_GAMMA * prior
        })
        .collect();
    let base_adj = adjusted[0];
    for (rank, &path_idx) in subset_indices.iter().enumerate().skip(1) {
        if should_clamp_to_base_score_with_context(view, base_path, &paths[path_idx], left_context)
        {
            adjusted[rank] = adjusted[rank].min(base_adj);
        }
    }
    let max_adj = adjusted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut best_rank, mut best_cost) = (0usize, i64::MAX);
    for (rank, (&path_idx, &adj)) in subset_indices.iter().zip(&adjusted).enumerate() {
        let eff = base_costs[path_idx].saturating_add(saturating_lm_penalty(max_adj - adj, alpha));
        if eff < best_cost {
            (best_cost, best_rank) = (eff, rank);
        }
    }
    (best_rank, adjusted[best_rank])
}

pub(super) fn is_auxiliary_kanji_inflation(
    base_reading_slice: &str,
    base_surf: &str,
    cand_surf: &str,
) -> bool {
    base_reading_slice == base_surf
        && matches!(
            (base_surf, cand_surf),
            ("ある", "有る")
                | ("あった", "有った")
                | ("あって", "有って")
                | ("いる", "居る")
                | ("いた", "居た")
                | ("いて", "居て")
                | ("こと", "事")
                | ("もの", "物")
                | ("ため", "為")
                | ("うち", "内")
                | ("もらう", "貰う")
                | ("もらって", "貰って")
                | ("できる", "出来る")
                | ("できた", "出来た")
                | ("ない", "無い")
                | ("などなど", "等など")
                | ("の", "之" | "ノ")
        )
}

pub(super) fn is_interior_attached_grammatical_particle(
    view: View<'_>,
    words: &[Word],
    k: usize,
) -> bool {
    if k == 0 || k + 1 >= words.len() {
        return false;
    }
    let (w, prev) = (&words[k], &words[k - 1]);
    let is_p = (w.reading.chars().count() == 1 && "はがをにへでとものやか".contains(&w.reading))
        || matches!(w.reading.as_str(), "から" | "まで" | "より");
    w.from_dictionary
        && w.surface == w.reading
        && is_p
        && !matches!(
            prev.surface.as_str(),
            "の" | "な" | "この" | "その" | "あの" | "どの" | "わが" | "我が"
        )
        && view.ranking().is_some_and(|r| {
            matches!(
                r.pos_class(w.left),
                POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL
            )
        })
}

pub(super) fn corrupts_interior_particle_to_content_word(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    base.words.len() >= 3
        && replaces_exact_base_word_span(base, cand, |k, bw, cw| {
            cw.surface != bw.surface
                && is_interior_attached_grammatical_particle(view, &base.words, k)
        })
}
