//! Ordinal `第`, post-quantity approximators (`強`/`弱`), compound counter HPD,
//! and left-context counter/proper-noun suffix host resolution.

use crate::candidate::Word;
use crate::dict::ranking::{POS_NOMINAL, POS_OTHER, POS_PROPER_NOUN};
use crate::dict::{IndexKind, View, WordClass};
use crate::text::{is_kanji, is_kanji_numeral, is_katakana, single_kanji_of};

#[inline]
pub(super) fn is_post_quantity_approx_word(w: &Word) -> bool {
    (w.surface == "強" && w.reading == "きょう") || (w.surface == "弱" && w.reading == "じゃく")
}

#[inline]
pub(super) fn bos_eos_energy(view: View<'_>, left: u16, right: u16, cost: i32) -> i64 {
    let sp = view.specials();
    i64::from(view.connection(sp.bos_right, left))
        .saturating_add(i64::from(cost))
        .saturating_add(i64::from(view.connection(right, sp.eos_left)))
}

pub(super) fn compound_counter_hpd(view: View<'_>, w: &Word) -> Option<i64> {
    if !w.from_dictionary || single_kanji_of(&w.surface).is_some() {
        return None;
    }
    let (r, mut cs) = (view.ranking()?, w.surface.chars());
    let ch = cs
        .next_back()
        .filter(|&c| is_kanji(c) && !is_kanji_numeral(c))?;
    if cs.clone().count() == 0 || !cs.all(is_kanji_numeral) {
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

pub(super) fn is_kanji_numeral_approx_compound(w: &Word) -> bool {
    let mut chars = w.surface.chars();
    let (Some(first), Some(last)) = (chars.next(), chars.next_back()) else {
        return false;
    };
    w.from_dictionary
        && is_kanji_numeral(first)
        && chars.all(is_kanji_numeral)
        && ((last == '強' && w.reading.ends_with("きょう"))
            || (last == '弱' && w.reading.ends_with("じゃく")))
}

pub(in crate::engine) fn follows_ordinal_dai(
    words: &[Word],
    i: usize,
    left_context: Option<&str>,
) -> bool {
    if i > words.len() {
        return false;
    }
    let is_num_ch = |c: char| c.is_ascii_digit() || matches!(c, '０'..='９') || is_kanji_numeral(c);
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
                    || is_kanji_numeral(c)
            }))
}

pub(in crate::engine) fn is_licensed_post_quantity_approximator(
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
        let kq = is_kanji_numeral(fc)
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

pub(super) fn resolve_left_context_suffix_host(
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
    if is_kanji_numeral(last_ch) {
        let num_start = ctx.trim_end_matches(is_kanji_numeral).len();
        let prev_ch = ctx[..num_start].chars().next_back();
        if prev_ch.is_none_or(|c| c == '第' || !is_kanji(c)) {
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
    if !is_kanji(last_ch) && !is_katakana(last_ch) {
        return None;
    }
    let ranking = view.ranking()?;
    let mut best_proper: Option<(usize, i32, u16)> = None;
    for (n, (off, ch)) in ctx.char_indices().rev().enumerate() {
        if n >= 8 || (!is_kanji(ch) && !is_katakana(ch)) {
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

pub(super) fn ctx_hosts_suffix_word(view: View<'_>, host: (u16, char, bool), word: &Word) -> bool {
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
