//! Span pair/preference bonus evaluation, `て`/`で` auxiliary guard, and stem matching.

use std::collections::HashMap;
use std::ops::Range;

use crate::dict::ranking::{is_kana, is_stem_kana, RankingView};
use crate::dict::View;

use super::decompose::decompose_word;
use super::MAX_DECOMPOSE_CHARS;

/// Standard auxiliary verb stems (`surface_prefix`, `reading_prefixes`) that
/// follow the conjunctive particle `て`/`で`.
const TE_AUX_STEMS: &[(&str, &[&str])] = &[
    ("見", &["み"]),
    ("行", &["い"]),
    ("来", &["く", "き", "こ"]),
    ("置", &["お"]),
    ("仕舞", &["しま"]),
    ("上", &["あげ"]),
    ("貰", &["もら"]),
    ("呉", &["くれ"]),
    ("下", &["くだ"]),
    ("過", &["すぎ"]),
];

pub(super) type MatchCache<'a> = HashMap<(&'a str, &'a str), Vec<u32>>;

pub(super) fn is_te_particle(surface: &str, reading: &str) -> bool {
    (surface == "て" && reading == "て") || (surface == "で" && reading == "で")
}

pub(super) fn is_te_aux_verb(surface: &str, reading: &str) -> bool {
    TE_AUX_STEMS.iter().any(|&(stem_surf, stem_reads)| {
        surface
            .strip_prefix(stem_surf)
            .is_some_and(|rest| rest.chars().all(is_stem_kana))
            && stem_reads.iter().any(|&prefix| reading.starts_with(prefix))
    })
}

/// Computes the ranking bonus attributable to positions in `focus` within
/// `words`. For a whole path, `focus = 0..words.len()`; for segment ranking,
/// `focus = cand_start..cand_end` inside `[left_ctx, cand_words, right_ctx]`.
pub(super) fn score_span<'a>(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    words: &[(&'a str, &'a str)],
    focus: Range<usize>,
    before_first: Option<(&str, &str)>,
    cache: &mut MatchCache<'a>,
) -> i64 {
    if words.is_empty() || focus.is_empty() {
        return 0;
    }

    // Ensure every word in `words` is cached before borrowing slices.
    for &(surface, reading) in words {
        cache
            .entry((surface, reading))
            .or_insert_with(|| match_word(dict_view, ranking, surface, reading));
    }

    let guard_enabled = ranking.guard_te_aux();
    let mut guarded: Vec<bool> = Vec::with_capacity(words.len());
    for (i, &(surface, reading)) in words.iter().enumerate() {
        let prev = if i > 0 {
            words.get(i - 1).copied()
        } else {
            before_first
        };
        let is_guarded = guard_enabled
            && prev.is_some_and(|(ps, pr)| is_te_particle(ps, pr))
            && is_te_aux_verb(surface, reading);
        guarded.push(is_guarded);
    }

    let mut total: i64 = 0;

    // 1. Standalone preference bonuses for focused positions.
    let pref_bonus = i64::from(ranking.pref_bonus());
    if pref_bonus != 0 {
        for i in focus.clone() {
            if guarded.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(&key) = words.get(i) else {
                continue;
            };
            let ids = cache.get(&key).map_or(&[][..], Vec::as_slice);
            let max_weight = ids
                .iter()
                .map(|&id| ranking.word_pref_weight(id))
                .max()
                .unwrap_or(0);
            if max_weight > 0 {
                total = total.saturating_add(i64::from(max_weight).saturating_mul(pref_bonus));
            }
        }
    }

    // 2. Pair bonuses for (i, j) with 1 <= j - i <= window touching `focus`.
    let pair_bonus = i64::from(ranking.pair_bonus());
    let window = usize::from(ranking.window());
    if pair_bonus != 0 && window > 0 && words.len() >= 2 {
        for i in 0..words.len() - 1 {
            let Some(&key_i) = words.get(i) else {
                continue;
            };
            let ids_i = cache.get(&key_i).map_or(&[][..], Vec::as_slice);
            if ids_i.is_empty() {
                continue;
            }
            let i_in_focus = focus.contains(&i);
            let guard_i = guarded.get(i).copied().unwrap_or(false);
            let max_j = i.saturating_add(window).min(words.len() - 1);
            for j in (i + 1)..=max_j {
                if !i_in_focus && !focus.contains(&j) {
                    continue;
                }
                let Some(&key_j) = words.get(j) else {
                    continue;
                };
                let ids_j = cache.get(&key_j).map_or(&[][..], Vec::as_slice);
                if ids_j.is_empty() {
                    continue;
                }
                let guard_j = guarded.get(j).copied().unwrap_or(false);
                let mut best: u8 = 0;
                'pair: for &a in ids_i {
                    for &b in ids_j {
                        if !guard_i {
                            best = best.max(ranking.pair_weights(a, b).1);
                        }
                        if !guard_j {
                            best = best.max(ranking.pair_weights(b, a).0);
                        }
                        if best >= 3 {
                            break 'pair;
                        }
                    }
                }
                if best > 0 {
                    total = total.saturating_add(i64::from(best).saturating_mul(pair_bonus));
                }
            }
        }
    }

    total
}

/// Finds all ranking word ids matching `(surface, reading)`, including
/// decomposed component words when `FLAG_DECOMPOSE` is enabled.
fn match_word(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    surface: &str,
    reading: &str,
) -> Vec<u32> {
    let mut matched = Vec::new();
    match_single_word(ranking, surface, reading, &mut matched);

    if ranking.decompose() {
        let mut s_chars = 0usize;
        let mut has_non_kana = false;
        for c in surface.chars() {
            s_chars += 1;
            if !is_kana(c) {
                has_non_kana = true;
            }
            if s_chars > MAX_DECOMPOSE_CHARS {
                break;
            }
        }
        if (2..=MAX_DECOMPOSE_CHARS).contains(&s_chars) && has_non_kana {
            let mut parts: Vec<(&str, &str)> = Vec::new();
            if decompose_word(dict_view, surface, reading, &mut parts) {
                for (sub_surf, sub_read) in parts {
                    match_single_word(ranking, sub_surf, sub_read, &mut matched);
                }
            }
        }
    }

    matched.sort_unstable();
    matched.dedup();
    matched
}

/// Matches `(surface, reading)` against `stem_index` without decomposing.
fn match_single_word(ranking: RankingView<'_>, surface: &str, reading: &str, out: &mut Vec<u32>) {
    if surface.is_empty() || reading.is_empty() {
        return;
    }
    let max_chars = ranking.max_stem_chars();
    if max_chars == 0 {
        return;
    }
    // Any prefix ending before `last_non_kana_end` leaves a non-kana character
    // in the suffix, so neither exact nor stem matching can succeed there.
    let mut last_non_kana_end = 0usize;
    for (offset, c) in surface.char_indices() {
        if !is_stem_kana(c) {
            last_non_kana_end = offset + c.len_utf8();
        }
    }

    for (index, (offset, c)) in surface.char_indices().enumerate() {
        if index >= max_chars {
            break;
        }
        let end = offset + c.len_utf8();
        if end < last_non_kana_end {
            continue;
        }
        let Some(prefix) = surface.get(..end) else {
            break;
        };
        let is_full = end == surface.len();
        let Some(stem) = ranking.find_stem(prefix) else {
            continue;
        };
        ranking.for_each_stem_word(stem, &mut |word_id| {
            let Some(word) = ranking.word(word_id) else {
                return;
            };
            let ok = if word.exact {
                is_full && reading == word.stem_reading
            } else {
                reading.starts_with(word.stem_reading)
            };
            if ok {
                out.push(word_id);
            }
        });
    }
}
