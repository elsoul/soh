//! Collision-safe Tier-1, Tier-2, and boundary-energy-guarded Tier-3 Sudachi
//! lexical selection against the base Mozc dictionary.

use std::collections::{HashMap, HashSet};

use soh_core::text::is_kanji;

use super::hygiene::{has_institutional_or_place_suffix, is_brand_ascii, is_kata_or_mark};
use super::{
    ExistingReadingSummary, ExistingSurfaceSummary, SudachiCandidate, SudachiPos, SudachiTier,
};

/// Resolves streamed Sudachi candidates against the base Mozc lexicon and
/// returns deterministic `(reading, surface, pos, calibrated_cost)` tuples
/// ready to be converted into `PartEntry` records.
pub fn select_collision_safe_entries(
    batches: &[Vec<SudachiCandidate>],
    existing_readings: &HashMap<String, ExistingReadingSummary>,
    existing_surfaces: &HashMap<String, ExistingSurfaceSummary>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
    pos_boundary_overhead: &HashMap<SudachiPos, i32>,
) -> Vec<(String, String, SudachiPos, i16)> {
    let mut sudachi_readings_by_surface: HashMap<&str, HashSet<&str>> = HashMap::new();
    for batch in batches {
        for cand in batch {
            sudachi_readings_by_surface
                .entry(cand.surface.as_str())
                .or_default()
                .insert(cand.reading.as_str());
        }
    }

    let mut chosen: HashMap<(String, String), (SudachiPos, i16)> = HashMap::new();
    let mut upsert = |reading: &str, surface: &str, pos: SudachiPos, cost: i16| {
        let key = (reading.to_owned(), surface.to_owned());
        match chosen.get_mut(&key) {
            Some(prev) if cost < prev.1 => *prev = (pos, cost),
            None => {
                chosen.insert(key, (pos, cost));
            }
            _ => {}
        }
    };

    for batch in batches {
        for cand in batch {
            if mozc_pair_costs.contains_key(&(cand.reading.clone(), cand.surface.clone())) {
                continue;
            }
            if has_palatalized_sibling(
                &cand.surface,
                &cand.reading,
                &sudachi_readings_by_surface,
                mozc_pair_costs,
            ) {
                continue;
            }

            let rd_chars = cand.reading.chars().count();
            let rd_chars_i32 = rd_chars as i32;
            let legacy_len_and_tier_ok = {
                let min_len = if cand.pos.is_proper() { 5 } else { 4 };
                let tier_ok = match cand.pos {
                    SudachiPos::ProperNoun => {
                        cand.tier != SudachiTier::NotCore || cand.raw_cost <= 9_000
                    }
                    SudachiPos::PlaceName => cand.tier != SudachiTier::NotCore,
                    _ => true,
                };
                (min_len..=14).contains(&rd_chars) && tier_ok
            };

            let existing_r = existing_readings.get(&cand.reading);
            let existing_s = existing_surfaces.get(&cand.surface);

            // Tier 2: reading exists in Mozc ONLY as pure kana, and Sudachi
            // supplies a brand / ASCII-mixed surface (`SDGs`, `1on1`).
            if let Some(er) = existing_r {
                if cand.has_ascii_alnum && er.all_pure_kana && legacy_len_and_tier_ok {
                    let t2_cost = (i32::from(er.min_cost) + 250).clamp(6_200, 11_500) as i16;
                    upsert(&cand.reading, &cand.surface, cand.pos, t2_cost);
                    continue;
                }
            }

            let two_part_gap = if !cand.has_ascii_alnum {
                min_two_part_mozc_homophone_gap(
                    &cand.reading,
                    &cand.surface,
                    existing_readings,
                    mozc_pair_costs,
                )
            } else {
                None
            };

            // Tier 1: truly OOV reading & truly OOV surface under legacy length/tier
            // bounds (preserves 100% of v0.6.0 Tier-1 admissions and cost curve).
            if existing_r.is_none()
                && existing_s.is_none()
                && two_part_gap.is_none()
                && legacy_len_and_tier_ok
            {
                let scaled =
                    (7_800 + (cand.raw_cost - 5_000).max(0) / 6 + 600 * (rd_chars_i32 - 4).max(0))
                        .clamp(7_800, 12_000) as i16;
                upsert(&cand.reading, &cand.surface, cand.pos, scaled);
                continue;
            }

            // Tier 3: energy-guarded secondary homophones, secondary readings,
            // short (`3..=4`-char) / `NotCore` expansions, and disambiguating
            // 2-part compounds.
            if !is_eligible_tier3_surface(cand, rd_chars) {
                continue;
            }

            let mut cost_i32 =
                (7_400 + (cand.raw_cost - 5_000).max(0) / 5 + 450 * (rd_chars_i32 - 4).max(0))
                    .clamp(7_200, 12_000);

            if let Some((min_gap, min_two_part_base_cost)) = two_part_gap {
                let Some(adjusted) =
                    admit_tier3_two_part_compound(cand, min_gap, min_two_part_base_cost, cost_i32)
                else {
                    continue;
                };
                cost_i32 = adjusted;
            }

            let b_sud = pos_boundary_overhead.get(&cand.pos).copied().unwrap_or(0);
            if let Some(er) = existing_r {
                let floor_r = (er.min_energy + 1_100 - b_sud).max(i32::from(er.min_cost) + 1_100);
                cost_i32 = cost_i32.max(floor_r);
            }
            if let Some(es) = existing_s {
                let floor_s = (es.min_energy + 1_000 - b_sud).max(i32::from(es.min_cost) + 1_000);
                cost_i32 = cost_i32.max(floor_s);
            }
            if cost_i32 > 13_200 {
                continue;
            }
            upsert(&cand.reading, &cand.surface, cand.pos, cost_i32 as i16);
        }
    }

    let mut out: Vec<(String, String, SudachiPos, i16)> = chosen
        .into_iter()
        .map(|((r, s), (pos, c))| (r, s, pos, c))
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out
}

fn admit_tier3_two_part_compound(
    cand: &SudachiCandidate,
    min_gap: i32,
    min_two_part_base_cost: i32,
    base_cost: i32,
) -> Option<i32> {
    if !cand.surface.chars().all(is_kanji) {
        return None;
    }
    if has_institutional_or_place_suffix(&cand.surface) {
        if cand.pos.is_proper() && min_gap >= 250 && cand.raw_cost <= 17_500 {
            return Some((min_two_part_base_cost + 1_050).clamp(7_400, 12_800));
        }
        return None;
    }
    if cand.pos.is_proper() {
        if min_gap >= 600 && cand.raw_cost <= 11_500 {
            return Some(base_cost.max(min_two_part_base_cost + 1_500));
        }
        return None;
    }
    // Attested A-unit (`small_lex.csv`) short lexical compounds (`2..=3` kanji,
    // e.g. `増台`, `府省`, `中食`, `容態`, `内海`) whose single-kanji constituents
    // trail Mozc's rank-1 homophones (`min_gap >= 600`) while keeping B/C-mode
    // multi-word concatenations (`core_lex.csv`/`notcore_lex.csv`) unmerged for
    // fine-grained `WorkContext` segmentation.
    let surf_chars = cand.surface.chars().count();
    if cand.tier == SudachiTier::Small
        && (2..=3).contains(&surf_chars)
        && min_gap >= 600
        && cand.raw_cost <= 9_500
    {
        return Some(base_cost.max(min_two_part_base_cost + 1_500));
    }
    None
}

/// Returns `Some((min_homophone_gap, min_two_part_rank1_sum))` when `(reading, surface)`
/// can be decomposed into two existing common Mozc pairs `(r1, s1) + (r2, s2)`
/// (`cost <= 9,500`), where `min_homophone_gap = (c1 - min_cost[r1]) + (c2 - min_cost[r2])`.
fn min_two_part_mozc_homophone_gap(
    reading: &str,
    surface: &str,
    existing_readings: &HashMap<String, ExistingReadingSummary>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
) -> Option<(i32, i32)> {
    let mut best: Option<(i32, i32)> = None;
    for (r_idx, _) in reading.char_indices().skip(1) {
        let r1 = &reading[..r_idx];
        let r2 = &reading[r_idx..];
        let (Some(er1), Some(er2)) = (existing_readings.get(r1), existing_readings.get(r2)) else {
            continue;
        };
        for (s_idx, _) in surface.char_indices().skip(1) {
            let s1 = &surface[..s_idx];
            let s2 = &surface[s_idx..];
            let (Some(&c1), Some(&c2)) = (
                mozc_pair_costs.get(&(r1.to_owned(), s1.to_owned())),
                mozc_pair_costs.get(&(r2.to_owned(), s2.to_owned())),
            ) else {
                continue;
            };
            if c1 <= 9_500 && c2 <= 9_500 {
                let gap = (i32::from(c1) - i32::from(er1.min_cost)).max(0)
                    + (i32::from(c2) - i32::from(er2.min_cost)).max(0);
                let base_sum = i32::from(er1.min_cost) + i32::from(er2.min_cost);
                if best.is_none_or(|(prev_gap, _)| gap < prev_gap) {
                    best = Some((gap, base_sum));
                }
            }
        }
    }
    best
}

fn has_palatalized_sibling(
    surface: &str,
    reading: &str,
    sudachi_readings_by_surface: &HashMap<&str, HashSet<&str>>,
    mozc_pair_costs: &HashMap<(String, String), i16>,
) -> bool {
    let sibs = sudachi_readings_by_surface.get(surface);
    for (big, small) in [('や', 'ゃ'), ('ゆ', 'ゅ'), ('よ', 'ょ'), ('つ', 'っ')] {
        if !reading.contains(big) {
            continue;
        }
        for (b_idx, ch) in reading.char_indices() {
            if ch != big {
                continue;
            }
            let mut alt = String::with_capacity(reading.len());
            alt.push_str(&reading[..b_idx]);
            alt.push(small);
            alt.push_str(&reading[b_idx + ch.len_utf8()..]);
            if sibs.is_some_and(|set| set.contains(alt.as_str()))
                || mozc_pair_costs.contains_key(&(alt, surface.to_owned()))
            {
                return true;
            }
        }
    }
    false
}

fn is_eligible_tier3_surface(cand: &SudachiCandidate, rd_chars: usize) -> bool {
    if cand.reading.starts_with('ぢ') || cand.reading.starts_with('づ') {
        return false;
    }
    if is_brand_ascii(&cand.surface) {
        return rd_chars >= 4;
    }
    if !cand.is_canonical && !cand.has_ascii_alnum {
        return false;
    }
    if cand.surface.chars().any(|c| c.is_ascii_digit()) {
        return false;
    }
    let kanji_cnt = cand.surface.chars().filter(|&c| is_kanji(c)).count();
    if kanji_cnt == 0 {
        return false;
    }
    let pure_kanji = cand.surface.chars().all(is_kanji);
    if rd_chars <= 4 && !pure_kanji {
        let allowed_4char_brand = rd_chars == 4
            && cand.has_ascii_alnum
            && [
                "Web", "Mac", "Win", "Net", "App", "Git", "Pro", "Air", "Pay",
            ]
            .iter()
            .any(|p| cand.surface.starts_with(p));
        if !allowed_4char_brand {
            return false;
        }
    }
    let kata_cnt = cand.surface.chars().filter(|&c| is_kata_or_mark(c)).count();
    !(kata_cnt > 0 && kanji_cnt < 2 && kata_cnt < 3)
}
