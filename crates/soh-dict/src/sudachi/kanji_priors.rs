//! Derives 1-kanji standalone heteronym reading-prior deltas and
//! compound-contaminated 1-kanji `名詞,一般` (`1851`) cost offsets from
//! `SudachiDict` (`small_lex.csv` + inflected `core_lex.csv` stems).

use std::collections::{HashMap, HashSet};

use soh_core::dict::ranking::HeteronymReadingPrior;
use soh_core::text::{is_hiragana, is_kanji, is_kanji_numeral, reading_mora_count};

use super::{SudachiLeadKanjiStats, SudachiTier};

#[allow(clippy::too_many_arguments)]
pub(super) fn record_single_and_lead_kanji_stats(
    tier: SudachiTier,
    fields: &[String],
    sp: &str,
    reading: &str,
    rd_chars: usize,
    scost: i32,
    single_kanji_standalone: &mut HashMap<(char, String), i32>,
    single_kanji_any: &mut HashMap<(char, String), i32>,
    lead_kanji_stats: &mut SudachiLeadKanjiStats,
) {
    let mut sc_iter = sp.chars();
    let Some(ch) = sc_iter.next().filter(|&c| is_kanji(c)) else {
        return;
    };
    let next_opt = sc_iter.next();
    let is_num_kanji = is_kanji_numeral(ch) || ch == '京';
    if next_opt.is_none() && tier == SudachiTier::Small && rd_chars <= 8 {
        let norm_head = fields[12].split(',').next().unwrap_or("");
        let is_canon = norm_head.is_empty() || norm_head == sp;
        let is_numeral = fields[5] == "名詞" && fields[6] == "数詞";
        let is_common_or_pron =
            (fields[5] == "名詞" && fields[6] == "普通名詞") || fields[5] == "代名詞";
        if scost <= 0 {
            if !is_num_kanji && is_common_or_pron && is_canon {
                lead_kanji_stats
                    .disabled_nominal_pairs
                    .insert((ch, reading.to_owned()));
            }
        } else {
            let key = (ch, reading.to_owned());
            single_kanji_any
                .entry(key.clone())
                .and_modify(|prev| *prev = (*prev).min(scost))
                .or_insert(scost);
            if is_common_or_pron || is_numeral {
                single_kanji_standalone
                    .entry(key.clone())
                    .and_modify(|prev| *prev = (*prev).min(scost))
                    .or_insert(scost);
                if is_common_or_pron {
                    if let Ok(lid) = fields[1].parse::<u16>() {
                        let lids = lead_kanji_stats.standalone_lids.entry(key).or_default();
                        if !lids.contains(&lid) {
                            lids.push(lid);
                        }
                        if !is_num_kanji {
                            let st = lead_kanji_stats
                                .lid_1kanji_mora_stats
                                .entry(lid)
                                .or_insert((0, 0));
                            st.0 += 1;
                            if reading_mora_count(reading) >= 3 {
                                st.1 += 1;
                            }
                        }
                    }
                } else if is_num_kanji {
                    lead_kanji_stats.free_numeral_pairs.insert(key);
                }
            } else if !is_num_kanji {
                if matches!(fields[5].as_str(), "接尾辞" | "接頭辞") && is_canon {
                    lead_kanji_stats
                        .affix_min
                        .entry(key)
                        .and_modify(|prev| *prev = (*prev).min(scost))
                        .or_insert(scost);
                } else {
                    lead_kanji_stats.other_pos_pairs.insert(key);
                }
            }
        }
    }
    if scost > 0 {
        let surf_chars = sp.chars().count();
        let track_lead = (tier == SudachiTier::Small && surf_chars <= 4)
            || (tier == SudachiTier::Core
                && (2..=4).contains(&surf_chars)
                && sp[ch.len_utf8()..].chars().all(is_hiragana));
        if track_lead {
            lead_kanji_stats
                .lead_any_min
                .entry(ch)
                .and_modify(|p| *p = (*p).min(scost))
                .or_insert(scost);
            let mut prefix_end = 0usize;
            for (k, (_, rch)) in reading.char_indices().enumerate() {
                if k >= 5 {
                    break;
                }
                prefix_end += rch.len_utf8();
                lead_kanji_stats
                    .lead_prefix_min
                    .entry((ch, reading[..prefix_end].to_owned()))
                    .and_modify(|p| *p = (*p).min(scost))
                    .or_insert(scost);
            }
        }
    }
}

/// Derives calibrated 1-kanji standalone reading-prior cost deltas (`>= 1_500`
/// Mozc cost units) from `SudachiDict`, preserving free native kun-yomi (`和語`)
/// standalone nouns and mono-reading kanji.
pub fn compute_1kanji_heteronym_priors(
    standalone: &HashMap<(char, String), i32>,
    any_pos: &HashMap<(char, String), i32>,
    lead_stats: &SudachiLeadKanjiStats,
    dict_1kanji_pairs: &HashSet<(char, String)>,
    dict_1kanji_nom_costs: &HashMap<(char, String), i16>,
) -> Vec<HeteronymReadingPrior> {
    let is_free_wago_lid = |lid: u16| -> bool {
        lead_stats
            .lid_1kanji_mora_stats
            .get(&lid)
            .is_some_and(|&(tot, ge3)| tot > 0 && u64::from(ge3) * 20 >= u64::from(tot) * 3)
    };
    let mut min_nom_by_kanji: HashMap<char, (i32, i32)> = HashMap::new();
    for (&(ch, _), &sc) in standalone {
        min_nom_by_kanji
            .entry(ch)
            .and_modify(|(m1, m2)| {
                if sc < *m1 {
                    *m2 = *m1;
                    *m1 = sc;
                } else if sc < *m2 {
                    *m2 = sc;
                }
            })
            .or_insert((sc, i32::MAX));
    }
    let mut out = Vec::new();
    for (ch, reading) in dict_1kanji_pairs {
        let key = (*ch, reading.clone());
        let nom_bounds = min_nom_by_kanji.get(ch).copied();
        let mut delta = if let Some((min_nom, _)) = nom_bounds {
            if let Some(&sc) = standalone.get(&key) {
                let raw = sc.saturating_sub(min_nom);
                if raw >= 1_500 {
                    raw.min(7_500) as u16
                } else {
                    0
                }
            } else if let Some(&any_sc) = any_pos.get(&key) {
                let raw = any_sc.saturating_sub(min_nom).max(0).saturating_add(1_800);
                if raw >= 2_200 {
                    raw.min(7_500) as u16
                } else {
                    0
                }
            } else {
                let raw = 13_000i32.saturating_sub(min_nom);
                if raw >= 1_500 {
                    raw.min(4_500) as u16
                } else {
                    0
                }
            }
        } else {
            0
        };
        let unambig_primary = standalone.get(&key).is_some_and(|&sc| {
            sc < 8_800
                && nom_bounds.is_some_and(|(m1, m2)| sc == m1 && m2.saturating_sub(m1) >= 1_500)
        });
        let is_free_standalone = reading_mora_count(reading) >= 3
            || unambig_primary
            || lead_stats.free_numeral_pairs.contains(&key)
            || lead_stats
                .standalone_lids
                .get(&key)
                .is_some_and(|lids| lids.iter().copied().any(is_free_wago_lid));
        if !is_free_standalone
            && dict_1kanji_nom_costs
                .get(&key)
                .is_some_and(|&mc| mc >= 5_000)
        {
            let st_c = standalone
                .get(&key)
                .or_else(|| any_pos.get(&key))
                .copied()
                .unwrap_or(11_000);
            if let Some(&any_lead) = lead_stats.lead_any_min.get(ch) {
                let prefix_c = lead_stats
                    .lead_prefix_min
                    .get(&key)
                    .copied()
                    .unwrap_or(st_c)
                    .min(st_c);
                let lead_gap = prefix_c.saturating_sub(any_lead);
                if lead_gap >= 1_500 {
                    delta = delta.max(st_c.saturating_sub(any_lead).min(7_500) as u16);
                }
            }
        }
        if delta > 0 {
            out.push(HeteronymReadingPrior {
                surface: *ch,
                reading: reading.clone(),
                delta_cost: delta,
            });
        }
    }
    out.sort_by(|a, b| {
        (a.surface as u32)
            .cmp(&(b.surface as u32))
            .then_with(|| a.reading.as_bytes().cmp(b.reading.as_bytes()))
    });
    out
}

/// Derives positive unigram cost offsets for compound-contaminated 1-kanji
/// `名詞,一般` (`1851`) secondary/affix-only readings in Mozc OSS by comparing
/// Mozc's reading gap against `SudachiDict` (`small_lex.csv`) standalone
/// `普通名詞`/`代名詞` reading gaps.
pub fn compute_1kanji_general_noun_cost_offsets(
    standalone: &HashMap<(char, String), i32>,
    lead_stats: &SudachiLeadKanjiStats,
    mozc_1851_costs: &HashMap<(char, String), i16>,
    mozc_nom_costs: &HashMap<(char, String), i16>,
) -> HashMap<(char, String), i32> {
    let is_num_kanji = |c: char| is_kanji_numeral(c) || c == '京';
    let is_free_wago_lid = |lid: u16| -> bool {
        lead_stats
            .lid_1kanji_mora_stats
            .get(&lid)
            .is_some_and(|&(tot, ge3)| tot > 0 && u64::from(ge3) * 20 >= u64::from(tot) * 3)
    };
    let mut sud_by_ch: HashMap<char, Vec<(i32, &str)>> = HashMap::new();
    for ((ch, r), &sc) in standalone {
        if !is_num_kanji(*ch) {
            sud_by_ch.entry(*ch).or_default().push((sc, r.as_str()));
        }
    }
    for list in sud_by_ch.values_mut() {
        list.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    }

    let mut offsets = HashMap::new();
    for (&(ch, ref r), &mc_i16) in mozc_1851_costs {
        if is_num_kanji(ch) {
            continue;
        }
        let Some(sud_list) = sud_by_ch.get(&ch) else {
            continue;
        };
        let s_min = sud_list[0].0;
        let mc = i32::from(mc_i16);
        let key = (ch, r.clone());
        let (eff_s_gap, bound_or_dis) = if let Some(&sc) = standalone.get(&key) {
            if reading_mora_count(r) >= 3
                || lead_stats
                    .standalone_lids
                    .get(&key)
                    .is_some_and(|lids| lids.iter().copied().any(is_free_wago_lid))
            {
                continue;
            }
            (sc.saturating_sub(s_min).min(7_500), false)
        } else if let Some(&aff_sc) = lead_stats
            .affix_min
            .get(&key)
            .filter(|_| !lead_stats.other_pos_pairs.contains(&key))
        {
            if reading_mora_count(r) >= 3 {
                continue;
            }
            (
                aff_sc
                    .saturating_sub(s_min)
                    .max(0)
                    .saturating_add(1_800)
                    .min(7_500),
                true,
            )
        } else if !lead_stats.other_pos_pairs.contains(&key) && mc <= 5_200 {
            if lead_stats.disabled_nominal_pairs.contains(&key) {
                (13_000i32.saturating_sub(s_min).clamp(0, 7_500), true)
            } else if reading_mora_count(r) <= 2 {
                (13_000i32.saturating_sub(s_min).clamp(0, 4_500), false)
            } else {
                continue;
            }
        } else {
            continue;
        };

        if eff_s_gap < 3_100 {
            continue;
        }
        let sc_self = standalone.get(&key).copied().unwrap_or(i32::MAX);
        let mut ref_mc: Option<i32> = None;
        for &(sc_ref, r_ref) in sud_list {
            if r_ref == r.as_str() || sc_ref >= sc_self {
                continue;
            }
            let ref_key = (ch, r_ref.to_owned());
            if let Some(&c_ref) = mozc_1851_costs
                .get(&ref_key)
                .or_else(|| mozc_nom_costs.get(&ref_key))
            {
                let c_ref = i32::from(c_ref);
                ref_mc = Some(ref_mc.map_or(c_ref, |prev| prev.min(c_ref)));
            }
        }
        let Some(ref_mc) = ref_mc.filter(|&rm| rm <= mc + 500) else {
            continue;
        };
        let m_gap = (mc - ref_mc).max(0);
        if eff_s_gap - m_gap < 2_400 {
            continue;
        }
        let target_gap = if bound_or_dis {
            eff_s_gap
        } else {
            (eff_s_gap * 68) / 100
        };
        let cap = if bound_or_dis { 4_600 } else { 3_400 };
        let offset = (target_gap - m_gap).clamp(0, cap);
        if offset > 0 {
            offsets.insert(key, offset);
        }
    }
    offsets
}
