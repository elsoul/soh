//! Unigram entry-cost calibrations and Sudachi 1-kanji heteronym-prior /
//! compound-contaminated `名詞,一般` (`1851`) calibration wiring.

use std::collections::{HashMap, HashSet};

use soh_core::dict::compile::PartEntry;
use soh_core::dict::ranking::{HeteronymReadingPrior, POS_NOMINAL};
use soh_core::text::{is_kanji, is_kanji_numeral};

use super::ranking_table::classify_pos_feature;
use super::{
    Report, SudachiInputs, ADV_NOUN_FEATURE, GENERAL_NOUN_FEATURE, HEIKI_NA_ADJ_COST_OFFSET,
    HEN_SUFFIX_COST_OFFSET, HOKA_GAI_DEPENDENT_COST_OFFSET, KE_CLAN_SUFFIX_COST_OFFSET,
    KINOSEI_IDIOM_COST_OFFSET, KYOU_ADV_NOUN_FEATURE, MACHI_SUFFIX_COST_OFFSET,
    NINATTE_VERB_COST_OFFSET, PERSON_SUFFIX_CAPABLE_FEATURE, SAISHINKA_VERBAL_NOUN_COST_OFFSET,
    SUUJIKAN_NOUN_COST_OFFSET,
};

/// Resolved POS IDs used for targeted lexical unigram cost calibrations.
pub(super) struct EntryCostCalibrationIds {
    suffix_general_id: Option<u16>,
    wa_godan_renyou_ta_id: Option<u16>,
    na_adj_stem_id: Option<u16>,
    ki_lexical_noun_id: Option<u16>,
    sei_dep_noun_id: Option<u16>,
    gai_dep_noun_id: Option<u16>,
    general_noun_id: Option<u16>,
    ka_sahen_suffix_id: Option<u16>,
    person_suffix_capable_id: Option<u16>,
    adv_noun_id: Option<u16>,
    kyou_adv_noun_id: Option<u16>,
    bos_kyou_off: i32,
}

impl EntryCostCalibrationIds {
    pub(super) fn resolve(id_of: &HashMap<&str, u16>, connection: &[i16]) -> Self {
        let adv_noun_id = id_of.get(ADV_NOUN_FEATURE).copied();
        let kyou_adv_noun_id = id_of.get(KYOU_ADV_NOUN_FEATURE).copied();
        let bos_kyou_off = match (adv_noun_id, kyou_adv_noun_id) {
            (Some(a), Some(k)) => {
                i32::from(connection.get(usize::from(k)).copied().unwrap_or(0))
                    - i32::from(connection.get(usize::from(a)).copied().unwrap_or(0))
            }
            _ => 0,
        };
        Self {
            suffix_general_id: id_of.get("名詞,接尾,一般,*,*,*,*").copied(),
            wa_godan_renyou_ta_id: id_of
                .get("動詞,自立,*,*,五段・ワ行促音便,連用タ接続,*")
                .copied(),
            na_adj_stem_id: id_of.get("名詞,形容動詞語幹,*,*,*,*,*").copied(),
            ki_lexical_noun_id: id_of.get("名詞,一般,*,*,*,*,気").copied(),
            sei_dep_noun_id: id_of.get("名詞,非自立,一般,*,*,*,せい").copied(),
            gai_dep_noun_id: id_of.get("名詞,非自立,副詞可能,*,*,*,外").copied(),
            general_noun_id: id_of.get(GENERAL_NOUN_FEATURE).copied(),
            ka_sahen_suffix_id: id_of.get("名詞,接尾,サ変接続,*,*,*,化").copied(),
            person_suffix_capable_id: id_of.get(PERSON_SUFFIX_CAPABLE_FEATURE).copied(),
            adv_noun_id,
            kyou_adv_noun_id,
            bos_kyou_off,
        }
    }

    pub(super) fn calibrate_entry(
        &self,
        reading: &str,
        surface: &str,
        left: u16,
        right: u16,
        cost: i16,
    ) -> (u16, u16, i16) {
        if left == right
            && Some(left) == self.adv_noun_id
            && reading == "きょう"
            && surface == "きょう"
        {
            if let Some(kyou_id) = self.kyou_adv_noun_id {
                let adj =
                    (i32::from(cost) - self.bos_kyou_off).clamp(0, i32::from(i16::MAX)) as i16;
                return (kyou_id, kyou_id, adj);
            }
        }
        let offset = if left == right && Some(left) == self.suffix_general_id {
            if reading == "まち" && surface == "待ち" {
                MACHI_SUFFIX_COST_OFFSET
            } else if reading == "へん" && surface == "編" {
                HEN_SUFFIX_COST_OFFSET
            } else {
                return (left, right, cost);
            }
        } else if left == right
            && Some(left) == self.wa_godan_renyou_ta_id
            && reading == "になっ"
            && surface == "担っ"
        {
            NINATTE_VERB_COST_OFFSET
        } else if left == right
            && Some(left) == self.na_adj_stem_id
            && reading == "へいき"
            && surface == "平気"
        {
            HEIKI_NA_ADJ_COST_OFFSET
        } else if Some(left) == self.ki_lexical_noun_id
            && Some(right) == self.sei_dep_noun_id
            && reading == "きのせい"
            && surface == "気のせい"
        {
            KINOSEI_IDIOM_COST_OFFSET
        } else if left == right
            && Some(left) == self.gai_dep_noun_id
            && reading == "ほか"
            && surface == "外"
        {
            HOKA_GAI_DEPENDENT_COST_OFFSET
        } else if Some(left) == self.general_noun_id
            && Some(right) == self.ka_sahen_suffix_id
            && reading == "さいしんか"
            && surface == "最新化"
        {
            SAISHINKA_VERBAL_NOUN_COST_OFFSET
        } else if left == right
            && Some(left) == self.general_noun_id
            && reading == "すうじかん"
            && surface == "数時間"
        {
            SUUJIKAN_NOUN_COST_OFFSET
        } else if left == right
            && Some(left) == self.person_suffix_capable_id
            && reading == "け"
            && surface == "家"
        {
            KE_CLAN_SUFFIX_COST_OFFSET
        } else {
            return (left, right, cost);
        };
        let adj = (i32::from(cost) + offset).clamp(0, i32::from(i16::MAX)) as i16;
        (left, right, adj)
    }
}

/// Derives the 1-kanji standalone reading-prior table from `SudachiInputs`
/// against all 1-kanji `(surface, reading)` pairs present in `entries`.
pub(super) fn build_sudachi_1kanji_heteronym_priors(
    sudachi_opt: Option<&SudachiInputs>,
    entries: &[PartEntry],
    features: &[&str],
    report: &mut Report,
) -> Vec<HeteronymReadingPrior> {
    let Some(sudachi) = sudachi_opt else {
        return Vec::new();
    };
    let mut dict_1kanji_pairs: HashSet<(char, String)> = HashSet::new();
    let mut dict_1kanji_nom_costs: HashMap<(char, String), i16> = HashMap::new();
    for e in entries {
        let mut it = e.surface.chars();
        if let (Some(ch), None) = (it.next(), it.next()) {
            if is_kanji(ch) {
                let key = (ch, e.reading.clone());
                if features
                    .get(usize::from(e.left))
                    .is_some_and(|f| classify_pos_feature(f) == POS_NOMINAL)
                {
                    dict_1kanji_nom_costs
                        .entry(key.clone())
                        .and_modify(|p| *p = (*p).min(e.cost))
                        .or_insert(e.cost);
                }
                dict_1kanji_pairs.insert(key);
            }
        }
    }
    let priors = crate::sudachi::compute_1kanji_heteronym_priors(
        &sudachi.single_kanji_standalone,
        &sudachi.single_kanji_any,
        &sudachi.lead_kanji_stats,
        &dict_1kanji_pairs,
        &dict_1kanji_nom_costs,
    );
    report.heteronym_priors = priors.len();
    priors
}

/// Calibrates compound-contaminated 1-kanji `POS_NOMINAL` secondary/affix
/// unigram costs in `entries` against `SudachiDict` standalone `普通名詞`
/// reading gaps and enforces a `6,500` `BOS` floor on lexicalized 1-kanji
/// bound suffixes carrying affix-contaminated readings.
pub(super) fn calibrate_sudachi_1kanji_general_noun_costs(
    sudachi_opt: Option<&SudachiInputs>,
    general_noun_id: Option<u16>,
    entries: &mut [PartEntry],
    connection: &mut [i16],
    features: &[&str],
    report: &mut Report,
) {
    let (Some(sudachi), Some(gn_id)) = (sudachi_opt, general_noun_id) else {
        return;
    };
    let is_target_kanji = |s: &str| -> Option<char> {
        let mut it = s.chars();
        match (it.next(), it.next()) {
            (Some(ch), None) if is_kanji(ch) && !is_kanji_numeral(ch) && ch != '京' => Some(ch),
            _ => None,
        }
    };
    let is_nom_id = |id: u16| {
        features
            .get(usize::from(id))
            .is_some_and(|f| classify_pos_feature(f) == POS_NOMINAL)
    };
    let is_lex_1kanji_bound_suffix = |id: u16| {
        features.get(usize::from(id)).is_some_and(|f| {
            (f.starts_with("名詞,接尾,一般,") || f.starts_with("名詞,接尾,副詞可能,"))
                && f.rsplit(',').next().and_then(is_target_kanji).is_some()
        })
    };
    let mut mozc_1851_costs: HashMap<(char, String), i16> = HashMap::new();
    let mut mozc_nom_costs: HashMap<(char, String), i16> = HashMap::new();
    let mut lex_suf_items: HashMap<u16, Vec<(char, String)>> = HashMap::new();
    for e in entries.iter() {
        let Some(ch) = is_target_kanji(&e.surface) else {
            continue;
        };
        let key = (ch, e.reading.clone());
        if e.left == gn_id && e.right == gn_id {
            mozc_1851_costs
                .entry(key.clone())
                .and_modify(|p| *p = (*p).min(e.cost))
                .or_insert(e.cost);
        }
        if is_nom_id(e.left) {
            mozc_nom_costs
                .entry(key.clone())
                .and_modify(|p| *p = (*p).min(e.cost))
                .or_insert(e.cost);
        }
        if e.left == e.right && is_lex_1kanji_bound_suffix(e.left) {
            let list = lex_suf_items.entry(e.left).or_default();
            if !list.contains(&key) {
                list.push(key);
            }
        }
    }
    let offsets = crate::sudachi::compute_1kanji_general_noun_cost_offsets(
        &sudachi.single_kanji_standalone,
        &sudachi.lead_kanji_stats,
        &mozc_1851_costs,
        &mozc_nom_costs,
    );
    if !offsets.is_empty() {
        for e in entries.iter_mut() {
            if e.left == e.right && is_nom_id(e.left) {
                if let Some(ch) = is_target_kanji(&e.surface) {
                    if let Some(&off) = offsets.get(&(ch, e.reading.clone())) {
                        e.cost = (i32::from(e.cost) + off).clamp(0, i32::from(i16::MAX)) as i16;
                        report.sudachi_1kanji_general_nouns_calibrated += 1;
                    }
                }
            }
        }
    }
    let mut sorted_suf_lids: Vec<u16> = lex_suf_items.keys().copied().collect();
    sorted_suf_lids.sort_unstable();
    for lid in sorted_suf_lids {
        let items = &lex_suf_items[&lid];
        let has_bound_contaminated = items.iter().any(|k| {
            offsets.contains_key(k)
                || (!mozc_nom_costs.contains_key(k)
                    && sudachi.lead_kanji_stats.affix_min.contains_key(k)
                    && !sudachi.single_kanji_standalone.contains_key(k)
                    && !sudachi.lead_kanji_stats.other_pos_pairs.contains(k))
        });
        let all_standalone_covered = items.iter().all(|k| {
            !sudachi.single_kanji_standalone.contains_key(k)
                || offsets.contains_key(k)
                || mozc_nom_costs.contains_key(k)
        });
        let col = usize::from(lid);
        if has_bound_contaminated
            && all_standalone_covered
            && col < connection.len()
            && connection[col] < 6_500
        {
            connection[col] = 6_500;
            report.sparsity_connection_cells_normalized += 1;
        }
    }
}
