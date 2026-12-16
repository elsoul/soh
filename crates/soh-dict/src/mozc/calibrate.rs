//! Mozc CRF connection-table sparsity normalization, unigram entry-cost
//! calibration, System A POS-class mapping, and Sudachi 1-kanji heteronym-prior
//! extraction for `soh-dict from-mozc`.

use std::collections::{HashMap, HashSet};

use soh_core::dict::compile::PartEntry;
use soh_core::dict::ranking::{
    HeteronymReadingPrior, POS_ADJ, POS_ADJ_GARU, POS_AUX, POS_NOMINAL, POS_OTHER,
    POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL, POS_PROPER_NOUN, POS_SYMBOL, POS_VERB,
    POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED, POS_VERB_HOJO_POLITE,
};

use super::{
    Report, SudachiInputs, ADNOMINAL_FEATURE_PREFIX, ADV_NOUN_FEATURE, COUNTER_FEATURE_PREFIX,
    GENERAL_NOUN_FEATURE, HEIKI_NA_ADJ_COST_OFFSET, HEN_SUFFIX_COST_OFFSET,
    HOKA_GAI_DEPENDENT_COST_OFFSET, KE_CLAN_SUFFIX_COST_OFFSET, KINOSEI_IDIOM_COST_OFFSET,
    KYOU_ADV_NOUN_FEATURE, MACHI_SUFFIX_COST_OFFSET, NINATTE_VERB_COST_OFFSET,
    NOUN_PREFIX_FEATURE_PREFIX, NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET, PARTICLE_GA_FEATURE,
    PARTICLE_HA_FEATURE, PERSON_SUFFIX_CAPABLE_FEATURE, SAISHINKA_VERBAL_NOUN_COST_OFFSET,
    SUUJIKAN_NOUN_COST_OFFSET,
};

/// Own rule: productive descriptive/negative/degree/polite noun-forming
/// prefixes (`接頭詞,名詞接続`) whose compound nouns freely follow adnominals
/// (`この`/`その`/`あの`/`どの` ...). Determiner/quantifier/ordinal prefixes
/// (`各`, `同`, `当`, `本`, `全`, `第`, `約`, `次`, `子`, `もと`, `み`, `故`)
/// are intentionally excluded.
pub(super) fn is_normalizable_noun_prefix(feature: &str) -> bool {
    let Some(base) = feature.strip_prefix(NOUN_PREFIX_FEATURE_PREFIX) else {
        return false;
    };
    matches!(
        base,
        "*" | "お"
            | "ご"
            | "御"
            | "不"
            | "低"
            | "元"
            | "再"
            | "初"
            | "前"
            | "古"
            | "大"
            | "小"
            | "新"
            | "最"
            | "未"
            | "無"
            | "被"
            | "要"
            | "超"
            | "長"
            | "非"
            | "高"
    )
}

/// Applies Soh's own-rule connection-matrix and segment-boundary calibrations
/// after folding `boundary.def` edge offsets into `connection`.
#[allow(clippy::too_many_arguments)]
pub(super) fn normalize_connection_and_boundary_own_rules(
    features: &[&str],
    id_of: &HashMap<&str, u16>,
    ids: usize,
    number_id: u16,
    unknown_id: u16,
    connection: &mut [i16],
    boundary: &mut [bool],
    report: &mut Report,
) {
    // Own rule: digits and a counter suffix after them are one segment.
    for (left, feature) in features.iter().enumerate() {
        if feature.starts_with(COUNTER_FEATURE_PREFIX) {
            if let Some(cell) = boundary.get_mut(usize::from(number_id) * ids + left) {
                report.counter_cells_joined += usize::from(*cell);
                *cell = false;
            }
        }
    }

    // Own rule: cap excess sparsity penalties in `連体詞 -> 接頭詞,名詞接続`
    // using each prefix's intrinsic offset over `名詞,一般` measured on `は`/`が`.
    if let (Some(&noun_id), Some(&ha_id), Some(&ga_id)) = (
        id_of.get(GENERAL_NOUN_FEATURE),
        id_of.get(PARTICLE_HA_FEATURE),
        id_of.get(PARTICLE_GA_FEATURE),
    ) {
        let noun_col = usize::from(noun_id);
        let ha_row = usize::from(ha_id) * ids;
        let ga_row = usize::from(ga_id) * ids;
        let rentai_rows: Vec<usize> = features
            .iter()
            .enumerate()
            .filter_map(|(id, f)| f.starts_with(ADNOMINAL_FEATURE_PREFIX).then_some(id))
            .collect();
        for (left, feature) in features.iter().enumerate() {
            if !is_normalizable_noun_prefix(feature) {
                continue;
            }
            let off_ha =
                i32::from(connection[ha_row + left]) - i32::from(connection[ha_row + noun_col]);
            let off_ga =
                i32::from(connection[ga_row + left]) - i32::from(connection[ga_row + noun_col]);
            let ref_offset = (off_ha + off_ga) / 2;
            for &right in &rentai_rows {
                let row = right * ids;
                let target = (i32::from(connection[row + noun_col]) + ref_offset)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                if connection[row + left] > target {
                    connection[row + left] = target;
                    report.adnominal_prefix_cells_normalized += 1;
                }
            }
        }
    }

    // Own rules:
    // 1. Cap excess sparsity penalty in `連体詞 -> 名詞,サ変接続` (`この意図でした`)
    //    using `名詞,サ変接続`'s intrinsic BOS offset over `名詞,一般`.
    // 2. Enforce morphosyntactic connection floor on ungrammatical
    //    `接頭詞,名詞接続 -> 動詞/形容詞/助詞/助動詞` transitions (`*この両組めている`).
    if let Some(&noun_id) = id_of.get(GENERAL_NOUN_FEATURE) {
        let noun_col = usize::from(noun_id);
        let sahen_col = usize::from(unknown_id);
        let bos_sahen_off = i32::from(connection[sahen_col]) - i32::from(connection[noun_col]);
        for (right, f) in features.iter().enumerate() {
            if f.starts_with(ADNOMINAL_FEATURE_PREFIX) {
                let row = right * ids;
                let target = (i32::from(connection[row + noun_col]) + bos_sahen_off)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                if connection[row + sahen_col] > target {
                    connection[row + sahen_col] = target;
                    report.sparsity_connection_cells_normalized += 1;
                }
            }
        }
        if let (Some(&adv_id), Some(&kyou_id)) = (
            id_of.get(ADV_NOUN_FEATURE),
            id_of.get(KYOU_ADV_NOUN_FEATURE),
        ) {
            let adv_c = usize::from(adv_id);
            let kyou_c = usize::from(kyou_id);
            let bos_kyou_off = i32::from(connection[kyou_c]) - i32::from(connection[adv_c]);
            let kn_adv = id_of
                .get("名詞,数,漢数字,*,*,*,*")
                .map(|&id| connection[usize::from(id) * ids + adv_c]);
            for (right, &f) in features.iter().enumerate() {
                let margin = if f == GENERAL_NOUN_FEATURE {
                    500
                } else if f == ADV_NOUN_FEATURE
                    || f == "名詞,接尾,一般,*,*,*,人"
                    || (f.starts_with(COUNTER_FEATURE_PREFIX) && f != "名詞,接尾,助数詞,*,*,*,*")
                {
                    700
                } else if f.starts_with("名詞,数,") && f != "名詞,数,区切り文字,*,*,*,*"
                {
                    0
                } else if f == "名詞,接尾,助数詞,*,*,*,*" {
                    1_450
                } else {
                    continue;
                };
                let row = right * ids;
                let base_adv = kn_adv
                    .filter(|_| f.starts_with("名詞,数,漢数字,"))
                    .map_or(connection[row + adv_c], |ka| {
                        connection[row + adv_c].min(ka)
                    });
                let cap = (i32::from(base_adv) + bos_kyou_off + margin)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                if connection[row + kyou_c] > cap {
                    connection[row + kyou_c] = cap;
                    report.sparsity_connection_cells_normalized += 1;
                }
            }
        }
        let pred_cols: Vec<usize> = features
            .iter()
            .enumerate()
            .filter_map(|(id, f)| {
                (f.starts_with("動詞,") || f.starts_with("形容詞,")).then_some(id)
            })
            .collect();
        let func_cols: Vec<usize> = features
            .iter()
            .enumerate()
            .filter_map(|(id, f)| {
                (f.starts_with("助詞,") || f.starts_with("助動詞,")).then_some(id)
            })
            .collect();
        let noun_row = noun_col * ids;
        for (right, f) in features.iter().enumerate() {
            let Some(base) = f.strip_prefix(NOUN_PREFIX_FEATURE_PREFIX) else {
                continue;
            };
            let row = right * ids;
            // Honorific (`お`/`ご`/`御`) and colloquial degree (`超`) prefixes
            // legitimately modify predicates (`お忙しい`, `ご立ち寄り`, `超わかる`).
            let include_pred = !matches!(base, "お" | "ご" | "御" | "超");
            for &col in func_cols.iter().chain(
                include_pred
                    .then_some(pred_cols.iter())
                    .into_iter()
                    .flatten(),
            ) {
                let floor = (i32::from(connection[noun_row + col])
                    + NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                if connection[row + col] < floor {
                    connection[row + col] = floor;
                    report.sparsity_connection_cells_normalized += 1;
                }
            }
        }
        // Cap excess sparsity in `接頭詞,数接続 -> 名詞,数,漢数字,{十,百,千,万,...}` (`第十一..第十九`, `第百`)
        // at `conn(接頭詞,数接続, 名詞,数,漢数字,*)`.
        if let Some(&kanji_num_id) = id_of.get("名詞,数,漢数字,*,*,*,*") {
            let kn_col = usize::from(kanji_num_id);
            let kn_cols: Vec<usize> = features
                .iter()
                .enumerate()
                .filter_map(|(id, f)| f.starts_with("名詞,数,漢数字,").then_some(id))
                .collect();
            for (right, f) in features.iter().enumerate() {
                if f.starts_with("接頭詞,数接続,") {
                    let row = right * ids;
                    let cap = connection[row + kn_col];
                    for &col in &kn_cols {
                        if connection[row + col] > cap {
                            connection[row + col] = cap;
                            report.sparsity_connection_cells_normalized += 1;
                        }
                    }
                }
            }
        }
        // `接頭詞,名詞接続,*,*,*,*,第` has 0/2672 trained outgoing cells in Mozc OSS;
        // inherit `接頭詞,数接続`'s trained outgoing transitions (`*第三共`, `*第さん`).
        if let (Some(&dai_id), Some(&num_pref_id)) = (
            id_of.get("接頭詞,名詞接続,*,*,*,*,第"),
            id_of.get("接頭詞,数接続,*,*,*,*,*"),
        ) {
            let dai_row = usize::from(dai_id) * ids;
            let num_row = usize::from(num_pref_id) * ids;
            for col in 0..ids {
                if connection[dai_row + col] < connection[num_row + col] {
                    connection[dai_row + col] = connection[num_row + col];
                    report.sparsity_connection_cells_normalized += 1;
                }
            }
        }
        // Personal names (`名詞,固有名詞,人名,*`) are never `サ変` verbal nouns (`*喬太した`).
        let sahen_suru_cols: Vec<usize> = features
            .iter()
            .enumerate()
            .filter_map(|(id, f)| f.starts_with("動詞,自立,*,*,サ変・スル,").then_some(id))
            .collect();
        for (right, f) in features.iter().enumerate() {
            if !f.starts_with("名詞,固有名詞,人名,") {
                continue;
            }
            let row = right * ids;
            for &col in &sahen_suru_cols {
                let floor = (i32::from(connection[noun_row + col]) + 4_500)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                if connection[row + col] < floor {
                    connection[row + col] = floor;
                    report.sparsity_connection_cells_normalized += 1;
                }
            }
        }
    }
}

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
            if matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々') {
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

/// Calibrates compound-contaminated 1-kanji `POS_NOMINAL` (`名詞,一般` `1851` and
/// dependent `名詞,非自立`) secondary/affix unigram costs in `entries` against
/// `SudachiDict` standalone `普通名詞` reading gaps after collision-safe Sudachi
/// Tier-1/2/3 OOV selection and heteronym-prior table construction, and enforces a
/// `BOS` floor (`6,500`) on lexicalized 1-kanji bound suffixes
/// (`名詞,接尾,(一般|副詞可能),*,*,*,<KANJI>`) carrying affix-contaminated readings.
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
            (Some(ch), None)
                if matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
                    && !"〇一二三四五六七八九十百千万億兆京".contains(ch) =>
            {
                Some(ch)
            }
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

/// Maps one `id.def` feature string (`p1,p2,p3,p4,ctype,cform,base`) to its
/// compact System A morphosyntactic & nominal/proper-noun class (`0..=13`).
pub(super) fn classify_pos_feature(feature: &str) -> u8 {
    let mut cols = feature.split(',');
    let p1 = cols.next().unwrap_or("");
    let p2 = cols.next().unwrap_or("");
    let _p3 = cols.next();
    let _p4 = cols.next();
    let _ctype = cols.next();
    let cform = cols.next().unwrap_or("");
    let base = cols.next().unwrap_or("");
    match p1 {
        "名詞" if p2 == "固有名詞" => POS_PROPER_NOUN,
        "名詞"
            if matches!(
                p2,
                "一般"
                    | "サ変接続"
                    | "形容動詞語幹"
                    | "副詞可能"
                    | "ナイ形容詞語幹"
                    | "代名詞"
                    | "非自立"
            ) =>
        {
            POS_NOMINAL
        }
        "動詞" if p2 == "非自立" => match base {
            "てる" | "ちゃう" | "じゃう" | "とく" | "どく" | "てく" => {
                POS_VERB_HOJO_CONTRACTED
            }
            "くださる" | "いただく" => POS_VERB_HOJO_POLITE,
            _ => POS_VERB_HOJO,
        },
        "動詞" => POS_VERB,
        "形容詞" if cform == "ガル接続" => POS_ADJ_GARU,
        "形容詞" => POS_ADJ,
        "助動詞" => POS_AUX,
        "助詞" => match p2 {
            "接続助詞" => POS_PART_CONJ,
            "終助詞" => POS_PART_FINAL,
            "格助詞" | "係助詞" | "副助詞" => POS_PART_CASE_TOPIC,
            _ => POS_OTHER,
        },
        "記号" => POS_SYMBOL,
        _ => POS_OTHER,
    }
}
