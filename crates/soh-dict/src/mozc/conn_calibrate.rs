//! Mozc CRF connection-table sparsity and boundary-table own-rule calibrations.

use std::collections::HashMap;

use super::{
    Report, ADNOMINAL_FEATURE_PREFIX, ADV_NOUN_FEATURE, COUNTER_FEATURE_PREFIX,
    GENERAL_NOUN_FEATURE, KYOU_ADV_NOUN_FEATURE, NOUN_PREFIX_FEATURE_PREFIX,
    NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET, PARTICLE_GA_FEATURE, PARTICLE_HA_FEATURE,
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

    let Some(&noun_id) = id_of.get(GENERAL_NOUN_FEATURE) else {
        return;
    };
    let noun_col = usize::from(noun_id);
    let sahen_col = usize::from(unknown_id);
    let bos_sahen_off = i32::from(connection[sahen_col]) - i32::from(connection[noun_col]);
    for (right, f) in features.iter().enumerate() {
        if f.starts_with(ADNOMINAL_FEATURE_PREFIX) {
            let row = right * ids;
            let target = (i32::from(connection[row + noun_col]) + bos_sahen_off)
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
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
        let bos_kyou_noun_off = i32::from(connection[kyou_c]) - i32::from(connection[noun_col]);
        let kn_adv = id_of
            .get("名詞,数,漢数字,*,*,*,*")
            .map(|&id| connection[usize::from(id) * ids + adv_c]);
        for (right, &f) in features.iter().enumerate() {
            let is_prenominal_only = f.starts_with(ADNOMINAL_FEATURE_PREFIX)
                || f.starts_with("助詞,連体化,")
                || ((f.starts_with("形容詞,") || f.starts_with("助動詞,"))
                    && f.contains(",体言接続,"));
            let margin = if f == GENERAL_NOUN_FEATURE {
                500
            } else if f == ADV_NOUN_FEATURE
                || f == "名詞,接尾,一般,*,*,*,人"
                || (f.starts_with(COUNTER_FEATURE_PREFIX) && f != "名詞,接尾,助数詞,*,*,*,*")
            {
                700
            } else if (f.starts_with("名詞,数,") && f != "名詞,数,区切り文字,*,*,*,*")
                || is_prenominal_only
            {
                0
            } else if f == "名詞,接尾,助数詞,*,*,*,*" {
                1_450
            } else {
                continue;
            };
            let row = right * ids;
            let cap_i32 = if is_prenominal_only {
                (i32::from(connection[row + adv_c]) + bos_kyou_off)
                    .min(i32::from(connection[row + noun_col]) + bos_kyou_noun_off)
            } else {
                let base_adv = kn_adv
                    .filter(|_| f.starts_with("名詞,数,漢数字,"))
                    .map_or(connection[row + adv_c], |ka| {
                        connection[row + adv_c].min(ka)
                    });
                i32::from(base_adv) + bos_kyou_off + margin
            };
            let cap = cap_i32.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            if connection[row + kyou_c] > cap {
                connection[row + kyou_c] = cap;
                report.sparsity_connection_cells_normalized += 1;
            }
        }
    }
    let pred_cols: Vec<usize> = features
        .iter()
        .enumerate()
        .filter_map(|(id, f)| (f.starts_with("動詞,") || f.starts_with("形容詞,")).then_some(id))
        .collect();
    let func_cols: Vec<usize> = features
        .iter()
        .enumerate()
        .filter_map(|(id, f)| (f.starts_with("助詞,") || f.starts_with("助動詞,")).then_some(id))
        .collect();
    let noun_row = noun_col * ids;
    for (right, f) in features.iter().enumerate() {
        let Some(base) = f.strip_prefix(NOUN_PREFIX_FEATURE_PREFIX) else {
            continue;
        };
        let row = right * ids;
        let include_pred = !matches!(base, "お" | "ご" | "御" | "超");
        for &col in func_cols.iter().chain(
            include_pred
                .then_some(pred_cols.iter())
                .into_iter()
                .flatten(),
        ) {
            let floor = (i32::from(connection[noun_row + col])
                + NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET)
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            if connection[row + col] < floor {
                connection[row + col] = floor;
                report.sparsity_connection_cells_normalized += 1;
            }
        }
    }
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
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            if connection[row + col] < floor {
                connection[row + col] = floor;
                report.sparsity_connection_cells_normalized += 1;
            }
        }
    }
}
