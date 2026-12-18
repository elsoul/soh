//! Parsers for `word-pairs.tsv` and `word-preferences.tsv`, and System A
//! morphosyntactic POS-class mapping (`0..=13`).

use soh_core::dict::ranking::{
    PairPosition, RankingPair, RankingParts, RankingPreference, MAX_WEIGHT, POS_ADJ, POS_ADJ_GARU,
    POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL,
    POS_PROPER_NOUN, POS_SYMBOL, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED,
    POS_VERB_HOJO_POLITE,
};

use super::rules::typed_reading;
use super::{fail, InputFile, MozcError, MozcErrorKind, RankingInputs, Report};

fn check_ranking_text(file: InputFile, line: usize, text: &str) -> Result<(), MozcError> {
    if text.is_empty() || text.chars().any(char::is_control) {
        return fail(file, line, MozcErrorKind::BadText);
    }
    Ok(())
}

pub(super) fn parse_ranking(
    inputs: &RankingInputs,
    features: &[&str],
    report: &mut Report,
) -> Result<RankingParts, MozcError> {
    use MozcErrorKind::*;
    let mut pairs = Vec::new();
    if let Some(text) = &inputs.pairs {
        let file = InputFile::RankingPairs;
        let mut saw_content = false;
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.trim_end_matches('\r');
            if content.trim().is_empty() || content.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = content.split('\t').collect();
            let first_content = !saw_content;
            saw_content = true;
            if first_content
                && fields.first() == Some(&"target_surface")
                && fields.get(1) == Some(&"target_reading")
            {
                continue;
            }
            let (
                Some(target_surface),
                Some(target_reading),
                Some(cue_surface),
                Some(cue_reading),
                Some(position),
                Some(weight),
            ) = (
                fields.first(),
                fields.get(1),
                fields.get(2),
                fields.get(3),
                fields.get(4),
                fields.get(5),
            )
            else {
                return fail(file, line, FieldCount);
            };
            for field in [target_surface, target_reading, cue_surface, cue_reading] {
                check_ranking_text(file, line, field)?;
            }
            let position = match *position {
                "before" => PairPosition::Before,
                "after" => PairPosition::After,
                "either" => PairPosition::Either,
                _ => return fail(file, line, BadKeyword),
            };
            let Ok(weight) = weight.parse::<u8>() else {
                return fail(file, line, BadNumber);
            };
            if weight == 0 || weight > MAX_WEIGHT {
                return fail(file, line, BadNumber);
            };
            pairs.push(RankingPair {
                target_surface: (*target_surface).to_owned(),
                target_reading: typed_reading(target_reading, report),
                cue_surface: (*cue_surface).to_owned(),
                cue_reading: typed_reading(cue_reading, report),
                position,
                weight,
            });
            report.ranking_pair_rows += 1;
        }
    }

    let mut preferences = Vec::new();
    if let Some(text) = &inputs.preferences {
        let file = InputFile::RankingPreferences;
        let mut saw_content = false;
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.trim_end_matches('\r');
            if content.trim().is_empty() || content.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = content.split('\t').collect();
            let first_content = !saw_content;
            saw_content = true;
            if first_content
                && fields.first() == Some(&"surface")
                && fields.get(1) == Some(&"reading")
            {
                continue;
            }
            let (Some(surface), Some(reading), Some(weight)) =
                (fields.first(), fields.get(1), fields.get(2))
            else {
                return fail(file, line, FieldCount);
            };
            check_ranking_text(file, line, surface)?;
            check_ranking_text(file, line, reading)?;
            let Ok(weight) = weight.parse::<u8>() else {
                return fail(file, line, BadNumber);
            };
            if weight == 0 || weight > MAX_WEIGHT {
                return fail(file, line, BadNumber);
            }
            preferences.push(RankingPreference {
                surface: (*surface).to_owned(),
                reading: typed_reading(reading, report),
                weight,
            });
            report.ranking_pref_rows += 1;
        }
    }

    let pos_classes = if inputs.config.morphosyntax {
        let table: Vec<u8> = features.iter().map(|f| classify_pos_feature(f)).collect();
        report.morphosyntax_pos_classes = table.len();
        table
    } else {
        Vec::new()
    };

    Ok(RankingParts {
        config: inputs.config,
        pairs,
        preferences,
        pos_classes,
    })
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
