//! Converts the Mozc OSS dictionary data (and optional `SudachiDict`,
//! supplementary word lists, symbol/emoji tables, and `PairRanker` tables)
//! into a Soh dictionary [`Parts`].

mod conn_calibrate;
mod entry_calibrate;
mod lexicon;
mod own_rules;
mod ranking_table;
mod rules;
mod supplements;
#[cfg(test)]
mod tests;

use std::collections::HashMap;

#[cfg(test)]
use soh_core::dict::compile::PartEntry;
use soh_core::dict::compile::Parts;
use soh_core::dict::ranking::{HeteronymReadingPrior, RankingConfig};
use soh_core::dict::{Specials, WordClass};

pub use own_rules::*;
#[cfg(test)]
use ranking_table::classify_pos_feature;

use conn_calibrate::normalize_connection_and_boundary_own_rules;
use entry_calibrate::{
    build_sudachi_1kanji_heteronym_priors, calibrate_sudachi_1kanji_general_noun_costs,
};
use lexicon::{load_base_aux_and_manual_entries, parse_filters};
use ranking_table::parse_ranking;
use rules::{
    fold_boundary_costs, parse_boundary_costs, parse_connection, parse_id_def, parse_segmenter,
};
use supplements::{append_emoji_entries, append_sudachi_entries, append_symbol_entries};

#[derive(Clone, Debug, Default)]
pub struct RankingInputs {
    pub config: RankingConfig,
    pub pairs: Option<String>,
    pub preferences: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Inputs {
    pub id_def: String,
    pub connection: String,
    pub dictionaries: Vec<String>,
    pub filter: String,
    pub aux: String,
    pub segmenter: String,
    pub boundary: String,
    pub manual: Option<ManualWords>,
    pub extra_words: Option<ManualWords>,
    pub sudachi: Option<SudachiInputs>,
    pub symbols: Option<String>,
    pub emoji: Option<String>,
    pub ranking: Option<RankingInputs>,
}

#[derive(Clone, Debug, Default)]
pub struct ManualWords {
    pub user_pos: String,
    pub files: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct SudachiInputs {
    pub user_pos: String,
    pub batches: Vec<Vec<crate::sudachi::SudachiCandidate>>,
    pub single_kanji_standalone: HashMap<(char, String), i32>,
    pub single_kanji_any: HashMap<(char, String), i32>,
    pub lead_kanji_stats: crate::sudachi::SudachiLeadKanjiStats,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFile {
    IdDef,
    Connection,
    Dictionary(usize),
    Filter,
    Aux,
    Segmenter,
    Boundary,
    Manual(usize),
    ExtraWords(usize),
    Sudachi,
    Symbols,
    Emoji,
    RankingPairs,
    RankingPreferences,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MozcErrorKind {
    FieldCount,
    BadNumber,
    BadIdOrder,
    BadMatrixSize,
    BadPattern,
    BadKeyword,
    PatternMatchesNothing,
    MissingBaseWord,
    UnknownPartOfSpeech,
    MissingPartOfSpeech,
    WordUsesEdgeId,
    CostOutOfRange,
    BadText,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MozcError {
    pub file: InputFile,
    pub line: usize,
    pub kind: MozcErrorKind,
}

pub(super) fn fail<T>(file: InputFile, line: usize, kind: MozcErrorKind) -> Result<T, MozcError> {
    Err(MozcError { file, line, kind })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub ids: usize,
    pub dictionary_lines: usize,
    pub filtered_out: usize,
    pub outside_matrix: usize,
    pub spelling_corrections: usize,
    pub aux_added: usize,
    pub manual_added: usize,
    pub manual_already_present: usize,
    pub extra_words_added: usize,
    pub extra_words_already_present: usize,
    pub sudachi_added: usize,
    pub symbols_added: usize,
    pub symbol_readings_skipped: usize,
    pub emoji_added: usize,
    pub emoji_readings_skipped: usize,
    pub ranking_pair_rows: usize,
    pub ranking_pref_rows: usize,
    pub morphosyntax_pos_classes: usize,
    pub heteronym_priors: usize,
    pub sudachi_1kanji_general_nouns_calibrated: usize,
    pub entries: usize,
    pub segmenter_rules: usize,
    pub prefix_rules: usize,
    pub suffix_rules: usize,
    pub boundary_cells: usize,
    pub counter_cells_joined: usize,
    pub adnominal_prefix_cells_normalized: usize,
    pub sparsity_connection_cells_normalized: usize,
    pub fullwidth_punct_mirrored: usize,
    pub readings_rewritten: usize,
    pub unknown_id: u16,
    pub number_id: u16,
    pub symbol_id: u16,
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn convert(inputs: &Inputs, label: &str) -> Result<(Parts, Report), MozcError> {
    let (parts, _priors, report) = convert_with_priors(inputs, label)?;
    Ok((parts, report))
}

pub fn convert_with_priors(
    inputs: &Inputs,
    label: &str,
) -> Result<(Parts, Vec<HeteronymReadingPrior>, Report), MozcError> {
    let mut report = Report::default();
    let features = parse_id_def(&inputs.id_def)?;
    let ids = features.len();
    report.ids = ids;
    let id_of: HashMap<&str, u16> = features
        .iter()
        .enumerate()
        .map(|(id, feature)| (*feature, id as u16))
        .collect();
    let required = |feature: &str| {
        id_of.get(feature).copied().ok_or(MozcError {
            file: InputFile::IdDef,
            line: 0,
            kind: MozcErrorKind::MissingPartOfSpeech,
        })
    };
    let unknown_id = required(UNKNOWN_FEATURE)?;
    let number_id = required(NUMBER_FEATURE)?;
    let symbol_id = required(SYMBOL_FEATURE)?;
    if !features
        .first()
        .is_some_and(|feature| feature.starts_with(EDGE_FEATURE_PREFIX))
    {
        return fail(InputFile::IdDef, 1, MozcErrorKind::MissingPartOfSpeech);
    }
    report.unknown_id = unknown_id;
    report.number_id = number_id;
    report.symbol_id = symbol_id;

    let mut connection = parse_connection(&inputs.connection, ids)?;
    let (prefix_costs, suffix_costs) =
        parse_boundary_costs(&inputs.boundary, &features, &mut report)?;
    let mut boundary = parse_segmenter(&inputs.segmenter, &features, &mut report)?;
    fold_boundary_costs(&mut connection, ids, &prefix_costs, &suffix_costs)?;
    normalize_connection_and_boundary_own_rules(
        &features,
        &id_of,
        ids,
        number_id,
        unknown_id,
        &mut connection,
        &mut boundary,
        &mut report,
    );

    let filters = parse_filters(&inputs.filter)?;
    let mut entries =
        load_base_aux_and_manual_entries(inputs, &id_of, ids, &connection, &filters, &mut report)?;
    if let Some(sudachi) = &inputs.sudachi {
        append_sudachi_entries(
            sudachi,
            &id_of,
            ids,
            &connection,
            &filters,
            &mut entries,
            &mut report,
        )?;
    }
    if let Some(symbols) = &inputs.symbols {
        append_symbol_entries(symbols, symbol_id, &mut entries, &mut report)?;
    }
    if let Some(emoji) = &inputs.emoji {
        append_emoji_entries(emoji, symbol_id, &mut entries, &mut report)?;
    }
    report.entries = entries.len();

    let heteronym_priors = build_sudachi_1kanji_heteronym_priors(
        inputs.sudachi.as_ref(),
        &entries,
        &features,
        &mut report,
    );
    calibrate_sudachi_1kanji_general_noun_costs(
        inputs.sudachi.as_ref(),
        id_of.get(GENERAL_NOUN_FEATURE).copied(),
        &mut entries,
        &mut connection,
        &features,
        &mut report,
    );

    let ranking = match &inputs.ranking {
        Some(ranking_in) => Some(parse_ranking(ranking_in, &features, &mut report)?),
        None => None,
    };

    let unknown = WordClass {
        left: unknown_id,
        right: unknown_id,
        cost: UNKNOWN_KANA_COST,
    };
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: unknown,
        unknown_kana_per_char: UNKNOWN_KANA_COST_PER_CHAR,
        number: WordClass {
            left: number_id,
            right: number_id,
            cost: NUMBER_COST,
        },
        literal: WordClass {
            cost: LITERAL_COST,
            ..unknown
        },
        symbol: WordClass {
            left: symbol_id,
            right: symbol_id,
            cost: SYMBOL_COST,
        },
        path_cost_margin: PATH_COST_MARGIN,
        unknown_kana_max_chars: UNKNOWN_KANA_MAX_CHARS,
    };
    let parts = Parts {
        label: label.to_owned(),
        specials,
        right_count: ids,
        left_count: ids,
        connection,
        boundary,
        entries,
        ranking,
    };
    Ok((parts, heteronym_priors, report))
}
