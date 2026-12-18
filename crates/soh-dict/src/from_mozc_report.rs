//! Diagnostic error formatting and conversion report output for `soh-dict from-mozc`.

use std::path::{Path, PathBuf};

use crate::mozc;

pub(crate) fn describe_mozc(
    error: mozc::MozcError,
    with_manual: bool,
    extra_words: &[PathBuf],
    ranking_pairs: Option<&Path>,
    ranking_prefs: Option<&Path>,
) -> String {
    use mozc::InputFile;
    let file: String = match error.file {
        InputFile::IdDef => mozc::ID_DEF.to_owned(),
        InputFile::Connection => mozc::CONNECTION.to_owned(),
        InputFile::Dictionary(index) => mozc::DICTIONARY_FILES
            .get(index)
            .copied()
            .unwrap_or("?")
            .to_owned(),
        InputFile::Filter => mozc::FILTER.to_owned(),
        InputFile::Aux => mozc::AUX.to_owned(),
        InputFile::Segmenter => mozc::SEGMENTER.to_owned(),
        InputFile::Boundary => mozc::BOUNDARY.to_owned(),
        InputFile::Manual(index) if with_manual => mozc::MANUAL_FILES
            .get(index)
            .copied()
            .unwrap_or("?")
            .to_owned(),
        InputFile::Manual(_) => "?".to_owned(),
        InputFile::ExtraWords(index) => extra_words
            .get(index)
            .map_or_else(|| "extra-words".to_owned(), |p| p.display().to_string()),
        InputFile::Sudachi => "sudachi-csv".to_owned(),
        InputFile::Symbols => mozc::SYMBOL_DATA.to_owned(),
        InputFile::Emoji => mozc::EMOJI_DATA.to_owned(),
        InputFile::RankingPairs => {
            ranking_pairs.map_or_else(|| "ranking-pairs".to_owned(), |p| p.display().to_string())
        }
        InputFile::RankingPreferences => ranking_prefs.map_or_else(
            || "ranking-preferences".to_owned(),
            |p| p.display().to_string(),
        ),
    };
    if error.line == 0 {
        format!("{file}: {:?}", error.kind)
    } else {
        format!("{file}, line {}: {:?}", error.line, error.kind)
    }
}

pub(crate) fn print_mozc_report(report: &mozc::Report) {
    println!("parts of speech: {}", report.ids);
    println!("dictionary lines: {}", report.dictionary_lines);
    println!("left out by dictionary_filter.tsv: {}", report.filtered_out);
    println!(
        "left out, ids outside the matrix: {}",
        report.outside_matrix
    );
    println!(
        "lines with a spelling-correction mark (kept): {}",
        report.spelling_corrections
    );
    println!("added from aux_dictionary.tsv: {}", report.aux_added);
    println!("added from dictionary_manual: {}", report.manual_added);
    println!(
        "dictionary_manual words already present: {}",
        report.manual_already_present
    );
    println!("added from extra-words: {}", report.extra_words_added);
    println!(
        "extra-words already present: {}",
        report.extra_words_already_present
    );
    println!("added from sudachi: {}", report.sudachi_added);
    println!("added from symbol.tsv: {}", report.symbols_added);
    println!(
        "symbol readings skipped by filter: {}",
        report.symbol_readings_skipped
    );
    println!("added from emoji_data.tsv: {}", report.emoji_added);
    println!(
        "emoji readings skipped by filter: {}",
        report.emoji_readings_skipped
    );
    println!("ranking pairs read: {}", report.ranking_pair_rows);
    println!("ranking preferences read: {}", report.ranking_pref_rows);
    println!(
        "morphosyntax pos classes: {}",
        report.morphosyntax_pos_classes
    );
    println!("1-kanji heteronym priors: {}", report.heteronym_priors);
    println!(
        "1-kanji general nouns calibrated from sudachi: {}",
        report.sudachi_1kanji_general_nouns_calibrated
    );
    println!("segmenter.def rules: {}", report.segmenter_rules);
    println!(
        "boundary.def rules: {} PREFIX, {} SUFFIX",
        report.prefix_rules, report.suffix_rules
    );
    println!("id pairs where a segment starts: {}", report.boundary_cells);
    println!(
        "id pairs joined by the digits-and-counter rule: {}",
        report.counter_cells_joined
    );
    println!(
        "adnominal-to-prefix connection cells normalized: {}",
        report.adnominal_prefix_cells_normalized
    );
    println!(
        "sparsity/morphosyntax connection cells normalized: {}",
        report.sparsity_connection_cells_normalized
    );
    println!(
        "fullwidth punctuation entries mirrored: {}",
        report.fullwidth_punct_mirrored
    );
    println!(
        "words whose reading got U+301C for U+FF5E: {}",
        report.readings_rewritten
    );
    println!(
        "ids of made-up words: unknown and kept-as-typed {}, digits {}, symbol {}",
        report.unknown_id, report.number_id, report.symbol_id
    );
}
