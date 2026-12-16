//! `soh-dict`: compiles the neutral text form of a dictionary into the file
//! that `soh_engine_new_with_dictionary` opens, and checks such files.
//!
//! ```text
//! soh-dict compile --meta FILE --entries FILE [--entries FILE]...
//!                  --connection FILE --boundary FILE --output FILE
//! soh-dict from-mozc --source DIR --output FILE --label NAME
//!                  [--without-manual-words] [--without-symbols] [--without-emoji]
//!                  [--ranking-pairs FILE] [--ranking-preferences FILE]
//!                  [--rerank-n N] [--pair-bonus B] [--pref-bonus P]
//!                  [--pair-window W] [--no-rerank-decompose] [--no-guard-te-aux]
//!                  [--no-morphosyntax]
//! soh-dict verify FILE
//! soh-dict info FILE
//! ```
//!
//! `compile` reads the neutral text form described in
//! `soh_core::dict::compile`. `from-mozc` reads the Mozc OSS dictionary data
//! from a directory that holds the upstream tree (see `mozc.rs` for the
//! files) and names the result `NAME+<hash>`, where the hash covers the
//! input files and the rules of the conversion. The command prints counts,
//! file names, hashes and the label of the dictionary, never entries.
//! Problems in a source are reported by file, line and kind.
//!
//! Exit status: 0 on success, 1 when a file cannot be read or is not valid,
//! 2 for a wrong command line.
#![forbid(unsafe_code)]

mod mozc;
mod pattern;
mod sha256;
mod sudachi;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use soh_core::dict::compile::{
    build_with_heteronym_priors, compile, CompileError, Compiled, Source, SourceFile,
};
use soh_core::dict::ranking::RankingConfig;
use soh_core::dict::FORMAT_VERSION;
use soh_core::{Dictionary, Image};

const USAGE: &str = "usage:
  soh-dict compile --meta FILE --entries FILE [--entries FILE]... \\
                   --connection FILE --boundary FILE --output FILE
  soh-dict from-mozc --source DIR --output FILE --label NAME \\
                     [--without-manual-words] [--without-symbols] [--without-emoji] \\
                     [--extra-words FILE]... [--sudachi-csv FILE]... \\
                     [--ranking-pairs FILE] [--ranking-preferences FILE] \\
                     [--rerank-n N] [--pair-bonus B] [--pref-bonus P] \\
                     [--pair-window W] [--no-rerank-decompose] [--no-guard-te-aux] \\
                     [--no-morphosyntax]
  soh-dict verify FILE
  soh-dict info FILE";

/// Why a run failed, with the exit status that reports it.
enum Failure {
    Usage(String),
    Invalid(String),
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Usage(message)) => {
            eprintln!("error: {message}\n{USAGE}");
            ExitCode::from(2)
        }
        Err(Failure::Invalid(message)) => {
            eprintln!("error: {message}");
            ExitCode::from(1)
        }
    }
}

fn run(arguments: &[String]) -> Result<(), Failure> {
    let (command, rest) = arguments
        .split_first()
        .ok_or_else(|| Failure::Usage("no command".to_owned()))?;
    match command.as_str() {
        "compile" => run_compile(rest),
        "from-mozc" => run_from_mozc(rest),
        "verify" => {
            let dictionary = open(single_path(rest)?)?;
            dictionary.verify().map_err(|error| {
                Failure::Invalid(format!("the content is not valid: {error:?}"))
            })?;
            println!("ok: every record is valid");
            print_info(&dictionary);
            Ok(())
        }
        "info" => {
            print_info(&open(single_path(rest)?)?);
            Ok(())
        }
        other => Err(Failure::Usage(format!("unknown command `{other}`"))),
    }
}

fn single_path(arguments: &[String]) -> Result<&Path, Failure> {
    match arguments {
        [path] => Ok(Path::new(path)),
        _ => Err(Failure::Usage("expected exactly one file".to_owned())),
    }
}

fn read_text(path: &Path) -> Result<String, Failure> {
    std::fs::read_to_string(path)
        .map_err(|error| Failure::Invalid(format!("cannot read {}: {error}", path.display())))
}

fn open(path: &Path) -> Result<Dictionary, Failure> {
    let bytes = std::fs::read(path)
        .map_err(|error| Failure::Invalid(format!("cannot read {}: {error}", path.display())))?;
    Dictionary::from_image(Image::new(bytes)).map_err(|error| {
        Failure::Invalid(format!(
            "{} is not a dictionary of format version 1..={FORMAT_VERSION}: {error:?}",
            path.display()
        ))
    })
}

fn print_info(dictionary: &Dictionary) {
    println!("label: {}", dictionary.label());
    println!("format version: {}", dictionary.format_version());
    println!("entries: {}", dictionary.entry_count());
    println!("readings: {}", dictionary.reading_count());
    println!("surfaces: {}", dictionary.surface_count());
    println!("left ids: {}", dictionary.left_id_count());
    println!("right ids: {}", dictionary.right_id_count());
    println!("bytes: {}", dictionary.image_bytes().len());
    let specials = dictionary.specials();
    match specials.path_cost_margin {
        0 => println!("path cost margin: none"),
        margin => println!("path cost margin: {margin}"),
    }
    println!(
        "unknown kana word: cost {} + {} per character",
        specials.unknown_kana.cost, specials.unknown_kana_per_char
    );
    match specials.unknown_kana_max_chars {
        0 => println!("unknown kana word, longest: the core's limit"),
        limit => println!("unknown kana word, longest: {limit} characters"),
    }
    match dictionary.ranking_info() {
        None => println!("ranking: none"),
        Some(info) => {
            println!(
                "ranking: version {}, words {}, stems {}, pairs {}, max stem chars {}, pos_classes {}",
                info.version,
                info.word_count,
                info.stem_count,
                info.pair_count,
                info.max_stem_chars,
                info.pos_class_count,
            );
            println!(
                "ranking config: N={}, B={}, P={}, W={}, decompose={}, guard_te_aux={}, morphosyntax={}",
                info.config.rerank_n,
                info.config.pair_bonus,
                info.config.pref_bonus,
                info.config.window,
                info.config.decompose,
                info.config.guard_te_aux,
                info.config.morphosyntax,
            );
            if info.config.morphosyntax && info.pos_class_count > 0 {
                println!(
                    "morphosyntax weights: invalid_hojo={}, bos_func={}, dangling_garu={}, mid_shujoshi={}",
                    info.config.w_invalid_hojo,
                    info.config.w_bos_func,
                    info.config.w_dangling_garu,
                    info.config.w_mid_shujoshi,
                );
            }
        }
    }
}

#[derive(Default)]
struct CompileArguments {
    meta: Option<PathBuf>,
    entries: Vec<PathBuf>,
    connection: Option<PathBuf>,
    boundary: Option<PathBuf>,
    output: Option<PathBuf>,
}

fn parse_compile_arguments(arguments: &[String]) -> Result<CompileArguments, Failure> {
    let mut parsed = CompileArguments::default();
    let mut rest = arguments.iter();
    while let Some(option) = rest.next() {
        let value = rest
            .next()
            .ok_or_else(|| Failure::Usage(format!("{option} needs a file")))?;
        let value = PathBuf::from(value);
        let slot = match option.as_str() {
            "--entries" => {
                parsed.entries.push(value);
                continue;
            }
            "--meta" => &mut parsed.meta,
            "--connection" => &mut parsed.connection,
            "--boundary" => &mut parsed.boundary,
            "--output" => &mut parsed.output,
            other => return Err(Failure::Usage(format!("unknown option `{other}`"))),
        };
        if slot.replace(value).is_some() {
            return Err(Failure::Usage(format!("{option} was given twice")));
        }
    }
    Ok(parsed)
}

fn describe(error: CompileError, arguments: &CompileArguments) -> String {
    let file = match error.file {
        SourceFile::Meta => arguments.meta.as_deref(),
        SourceFile::Entries(index) => arguments.entries.get(index).map(PathBuf::as_path),
        SourceFile::Connection => arguments.connection.as_deref(),
        SourceFile::Boundary => arguments.boundary.as_deref(),
    };
    let file = file.map_or_else(|| "source".to_owned(), |path| path.display().to_string());
    if error.line == 0 {
        format!("{file}: {:?}", error.kind)
    } else {
        format!("{file}, line {}: {:?}", error.line, error.kind)
    }
}

fn run_compile(arguments: &[String]) -> Result<(), Failure> {
    let arguments = parse_compile_arguments(arguments)?;
    let missing = |name: &str| Failure::Usage(format!("{name} is required"));
    let meta_path = arguments.meta.as_deref().ok_or_else(|| missing("--meta"))?;
    let connection_path = arguments
        .connection
        .as_deref()
        .ok_or_else(|| missing("--connection"))?;
    let boundary_path = arguments
        .boundary
        .as_deref()
        .ok_or_else(|| missing("--boundary"))?;
    let output = arguments
        .output
        .as_deref()
        .ok_or_else(|| missing("--output"))?;
    if arguments.entries.is_empty() {
        return Err(missing("--entries"));
    }

    let meta = read_text(meta_path)?;
    let connection = read_text(connection_path)?;
    let boundary = read_text(boundary_path)?;
    let entries: Vec<String> = arguments
        .entries
        .iter()
        .map(|path| read_text(path))
        .collect::<Result<_, _>>()?;
    let entry_texts: Vec<&str> = entries.iter().map(String::as_str).collect();

    let compiled = compile(&Source {
        meta: &meta,
        entries: &entry_texts,
        connection: &connection,
        boundary: &boundary,
    })
    .map_err(|error| Failure::Invalid(describe(error, &arguments)))?;
    finish(compiled, output)
}

/// Checks a compiled image by opening it and verifying every record, writes
/// it, and prints what it holds.
fn finish(compiled: Compiled, output: &Path) -> Result<(), Failure> {
    let stats = compiled.stats;

    // Read back what was built before anything is written.
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).map_err(|error| {
        Failure::Invalid(format!("the compiled image does not open: {error:?}"))
    })?;
    dictionary
        .verify()
        .map_err(|error| Failure::Invalid(format!("the compiled image is not valid: {error:?}")))?;

    // Write next to the destination and rename, so that a file at the
    // destination is always a complete dictionary.
    let mut partial = output.as_os_str().to_owned();
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    std::fs::write(&partial, dictionary.image_bytes())
        .and_then(|()| std::fs::rename(&partial, output))
        .map_err(|error| {
            let _ = std::fs::remove_file(&partial);
            Failure::Invalid(format!("cannot write {}: {error}", output.display()))
        })?;

    println!("wrote {}", output.display());
    print_info(&dictionary);
    println!("merged duplicate entries: {}", stats.merged);
    Ok(())
}

/// Reads one input of the Mozc conversion and records its name, size and
/// hash.
fn read_input(source: &Path, relative: &str, manifest: &mut String) -> Result<String, Failure> {
    let path = source.join(relative);
    let text = read_text(&path)?;
    let digest = sha256::hex_digest(text.as_bytes());
    println!("input: {digest}  {relative} ({} bytes)", text.len());
    manifest.push_str(&format!("{digest}  {relative}\n"));
    Ok(text)
}

/// Reads one input outside the Mozc source tree (e.g. a ranking TSV) and
/// records its canonical role name, size and hash so the dictionary label is
/// reproducible regardless of the file's directory on disk.
fn read_external_input(path: &Path, role: &str, manifest: &mut String) -> Result<String, Failure> {
    let text = read_text(path)?;
    let digest = sha256::hex_digest(text.as_bytes());
    println!("input: {digest}  {role} ({} bytes)", text.len());
    manifest.push_str(&format!("{digest}  {role}\n"));
    Ok(text)
}

fn describe_mozc(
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

fn parse_number<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, Failure> {
    value
        .parse::<T>()
        .map_err(|_| Failure::Usage(format!("{option} expects a valid number")))
}

fn run_from_mozc(arguments: &[String]) -> Result<(), Failure> {
    let mut source: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut label: Option<String> = None;
    let mut with_manual = true;
    let mut with_symbols = true;
    let mut with_emoji = true;
    let mut extra_words_paths: Vec<PathBuf> = Vec::new();
    let mut sudachi_csv_paths: Vec<PathBuf> = Vec::new();
    let mut ranking_pairs: Option<PathBuf> = None;
    let mut ranking_prefs: Option<PathBuf> = None;
    let mut rerank_n: Option<u32> = None;
    let mut pair_bonus: Option<i32> = None;
    let mut pref_bonus: Option<i32> = None;
    let mut pair_window: Option<u16> = None;
    let mut decompose = true;
    let mut guard_te_aux = true;
    let mut morphosyntax = true;

    let mut rest = arguments.iter();
    while let Some(option) = rest.next() {
        match option.as_str() {
            "--without-manual-words" => {
                with_manual = false;
                continue;
            }
            "--without-symbols" => {
                with_symbols = false;
                continue;
            }
            "--without-emoji" => {
                with_emoji = false;
                continue;
            }
            "--no-rerank-decompose" => {
                decompose = false;
                continue;
            }
            "--no-guard-te-aux" => {
                guard_te_aux = false;
                continue;
            }
            "--no-morphosyntax" => {
                morphosyntax = false;
                continue;
            }
            _ => {}
        }
        let value = rest
            .next()
            .ok_or_else(|| Failure::Usage(format!("{option} needs a value")))?;
        let duplicate = match option.as_str() {
            "--source" => source.replace(PathBuf::from(value)).is_some(),
            "--output" => output.replace(PathBuf::from(value)).is_some(),
            "--label" => label.replace(value.clone()).is_some(),
            "--extra-words" => {
                extra_words_paths.push(PathBuf::from(value));
                false
            }
            "--sudachi-csv" => {
                sudachi_csv_paths.push(PathBuf::from(value));
                false
            }
            "--ranking-pairs" => ranking_pairs.replace(PathBuf::from(value)).is_some(),
            "--ranking-preferences" => ranking_prefs.replace(PathBuf::from(value)).is_some(),
            "--rerank-n" => rerank_n.replace(parse_number(option, value)?).is_some(),
            "--pair-bonus" => pair_bonus.replace(parse_number(option, value)?).is_some(),
            "--pref-bonus" => pref_bonus.replace(parse_number(option, value)?).is_some(),
            "--pair-window" => pair_window.replace(parse_number(option, value)?).is_some(),
            other => return Err(Failure::Usage(format!("unknown option `{other}`"))),
        };
        if duplicate {
            return Err(Failure::Usage(format!("{option} was given twice")));
        }
    }
    let missing = |name: &str| Failure::Usage(format!("{name} is required"));
    let source = source.ok_or_else(|| missing("--source"))?;
    let output = output.ok_or_else(|| missing("--output"))?;
    let label = label.ok_or_else(|| missing("--label"))?;

    // Every file that is read goes into the manifest, in the order read.
    let mut manifest = String::new();
    let mut inputs = mozc::Inputs {
        id_def: read_input(&source, mozc::ID_DEF, &mut manifest)?,
        connection: read_input(&source, mozc::CONNECTION, &mut manifest)?,
        ..mozc::Inputs::default()
    };
    for relative in mozc::DICTIONARY_FILES {
        inputs
            .dictionaries
            .push(read_input(&source, relative, &mut manifest)?);
    }
    inputs.filter = read_input(&source, mozc::FILTER, &mut manifest)?;
    inputs.aux = read_input(&source, mozc::AUX, &mut manifest)?;
    inputs.segmenter = read_input(&source, mozc::SEGMENTER, &mut manifest)?;
    inputs.boundary = read_input(&source, mozc::BOUNDARY, &mut manifest)?;
    let mut cached_user_pos: Option<String> = None;
    if with_manual {
        let user_pos = read_input(&source, mozc::USER_POS, &mut manifest)?;
        cached_user_pos = Some(user_pos.clone());
        let mut manual = mozc::ManualWords {
            user_pos,
            files: Vec::new(),
        };
        for relative in mozc::MANUAL_FILES {
            manual
                .files
                .push(read_input(&source, relative, &mut manifest)?);
        }
        inputs.manual = Some(manual);
    }
    if !extra_words_paths.is_empty() {
        let user_pos = match &cached_user_pos {
            Some(up) => up.clone(),
            None => {
                let up = read_input(&source, mozc::USER_POS, &mut manifest)?;
                cached_user_pos = Some(up.clone());
                up
            }
        };
        let mut files = Vec::with_capacity(extra_words_paths.len());
        for path in &extra_words_paths {
            files.push(read_external_input(path, "extra-words", &mut manifest)?);
        }
        inputs.extra_words = Some(mozc::ManualWords { user_pos, files });
    }
    if !sudachi_csv_paths.is_empty() {
        let user_pos = match cached_user_pos {
            Some(up) => up,
            None => read_input(&source, mozc::USER_POS, &mut manifest)?,
        };
        let mut batches = Vec::with_capacity(sudachi_csv_paths.len());
        let mut single_kanji_standalone = std::collections::HashMap::new();
        let mut single_kanji_any = std::collections::HashMap::new();
        let mut lead_kanji_stats = sudachi::SudachiLeadKanjiStats::default();
        for path in &sudachi_csv_paths {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("lex.csv");
            let role = format!("sudachi-{fname}");
            let tier = sudachi::SudachiTier::from_filename(fname);
            let file = std::fs::File::open(path).map_err(|error| {
                Failure::Invalid(format!("cannot read {}: {error}", path.display()))
            })?;
            let streamed = sudachi::stream_sudachi_csv(std::io::BufReader::new(file), &role, tier)
                .map_err(|error| {
                    Failure::Invalid(format!("cannot parse {}: {error}", path.display()))
                })?;
            println!(
                "input: {}  {} ({} bytes, {} rows)",
                streamed.sha256, streamed.role, streamed.bytes, streamed.rows_read
            );
            manifest.push_str(&format!("{}  {}\n", streamed.sha256, streamed.role));
            for (k, v) in streamed.single_kanji_standalone {
                single_kanji_standalone
                    .entry(k)
                    .and_modify(|prev: &mut i32| *prev = (*prev).min(v))
                    .or_insert(v);
            }
            for (k, v) in streamed.single_kanji_any {
                single_kanji_any
                    .entry(k)
                    .and_modify(|prev: &mut i32| *prev = (*prev).min(v))
                    .or_insert(v);
            }
            lead_kanji_stats.merge_from(streamed.lead_kanji_stats);
            batches.push(streamed.candidates);
        }
        inputs.sudachi = Some(mozc::SudachiInputs {
            user_pos,
            batches,
            single_kanji_standalone,
            single_kanji_any,
            lead_kanji_stats,
        });
    }
    if with_emoji {
        inputs.emoji = Some(read_input(&source, mozc::EMOJI_DATA, &mut manifest)?);
    }
    if with_symbols && source.join(mozc::SYMBOL_DATA).is_file() {
        inputs.symbols = Some(read_input(&source, mozc::SYMBOL_DATA, &mut manifest)?);
    }

    let ranking_config = if ranking_pairs.is_some() || ranking_prefs.is_some() || morphosyntax {
        let defaults = RankingConfig::default();
        let config = RankingConfig {
            rerank_n: rerank_n.unwrap_or(defaults.rerank_n),
            pair_bonus: pair_bonus.unwrap_or(defaults.pair_bonus),
            pref_bonus: pref_bonus.unwrap_or(defaults.pref_bonus),
            window: pair_window.unwrap_or(defaults.window),
            decompose,
            guard_te_aux,
            morphosyntax,
            w_invalid_hojo: if morphosyntax {
                defaults.w_invalid_hojo
            } else {
                0
            },
            w_bos_func: if morphosyntax { defaults.w_bos_func } else { 0 },
            w_dangling_garu: if morphosyntax {
                defaults.w_dangling_garu
            } else {
                0
            },
            w_mid_shujoshi: if morphosyntax {
                defaults.w_mid_shujoshi
            } else {
                0
            },
        };
        let pairs = match &ranking_pairs {
            Some(path) => Some(read_external_input(path, "ranking-pairs", &mut manifest)?),
            None => None,
        };
        let preferences = match &ranking_prefs {
            Some(path) => Some(read_external_input(
                path,
                "ranking-preferences",
                &mut manifest,
            )?),
            None => None,
        };
        inputs.ranking = Some(mozc::RankingInputs {
            config,
            pairs,
            preferences,
        });
        Some(config)
    } else {
        None
    };

    // The name says which files and which rules the dictionary came from:
    // the first 12 digits of the SHA-256 of the lines printed above (as
    // `<sha256>  <path>` each) followed by the rules of the conversion.
    let rules = mozc::own_rules_with_ranking(ranking_config);
    print!("{rules}");
    manifest.push_str(&rules);
    let digest = sha256::hex_digest(manifest.as_bytes());
    let label = format!("{label}+{}", digest.get(..12).unwrap_or(&digest));

    let (parts, heteronym_priors, report) =
        mozc::convert_with_priors(&inputs, &label).map_err(|error| {
            Failure::Invalid(describe_mozc(
                error,
                with_manual,
                &extra_words_paths,
                ranking_pairs.as_deref(),
                ranking_prefs.as_deref(),
            ))
        })?;
    drop(inputs);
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

    let compiled = build_with_heteronym_priors(parts, &heteronym_priors)
        .map_err(|error| Failure::Invalid(format!("the dictionary cannot be built: {error:?}")))?;
    finish(compiled, &output)
}
