//! `soh-dict`: compiles the neutral text form of a dictionary into the file
//! that `soh_engine_new_with_dictionary` opens, and checks such files.
//!
//! Exit status: 0 on success, 1 when a file cannot be read or is not valid,
//! 2 for a wrong command line.
#![forbid(unsafe_code)]

mod from_mozc_cmd;
mod from_mozc_report;
mod mozc;
mod pattern;
mod sha256;
mod sudachi;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use soh_core::dict::compile::{compile, CompileError, Compiled, Source, SourceFile};
use soh_core::dict::FORMAT_VERSION;
use soh_core::{Dictionary, Image};

use from_mozc_cmd::run_from_mozc;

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
pub(crate) enum Failure {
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

pub(crate) fn read_text(path: &Path) -> Result<String, Failure> {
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
/// it atomically, and prints what it holds.
pub(crate) fn finish(compiled: Compiled, output: &Path) -> Result<(), Failure> {
    let stats = compiled.stats;
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).map_err(|error| {
        Failure::Invalid(format!("the compiled image does not open: {error:?}"))
    })?;
    dictionary
        .verify()
        .map_err(|error| Failure::Invalid(format!("the compiled image is not valid: {error:?}")))?;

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
