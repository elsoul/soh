//! CLI handler for `soh-dict from-mozc`.

use std::path::{Path, PathBuf};

use soh_core::dict::compile::build_with_heteronym_priors;
use soh_core::dict::ranking::RankingConfig;

use crate::from_mozc_report::{describe_mozc, print_mozc_report};
use crate::{finish, mozc, read_text, sha256, sudachi, Failure};

/// Reads one input of the Mozc conversion and records its name, size and hash.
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

fn parse_number<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, Failure> {
    value
        .parse::<T>()
        .map_err(|_| Failure::Usage(format!("{option} expects a valid number")))
}

pub(crate) fn run_from_mozc(arguments: &[String]) -> Result<(), Failure> {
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
        inputs.sudachi = Some(stream_all_sudachi_inputs(
            user_pos,
            &sudachi_csv_paths,
            &mut manifest,
        )?);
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
    print_mozc_report(&report);

    let compiled = build_with_heteronym_priors(parts, &heteronym_priors)
        .map_err(|error| Failure::Invalid(format!("the dictionary cannot be built: {error:?}")))?;
    finish(compiled, &output)
}

fn stream_all_sudachi_inputs(
    user_pos: String,
    sudachi_csv_paths: &[PathBuf],
    manifest: &mut String,
) -> Result<mozc::SudachiInputs, Failure> {
    let mut batches = Vec::with_capacity(sudachi_csv_paths.len());
    let mut single_kanji_standalone = std::collections::HashMap::new();
    let mut single_kanji_any = std::collections::HashMap::new();
    let mut lead_kanji_stats = sudachi::SudachiLeadKanjiStats::default();
    for path in sudachi_csv_paths {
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
    Ok(mozc::SudachiInputs {
        user_pos,
        batches,
        single_kanji_standalone,
        single_kanji_any,
        lead_kanji_stats,
    })
}
