//! `soh-dict from-mozc`, run as a program.
//!
//! The first tests use a made-up data set written here in the upstream
//! layout and formats; no third-party data is in the repository. The last
//! test converts the real data when it has been fetched to `downloads/dict/`
//! and is skipped otherwise. It takes a while in a debug build, so it is
//! marked `ignore`; run it with
//! `cargo test --release -p soh-dict -- --ignored`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use soh_core::{Dictionary, Engine, Image, Reading};

fn tool() -> Command {
    Command::new(env!("CARGO_BIN_EXE_soh-dict"))
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn scratch(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("soh-dict-{name}"));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).expect("the scratch directory can be created");
    directory
}

// Made-up data. The parts of speech are invented, apart from the names the
// converter looks for.
const ID_DEF: &str = "0 BOS/EOS,*,*,*,*,*,*\n\
    1 助詞,格助詞,*,*,*,*,が\n\
    2 助詞,格助詞,*,*,*,*,を\n\
    3 動詞,自立,*,*,*,基本形,*\n\
    4 名詞,サ変接続,*,*,*,*,*\n\
    5 名詞,一般,*,*,*,*,*\n\
    6 名詞,接尾,助数詞,*,*,*,*\n\
    7 名詞,数,アラビア数字,*,*,*,*\n\
    8 記号,一般,*,*,*,*,*\n";
const SEGMENTER: &str = "名詞,数 名詞,接尾,助数詞 true\n* ^助詞 false\n* * true\n";
const BOUNDARY: &str = "PREFIX 助詞 4000\nSUFFIX 名詞,一般 200\n";
const DICTIONARY_0: &str = "ねこ\t5\t5\t2000\t猫\n\
    ねこ\t5\t5\t4000\t寝子\n\
    が\t1\t1\t100\tが\n\
    を\t2\t2\t100\tを\n\
    みる\t3\t3\t1500\t見る\n";
const DICTIONARY_5: &str = "にん\t6\t6\t1200\t人\nいぬ\t5\t5\t2600\t犬\n";
const FILTER: &str = "# reading\tsurface\nねこ\t寝.*\n";
const AUX: &str = "# reading\tsurface\tbase reading\tbase surface\toffset\n\
    にゃんこ\tにゃんこ\tねこ\t猫\t-5\n";
const USER_POS: &str = "名詞\tNOUN\t*\t名詞,一般,*,*,*,*\t2500\n";
const WORDS: &str = "# reading\tsurface\tpos\nとり\t鳥\t名詞\n";
const EMOJI: &str = "# codepoint\tsurface\treadings\n\
    23 FE0F 20E3\t#️⃣\t# 0 Cまーく しゃーぷ\n\
    1F408 200D 2B1B\t🐈\u{200D}⬛\tねこ\n\
    1F431\t🐱\tねこ\n";

/// Writes the made-up data set in the layout of the upstream tree.
fn write_source(root: &Path) {
    let oss = root.join("src/data/dictionary_oss");
    let rules = root.join("src/data/rules");
    let manual = root.join("src/data/dictionary_manual");
    let emoji = root.join("src/data/emoji");
    for directory in [&oss, &rules, &manual, &emoji] {
        std::fs::create_dir_all(directory).unwrap();
    }
    let mut connection = String::from("9\n");
    for right in 0..9 {
        for left in 0..9 {
            let cost = match (right, left) {
                (5, 1 | 2) => 0,
                (1 | 2, 3) => 100,
                (7, 6) => 50,
                _ => 1000,
            };
            connection.push_str(&format!("{cost}\n"));
        }
    }
    let write = |path: PathBuf, text: &str| std::fs::write(path, text).unwrap();
    write(oss.join("id.def"), ID_DEF);
    write(oss.join("connection_single_column.txt"), &connection);
    for index in 0..10 {
        let text = match index {
            0 => DICTIONARY_0,
            5 => DICTIONARY_5,
            _ => "",
        };
        write(oss.join(format!("dictionary0{index}.txt")), text);
    }
    write(oss.join("dictionary_filter.tsv"), FILTER);
    write(oss.join("aux_dictionary.tsv"), AUX);
    write(rules.join("segmenter.def"), SEGMENTER);
    write(rules.join("boundary.def"), BOUNDARY);
    write(rules.join("user_pos.def"), USER_POS);
    write(manual.join("places.tsv"), "# reading\tsurface\tpos\n");
    write(manual.join("words.tsv"), WORDS);
    write(emoji.join("emoji_data.tsv"), EMOJI);
}

fn from_mozc(source: &Path, output: &Path, label: &str, extra: &[&str]) -> Output {
    tool()
        .arg("from-mozc")
        .arg("--source")
        .arg(source)
        .arg("--output")
        .arg(output)
        .arg("--label")
        .arg(label)
        .args(extra)
        .output()
        .expect("the command runs")
}

fn label_of(report: &str) -> String {
    report
        .lines()
        .find_map(|line| line.strip_prefix("label: "))
        .expect("the report names the dictionary")
        .to_owned()
}

fn shown(engine: &Engine, text: &str) -> String {
    let reading = Reading::untyped(text);
    let segments = engine.convert(&reading, 0..reading.len());
    let texts: Vec<&str> = segments
        .iter()
        .map(|segment| segment.candidates[0].surface.as_str())
        .collect();
    texts.join("｜")
}

#[test]
fn a_tree_in_the_upstream_layout_becomes_a_dictionary() {
    let directory = scratch("from-mozc");
    let source = directory.join("mozc");
    write_source(&source);
    let file = directory.join("made-up.sohdict");
    let output = from_mozc(&source, &file, "made-up@test", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let report = stdout(&output);

    // Every file that was read is listed with its hash, in the order read.
    let inputs: Vec<&str> = report
        .lines()
        .filter_map(|line| line.strip_prefix("input: "))
        .collect();
    assert_eq!(inputs.len(), 20, "{report}");
    assert!(inputs[0].contains("src/data/dictionary_oss/id.def"));
    assert!(inputs[18].contains("src/data/dictionary_manual/words.tsv"));
    assert!(inputs[19].contains("src/data/emoji/emoji_data.tsv"));
    // SHA-256 of an empty file, for one of the empty dictionary files.
    assert!(report.contains(
        "input: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  \
         src/data/dictionary_oss/dictionary01.txt (0 bytes)"
    ));
    assert!(
        report.contains("left out by dictionary_filter.tsv: 1"),
        "{report}"
    );
    assert!(
        report.contains("added from aux_dictionary.tsv: 1"),
        "{report}"
    );
    assert!(
        report.contains("added from dictionary_manual: 1"),
        "{report}"
    );
    assert!(report.contains("added from emoji_data.tsv: 3"), "{report}");
    assert!(
        report.contains("emoji readings skipped by filter: 3"),
        "{report}"
    );
    assert!(report.contains("soh from-mozc rules"), "{report}");
    assert!(
        report.contains("words whose reading got U+301C for U+FF5E: 0"),
        "{report}"
    );
    assert!(
        report.contains("unknown kana word: cost 3500 + 2300 per character"),
        "{report}"
    );
    assert!(
        report.contains("unknown kana word, longest: 6 characters"),
        "{report}"
    );
    // The made-up words and emoji entries must not be echoed.
    assert!(
        !report.contains("寝子")
            && !report.contains("にゃんこ")
            && !report.contains("🐱")
            && !report.contains("しゃーぷ")
    );

    // The name is the given one, a plus sign and 12 hexadecimal digits.
    let label = label_of(&report);
    let (name, hash) = label.split_once('+').unwrap();
    assert_eq!(name, "made-up@test");
    assert_eq!(hash.len(), 12);
    assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));

    let dictionary = Dictionary::from_image(Image::new(std::fs::read(&file).unwrap())).unwrap();
    assert_eq!(dictionary.label(), label);
    assert_eq!(dictionary.verify(), Ok(()));
    assert_eq!(dictionary.entry_count(), 11);
    let engine = Engine::with_dictionary(dictionary);
    assert_eq!(shown(&engine, "ねこがいぬをみる"), "猫が｜犬を｜見る");
    assert_eq!(shown(&engine, "3にん"), "3人");
    assert_eq!(shown(&engine, "とり"), "鳥");
    // Normal word leads; non-ZWJ emoji precedes ZWJ emoji in exact-reading candidates.
    let reading = Reading::untyped("ねこ");
    let one = engine.convert_as_one(&reading, 0..reading.len());
    let surfaces: Vec<&str> = one.candidates.iter().map(|c| c.surface.as_str()).collect();
    assert_eq!(surfaces[0], "猫");
    let cat_pos = surfaces.iter().position(|&s| s == "🐱").unwrap();
    let zwj_pos = surfaces.iter().position(|&s| s == "🐈\u{200D}⬛").unwrap();
    assert!(cat_pos < zwj_pos, "{surfaces:?}");
    // ASCII/symbol emoji readings are filtered out.
    let reading = Reading::untyped("#");
    let one = engine.convert_as_one(&reading, 0..reading.len());
    assert!(one.candidates.iter().all(|c| c.surface != "#️⃣"));

    // The same input gives the same file and the same name.
    let again = directory.join("again.sohdict");
    let second = from_mozc(&source, &again, "made-up@test", &[]);
    assert_eq!(label_of(&stdout(&second)), label);
    assert_eq!(
        std::fs::read(&again).unwrap(),
        std::fs::read(&file).unwrap()
    );
}

#[test]
fn the_name_changes_with_the_input_and_with_what_is_read() {
    let directory = scratch("from-mozc-label");
    let source = directory.join("mozc");
    write_source(&source);
    let file = directory.join("d.sohdict");
    let base = label_of(&stdout(&from_mozc(&source, &file, "x", &[])));

    // Leaving the manual words out reads three files fewer.
    let output = from_mozc(&source, &file, "x", &["--without-manual-words"]);
    assert!(output.status.success());
    let report = stdout(&output);
    assert_eq!(
        report.lines().filter(|l| l.starts_with("input: ")).count(),
        17
    );
    assert!(report.contains("added from dictionary_manual: 0"));
    assert!(report.contains("added from emoji_data.tsv: 3"));
    let without_manual = label_of(&report);
    assert_ne!(without_manual, base);
    let dictionary = Dictionary::from_image(Image::new(std::fs::read(&file).unwrap())).unwrap();
    assert_eq!(dictionary.entry_count(), 10);

    // Leaving emoji out reads one file fewer and omits emoji candidates.
    let output = from_mozc(&source, &file, "x", &["--without-emoji"]);
    assert!(output.status.success());
    let report = stdout(&output);
    assert_eq!(
        report.lines().filter(|l| l.starts_with("input: ")).count(),
        19
    );
    assert!(!report.contains("src/data/emoji/emoji_data.tsv"));
    assert!(report.contains("added from emoji_data.tsv: 0"));
    assert!(report.contains("emoji readings skipped by filter: 0"));
    let without_emoji = label_of(&report);
    assert_ne!(without_emoji, base);
    assert_ne!(without_emoji, without_manual);
    let dictionary = Dictionary::from_image(Image::new(std::fs::read(&file).unwrap())).unwrap();
    assert_eq!(dictionary.entry_count(), 8);
    let engine = Engine::with_dictionary(dictionary);
    let reading = Reading::untyped("ねこ");
    let one = engine.convert_as_one(&reading, 0..reading.len());
    assert!(one.candidates.iter().all(|c| c.surface != "🐱"));

    // One changed cost in one file.
    let changed = source.join("src/data/dictionary_oss/dictionary05.txt");
    std::fs::write(&changed, DICTIONARY_5.replace("2600", "2601")).unwrap();
    assert_ne!(
        label_of(&stdout(&from_mozc(&source, &file, "x", &[]))),
        base
    );
}

#[test]
fn problems_in_the_tree_are_reported_and_nothing_is_written() {
    let directory = scratch("from-mozc-errors");
    let source = directory.join("mozc");
    write_source(&source);
    let file = directory.join("d.sohdict");

    // A rule this converter cannot read: the file, the line and the kind.
    let segmenter = source.join("src/data/rules/segmenter.def");
    std::fs::write(&segmenter, format!("{SEGMENTER}* 動詞{{2}} true\n")).unwrap();
    let output = from_mozc(&source, &file, "x", &[]);
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(
        message.contains("src/data/rules/segmenter.def, line 4: BadPattern"),
        "{message}"
    );
    assert!(!file.exists());
    std::fs::write(&segmenter, SEGMENTER).unwrap();

    // A missing file.
    std::fs::remove_file(source.join("src/data/dictionary_oss/dictionary07.txt")).unwrap();
    let output = from_mozc(&source, &file, "x", &[]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("dictionary07.txt"));
    assert!(!file.exists());
    std::fs::write(source.join("src/data/dictionary_oss/dictionary07.txt"), "").unwrap();

    // A malformed emoji file: file, line and kind; nothing written.
    let emoji = source.join("src/data/emoji/emoji_data.tsv");
    std::fs::write(&emoji, format!("{EMOJI}1F525\t🔥\n")).unwrap();
    let output = from_mozc(&source, &file, "x", &[]);
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(
        message.contains("src/data/emoji/emoji_data.tsv, line 5: FieldCount"),
        "{message}"
    );
    assert!(!file.exists());

    // A missing emoji file fails by default, but succeeds with --without-emoji.
    std::fs::remove_file(&emoji).unwrap();
    let output = from_mozc(&source, &file, "x", &[]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("emoji_data.tsv"));
    assert!(!file.exists());
    let output = from_mozc(&source, &file, "x", &["--without-emoji"]);
    assert!(output.status.success(), "{}", stderr(&output));
    std::fs::remove_file(&file).unwrap();
    std::fs::write(&emoji, EMOJI).unwrap();

    // Wrong command lines.
    for arguments in [
        vec!["from-mozc"],
        vec!["from-mozc", "--source", "a", "--output", "b"],
        vec![
            "from-mozc",
            "--source",
            "a",
            "--source",
            "b",
            "--output",
            "c",
            "--label",
            "d",
        ],
        vec!["from-mozc", "--colour", "red"],
        vec!["from-mozc", "--label"],
    ] {
        let output = tool().args(&arguments).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{arguments:?}");
    }
    // A label that the format cannot hold.
    let long = "x".repeat(200);
    let output = from_mozc(&source, &file, &long, &[]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("BadLabel"), "{}", stderr(&output));
}

#[test]
fn ranking_options_compile_verify_info_determinism_and_errors() {
    let directory = scratch("from-mozc-ranking");
    let source = directory.join("mozc");
    write_source(&source);
    // Add a slightly more expensive homophone 観る (1800 vs 見る 1500) so a
    // synthetic pair rule can flip the rank-1 conversion.
    let dict0 = source.join("src/data/dictionary_oss/dictionary00.txt");
    std::fs::write(&dict0, format!("{DICTIONARY_0}みる\t3\t3\t1800\t観る\n")).unwrap();

    let pairs_path = directory.join("pairs.tsv");
    let prefs_path = directory.join("prefs.tsv");
    let pairs_text = "# synthetic pairs\n\
                      # second comment line\n\
                      target_surface\ttarget_reading\tcue_surface\tcue_reading\tposition\tweight\tgroup\n\
                      観る\tみる\t犬\tいぬ\tbefore\t1\tsynthetic\n";
    let prefs_text = "# synthetic preferences\n\
                      # second comment line\n\
                      surface\treading\tweight\tnote\n\
                      猫\tねこ\t1\tsynthetic\n";
    std::fs::write(&pairs_path, pairs_text).unwrap();
    std::fs::write(&prefs_path, prefs_text).unwrap();

    // Baseline without ranking TSVs and with --no-morphosyntax: format v2, ranking: none, 見る leads.
    let unranked_file = directory.join("unranked.sohdict");
    let output = from_mozc(&source, &unranked_file, "rank@test", &["--no-morphosyntax"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let unranked_report = stdout(&output);
    assert!(
        unranked_report.contains("format version: 2"),
        "{unranked_report}"
    );
    assert!(
        unranked_report.contains("ranking: none"),
        "{unranked_report}"
    );
    let unranked_label = label_of(&unranked_report);
    let unranked_dict =
        Dictionary::from_image(Image::new(std::fs::read(&unranked_file).unwrap())).unwrap();
    assert!(!unranked_dict.has_ranking());
    assert_eq!(
        shown(&Engine::with_dictionary(unranked_dict), "ねこがいぬをみる"),
        "猫が｜犬を｜見る"
    );

    // Default without ranking TSVs emits ranking v2 with morphosyntax pos_classes enabled.
    let morph_only_file = directory.join("morph-only.sohdict");
    let morph_only_out = from_mozc(&source, &morph_only_file, "rank@test", &[]);
    assert!(
        morph_only_out.status.success(),
        "{}",
        stderr(&morph_only_out)
    );
    let morph_only_report = stdout(&morph_only_out);
    assert!(
        morph_only_report.contains(
            "ranking: version 2, words 0, stems 0, pairs 0, max stem chars 0, pos_classes 9"
        ),
        "{morph_only_report}"
    );
    assert!(
        morph_only_report.contains("morphosyntax=true"),
        "{morph_only_report}"
    );
    assert_ne!(label_of(&morph_only_report), unranked_label);

    // With ranking TSVs: PairRanker activates automatically (v2 with morphosyntax) and chooses 観る.
    let ranked_file = directory.join("ranked.sohdict");
    let pairs_arg = pairs_path.to_str().unwrap();
    let prefs_arg = prefs_path.to_str().unwrap();
    let output = from_mozc(
        &source,
        &ranked_file,
        "rank@test",
        &[
            "--ranking-pairs",
            pairs_arg,
            "--ranking-preferences",
            prefs_arg,
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let report = stdout(&output);
    assert!(report.contains("soh from-mozc rules 15"), "{report}");
    assert!(report.contains("ranking-pairs"), "{report}");
    assert!(report.contains("ranking-preferences"), "{report}");
    assert!(report.contains("ranking pairs read: 1"), "{report}");
    assert!(report.contains("ranking preferences read: 1"), "{report}");
    assert!(report.contains("morphosyntax pos classes: 9"), "{report}");
    assert!(
        !report.contains("観る") && !report.contains("synthetic"),
        "{report}"
    );
    let ranked_label = label_of(&report);
    assert_ne!(ranked_label, unranked_label);

    // `verify` and `info` report v2 and the compiled ranking + morphosyntax summary.
    let verified = tool().arg("verify").arg(&ranked_file).output().unwrap();
    assert!(verified.status.success(), "{}", stderr(&verified));
    let info = tool().arg("info").arg(&ranked_file).output().unwrap();
    assert!(info.status.success(), "{}", stderr(&info));
    let info_text = stdout(&info);
    assert!(info_text.contains("format version: 2"), "{info_text}");
    assert!(
        info_text.contains(
            "ranking: version 2, words 3, stems 3, pairs 1, max stem chars 1, pos_classes 9"
        ),
        "{info_text}"
    );
    assert!(
        info_text.contains(
            "ranking config: N=30, B=800, P=50, W=3, decompose=true, guard_te_aux=true, morphosyntax=true"
        ),
        "{info_text}"
    );
    assert!(
        info_text.contains(
            "morphosyntax weights: invalid_hojo=1200, bos_func=800, dangling_garu=1200, mid_shujoshi=800"
        ),
        "{info_text}"
    );

    // Ablation: --no-morphosyntax with ranking TSVs emits v1 ranking section and distinct label.
    let v1_ranked_file = directory.join("v1-ranked.sohdict");
    let v1_out = from_mozc(
        &source,
        &v1_ranked_file,
        "rank@test",
        &[
            "--ranking-pairs",
            pairs_arg,
            "--ranking-preferences",
            prefs_arg,
            "--no-morphosyntax",
        ],
    );
    assert!(v1_out.status.success(), "{}", stderr(&v1_out));
    let v1_report = stdout(&v1_out);
    assert_ne!(label_of(&v1_report), ranked_label);
    assert!(
        v1_report.contains(
            "ranking: version 1, words 3, stems 3, pairs 1, max stem chars 1, pos_classes 0"
        ),
        "{v1_report}"
    );
    assert!(v1_report.contains("morphosyntax=false"), "{v1_report}");
    let v1_dict =
        Dictionary::from_image(Image::new(std::fs::read(&v1_ranked_file).unwrap())).unwrap();
    assert_eq!(v1_dict.verify(), Ok(()));
    assert_eq!(v1_dict.ranking_info().unwrap().version, 1);

    let ranked_dict =
        Dictionary::from_image(Image::new(std::fs::read(&ranked_file).unwrap())).unwrap();
    assert!(ranked_dict.has_ranking());
    assert_eq!(ranked_dict.verify(), Ok(()));
    assert_eq!(
        shown(&Engine::with_dictionary(ranked_dict), "ねこがいぬをみる"),
        "猫が｜犬を｜観る"
    );

    // Deterministic across different ranking file paths with identical content.
    let alt_dir = directory.join("elsewhere");
    std::fs::create_dir_all(&alt_dir).unwrap();
    let alt_pairs = alt_dir.join("other-pairs.tsv");
    let alt_prefs = alt_dir.join("other-prefs.tsv");
    std::fs::write(&alt_pairs, pairs_text).unwrap();
    std::fs::write(&alt_prefs, prefs_text).unwrap();
    let again_file = directory.join("again.sohdict");
    let again = from_mozc(
        &source,
        &again_file,
        "rank@test",
        &[
            "--ranking-pairs",
            alt_pairs.to_str().unwrap(),
            "--ranking-preferences",
            alt_prefs.to_str().unwrap(),
        ],
    );
    assert!(again.status.success(), "{}", stderr(&again));
    assert_eq!(label_of(&stdout(&again)), ranked_label);
    assert_eq!(
        std::fs::read(&again_file).unwrap(),
        std::fs::read(&ranked_file).unwrap()
    );

    // Custom parameters change the label hash and take effect in PairRanker.
    let tuned_file = directory.join("tuned.sohdict");
    let tuned = from_mozc(
        &source,
        &tuned_file,
        "rank@test",
        &[
            "--ranking-pairs",
            pairs_arg,
            "--rerank-n",
            "16",
            "--pair-bonus",
            "100",
            "--pref-bonus",
            "25",
            "--pair-window",
            "2",
            "--no-rerank-decompose",
            "--no-guard-te-aux",
        ],
    );
    assert!(tuned.status.success(), "{}", stderr(&tuned));
    let tuned_report = stdout(&tuned);
    assert_ne!(label_of(&tuned_report), ranked_label);
    assert!(
        tuned_report.contains(
            "ranking config: N=16, B=100, P=25, W=2, decompose=false, guard_te_aux=false"
        ),
        "{tuned_report}"
    );
    let tuned_dict =
        Dictionary::from_image(Image::new(std::fs::read(&tuned_file).unwrap())).unwrap();
    // With B=100 (< 300 cost gap), 見る remains #1.
    assert_eq!(
        shown(&Engine::with_dictionary(tuned_dict), "ねこがいぬをみる"),
        "猫が｜犬を｜見る"
    );

    // Malformed pairs TSV reports file, line and kind without echoing line text.
    let bad_pairs = directory.join("bad-pairs.tsv");
    std::fs::write(
        &bad_pairs,
        "# header\n\nSOH-MARKER-TEXT\tみる\t犬\tいぬ\tinvalid\t1\n",
    )
    .unwrap();
    let bad_out = directory.join("should-not-exist.sohdict");
    let output = from_mozc(
        &source,
        &bad_out,
        "rank@test",
        &["--ranking-pairs", bad_pairs.to_str().unwrap()],
    );
    assert_eq!(output.status.code(), Some(1));
    let err = stderr(&output);
    assert!(err.contains("bad-pairs.tsv, line 3: BadKeyword"), "{err}");
    assert!(!err.contains("SOH-MARKER-TEXT"), "{err}");
    assert!(!stdout(&output).contains("SOH-MARKER-TEXT"));
    assert!(!bad_out.exists());

    // Malformed preferences TSV reports file, line and kind.
    let bad_prefs = directory.join("bad-prefs.tsv");
    std::fs::write(&bad_prefs, "# header\n猫\tねこ\t4\n").unwrap();
    let output = from_mozc(
        &source,
        &bad_out,
        "rank@test",
        &["--ranking-preferences", bad_prefs.to_str().unwrap()],
    );
    assert_eq!(output.status.code(), Some(1));
    let err = stderr(&output);
    assert!(err.contains("bad-prefs.tsv, line 2: BadNumber"), "{err}");
    assert!(!bad_out.exists());

    // Bad numeric option values exit with usage status 2.
    for extra in [vec!["--rerank-n", "abc"], vec!["--pair-window", "-1"]] {
        let output = from_mozc(&source, &bad_out, "rank@test", &extra);
        assert_eq!(output.status.code(), Some(2), "{extra:?}");
    }
}

#[test]
fn machi_suffix_cost_offset_prefers_wait_after_sahen_without_harming_standalone_street() {
    let directory = scratch("machi-suffix-offset");
    let source = directory.join("mozc");
    write_source(&source);

    // Extend minimal fixture with POS 6 = `名詞,接尾,一般,*,*,*,*` in strict
    // lexicographic order, using upstream-like connection + boundary.def gaps:
    //   BOS(0)->街(5)=5115 vs BOS(0)->待ち(6)=7409 (standalone prefers 街)
    //   サ変(4)->街(5)+EOS=5283 vs サ変(4)->待ち(6)+EOS=5686 (+403 before -700 offset)
    let oss = source.join("src/data/dictionary_oss");
    let rules = source.join("src/data/rules");
    std::fs::write(
        rules.join("boundary.def"),
        "PREFIX 助詞 4000\nPREFIX 名詞,接尾,一般, 1000\nSUFFIX 名詞,接尾,一般 700\nSUFFIX 名詞,一般 300\n",
    )
    .unwrap();
    let id_def = "\
0 BOS/EOS,*,*,*,*,*,*\n\
1 助詞,格助詞,*,*,*,*,が\n\
2 助詞,格助詞,*,*,*,*,を\n\
3 動詞,自立,*,*,*,基本形,*\n\
4 名詞,サ変接続,*,*,*,*,*\n\
5 名詞,一般,*,*,*,*,*\n\
6 名詞,接尾,一般,*,*,*,*\n\
7 名詞,接尾,助数詞,*,*,*,*\n\
8 名詞,数,アラビア数字,*,*,*,*\n\
9 記号,一般,*,*,*,*,*\n";
    std::fs::write(oss.join("id.def"), id_def).unwrap();
    let mut connection = String::from("10\n");
    for right in 0..10 {
        for left in 0..10 {
            let cost = match (right, left) {
                (0, 5) => 1067,
                (0, 6) => 2212,
                (4, 5) => 1235,
                (4, 6) => 1489,
                (5, 0) | (6, 0) => 0,
                _ => 1000,
            };
            connection.push_str(&format!("{cost}\n"));
        }
    }
    std::fs::write(oss.join("connection_single_column.txt"), connection).unwrap();
    let dict0 = format!(
        "{DICTIONARY_0}\
        あくてぃべーしょん\t4\t4\t5734\tアクティベーション\n\
        まち\t5\t5\t3748\t街\n\
        まち\t6\t6\t3497\t待ち\n"
    );
    std::fs::write(oss.join("dictionary00.txt"), dict0).unwrap();
    std::fs::write(
        oss.join("dictionary05.txt"),
        "にん\t7\t7\t1200\t人\nいぬ\t5\t5\t2600\t犬\n",
    )
    .unwrap();

    let out = directory.join("machi.sohdict");
    let output = from_mozc(&source, &out, "machi@test", &[]);
    assert!(output.status.success(), "{}", stderr(&output));

    let dict = Dictionary::from_image(Image::new(std::fs::read(&out).unwrap())).unwrap();
    let engine = Engine::with_dictionary(dict);

    // Compound after sahen noun resolves to `待ち` instead of `街`.
    assert_eq!(
        shown(&engine, "あくてぃべーしょんまち").replace('｜', ""),
        "アクティベーション待ち"
    );
    // Standalone `まち` keeps `街` ahead of suffix `待ち`.
    assert_eq!(shown(&engine, "まち"), "街");
}

#[test]
fn sudachi_csv_imports_collision_safe_tier1_and_tier2_and_hashes_into_label() {
    let directory = scratch("sudachi-csv");
    let source = directory.join("mozc");
    write_source(&source);

    let oss = source.join("src/data/dictionary_oss");
    let dict0 = format!(
        "{DICTIONARY_0}\
        えすでぃーじーず\t5\t5\t5000\tエスディージーズ\n"
    );
    std::fs::write(oss.join("dictionary00.txt"), dict0).unwrap();

    let base_out = directory.join("base.sohdict");
    let base_run = from_mozc(&source, &base_out, "sudachi@test", &[]);
    assert!(base_run.status.success(), "{}", stderr(&base_run));
    let base_label = label_of(&stdout(&base_run));

    // Synthetic 19-column Sudachi CSV testing:
    // 1. Tier-1 OOV reading (`えーあいすいろん -> AI推論`) -> admitted.
    // 2. Tier-2 kana-only Mozc reading (`えすでぃーじーず -> SDGs`) -> admitted behind kana.
    // 3. Homophone collision (`ねこ -> 根子`, `ねこ -> 猫` exists) -> rejected.
    // 4. Existing surface collision (`みけねこ -> 猫`, `猫` surface exists) -> rejected.
    // 5. Redundant 2-part Mozc concatenation (`ねこいぬ -> 猫犬`) -> rejected.
    let sudachi_csv = directory.join("core_lex.csv");
    let csv_text = "\
ai推論,4786,4786,6200,AI推論,名詞,普通名詞,一般,*,*,*,エーアイスイロン,AI推論,*,A,*,*,*,*\n\
sdgs,4786,4786,5800,SDGs,名詞,普通名詞,一般,*,*,*,エスディージーズ,SDGs,*,A,*,*,*,*\n\
根子,4786,4786,5200,根子,名詞,普通名詞,一般,*,*,*,ネコ,根子,*,A,*,*,*,*\n\
猫,4786,4786,5200,猫,名詞,普通名詞,一般,*,*,*,ミケネコ,猫,*,A,*,*,*,*\n\
猫犬,4786,4786,5200,猫犬,名詞,普通名詞,一般,*,*,*,ネコイヌ,猫犬,*,A,*,*,*,*\n";
    std::fs::write(&sudachi_csv, csv_text).unwrap();

    let sudachi_out = directory.join("with-sudachi.sohdict");
    let sudachi_run = from_mozc(
        &source,
        &sudachi_out,
        "sudachi@test",
        &["--sudachi-csv", sudachi_csv.to_str().unwrap()],
    );
    assert!(sudachi_run.status.success(), "{}", stderr(&sudachi_run));
    let report = stdout(&sudachi_run);
    assert!(report.contains("sudachi-core_lex.csv"), "{report}");
    assert!(report.contains("added from sudachi: 2"), "{report}");
    assert!(
        !report.contains("AI推論") && !report.contains("根子"),
        "{report}"
    );
    assert_ne!(label_of(&report), base_label);

    let dict = Dictionary::from_image(Image::new(std::fs::read(&sudachi_out).unwrap())).unwrap();
    assert_eq!(dict.verify(), Ok(()));
    let engine = Engine::with_dictionary(dict);

    // Tier-1 OOV reading converts directly to `AI推論`.
    assert_eq!(shown(&engine, "えーあいすいろん"), "AI推論");

    // Tier-2 kana-only reading keeps `エスディージーズ` at rank 1 without context
    // while offering `SDGs` as a single-word candidate.
    let sdgs_reading = Reading::untyped("えすでぃーじーず");
    let sdgs_one = engine.convert_as_one(&sdgs_reading, 0..sdgs_reading.len());
    assert_eq!(sdgs_one.candidates[0].surface, "エスディージーズ");
    assert!(sdgs_one.candidates.iter().any(|c| c.surface == "SDGs"));

    // Rejected collisions stay absent.
    let neko_reading = Reading::untyped("ねこ");
    let neko_one = engine.convert_as_one(&neko_reading, 0..neko_reading.len());
    assert!(!neko_one.candidates.iter().any(|c| c.surface == "根子"));

    let mike_reading = Reading::untyped("みけねこ");
    let mike_one = engine.convert_as_one(&mike_reading, 0..mike_reading.len());
    assert!(!mike_one.candidates.iter().any(|c| c.surface == "猫"));

    // `ねこいぬ` splits cleanly into `猫｜犬` rather than fusing as a single Sudachi word `猫犬`.
    assert_eq!(shown(&engine, "ねこいぬ"), "猫｜犬");
}

/// Where the fetch script of the comparison tooling puts the upstream tree.
fn fetched_data() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../downloads/dict/mozc");
    root.join("src/data/dictionary_oss/id.def")
        .exists()
        .then_some(root)
}

#[test]
#[ignore = "converts the fetched Mozc data; slow in a debug build"]
fn the_fetched_data_converts_and_the_result_is_usable() {
    let Some(source) = fetched_data() else {
        println!("skipped: downloads/dict/mozc is not there");
        return;
    };
    let directory = scratch("from-mozc-fetched");
    let file = directory.join("system.sohdict");
    let output = from_mozc(&source, &file, "mozc-oss@test", &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let report = stdout(&output);
    println!("{report}");

    let dictionary = Dictionary::from_image(Image::new(std::fs::read(&file).unwrap())).unwrap();
    assert_eq!(dictionary.verify(), Ok(()));
    assert!(dictionary.entry_count() > 1_000_000);
    assert!(dictionary.label().starts_with("mozc-oss@test+"));
    assert_eq!(dictionary.left_id_count(), dictionary.right_id_count());

    // What must hold whatever the data ranks first: the reading is covered,
    // every segment offers its reading, typed digits lead in half width,
    // and a counter joins the digits before it.
    let engine = Engine::with_dictionary(dictionary);
    for text in [
        "きょうはいしゃにいく",
        "こうするひつようがある",
        "わたしのなまえはなかのです",
        "へにょ",
        "3にん",
        "2026ねん11がつ29にち",
        "Macをつかう。",
    ] {
        let reading = Reading::untyped(text);
        let segments = engine.convert(&reading, 0..reading.len());
        let mut next = 0;
        for segment in &segments {
            assert_eq!(segment.range.start, next, "{text}");
            next = segment.range.end;
            let part = reading.slice(segment.range.clone());
            assert!(
                segment.candidates.iter().any(|c| c.surface == part),
                "{text}: the segment {part} offers its reading"
            );
        }
        assert_eq!(next, reading.len(), "{text}");
    }
    let reading = Reading::untyped("3にん");
    let segments = engine.convert(&reading, 0..reading.len());
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].candidates[0].surface, "3人");
    let texts: Vec<&str> = segments[0]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    for form in ["３人", "三人", "3にん"] {
        assert!(texts.contains(&form), "{form} in {texts:?}");
    }
    // Unknown kana words stay intact instead of turning into fragments,
    // without absorbing neighbouring particles.
    assert_eq!(shown(&engine, "へにょ"), "へにょ");
    assert_eq!(shown(&engine, "これはへにょです"), "これは｜へにょです");
    assert_eq!(shown(&engine, "ねこはもふもふだ"), "猫は｜もふもふだ");
    // Wave dash readings rewritten from U+FF5E match typed `~` (U+301C).
    assert_eq!(shown(&engine, "\u{301C}"), "\u{FF5E}");
    // Emoji candidates are offered without displacing rank-1 Japanese words or phrases.
    assert!(report.contains("src/data/emoji/emoji_data.tsv"));
    assert!(report.contains("added from emoji_data.tsv:"));
    let candidate_surfaces = |text: &str| -> Vec<String> {
        let reading = Reading::untyped(text);
        let one = engine.convert_as_one(&reading, 0..reading.len());
        one.candidates.into_iter().map(|c| c.surface).collect()
    };
    let flame = candidate_surfaces("ほのお");
    assert_eq!(flame[0], "炎");
    let fire_pos = flame.iter().position(|s| s == "🔥").unwrap();
    let heart_fire_pos = flame
        .iter()
        .position(|s| s == "❤\u{FE0F}\u{200D}🔥")
        .unwrap();
    assert!(fire_pos < heart_fire_pos, "{flame:?}");
    let sushi = candidate_surfaces("すし");
    assert_eq!(sushi[0], "寿司");
    assert!(sushi.iter().any(|s| s == "🍣"));
    let hi = candidate_surfaces("ひ");
    assert_eq!(hi[0], "日");
    assert!(hi.iter().any(|s| s == "🔥"));
    let smile = candidate_surfaces("えがお");
    assert_eq!(smile[0], "笑顔");
    assert!(smile.iter().any(|s| s == "😀"));
    let heart = candidate_surfaces("はーと");
    assert_eq!(heart[0], "ハート");
    assert!(heart.iter().any(|s| s == "❤\u{FE0F}"));
    // In-sentence and multi-word normal conversion stay free of emoji takeover.
    assert_eq!(shown(&engine, "あついひ"), "暑い日");
    assert_eq!(shown(&engine, "みずをのむ"), "水を｜飲む");
    assert_eq!(shown(&engine, "ときどきくもり"), "時々｜曇り");
    // The homophone of the regression pair stays selectable.
    let reading = Reading::untyped("する");
    let one = engine.convert_as_one(&reading, 0..reading.len());
    assert_eq!(one.candidates[0].surface, "する");
    assert!(one.candidates.iter().any(|c| c.surface == "刷る"));
    // Committed text is read back through the surface index.
    assert_eq!(
        engine.reading_of("今日は医者に行く").as_deref(),
        Some("きょうはいしゃにいく")
    );
}

#[test]
fn symbol_tsv_imports_euro_and_symbols_ahead_of_emoji_without_prose_takeover() {
    let directory = scratch("from-mozc-symbols");
    let source = directory.join("mozc");
    write_source(&source);
    std::fs::write(
        source.join("src/data/dictionary_oss/dictionary01.txt"),
        "ゆーろ\t5\t5\t3500\tユーロ\nきごう\t5\t5\t3200\t記号\n",
    )
    .unwrap();
    std::fs::write(
        source.join("src/data/emoji/emoji_data.tsv"),
        "1F4B6\t💶\tゆーろ\n",
    )
    .unwrap();
    let sym_dir = source.join("src/data/symbol");
    std::fs::create_dir_all(&sym_dir).unwrap();
    std::fs::write(
        sym_dir.join("symbol.tsv"),
        "POS\tCHAR\tReading (space separated)\tdescription\tadditional\tcategory\n\
         記号\t€\tゆーろ つうか $euro\t通貨記号\tユーロ\tOTHER\n\
         記号\t→\tやじるし みぎ\t右矢印\t\tSYMBOL\n",
    )
    .unwrap();

    let file = directory.join("sym.sohdict");
    let out = from_mozc(&source, &file, "sym@test", &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("src/data/symbol/symbol.tsv"), "{report}");
    assert!(report.contains("added from symbol.tsv: 4"), "{report}");
    assert!(
        report.contains("symbol readings skipped by filter: 1"),
        "{report}"
    );

    let dictionary = Dictionary::from_image(Image::new(std::fs::read(&file).unwrap())).unwrap();
    let engine = Engine::with_dictionary(dictionary);

    // `ゆーろ` keeps `ユーロ` at rank 1 and offers `€` ahead of emoji `💶`.
    let r_euro = Reading::untyped("ゆーろ");
    let c_euro: Vec<String> = engine
        .convert_as_one(&r_euro, 0..r_euro.len())
        .candidates
        .into_iter()
        .map(|c| c.surface)
        .collect();
    assert_eq!(c_euro[0], "ユーロ");
    let euro_pos = c_euro.iter().position(|s| s == "€").expect("€ in list");
    let bill_pos = c_euro.iter().position(|s| s == "💶").expect("💶 in list");
    assert!(euro_pos < bill_pos, "{c_euro:?}");

    // `--without-symbols` omits `symbol.tsv` and produces a distinct dictionary label.
    let file_no_sym = directory.join("nosym.sohdict");
    let out_no = from_mozc(&source, &file_no_sym, "sym@test", &["--without-symbols"]);
    assert!(out_no.status.success(), "{}", stderr(&out_no));
    assert!(stdout(&out_no).contains("added from symbol.tsv: 0"));
}

#[test]
fn emoji_data_tsv_skips_unreleased_e18_draft_codepoints_while_keeping_e17_and_unversioned() {
    let directory = scratch("from-mozc-emoji-ver");
    let source = directory.join("mozc");
    write_source(&source);
    std::fs::write(
        source.join("src/data/dictionary_oss/dictionary01.txt"),
        "へんしん\t5\t5\t3500\t返信\nへんしん\t5\t5\t3900\t変身\n",
    )
    .unwrap();
    std::fs::write(
        source.join("src/data/emoji/emoji_data.tsv"),
        "# codepoint\tsurface\treadings\tname\tpos\tkeywords\tversion\n\
         1F431\t🐱\tねこ\n\
         1FA8A\t\u{1FA8A}\tねこ\ttrombone\t名詞\t\tE17.0\n\
         1FACC\t\u{1FACC}\tへんしん ちょう\tdraft1\t名詞\t\tE18.0\n\
         1FAEB\t\u{1FAEB}\tへんしん\tdraft2\t名詞\t\tE18.0\n",
    )
    .unwrap();

    let file = directory.join("emoji-ver.sohdict");
    let out = from_mozc(&source, &file, "emojiver@test", &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report = stdout(&out);
    assert!(report.contains("added from emoji_data.tsv: 2"), "{report}");
    assert!(
        report.contains("emoji readings skipped by filter: 3"),
        "{report}"
    );

    let dictionary = Dictionary::from_image(Image::new(std::fs::read(&file).unwrap())).unwrap();
    let engine = Engine::with_dictionary(dictionary);

    let r_henshin = Reading::untyped("へんしん");
    let c_henshin: Vec<String> = engine
        .convert_as_one(&r_henshin, 0..r_henshin.len())
        .candidates
        .into_iter()
        .map(|c| c.surface)
        .collect();
    assert_eq!(c_henshin[0], "返信");
    assert_eq!(c_henshin[1], "変身");
    assert!(!c_henshin
        .iter()
        .any(|s| s == "\u{1FACC}" || s == "\u{1FAEB}"));
}

#[test]
#[ignore = "verifies compiled target/dict/system.sohdict when built"]
fn compiled_system_dictionary_includes_a_unit_compounds_and_preserves_rank1_defaults() {
    use soh_core::{Key, KeyEvent, Session, SessionFeatures};

    let dict_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dict/system.sohdict");
    if !dict_path.exists() {
        println!("skipped: target/dict/system.sohdict is not built");
        return;
    }
    let dictionary =
        Dictionary::from_image(Image::new(std::fs::read(&dict_path).unwrap())).unwrap();
    let engine = std::sync::Arc::new(Engine::with_dictionary(dictionary));

    let candidates_of = |text: &str| -> Vec<String> {
        let reading = Reading::untyped(text);
        engine
            .convert_as_one(&reading, 0..reading.len())
            .candidates
            .into_iter()
            .map(|c| c.surface)
            .collect()
    };

    for (reading, expected_top1, expected_in_list) in [
        ("ぞうだい", "増大", "増台"),
        ("げんだい", "現代", "減台"),
        ("ようたい", "幼体", "容態"),
        ("ちゅうしょく", "昼食", "中食"),
        ("ふしょう", "負傷", "府省"),
        ("ないかい", "内科医", "内海"),
    ] {
        let cands = candidates_of(reading);
        assert_eq!(
            cands.first().map(String::as_str),
            Some(expected_top1),
            "{reading}: context-free rank 1 must remain {expected_top1}: {cands:?}"
        );
        assert!(
            cands.iter().any(|s| s == expected_in_list),
            "{reading}: {expected_in_list} must be present in candidates: {cands:?}"
        );
    }

    // Multi-segment phrase (`リージョン｜ぞうだい`) ranks `増台` #1 zero-shot via PairRanker,
    // while `負荷｜ぞうだい` ranks `増大` #1.
    let phrase = Reading::untyped("りーじょんぞうだい");
    let segs = engine.convert(&phrase, 0..phrase.len());
    assert_eq!(segs.len(), 2);
    assert_eq!(segs[0].candidates[0].surface, "リージョン");
    let seg1_surfaces: Vec<&str> = segs[1]
        .candidates
        .iter()
        .map(|c| c.surface.as_str())
        .collect();
    assert_eq!(
        seg1_surfaces[0], "増台",
        "segment 2 after `リージョン` must rank `増台` #1 zero-shot: {seg1_surfaces:?}"
    );
    assert!(seg1_surfaces.contains(&"増大"));

    let fuka_phrase = Reading::untyped("ふかがぞうだい");
    let fuka_segs = engine.convert(&fuka_phrase, 0..fuka_phrase.len());
    assert_eq!(fuka_segs[0].candidates[0].surface, "負荷が");
    assert_eq!(fuka_segs[1].candidates[0].surface, "増大");

    // Cross-boundary committed `フランクフルトリージョン` + `ぞうだい` ranks `増台` #1 zero-shot
    // via Bridge 3 compound-noun PairRanker forwarding even without LM or WorkContext.
    let zoudai_r = Reading::untyped("ぞうだい");
    let zs_plan = engine.plan_with_context_and_lm(
        &zoudai_r,
        0..zoudai_r.len(),
        Some("フランクフルトリージョン"),
        None,
    );
    let zs_shown: String = zs_plan.segments.iter().map(|s| s.shown.as_str()).collect();
    assert_eq!(
        zs_shown, "増台",
        "Committed `フランクフルトリージョン` + `ぞうだい` must rank `増台` #1 zero-shot"
    );

    // WorkContext (`B2`): surrounding text mentioning `増台` promotes `増台` to rank 1.
    let mut session = Session::new(std::sync::Arc::clone(&engine));
    session.set_features(SessionFeatures::WORK_CONTEXT);
    session.set_context(1, "来週サーバー増台を実施する。");
    for ch in "zoudai".chars() {
        session.handle_key(KeyEvent::plain(Key::Char(ch)));
    }
    let resp = session.handle_key(KeyEvent::plain(Key::Space));
    assert_eq!(
        resp.preedit, "増台",
        "WorkContext mentioning `増台` must promote `増台` to rank 1"
    );
}
