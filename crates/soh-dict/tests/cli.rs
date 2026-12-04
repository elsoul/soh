//! The `soh-dict` command, run as a program on the built-in synthetic
//! source. All text is synthetic.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use soh_core::dict::builtin;
use soh_core::{Dictionary, Engine, Image, Reading};

fn tool() -> Command {
    Command::new(env!("CARGO_BIN_EXE_soh-dict"))
}

/// The directory of the built-in source in the neutral text form.
fn builtin_source() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../soh-core/data/builtin")
}

/// A fresh directory for one test under Cargo's temporary directory.
fn scratch(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("soh-dict-{name}"));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).expect("the scratch directory can be created");
    directory
}

fn compile_builtin(output: &Path) -> Output {
    let source = builtin_source();
    tool()
        .arg("compile")
        .arg("--meta")
        .arg(source.join("meta.tsv"))
        .arg("--entries")
        .arg(source.join("entries.tsv"))
        .arg("--connection")
        .arg(source.join("connection.tsv"))
        .arg("--boundary")
        .arg(source.join("boundary.tsv"))
        .arg("--output")
        .arg(output)
        .output()
        .expect("the command runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn the_builtin_source_compiles_to_the_image_the_core_embeds() {
    let directory = scratch("builtin");
    let file = directory.join("builtin.sohdict");
    let output = compile_builtin(&file);
    assert!(output.status.success(), "{}", stderr(&output));
    let report = stdout(&output);
    assert!(report.contains("label: soh-builtin"), "{report}");
    assert!(report.contains("merged duplicate entries: 0"), "{report}");
    assert!(!directory.join("builtin.sohdict.partial").exists());

    // Byte for byte what the core compiles for `soh_engine_new`.
    let written = std::fs::read(&file).unwrap();
    assert_eq!(written, builtin::image().unwrap());

    // And an engine on the file converts exactly like the built-in engine.
    let from_file = Engine::with_dictionary(Dictionary::from_image(Image::new(written)).unwrap());
    let embedded = Engine::new();
    assert_eq!(from_file.dictionary_label(), embedded.dictionary_label());
    for text in [
        "にほんご",
        "かんじ",
        "こうするひつようがある",
        "ぽすたーをする",
        "きょうはいしゃにいく",
        "わたしのなまえはなかのです",
        "よしのや",
        "すし",
        "へにょ",
        "3にん",
        "123",
        "Mac",
        "。",
    ] {
        let reading = Reading::untyped(text);
        assert_eq!(
            from_file.convert(&reading, 0..reading.len()),
            embedded.convert(&reading, 0..reading.len()),
            "{text}"
        );
    }
    assert_eq!(
        from_file.reading_of("今日は医者に行く"),
        embedded.reading_of("今日は医者に行く")
    );
}

#[test]
fn verify_and_info_read_a_compiled_file() {
    let directory = scratch("verify");
    let file = directory.join("d.sohdict");
    assert!(compile_builtin(&file).status.success());

    let verified = tool().arg("verify").arg(&file).output().unwrap();
    assert!(verified.status.success(), "{}", stderr(&verified));
    assert!(stdout(&verified).contains("ok: every record is valid"));

    let info = tool().arg("info").arg(&file).output().unwrap();
    assert!(info.status.success());
    let report = stdout(&info);
    let embedded = Dictionary::builtin();
    assert!(
        report.contains(&format!("label: {}", embedded.label())),
        "{report}"
    );
    assert!(
        report.contains(&format!("entries: {}", embedded.entry_count())),
        "{report}"
    );
    assert!(report.contains("format version: 2"), "{report}");
    assert!(report.contains("ranking: none"), "{report}");

    // A damaged copy is refused by both.
    let mut bytes = std::fs::read(&file).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x10;
    let damaged = directory.join("damaged.sohdict");
    std::fs::write(&damaged, &bytes).unwrap();
    for command in ["verify", "info"] {
        let output = tool().arg(command).arg(&damaged).output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{command}");
        assert!(stderr(&output).contains("ChecksumMismatch"), "{command}");
    }
    let missing = tool()
        .arg("info")
        .arg(directory.join("none"))
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1));
}

#[test]
fn a_bad_source_is_reported_by_file_line_and_kind_without_its_text() {
    let directory = scratch("bad-source");
    let source = builtin_source();
    let entries = directory.join("entries.tsv");
    // Line 3 has a cost that is not a number; the surface is a marker that
    // must not be echoed.
    std::fs::write(
        &entries,
        "# comment\nあ\t亜\t1\t1\t100\nい\tSOH-SYNTHETIC-MARKER\t1\t1\t高い\n",
    )
    .unwrap();
    let file = directory.join("out.sohdict");
    let output = tool()
        .arg("compile")
        .arg("--meta")
        .arg(source.join("meta.tsv"))
        .arg("--entries")
        .arg(source.join("entries.tsv"))
        .arg("--entries")
        .arg(&entries)
        .arg("--connection")
        .arg(source.join("connection.tsv"))
        .arg("--boundary")
        .arg(source.join("boundary.tsv"))
        .arg("--output")
        .arg(&file)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(message.contains("line 3"), "{message}");
    assert!(message.contains("BadCost"), "{message}");
    assert!(message.contains("entries.tsv"), "{message}");
    assert!(!message.contains("SOH-SYNTHETIC-MARKER"), "{message}");
    assert!(!stdout(&output).contains("SOH-SYNTHETIC-MARKER"));
    assert!(!file.exists(), "nothing is written when the source is bad");
}

#[test]
fn several_entries_files_are_read_as_one() {
    let directory = scratch("several");
    let source = builtin_source();
    let extra = directory.join("extra.tsv");
    std::fs::write(
        &extra,
        "そう\t草\t1\t1\t6000\nにほんご\t日本語\t1\t1\t9000\n",
    )
    .unwrap();
    let file = directory.join("out.sohdict");
    let output = tool()
        .arg("compile")
        .arg("--meta")
        .arg(source.join("meta.tsv"))
        .arg("--entries")
        .arg(source.join("entries.tsv"))
        .arg("--entries")
        .arg(&extra)
        .arg("--connection")
        .arg(source.join("connection.tsv"))
        .arg("--boundary")
        .arg(source.join("boundary.tsv"))
        .arg("--output")
        .arg(&file)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    // 日本語 was already an entry with the same ids: merged, lowest cost kept.
    assert!(stdout(&output).contains("merged duplicate entries: 1"));
    let dictionary = Dictionary::from_image(Image::new(std::fs::read(&file).unwrap())).unwrap();
    assert_eq!(
        dictionary.entry_count(),
        Dictionary::builtin().entry_count() + 1
    );
    let engine = Engine::with_dictionary(dictionary);
    let reading = Reading::untyped("そう");
    let segments = engine.convert(&reading, 0..reading.len());
    assert!(segments[0].candidates.iter().any(|c| c.surface == "草"));
}

#[test]
fn wrong_command_lines_exit_with_status_2() {
    let cases: [&[&str]; 7] = [
        &[],
        &["frobnicate"],
        &["verify"],
        &["info", "a", "b"],
        &["compile"],
        &["compile", "--meta"],
        &["compile", "--meta", "a", "--meta", "b"],
    ];
    for arguments in cases {
        let output = tool().args(arguments).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{arguments:?}");
        assert!(stderr(&output).contains("usage:"), "{arguments:?}");
    }
    let unknown = tool()
        .args(["compile", "--colour", "red"])
        .output()
        .unwrap();
    assert_eq!(unknown.status.code(), Some(2));
}
