#![cfg(test)]

use crate::dict::format::MAX_LABEL_BYTES;
use crate::dict::{Dictionary, Image, IndexKind, Specials, WordClass};

use super::*;

const META: &str = "# comment\nlabel  a test label\nbos_right_id 0\neos_left_id 0\n\
    unknown_kana 1 1 5000 1000\nnumber 1 1 900\nliteral 1 1 900\nsymbol 1 1 900\n";
const CONNECTION: &str = "# sizes\n2 3\n* * 100\n";
const BOUNDARY: &str = "* * 1\n";

fn source<'a>(
    meta: &'a str,
    entries: &'a [&'a str],
    connection: &'a str,
    boundary: &'a str,
) -> Source<'a> {
    Source {
        meta,
        entries,
        connection,
        boundary,
    }
}

fn error_of(meta: &str, entries: &[&str], connection: &str, boundary: &str) -> CompileError {
    compile(&source(meta, entries, connection, boundary)).expect_err("the source is malformed")
}

#[test]
fn compiles_sorts_and_merges() {
    let entries = [
        "# no tab: a comment\n\nか\t蚊\t1\t1\t30\r\nあ\t亜\t2\t1\t20\nか\t課\t1\t1\t10\n",
        "か\t蚊\t1\t1\t5\nか\t蚊\t2\t1\t40\n#\t＃\t0\t0\t1\n",
    ];
    let compiled = compile(&source(META, &entries, CONNECTION, BOUNDARY)).unwrap();
    assert_eq!(
        compiled.stats,
        CompileStats {
            entries: 5,
            readings: 3,
            surfaces: 4,
            merged: 1,
            left_ids: 3,
            right_ids: 2,
        }
    );
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.label(), "a test label");
    assert_eq!(dictionary.verify(), Ok(()));
    let view = dictionary.view();
    let key = view.find(IndexKind::Reading, "か").unwrap();
    let mut found = Vec::new();
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        let class = view.entry_class(entry).unwrap();
        found.push((view.entry_surface(entry), class.left, class.cost));
    });
    // The cheaper duplicate of 蚊 (ids 1, 1) won; the one with another
    // left id is a different entry.
    assert_eq!(found, [("蚊", 1, 5), ("課", 1, 10), ("蚊", 2, 40)]);
    // A reading that starts with `#` is an entry when the line has TABs.
    assert!(view.find(IndexKind::Reading, "#").is_some());
}

#[test]
fn the_same_source_gives_the_same_bytes() {
    let entries = ["い\t胃\t1\t1\t1\nあ\t亜\t1\t1\t1\nあ\t阿\t1\t1\t1\n"];
    let first = compile(&source(META, &entries, CONNECTION, BOUNDARY)).unwrap();
    let second = compile(&source(META, &entries, CONNECTION, BOUNDARY)).unwrap();
    assert_eq!(first.image, second.image);
    // Equal costs keep the order of the source.
    let dictionary = Dictionary::from_image(Image::new(first.image)).unwrap();
    let view = dictionary.view();
    let key = view.find(IndexKind::Reading, "あ").unwrap();
    let mut found = Vec::new();
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        found.push(view.entry_surface(entry));
    });
    assert_eq!(found, ["亜", "阿"]);
}

#[test]
fn connection_rows_ranges_and_overrides() {
    let connection = "2 3\n* * 100\nrow 1 7 8 9\n0 1-2 -5\n1 2 32767\n";
    let boundary = "* * 0\n0 * 1\n0 1 0\n";
    let compiled = compile(&source(META, &[], connection, boundary)).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let view = dictionary.view();
    let costs: Vec<i32> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
        .into_iter()
        .map(|(right, left)| view.connection(right, left))
        .collect();
    assert_eq!(costs, [100, -5, -5, 7, 8, 32767]);
    let starts: Vec<bool> = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
        .into_iter()
        .map(|(right, left)| view.is_boundary(right, left))
        .collect();
    assert_eq!(starts, [true, false, true, false, false, false]);
    assert_eq!(dictionary.entry_count(), 0);
    assert_eq!(dictionary.verify(), Ok(()));
}

fn parts() -> Parts {
    Parts {
        label: "parts".to_owned(),
        specials: Specials {
            unknown_kana: WordClass {
                left: 1,
                right: 1,
                cost: 100,
            },
            ..Specials::default()
        },
        right_count: 2,
        left_count: 2,
        connection: vec![0, 1, 2, 3],
        boundary: vec![true, false, true, true],
        entries: vec![
            PartEntry {
                reading: "い".to_owned(),
                surface: "胃".to_owned(),
                left: 1,
                right: 1,
                cost: 7,
            },
            PartEntry {
                reading: "あ".to_owned(),
                surface: "亜".to_owned(),
                left: 1,
                right: 0,
                cost: 5,
            },
        ],
        ranking: None,
    }
}

#[test]
fn parts_filled_in_directly_build_the_same_kind_of_image() {
    let compiled = build(parts()).unwrap();
    assert_eq!(compiled.stats.entries, 2);
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.label(), "parts");
    assert_eq!(dictionary.verify(), Ok(()));
    assert_eq!(dictionary.specials().path_cost_margin, 0);
    let view = dictionary.view();
    assert_eq!(view.connection(1, 0), 2);
    assert!(!view.is_boundary(0, 1));
    assert!(view.find(IndexKind::Reading, "あ").is_some());
}

#[test]
fn parts_are_checked_as_a_whole() {
    let broken = |change: &dyn Fn(&mut Parts)| {
        let mut parts = parts();
        change(&mut parts);
        build(parts).err()
    };
    assert_eq!(broken(&|_| {}), None);
    assert_eq!(broken(&|p| p.label.clear()), Some(BuildError::BadLabel));
    assert_eq!(
        broken(&|p| p.label = "a\nb".to_owned()),
        Some(BuildError::BadLabel)
    );
    assert_eq!(broken(&|p| p.left_count = 0), Some(BuildError::BadSize));
    assert_eq!(broken(&|p| p.connection.push(0)), Some(BuildError::BadSize));
    assert_eq!(
        broken(&|p| {
            p.boundary.pop();
        }),
        Some(BuildError::BadSize)
    );
    assert_eq!(
        broken(&|p| p.specials.number.right = 2),
        Some(BuildError::BadId)
    );
    assert_eq!(broken(&|p| p.entries[0].left = 2), Some(BuildError::BadId));
    assert_eq!(
        broken(&|p| p.entries[1].surface.clear()),
        Some(BuildError::BadText)
    );
    assert_eq!(
        broken(&|p| p.entries[0].reading = "a\tb".to_owned()),
        Some(BuildError::BadText)
    );
    assert_eq!(
        broken(&|p| p.entries[0].surface = "亜".repeat(30_000)),
        Some(BuildError::TextTooLong)
    );
}

#[test]
fn the_path_cost_margin_is_optional_in_the_meta_text() {
    let with = format!("{META}path_cost_margin 7000\n");
    let compiled = compile(&source(&with, &[], CONNECTION, BOUNDARY)).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.specials().path_cost_margin, 7000);
    let compiled = compile(&source(META, &[], CONNECTION, BOUNDARY)).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.specials().path_cost_margin, 0);
    for (line, kind) in [
        ("path_cost_margin -1\n", CompileErrorKind::BadValue),
        ("path_cost_margin\n", CompileErrorKind::FieldCount),
        (
            "path_cost_margin 1\npath_cost_margin 2\n",
            CompileErrorKind::DuplicateKey,
        ),
    ] {
        let meta = format!("{META}{line}");
        assert_eq!(error_of(&meta, &[], CONNECTION, BOUNDARY).kind, kind);
    }
}

#[test]
fn the_longest_unknown_word_is_optional_in_the_meta_text() {
    let with = format!("{META}unknown_kana_max_chars 6\n");
    let compiled = compile(&source(&with, &[], CONNECTION, BOUNDARY)).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.specials().unknown_kana_max_chars, 6);
    let compiled = compile(&source(META, &[], CONNECTION, BOUNDARY)).unwrap();
    let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    assert_eq!(dictionary.specials().unknown_kana_max_chars, 0);
    for (line, kind) in [
        ("unknown_kana_max_chars 0\n", CompileErrorKind::BadValue),
        ("unknown_kana_max_chars 17\n", CompileErrorKind::BadValue),
        ("unknown_kana_max_chars -1\n", CompileErrorKind::BadValue),
        ("unknown_kana_max_chars\n", CompileErrorKind::FieldCount),
        (
            "unknown_kana_max_chars 4\nunknown_kana_max_chars 4\n",
            CompileErrorKind::DuplicateKey,
        ),
    ] {
        let meta = format!("{META}{line}");
        assert_eq!(error_of(&meta, &[], CONNECTION, BOUNDARY).kind, kind);
    }
}

#[test]
fn meta_errors() {
    use CompileErrorKind::*;
    let cases: [(&str, usize, CompileErrorKind); 9] = [
        ("colour 1\n", 1, UnknownKey),
        ("label a\nlabel b\n", 2, DuplicateKey),
        ("label\n", 1, BadLabel),
        ("label a\nbos_right_id x\n", 2, BadValue),
        ("label a\nbos_right_id 0 0\n", 2, FieldCount),
        ("label a\nnumber 1 1\n", 2, FieldCount),
        ("label a\nnumber 1 1 9999999\n", 2, BadValue),
        ("label a\nbos_right_id 0\n", 0, MissingKey),
        ("", 0, MissingKey),
    ];
    for (meta, line, kind) in cases {
        assert_eq!(
            error_of(meta, &[], CONNECTION, BOUNDARY),
            CompileError {
                file: SourceFile::Meta,
                line,
                kind
            },
            "{meta:?}"
        );
    }
    let long_label = format!("label {}\n", "x".repeat(MAX_LABEL_BYTES + 1));
    assert_eq!(
        error_of(&long_label, &[], CONNECTION, BOUNDARY).kind,
        BadLabel
    );
    // Ids of the made-up words must exist in the tables.
    let meta = META.replace("number 1 1 900", "number 1 2 900");
    assert_eq!(
        error_of(&meta, &[], CONNECTION, BOUNDARY),
        CompileError {
            file: SourceFile::Meta,
            line: 0,
            kind: BadId
        }
    );
}

#[test]
fn table_errors() {
    use CompileErrorKind::*;
    let connection_cases: [(&str, usize, CompileErrorKind); 9] = [
        ("", 0, BadSize),
        ("2\n", 1, BadSize),
        ("0 3\n", 1, BadSize),
        ("2 70000\n", 1, BadSize),
        ("2 3\n", 0, IncompleteTable),
        ("2 3\n* * 1\n2 0 1\n", 3, BadId),
        ("2 3\n* 2-1 1\n", 2, BadId),
        ("2 3\n* * 40000\n", 2, BadCost),
        ("2 3\n* *\n", 2, FieldCount),
    ];
    for (connection, line, kind) in connection_cases {
        assert_eq!(
            error_of(META, &[], connection, BOUNDARY),
            CompileError {
                file: SourceFile::Connection,
                line,
                kind
            },
            "{connection:?}"
        );
    }
    assert_eq!(
        error_of(META, &[], "2 3\n* * 1\nrow 0 1 2\n", BOUNDARY).kind,
        FieldCount
    );
    let boundary_cases: [(&str, usize, CompileErrorKind); 4] = [
        ("", 0, IncompleteTable),
        ("0 * 1\n", 0, IncompleteTable),
        ("* * 2\n", 1, BadCost),
        ("* * 1\nrow 0 1 1 1\n", 2, FieldCount),
    ];
    for (boundary, line, kind) in boundary_cases {
        assert_eq!(
            error_of(META, &[], CONNECTION, boundary),
            CompileError {
                file: SourceFile::Boundary,
                line,
                kind
            },
            "{boundary:?}"
        );
    }
}

#[test]
fn entry_errors_name_the_file_and_line() {
    use CompileErrorKind::*;
    let cases: [(&str, CompileErrorKind); 8] = [
        ("あ\t亜\t1\t1", FieldCount),
        ("あ\t亜\t1\t1\t1\t余分", FieldCount),
        ("\t亜\t1\t1\t1", BadText),
        ("あ\t\t1\t1\t1", BadText),
        ("あ\t亜\t3\t1\t1", BadId),
        ("あ\t亜\t1\t2\t1", BadId),
        ("あ\t亜\t1\t1\t高", BadCost),
        ("あ\t亜\t1\t1\t40000", BadCost),
    ];
    for (line, kind) in cases {
        let good = "い\t胃\t1\t1\t1\n";
        let bad = format!("# header\n{line}\n");
        assert_eq!(
            error_of(META, &[good, &bad], CONNECTION, BOUNDARY),
            CompileError {
                file: SourceFile::Entries(1),
                line: 2,
                kind
            },
            "{line:?}"
        );
    }
    let long = format!("あ\t{}\t1\t1\t1\n", "亜".repeat(MAX_SURFACE_BYTES / 3 + 1));
    assert_eq!(
        error_of(META, &[&long], CONNECTION, BOUNDARY).kind,
        TextTooLong
    );
}
