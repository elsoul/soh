#![cfg(test)]

use super::*;
use crate::dict::compile::{compile, Source};
use crate::dict::{Dictionary, Image};

// Ids: 0 sentence edge, 1 noun, 2 particle, 3 made-up words.
const META: &str = "label lattice-test\nbos_right_id 0\neos_left_id 0\n\
    unknown_kana 3 3 3000 1000\nnumber 3 3 500\nliteral 3 3 500\nsymbol 3 3 500\n";
const CONNECTION: &str = "4 4\n* * 500\n1 2 0\n2 1 100\n0 2 4000\n1 1 900\n";
const BOUNDARY: &str = "* * 1\n* 2 0\n3 3 0\n";
const ENTRIES: &str = "きょう\t今日\t1\t1\t1000\nきょう\t京\t1\t1\t2500\nは\tは\t2\t2\t100\n\
    は\t歯\t1\t1\t2000\nいしゃ\t医者\t1\t1\t1500\nはいしゃ\t歯医者\t1\t1\t1900\n";

fn dictionary() -> Dictionary {
    let compiled = compile(&Source {
        meta: META,
        entries: &[ENTRIES],
        connection: CONNECTION,
        boundary: BOUNDARY,
    })
    .unwrap();
    Dictionary::from_image(Image::new(compiled.image)).unwrap()
}

fn output(lattice: &Lattice<'_>, path: &[u32]) -> String {
    let mut out = String::new();
    for (position, &index) in path.iter().enumerate() {
        let node = lattice.node(index).unwrap();
        if position > 0 {
            let before = lattice.node(path[position - 1]).unwrap();
            if lattice.is_boundary(before, node) {
                out.push('|');
            }
        }
        lattice.write_output(node, &mut out);
    }
    out
}

fn convert(dictionary: &Dictionary, reading: &str) -> String {
    let lattice = Lattice::build(dictionary.view(), reading, IndexKind::Reading);
    let forward = lattice.forward(Some(0));
    let path = lattice
        .best_path(&forward, Some(0))
        .expect("a reading is always covered");
    output(&lattice, &path)
}

#[test]
fn the_cheapest_path_and_its_segments() {
    let dictionary = dictionary();
    // 今日 + は + 医者 beats 今日 + 歯医者: two nouns in a row cost 900.
    assert_eq!(convert(&dictionary, "きょうはいしゃ"), "今日は|医者");
    // At the start of the text the particle は costs 4000 to enter.
    assert_eq!(convert(&dictionary, "はいしゃ"), "歯医者");
    assert_eq!(convert(&dictionary, "きょう"), "今日");
}

#[test]
fn text_without_entries_is_still_covered() {
    let dictionary = dictionary();
    assert_eq!(convert(&dictionary, "へにょ"), "へにょ");
    assert_eq!(convert(&dictionary, "123"), "123");
    assert_eq!(convert(&dictionary, "Mac"), "Mac");
    assert_eq!(convert(&dictionary, "。"), "。");
    // Made-up words of this test data do not start a segment after each
    // other, and a particle joins what is before it.
    assert_eq!(convert(&dictionary, "へにょ123は"), "へにょ123は");
    // Nothing covers an empty text; callers do not build a lattice for it.
    let empty = Lattice::build(dictionary.view(), "", IndexKind::Reading);
    assert_eq!(empty.len(), 0);
    assert!(empty.best_path(&empty.forward(Some(0)), Some(0)).is_none());
    // A run longer than one unknown word is covered by several.
    let long = "ぬ".repeat(MAX_UNKNOWN_KANA_CHARS * 2 + 3);
    assert_eq!(convert(&dictionary, &long), long);
}

#[test]
fn next_best_paths_come_in_order_of_cost_starting_with_the_best() {
    let dictionary = dictionary();
    let lattice = Lattice::build(dictionary.view(), "きょうは", IndexKind::Reading);
    let forward = lattice.forward(Some(0));
    let best = lattice.best_path(&forward, Some(0)).unwrap();
    let mut listed: Vec<(i64, String)> = Vec::new();
    lattice.next_best(&forward, Some(0), None, &mut |cost, path| {
        listed.push((cost, output(&lattice, path)));
        listed.len() < 6
    });
    assert_eq!(listed.len(), 6);
    assert_eq!(listed[0].1, output(&lattice, &best));
    assert_eq!(listed[0].1, "今日は");
    // 500 + 1000 + 0 + 100 + 500.
    assert_eq!(listed[0].0, 2100);
    for pair in listed.windows(2) {
        assert!(pair[0].0 <= pair[1].0, "{listed:?}");
    }
    let outputs: Vec<&str> = listed.iter().map(|(_, text)| text.as_str()).collect();
    assert!(outputs.contains(&"京は"));
    assert!(outputs.contains(&"今日|歯"));
}

#[test]
fn a_margin_cuts_the_listing_at_the_best_cost_plus_the_margin() {
    let dictionary = dictionary();
    let lattice = Lattice::build(dictionary.view(), "きょうは", IndexKind::Reading);
    let forward = lattice.forward(Some(0));
    assert_eq!(lattice.best_cost(&forward, Some(0)), Some(2100));
    let list = |margin: Option<i64>| {
        let mut listed: Vec<(i64, String)> = Vec::new();
        lattice.next_best(&forward, Some(0), margin, &mut |cost, path| {
            listed.push((cost, output(&lattice, path)));
            listed.len() < 100
        });
        listed
    };
    let all = list(None);
    // 今日は 2100, 京は 3600, 今日|歯 4900, ...
    for margin in [0, 1499, 1500, 2800, 5000] {
        let cut = list(Some(margin));
        let expected: Vec<&(i64, String)> = all
            .iter()
            .filter(|(cost, _)| *cost <= 2100 + margin)
            .collect();
        assert_eq!(cut.iter().collect::<Vec<_>>(), expected, "margin {margin}");
        assert!(!cut.is_empty());
    }
    assert_eq!(list(Some(0)).len(), 1);
    assert_eq!(list(Some(1500)).len(), 2);
}

#[test]
fn the_same_text_gives_the_same_listing() {
    let dictionary = dictionary();
    let list = || {
        let lattice = Lattice::build(dictionary.view(), "きょうはいしゃ", IndexKind::Reading);
        let forward = lattice.forward(Some(0));
        let mut listed = Vec::new();
        lattice.next_best(&forward, Some(0), None, &mut |cost, path| {
            listed.push((cost, output(&lattice, path)));
            listed.len() < 40
        });
        listed
    };
    assert_eq!(list(), list());
}

#[test]
fn open_edges_add_no_cost() {
    let dictionary = dictionary();
    let lattice = Lattice::build(dictionary.view(), "は", IndexKind::Reading);
    let path_from = |left: Option<u16>| {
        let forward = lattice.forward(left);
        let path = lattice.best_path(&forward, None).unwrap();
        output(&lattice, &path)
    };
    // After a noun (right id 1) the particle; with nothing known about
    // the left side the particle too; at the start of a sentence 歯.
    assert_eq!(path_from(Some(1)), "は");
    assert_eq!(path_from(None), "は");
    assert_eq!(path_from(Some(0)), "歯");
}

#[test]
fn deriving_a_reading_from_text() {
    let dictionary = dictionary();
    let reading_of = |text: &str| {
        let lattice = Lattice::build(dictionary.view(), text, IndexKind::Surface);
        let forward = lattice.forward(Some(0));
        lattice.best_path(&forward, Some(0)).map(|path| {
            let mut out = String::new();
            for &index in &path {
                lattice.write_output(lattice.node(index).unwrap(), &mut out);
            }
            out
        })
    };
    assert_eq!(
        reading_of("今日は歯医者").as_deref(),
        Some("きょうははいしゃ")
    );
    assert_eq!(reading_of("キョウは3時").as_deref(), None);
    assert_eq!(reading_of("キョウは3A。").as_deref(), Some("きょうは3A。"));
    // A kanji no entry has: no reading.
    assert_eq!(reading_of("今日は雨"), None);
}

#[test]
fn unknown_kana_max_chars_caps_one_unknown_word() {
    let with_limit = |limit: u32| {
        let meta = if limit == 0 {
            META.to_owned()
        } else {
            format!("{META}unknown_kana_max_chars {limit}\n")
        };
        let compiled = compile(&Source {
            meta: &meta,
            entries: &[ENTRIES],
            connection: CONNECTION,
            boundary: BOUNDARY,
        })
        .unwrap();
        Dictionary::from_image(Image::new(compiled.image)).unwrap()
    };

    // Limit 3: a 5-character unknown run cannot be covered by one node
    // and pays two base costs (3000 * 2) plus an internal connection (500).
    let capped = with_limit(3);
    let reading = "ぬぬぬぬぬ";
    let lattice = Lattice::build(capped.view(), reading, IndexKind::Reading);
    let forward = lattice.forward(Some(0));
    let path = lattice.best_path(&forward, Some(0)).unwrap();
    assert_eq!(path.len(), 2);
    for &index in &path {
        let node = lattice.node(index).unwrap();
        assert_eq!(node.kind, NodeKind::UnknownKana);
        assert!(node.end - node.start <= 3);
    }
    // 500 (BOS->3) + (3000+3000) + 500 (3->3) + (3000+2000) + 500 (3->EOS) = 12500.
    assert_eq!(lattice.best_cost(&forward, Some(0)), Some(12_500));

    // Default (0): the core's limit applies, so 5 characters are one node.
    let default = with_limit(0);
    let lattice = Lattice::build(default.view(), reading, IndexKind::Reading);
    let forward = lattice.forward(Some(0));
    let path = lattice.best_path(&forward, Some(0)).unwrap();
    assert_eq!(path.len(), 1);
    // 500 (BOS->3) + (3000+5000) + 500 (3->EOS) = 9000.
    assert_eq!(lattice.best_cost(&forward, Some(0)), Some(9_000));

    // Values larger than the core's limit (from a Parts build) are still
    // cut to MAX_UNKNOWN_KANA_CHARS.
    let over_limit = {
        let mut parts = crate::dict::compile::Parts {
            label: "over-limit".to_owned(),
            specials: *default.specials(),
            right_count: 4,
            left_count: 4,
            connection: vec![500; 16],
            boundary: vec![false; 16],
            entries: Vec::new(),
            ranking: None,
        };
        parts.specials.unknown_kana_max_chars = (MAX_UNKNOWN_KANA_CHARS as u32) + 10;
        let compiled = crate::dict::compile::build(parts).unwrap();
        Dictionary::from_image(Image::new(compiled.image)).unwrap()
    };
    let long = "ぬ".repeat(MAX_UNKNOWN_KANA_CHARS + 2);
    let lattice = Lattice::build(over_limit.view(), &long, IndexKind::Reading);
    let forward = lattice.forward(Some(0));
    let path = lattice.best_path(&forward, Some(0)).unwrap();
    assert_eq!(path.len(), 2);
    assert!(path.iter().all(
        |&i| lattice.node(i).unwrap().end - lattice.node(i).unwrap().start
            <= MAX_UNKNOWN_KANA_CHARS
    ));
}

#[test]
fn unknown_loanword_kana_emits_katakana_node_for_long_vowel_and_foreign_digraphs() {
    let compiled = compile(&Source {
        meta: META,
        entries: &[ENTRIES],
        connection: CONNECTION,
        boundary: BOUNDARY,
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();

    // Loanword with ー (`はーぞぐ`) produces Katakana as best unknown path
    // while keeping raw hiragana adjacent for LM disambiguation.
    let lat_long = Lattice::build(dict.view(), "はーぞぐ", IndexKind::Reading);
    let fwd_long = lat_long.forward(Some(0));
    let best_long = lat_long.best_path(&fwd_long, Some(0)).unwrap();
    let mut out_long = String::new();
    for &idx in &best_long {
        lat_long.write_output(lat_long.node(idx).unwrap(), &mut out_long);
    }
    assert_eq!(out_long, "ハーゾグ");

    // Foreign kana digraph (`ふぁぼ` and `でゅえ` / `てゅる`) also emit Katakana unknown nodes.
    for (input, expected) in [
        ("ふぁぼ", "ファボ"),
        ("でゅえ", "デュエ"),
        ("てゅる", "テュル"),
    ] {
        let lat_dig = Lattice::build(dict.view(), input, IndexKind::Reading);
        let fwd_dig = lat_dig.forward(Some(0));
        let best_dig = lat_dig.best_path(&fwd_dig, Some(0)).unwrap();
        let mut out_dig = String::new();
        for &idx in &best_dig {
            lat_dig.write_output(lat_dig.node(idx).unwrap(), &mut out_dig);
        }
        assert_eq!(out_dig, expected, "input={input}");
    }

    // Plain unknown hiragana without loanword markers stays hiragana.
    let lat_plain = Lattice::build(dict.view(), "ぬぬぬ", IndexKind::Reading);
    let fwd_plain = lat_plain.forward(Some(0));
    let best_plain = lat_plain.best_path(&fwd_plain, Some(0)).unwrap();
    let mut out_plain = String::new();
    for &idx in &best_plain {
        lat_plain.write_output(lat_plain.node(idx).unwrap(), &mut out_plain);
    }
    assert_eq!(out_plain, "ぬぬぬ");
}

#[test]
fn path_cost_and_subspan_listing_match_full_lattice_and_boundary_contexts() {
    let dictionary = dictionary();
    let lattice = Lattice::build(dictionary.view(), "きょうはいしゃ", IndexKind::Reading);
    let forward = lattice.forward(Some(0));
    let mut checked = 0usize;
    lattice.next_best(&forward, Some(0), None, &mut |cost, path| {
        assert_eq!(lattice.path_cost(path, Some(0), Some(0)), Some(cost));
        checked += 1;
        checked < 10
    });
    assert!(checked >= 4);

    // Sub-span `0..3` (`きょう`) between BOS (0) and particle `は` (left id 2)
    // lists `今日` (1500) then `京` (3000) in ascending cost order.
    let mut sub_surfaces = Vec::new();
    lattice.next_best_subspan(0..3, Some(0), Some(2), Some(2000), &mut |sub_cost, sub| {
        let mut s = String::new();
        for &idx in sub {
            lattice.write_output(lattice.node(idx).unwrap(), &mut s);
        }
        sub_surfaces.push((sub_cost, s));
        true
    });
    assert_eq!(
        sub_surfaces,
        vec![(1500, "今日".to_owned()), (3000, "京".to_owned())]
    );
}

#[test]
fn best_boundary_crossing_subspans_enumerates_distinct_straddlers_and_build_for_lm_katakana() {
    let extra_entries = "こう\t高\t1\t1\t1000\nせいひ\t成否\t1\t1\t1000\n\
        こうせいひ\t恒星日\t1\t1\t2200\nこうせいひ\t構成比\t1\t1\t2400\nの\tの\t2\t2\t100\n";
    let compiled = compile(&Source {
        meta: META,
        entries: &[ENTRIES, extra_entries],
        connection: CONNECTION,
        boundary: BOUNDARY,
    })
    .unwrap();
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let lat = Lattice::build(dict.view(), "こうせいひの", IndexKind::Reading);

    // Unconstrained split is `高(0..2) | 成否(2..5) + の(5..6)` with boundary at `2`.
    // `best_boundary_crossing_subspans` across `&[2]` must return BOTH distinct
    // straddling lexical compounds (`恒星日の` and `構成比の`) even though both share
    // the exact same trailing particle node `の` at `5..6`.
    let crossed = lat.best_boundary_crossing_subspans(0..6, &[2], Some(0), Some(0), 4_000, 4);
    let rendered: Vec<String> = crossed
        .iter()
        .map(|p| {
            let mut s = String::new();
            for &nid in p {
                lat.write_output(lat.node(nid).unwrap(), &mut s);
            }
            s
        })
        .collect();
    assert_eq!(rendered, vec!["恒星日の".to_owned(), "構成比の".to_owned()]);

    // `Lattice::build` keeps OOV non-loanword kana strictly hiragana-only, while
    // `Lattice::build_for_lm` offers a `+700`-penalized `UnknownKatakana` node on `3..=10` chars.
    let std_lat = Lattice::build(dict.view(), "とるぐねす", IndexKind::Reading);
    assert!(!std_lat
        .nodes
        .iter()
        .any(|n| n.kind == NodeKind::UnknownKatakana));

    let lm_lat = Lattice::build_for_lm(dict.view(), "とるぐねす", &[]);
    let fwd_lm = lm_lat.forward(Some(0));
    let best_lm = lm_lat.best_path(&fwd_lm, Some(0)).unwrap();
    let mut best_surf = String::new();
    for &nid in &best_lm {
        lm_lat.write_output(lm_lat.node(nid).unwrap(), &mut best_surf);
    }
    assert_eq!(best_surf, "とるぐねす", "B0+P 1-best must stay hiragana");
    assert!(lm_lat
        .nodes
        .iter()
        .any(|n| n.start == 0 && n.end == 5 && n.kind == NodeKind::UnknownKatakana));
}
