#![cfg(test)]

use super::compile::{compile, Source};
use super::format::{
    at, checksum, section, u64_at, FORMAT_VERSION_V1, HEADER_SIZE_V1, HEADER_SIZE_V2, INDEX_RECORD,
    SECTION_COUNT_V1,
};
use super::*;

const META: &str = "label\ttest-dictionary\nbos_right_id\t0\neos_left_id\t0\n\
    unknown_kana\t1\t1\t5000\t1000\nnumber\t1\t1\t900\nliteral\t1\t1\t900\nsymbol\t1\t1\t900\n";
const CONNECTION: &str = "2 2\n* * 100\n1 1 7\n";
const BOUNDARY: &str = "* * 1\n1 1 0\n";
const ENTRIES: &str = "あい\t愛\t1\t1\t300\nあい\t藍\t1\t1\t200\nあ\t亜\t1\t1\t50\n\
    あいう\tアイウ\t1\t1\t10\nかき\t柿\t1\t1\t10\nかき\t愛\t1\t1\t20\n";

fn image() -> Vec<u8> {
    compile(&Source {
        meta: META,
        entries: &[ENTRIES],
        connection: CONNECTION,
        boundary: BOUNDARY,
    })
    .expect("the test source is well formed")
    .image
}

fn open(bytes: Vec<u8>) -> Result<Dictionary, DictionaryError> {
    Dictionary::from_image(Image::new(bytes))
}

fn surfaces(view: View<'_>, kind: IndexKind, key: u32) -> Vec<&str> {
    let mut found = Vec::new();
    view.for_each_entry(kind, key, &mut |entry| {
        found.push(view.entry_surface(entry))
    });
    found
}

#[test]
fn dictionary_is_shareable_between_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Dictionary>();
}

#[test]
fn a_compiled_image_opens_and_passes_the_deep_check() {
    let dictionary = open(image()).unwrap();
    assert_eq!(dictionary.label(), "test-dictionary");
    assert_eq!(dictionary.entry_count(), 6);
    assert_eq!(dictionary.reading_count(), 4);
    assert_eq!(dictionary.surface_count(), 5);
    assert_eq!(dictionary.verify(), Ok(()));
    let specials = dictionary.specials();
    assert_eq!(specials.unknown_kana.cost, 5000);
    assert_eq!(specials.unknown_kana_per_char, 1000);
    let view = dictionary.view();
    assert_eq!(view.connection(0, 0), 100);
    assert_eq!(view.connection(1, 1), 7);
    assert!(view.is_boundary(0, 1));
    assert!(!view.is_boundary(1, 1));
    // Ids outside the tables: a high cost and a boundary, no panic.
    assert_eq!(view.connection(2, 0), MISSING_CONNECTION);
    assert!(view.is_boundary(0, 9));
}

#[test]
fn prefixes_are_found_shortest_first_with_entries_in_cost_order() {
    let dictionary = open(image()).unwrap();
    let view = dictionary.view();
    let mut found = Vec::new();
    view.walk_prefixes(IndexKind::Reading, "あいうえ", &mut |chars, key| {
        found.push((
            chars,
            view.key(IndexKind::Reading, key),
            surfaces(view, IndexKind::Reading, key),
        ));
    });
    assert_eq!(
        found,
        [
            (1, "あ", vec!["亜"]),
            (2, "あい", vec!["藍", "愛"]),
            (3, "あいう", vec!["アイウ"]),
        ]
    );
    let mut count = 0;
    view.walk_prefixes(IndexKind::Reading, "いあ", &mut |_, _| count += 1);
    view.walk_prefixes(IndexKind::Reading, "", &mut |_, _| count += 1);
    view.walk_prefixes(IndexKind::Reading, "かa", &mut |_, _| count += 1);
    assert_eq!(count, 0);
}

#[test]
fn exact_lookup_and_the_surface_index() {
    let dictionary = open(image()).unwrap();
    let view = dictionary.view();
    let key = view.find(IndexKind::Reading, "かき").unwrap();
    assert_eq!(surfaces(view, IndexKind::Reading, key), ["柿", "愛"]);
    assert_eq!(view.find(IndexKind::Reading, "か"), None);
    assert_eq!(view.find(IndexKind::Reading, "かきく"), None);
    assert_eq!(view.find(IndexKind::Reading, ""), None);

    // 愛 is the surface of two entries with different readings.
    let key = view.find(IndexKind::Surface, "愛").unwrap();
    let mut readings = Vec::new();
    view.for_each_entry(IndexKind::Surface, key, &mut |entry| {
        readings.push(view.entry_reading(entry));
    });
    readings.sort_unstable();
    assert_eq!(readings, ["あい", "かき"]);
    let mut found = Vec::new();
    view.walk_prefixes(IndexKind::Surface, "アイウエ", &mut |chars, key| {
        found.push((chars, view.key(IndexKind::Surface, key)));
    });
    assert_eq!(found, [(3, "アイウ")]);
}

#[test]
fn damaged_images_are_rejected() {
    let good = image();
    assert_eq!(open(Vec::new()).err(), Some(DictionaryError::TooShort));
    assert_eq!(
        open(good[..HEADER_SIZE_V1 - 1].to_vec()).err(),
        Some(DictionaryError::TooShort)
    );

    let mut bad = good.clone();
    bad[0] ^= 0xff;
    assert_eq!(open(bad).err(), Some(DictionaryError::BadMagic));

    for unsupported in [0u8, 3, 99] {
        let mut bad = good.clone();
        bad[at::VERSION] = unsupported;
        assert_eq!(
            open(bad).err(),
            Some(DictionaryError::UnsupportedVersion),
            "version {unsupported}"
        );
    }

    // Version 1 with v2 header size (272) is rejected as BadHeader.
    let mut bad = good.clone();
    bad[at::VERSION] = 1;
    assert_eq!(open(bad).err(), Some(DictionaryError::BadHeader));

    // Version 2 with v1 header size (256) is rejected as BadHeader.
    let mut bad = good.clone();
    bad[at::HEADER_SIZE..at::HEADER_SIZE + 4]
        .copy_from_slice(&(HEADER_SIZE_V1 as u32).to_le_bytes());
    assert_eq!(open(bad).err(), Some(DictionaryError::BadHeader));

    let mut bad = good.clone();
    bad.pop();
    assert_eq!(open(bad).err(), Some(DictionaryError::SizeMismatch));
    let mut bad = good.clone();
    bad.push(0);
    assert_eq!(open(bad).err(), Some(DictionaryError::SizeMismatch));

    // Any changed byte after the check value is detected.
    for position in [
        at::LEFT_COUNT,
        at::SECTIONS + 3,
        at::RANKING_SECTION,
        HEADER_SIZE_V2,
        good.len() - 1,
    ] {
        let mut bad = good.clone();
        bad[position] ^= 0x01;
        assert_eq!(
            open(bad).err(),
            Some(DictionaryError::ChecksumMismatch),
            "byte {position}"
        );
    }
}

#[test]
fn a_consistent_check_value_does_not_hide_a_bad_header() {
    // Rewrites a header field and the check value, as a different
    // writer could.
    let rewrite = |change: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = image();
        change(&mut bytes);
        let sum = checksum(&bytes[at::CHECKSUM_START..]);
        bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        open(bytes).err()
    };
    assert_eq!(rewrite(&|_| {}), None);
    assert_eq!(
        rewrite(&|bytes| bytes[at::LEFT_COUNT] = 3),
        Some(DictionaryError::BadHeader)
    );
    assert_eq!(
        rewrite(&|bytes| bytes[at::ENTRY_COUNT] += 1),
        Some(DictionaryError::BadHeader)
    );
    assert_eq!(
        rewrite(&|bytes| bytes[at::BOS_RIGHT] = 2),
        Some(DictionaryError::BadHeader)
    );
    assert_eq!(
        rewrite(&|bytes| bytes[at::SECTIONS] += 1),
        Some(DictionaryError::BadHeader)
    );
}

#[test]
fn the_deep_check_finds_content_the_header_check_cannot_see() {
    let reopen = |change: &dyn Fn(&mut Vec<u8>, &Layout)| {
        let mut bytes = image();
        let layout = open(bytes.clone()).unwrap().0.layout.clone();
        change(&mut bytes, &layout);
        let sum = checksum(&bytes[at::CHECKSUM_START..]);
        bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        open(bytes).unwrap()
    };
    assert_eq!(reopen(&|_, _| {}).verify(), Ok(()));
    // A left id outside the matrix.
    let damaged = reopen(&|bytes, layout| {
        bytes[layout.sections[section::ENTRIES].start + 10] = 9;
    });
    assert_eq!(damaged.verify(), Err(DictionaryError::BadContent));
    // Two readings swapped: the index is no longer sorted.
    let damaged = reopen(&|bytes, layout| {
        let start = layout.sections[section::READING_INDEX].start;
        let (first, second) = bytes[start..start + 2 * INDEX_RECORD].split_at_mut(INDEX_RECORD);
        first.swap_with_slice(second);
    });
    assert_eq!(damaged.verify(), Err(DictionaryError::BadContent));
    // Lookups on damaged content still return without panicking.
    let view = damaged.view();
    view.walk_prefixes(IndexKind::Reading, "あいう", &mut |_, key| {
        view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
            let _ = (view.entry_surface(entry), view.entry_class(entry));
        });
    });
}

#[test]
fn damaged_content_with_a_valid_check_value_never_panics_a_search() {
    use crate::composer::Reading;
    use crate::engine::Engine;

    // A fixed pseudo-random sequence: no clock, no external crate.
    let mut state = 0x5EED_u64;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % bound as u64) as usize
    };
    let good = builtin::image().unwrap();
    let mut opened = 0;
    for round in 0..300 {
        let mut bytes = good.clone();
        // Rounds alternate between the body only and anywhere after the
        // check value, which includes the counts and the section table.
        let from = if round % 2 == 0 {
            HEADER_SIZE_V2
        } else {
            at::CHECKSUM_START
        };
        for _ in 0..1 + next(8) {
            let position = from + next(bytes.len() - from);
            bytes[position] = next(256) as u8;
        }
        let sum = checksum(&bytes[at::CHECKSUM_START..]);
        bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        let Ok(dictionary) = Dictionary::from_image(Image::new(bytes)) else {
            continue;
        };
        opened += 1;
        // Whatever the deep check says, it says it without panicking.
        let _ = dictionary.verify();
        let engine = Engine::with_dictionary(dictionary);
        for text in [
            "きょうはいしゃにいく",
            "わたしのなまえはなかのです",
            "3にんでMac。",
            "へにょ",
        ] {
            let reading = Reading::untyped(text);
            let segments = engine.convert(&reading, 0..reading.len());
            // The reading is always covered, and every segment has a
            // candidate.
            assert_eq!(segments.first().map(|s| s.range.start), Some(0));
            assert_eq!(segments.last().map(|s| s.range.end), Some(reading.len()));
            assert!(segments.iter().all(|s| !s.candidates.is_empty()));
            let _ = engine.convert_as_one(&reading, 1..reading.len());
        }
        let _ = engine.reading_of("今日は医者に行く。");
    }
    assert!(opened > 100, "most damaged images still open: {opened}");
}

#[test]
fn the_empty_fallback_answers_every_lookup() {
    let dictionary = Dictionary::empty();
    let view = dictionary.view();
    assert_eq!(view.find(IndexKind::Reading, "あ"), None);
    view.walk_prefixes(IndexKind::Reading, "あ", &mut |_, _| {
        panic!("no key in an empty dictionary")
    });
    assert_eq!(view.connection(0, 0), MISSING_CONNECTION);
    assert!(view.is_boundary(0, 0));
    assert_eq!(view.entry_surface(0), "");
    assert_eq!(view.entry_class(0), None);
}

/// Converts a v2 image without ranking into an exact v1 image (256-byte
/// header, 9 sections) to verify backwards compatibility.
fn downgrade_to_v1(v2: &[u8]) -> Vec<u8> {
    let delta = HEADER_SIZE_V2 - HEADER_SIZE_V1;
    let mut v1 = Vec::with_capacity(v2.len() - delta);
    v1.extend_from_slice(&v2[..HEADER_SIZE_V1]);
    v1.extend_from_slice(&v2[HEADER_SIZE_V2..]);
    let size = v1.len() as u64;
    v1[at::VERSION..at::VERSION + 4].copy_from_slice(&FORMAT_VERSION_V1.to_le_bytes());
    v1[at::HEADER_SIZE..at::HEADER_SIZE + 4]
        .copy_from_slice(&(HEADER_SIZE_V1 as u32).to_le_bytes());
    v1[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&size.to_le_bytes());
    for index in 0..SECTION_COUNT_V1 {
        let record = at::SECTIONS + index * 16;
        let old_off = u64_at(&v1, record).unwrap();
        let new_off = old_off - delta as u64;
        v1[record..record + 8].copy_from_slice(&new_off.to_le_bytes());
    }
    let sum = checksum(&v1[at::CHECKSUM_START..]);
    v1[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
    v1
}

#[test]
fn format_version_1_images_open_verify_and_convert_identically() {
    use crate::composer::Reading;
    use crate::engine::Engine;

    let v2_bytes = builtin::image().unwrap();
    let v1_bytes = downgrade_to_v1(&v2_bytes);
    assert_eq!(
        Dictionary::check_header(&v1_bytes[..HEADER_BYTES]),
        Ok(v1_bytes.len() as u64)
    );
    assert_eq!(
        Dictionary::check_header(&v2_bytes[..HEADER_BYTES]),
        Ok(v2_bytes.len() as u64)
    );

    let v1 = open(v1_bytes).unwrap();
    let v2 = open(v2_bytes).unwrap();
    assert_eq!(v1.format_version(), 1);
    assert_eq!(v2.format_version(), 2);
    assert!(!v1.has_ranking());
    assert!(!v2.has_ranking());
    assert_eq!(v1.verify(), Ok(()));
    assert_eq!(v1.label(), v2.label());
    assert_eq!(v1.entry_count(), v2.entry_count());

    let e1 = Engine::with_dictionary(v1);
    let e2 = Engine::with_dictionary(v2);
    for text in ["きょうはいしゃにいく", "ぽすたーをする", "3にん", "へにょ"]
    {
        let reading = Reading::untyped(text);
        assert_eq!(
            e1.convert(&reading, 0..reading.len()),
            e2.convert(&reading, 0..reading.len()),
            "{text}"
        );
    }
}

#[test]
fn damaged_ranking_section_never_panics_verify_or_pair_ranker() {
    use super::compile::{build, PartEntry, Parts};
    use super::ranking::{
        PairPosition, RankingConfig, RankingPair, RankingParts, RankingPreference,
    };
    use crate::composer::Reading;
    use crate::engine::Engine;

    let parts = Parts {
        label: "ranking-fuzz".to_owned(),
        specials: Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 1,
                right: 1,
                cost: 4000,
            },
            unknown_kana_per_char: 1500,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            literal: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            symbol: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            path_cost_margin: 7000,
        },
        right_count: 2,
        left_count: 2,
        connection: vec![100; 4],
        boundary: vec![true, true, true, false],
        entries: vec![
            PartEntry {
                reading: "あめ".to_owned(),
                surface: "雨".to_owned(),
                left: 1,
                right: 1,
                cost: 1200,
            },
            PartEntry {
                reading: "あめ".to_owned(),
                surface: "飴".to_owned(),
                left: 1,
                right: 1,
                cost: 1000,
            },
            PartEntry {
                reading: "ふる".to_owned(),
                surface: "降る".to_owned(),
                left: 1,
                right: 1,
                cost: 1000,
            },
        ],
        ranking: Some(RankingParts {
            config: RankingConfig::default(),
            pairs: vec![RankingPair {
                target_surface: "雨".to_owned(),
                target_reading: "あめ".to_owned(),
                cue_surface: "降る".to_owned(),
                cue_reading: "ふる".to_owned(),
                position: PairPosition::After,
                weight: 2,
            }],
            preferences: vec![RankingPreference {
                surface: "雨".to_owned(),
                reading: "あめ".to_owned(),
                weight: 1,
            }],
            pos_classes: vec![ranking::POS_OTHER, ranking::POS_VERB],
        }),
    };
    let good = build(parts).unwrap().image;
    let base_dict = open(good.clone()).unwrap();
    assert_eq!(base_dict.verify(), Ok(()));
    let rank_range = base_dict.0.layout.sections[section::RANKING].clone();
    assert!(!rank_range.is_empty());

    let mut state = 0xCAFE_BABEu64;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % bound as u64) as usize
    };
    let mut opened = 0usize;
    for _ in 0..200 {
        let mut bytes = good.clone();
        for _ in 0..1 + next(6) {
            let pos = rank_range.start + next(rank_range.len());
            bytes[pos] = next(256) as u8;
        }
        let sum = checksum(&bytes[at::CHECKSUM_START..]);
        bytes[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        let Ok(dict) = open(bytes) else {
            continue;
        };
        opened += 1;
        let _ = dict.verify();
        let engine = Engine::with_dictionary(dict);
        let reading = Reading::untyped("あめふる");
        let segments = engine.convert(&reading, 0..reading.len());
        assert_eq!(segments.first().map(|s| s.range.start), Some(0));
        assert_eq!(segments.last().map(|s| s.range.end), Some(reading.len()));
        assert!(segments.iter().all(|s| !s.candidates.is_empty()));
    }
    assert!(
        opened > 50,
        "some damaged ranking sections still open: {opened}"
    );
}
