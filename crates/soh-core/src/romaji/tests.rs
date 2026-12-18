#![cfg(test)]

use super::*;

#[test]
fn no_key_is_a_proper_prefix_of_another_key() {
    let table = RomajiTable::new();
    for &(romaji, _) in TABLE {
        assert!(
            !table.is_prefix(romaji),
            "a complete spelling must not also be a prefix (table row {romaji:?})"
        );
    }
}

#[test]
fn keys_are_unique_ascii_and_values_are_not_empty() {
    let mut seen = HashSet::new();
    for &(romaji, kana) in TABLE {
        assert!(seen.insert(romaji), "duplicate table row {romaji:?}");
        assert!(romaji.is_ascii() && !romaji.is_empty());
        assert!(!romaji.chars().any(|c| c.is_ascii_uppercase()));
        assert!(!kana.is_empty());
        assert!(
            kana.chars().count() <= 2,
            "unit_spelling looks at two characters"
        );
    }
}

#[test]
fn a_lone_n_waits_for_more_input() {
    let table = RomajiTable::new();
    assert_eq!(table.lookup("n"), None);
    assert!(table.is_prefix("n"));
}

#[test]
fn start_characters() {
    let table = RomajiTable::new();
    for c in [
        'a', 'k', 'q', 'A', 'Z', '0', '9', '-', ',', '.', '!', '?', '(', ')', '[', ']', '/', '~',
        ':', ';',
    ] {
        assert!(table.can_start(c), "{c:?} starts a composition");
    }
    for c in [' ', '\'', '@', '#', '"', '+', '=', '\\', 'あ', '🍣', '１'] {
        assert!(!table.can_start(c), "{c:?} does not start a composition");
    }
}

#[test]
fn the_symbols_of_the_contract_table() {
    let table = RomajiTable::new();
    let rows = [
        (",", "、"),
        (".", "。"),
        ("-", "ー"),
        ("!", "！"),
        ("?", "？"),
        ("(", "（"),
        (")", "）"),
        ("[", "「"),
        ("]", "」"),
        ("/", "・"),
        ("~", "\u{301C}"),
        (":", "："),
        (";", "；"),
    ];
    for (key, symbol) in rows {
        assert_eq!(table.lookup(key), Some(symbol));
    }
}

#[test]
fn romanize_uses_the_first_spelling_of_the_table() {
    let table = RomajiTable::new();
    let cases = [
        ("かんじ", "kanji"),
        ("へにょ", "henyo"),
        ("にほんご", "nihongo"),
        ("しんぶん", "shinbun"),
        ("きって", "kitte"),
        ("ちゃっと", "chatto"),
        ("つづく", "tsuduku"),
        ("ふじ", "fuji"),
        ("ぽすたー", "posuta-"),
        ("おんな", "onnna"),
        ("ほんや", "honnya"),
        ("ほんを", "honwo"),
        ("っ", "xtu"),
        ("あっ", "axtu"),
        ("あっな", "axtuna"),
        ("ぁゃ", "xaxya"),
        ("ゔぁ", "va"),
        ("3にん。", "3nin."),
        ("Mac", "Mac"),
        ("ゐ漢", "ゐ漢"),
        ("", ""),
    ];
    for (kana, romaji) in cases {
        assert_eq!(table.romanize(kana), romaji, "{kana}");
    }
}
