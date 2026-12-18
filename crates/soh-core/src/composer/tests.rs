#![cfg(test)]

use super::*;

fn typed(keys: &str) -> (Composer, RomajiTable) {
    let table = RomajiTable::new();
    let mut composer = Composer::new();
    for c in keys.chars() {
        composer.insert(c, &table);
    }
    (composer, table)
}

fn display(composer: &Composer) -> String {
    let mut out = String::new();
    composer.write_display(&mut out);
    out
}

#[test]
fn the_keystroke_record_follows_the_units() {
    let (mut composer, table) = typed("kyouhasinbunnwokitteyomu");
    let reading = composer.reading();
    assert_eq!(reading.text(), "きょうはしんぶんをきってよむ");
    assert_eq!(reading.len(), 14);
    // The whole reading: exactly what was typed, not a respelling.
    assert_eq!(reading.spelling(0..14, &table), "kyouhasinbunnwokitteyomu");
    // きょう | は
    assert_eq!(reading.spelling(0..3, &table), "kyou");
    assert_eq!(reading.spelling(3..4, &table), "ha");
    // A range that cuts きょ in the middle spells the cut part from the
    // kana and keeps the keystrokes of the complete units.
    assert_eq!(reading.spelling(0..1, &table), "ki");
    assert_eq!(reading.spelling(1..4, &table), "xyouha");
    assert_eq!(reading.slice(1..4), "ょうは");
    assert_eq!(reading.slice(3..99), "");
}

#[test]
fn deleting_part_of_a_unit_drops_its_record_only() {
    let (mut composer, table) = typed("sikyo");
    assert_eq!(display(&composer), "しきょ");
    assert!(composer.delete_backward());
    assert_eq!(display(&composer), "しき");
    let reading = composer.reading();
    // し keeps `si`; き lost `kyo` and is spelled from the kana.
    assert_eq!(reading.spelling(0..2, &table), "siki");
}

#[test]
fn a_pending_spelling_survives_backspace_and_joins_the_next_key() {
    let (mut composer, table) = typed("ky");
    assert!(composer.delete_backward());
    composer.insert('a', &table);
    assert_eq!(display(&composer), "か");
    assert_eq!(composer.reading().spelling(0..1, &table), "ka");
}

#[test]
fn the_caret_moves_by_scalar_values_and_settles_the_spelling() {
    let (mut composer, table) = typed("kyoun");
    assert_eq!(display(&composer), "きょうn");
    assert_eq!(composer.caret_utf16(), 4);
    composer.move_left();
    assert_eq!(display(&composer), "きょうん");
    assert_eq!(composer.caret_utf16(), 3);
    composer.move_home();
    assert_eq!(composer.caret_utf16(), 0);
    composer.move_left();
    assert_eq!(composer.caret_utf16(), 0);
    composer.move_right();
    assert_eq!(composer.caret_utf16(), 1);
    // Typing between き and ょ.
    composer.insert('a', &table);
    assert_eq!(display(&composer), "きあょうん");
    assert_eq!(composer.caret_utf16(), 2);
    assert!(composer.delete_forward());
    assert_eq!(display(&composer), "きあうん");
    composer.move_end();
    assert_eq!(composer.caret_utf16(), 4);
    composer.move_right();
    assert_eq!(composer.caret_utf16(), 4);
    assert!(!composer.delete_forward());
    // き was cut out of きょ, so it is spelled from the kana.
    let reading = composer.reading();
    assert_eq!(reading.spelling(0..4, &table), "kiaun");
}

#[test]
fn an_uppercase_letter_keeps_everything_after_it_as_typed() {
    let (mut composer, table) = typed("kanMac1.a");
    assert_eq!(display(&composer), "かんMac1.a");
    let reading = composer.reading();
    assert_eq!(reading.spelling(0..reading.len(), &table), "kanMac1.a");
    composer.clear();
    composer.insert('a', &table);
    assert_eq!(display(&composer), "あ");
}

#[test]
fn finish_turns_a_leading_n_into_the_kana_and_keeps_the_rest() {
    for (keys, shown, finished) in [
        ("hon", "ほn", "ほん"),
        ("ny", "ny", "んy"),
        ("k", "k", "k"),
        ("kitt", "きっt", "きっt"),
        ("xt", "xt", "xt"),
    ] {
        let (mut composer, _) = typed(keys);
        assert_eq!(display(&composer), shown);
        composer.finish();
        assert_eq!(display(&composer), finished, "{keys}");
        assert_eq!(composer.pending(), "");
    }
}

#[test]
fn the_hepburn_sokuon_tch() {
    for (keys, shown) in [
        ("matcha", "まっちゃ"),
        ("tchi", "っち"),
        ("matc", "まtc"),
        ("match", "まっch"),
        ("tcya", "tちゃ"),
        ("kitte", "きって"),
        ("kitt", "きっt"),
    ] {
        let (composer, _) = typed(keys);
        assert_eq!(display(&composer), shown, "{keys}");
    }
    let (mut composer, table) = typed("matcha");
    assert_eq!(composer.reading().spelling(0..4, &table), "matcha");
}

#[test]
fn a_separator_between_digits_goes_back_to_the_typed_character() {
    for (keys, shown) in [
        ("3.", "3。"),
        ("3.5", "3.5"),
        ("1,000", "1,000"),
        ("1,000,000", "1,000,000"),
        ("10:30", "10:30"),
        ("3-5", "3-5"),
        ("1/2", "1/2"),
        // Not after a digit, or no digit after it: the table symbol.
        (".5", "。5"),
        ("a.5", "あ。5"),
        ("3.a", "3。あ"),
        ("3..5", "3。。5"),
        ("3!5", "3！5"),
        ("3~5", "3\u{301C}5"),
    ] {
        let (composer, _) = typed(keys);
        assert_eq!(display(&composer), shown, "{keys}");
    }
    let (mut composer, table) = typed("3.5");
    assert_eq!(composer.reading().spelling(0..3, &table), "3.5");
}

#[test]
fn reading_without_keystrokes_is_spelled_from_the_kana() {
    let table = RomajiTable::new();
    let reading = Reading::untyped("きょうはいしゃ");
    assert_eq!(reading.spelling(0..7, &table), "kyouhaisha");
    assert_eq!(reading.spelling(4..7, &table), "isha");
    assert!(Reading::untyped("").is_empty());
}

#[test]
fn dangling_lowercase_romaji_prefix_recombines_with_next_key() {
    // `ks` + Backspace + `a` -> か (and spelling is `ka`).
    let (mut composer, table) = typed("ks");
    assert!(composer.delete_backward());
    assert_eq!(display(&composer), "k");
    assert_eq!(composer.pending(), "");
    composer.insert('a', &table);
    assert_eq!(display(&composer), "か");
    assert_eq!(composer.reading().spelling(0..1, &table), "ka");

    // `ks` + `a` WITHOUT Backspace still produces `kさ` because pending is "s".
    let (mut composer, table) = typed("ks");
    composer.insert('a', &table);
    assert_eq!(display(&composer), "kさ");

    // `k` + Right + `a` -> か.
    let (mut composer, table) = typed("k");
    composer.move_right();
    composer.insert('a', &table);
    assert_eq!(display(&composer), "か");
    assert_eq!(composer.reading().spelling(0..1, &table), "ka");

    // `kitt` + Left + Right + `e` -> きって (and spelling is `kitte`).
    let (mut composer, table) = typed("kitt");
    composer.move_left();
    composer.move_right();
    composer.insert('e', &table);
    assert_eq!(display(&composer), "きって");
    assert_eq!(composer.reading().spelling(0..3, &table), "kitte");

    // `sh` + Left + Right + `a` -> しゃ (longest prefix len 2, spelling `sha`).
    let (mut composer, table) = typed("sh");
    composer.move_left();
    composer.move_right();
    composer.insert('a', &table);
    assert_eq!(display(&composer), "しゃ");
    assert_eq!(composer.reading().spelling(0..2, &table), "sha");

    // `xts` + Right + `u` -> っ (longest prefix len 3, spelling `xtsu`).
    let (mut composer, table) = typed("xts");
    composer.move_right();
    composer.insert('u', &table);
    assert_eq!(display(&composer), "っ");
    assert_eq!(composer.reading().spelling(0..1, &table), "xtsu");

    // `matc` + Right + `h` + `a` -> まっちゃ (`tc` Hepburn sokuon prefix).
    let (mut composer, table) = typed("matc");
    composer.move_right();
    composer.insert('h', &table);
    assert_eq!(display(&composer), "まっch");
    composer.insert('a', &table);
    assert_eq!(display(&composer), "まっちゃ");
    assert_eq!(composer.reading().spelling(0..4, &table), "matcha");

    // `ny` + Left + End + `a` -> んや (`ん` stays settled, `y` recombines).
    let (mut composer, table) = typed("ny");
    composer.move_left();
    composer.move_end();
    composer.insert('a', &table);
    assert_eq!(display(&composer), "んや");

    // `k` + Space (reading) + Escape (restore) + `a` -> か.
    let (mut composer, table) = typed("k");
    let reading = composer.reading();
    composer.restore(&reading);
    composer.insert('a', &table);
    assert_eq!(display(&composer), "か");
    assert_eq!(composer.reading().spelling(0..1, &table), "ka");

    // `xk` + Right + `a` -> xか (only `k` is pulled; `xk` is not a prefix).
    let (mut composer, table) = typed("xk");
    composer.move_right();
    composer.insert('a', &table);
    assert_eq!(display(&composer), "xか");
    assert_eq!(composer.reading().spelling(0..2, &table), "xka");

    // `kan` + Right + `a` -> かんあ (settled `ん` never rejoins).
    let (mut composer, table) = typed("kan");
    composer.move_right();
    composer.insert('a', &table);
    assert_eq!(display(&composer), "かんあ");

    // `aM` + Backspace + `ka` -> あka (literal mode preserved).
    let (mut composer, table) = typed("aM");
    assert!(composer.delete_backward());
    composer.insert('k', &table);
    composer.insert('a', &table);
    assert_eq!(display(&composer), "あka");

    // `k@` + `a` -> k@あ (symbol breaks suffix).
    let (mut composer, table) = typed("k@");
    composer.insert('a', &table);
    assert_eq!(display(&composer), "k@あ");

    // `k` + Right + `-` -> kー (non-combining table symbol settles `k` back).
    let (mut composer, table) = typed("k");
    composer.move_right();
    composer.insert('-', &table);
    assert_eq!(display(&composer), "kー");
}

#[test]
fn stray_romaji_provenance_tracks_isolated_hiragana_consonants_only() {
    // Flanked isolated stray consonant `s` in `tatoebaskonoyouni`.
    let (mut c, _t) = typed("tatoebaskonoyouni");
    let r = c.reading();
    assert_eq!(r.text(), "たとえばsこのように");
    assert!(r.has_stray_romaji());
    assert!(r.has_stray_romaji_in(0..5));
    assert!(!r.has_stray_romaji_in(5..r.len()));
    let strays = r.stray_romaji_in(0..r.len());
    assert_eq!(strays.len(), 1);
    assert_eq!(strays[0].local_idx, 4);
    assert_eq!(strays[0].ch, 's');
    assert_eq!(strays[0].prev_key, Some('a'));
    assert_eq!(strays[0].next_key, Some('k'));

    // Sub-range starting right at `s` excludes it (no left kana inside range).
    assert!(r.stray_romaji_in(4..r.len()).is_empty());

    // Normal clean kana: O(1) guard is false.
    let (mut c, _t) = typed("tatoebakonoyouni");
    let r = c.reading();
    assert!(!r.has_stray_romaji());
    assert!(r.stray_romaji_in(0..r.len()).is_empty());

    // Leading consonant (`p値`, `c言語`, `jキー`) is excluded (pos 0).
    let (mut c, _t) = typed("jki-woosu");
    let r = c.reading();
    assert!(r.stray_romaji_in(0..r.len()).is_empty());

    // Trailing consonant settled by finish() is excluded.
    let (mut c, _t) = typed("tatoebas");
    let r = c.reading();
    assert!(!r.has_stray_romaji());
    assert!(r.stray_romaji_in(0..r.len()).is_empty());

    // Multi-letter ASCII sequences (`pdf`, `js`) are excluded.
    let (mut c, _t) = typed("korehapdffairu");
    let r = c.reading();
    assert!(r.stray_romaji_in(0..r.len()).is_empty());

    // Uppercase Shift literal mode is excluded.
    let (mut c, _t) = typed("konoSsaizu");
    let r = c.reading();
    assert!(!r.has_stray_romaji());
    assert!(r.stray_romaji_in(0..r.len()).is_empty());

    // Reconversion / untyped readings are excluded.
    let r = Reading::untyped("たとえばsこのように");
    assert!(!r.has_stray_romaji());
    assert!(r.stray_romaji_in(0..r.len()).is_empty());

    // Reclaiming pending consonant after Backspace clears stray flag.
    let (mut c, t) = typed("tatoebask");
    assert!(c.delete_backward());
    c.insert('a', &t);
    let r = c.reading();
    assert_eq!(r.text(), "たとえばさ");
    assert!(!r.has_stray_romaji());

    // Pre-punctuation V-C transposition (`...natteimasuak?` -> `...なっていますあk？`).
    let (mut c, _t) = typed("kochirasaikaikanouninatteimasuak?");
    let r = c.reading();
    assert_eq!(r.text(), "こちらさいかいかのうになっていますあk？");
    let strays = r.stray_romaji_in(0..r.len());
    assert_eq!(strays.len(), 1);
    assert_eq!(strays[0].ch, 'k');
    assert_eq!(strays[0].prev_pure_vowel, Some('a'));
    assert!(!strays[0].allow_deletion);

    // Clause-final V-C transposition (`...natteimasuak` -> `...なっていますあk`).
    let (mut c, t) = typed("kochirasaikaikanouninatteimasuak");
    let r = c.reading();
    assert_eq!(r.text(), "こちらさいかいかのうになっていますあk");
    assert!(!r.has_stray_romaji());
    assert!(r.has_recoverable_stray_romaji());
    let strays = r.stray_romaji_in(0..r.len());
    assert_eq!(strays.len(), 1);
    assert_eq!(strays[0].ch, 'k');
    assert_eq!(strays[0].prev_pure_vowel, Some('a'));
    assert!(!strays[0].allow_deletion);
    // Escape restore + typing `a` still reclaims `k` into `か` without loss.
    c.restore(&r);
    c.insert('a', &t);
    assert_eq!(c.reading().text(), "こちらさいかいかのうになっていますあか");
}

#[test]
fn n_omission_sites_track_live_romaji_provenance_only() {
    use super::apply_n_omission_sites;

    // Pattern A: `unyou` -> `うにょう` has one `nyo -> んよ` site at 1..3.
    let (mut c, _t) = typed("unyou");
    let r = c.reading();
    assert_eq!(r.text(), "うにょう");
    assert!(r.has_n_omission_site());
    let sites = r.n_omission_sites_in(0..r.len());
    assert_eq!(sites.len(), 1);
    assert_eq!((sites[0].local_start, sites[0].local_len), (1, 2));
    assert_eq!(sites[0].replacement, "んよ");
    let (expanded, map, anchors) = apply_n_omission_sites(r.text(), &sites);
    assert_eq!(expanded, "うんよう");
    assert_eq!(map, vec![0, 1, 2, 3]);
    assert_eq!(anchors, vec![(1, 2, 3)]);

    // Chained 2-site Pattern A: `shikenunyou` -> `しけぬにょう` -> `しけんうんよう`.
    let (mut c, _t) = typed("shikenunyou");
    let r = c.reading();
    assert_eq!(r.text(), "しけぬにょう");
    let sites = r.n_omission_sites_in(0..r.len());
    assert_eq!(sites.len(), 2);
    let (expanded, map, _) = apply_n_omission_sites(r.text(), &sites);
    assert_eq!(expanded, "しけんうんよう");
    assert_eq!(map, vec![0, 1, 2, 2, 3, 4, 5]);

    // Pattern B: `annai` -> `あんあい` (`nn` + `a` -> `んな`) -> `あんない`.
    let (mut c, _t) = typed("annai");
    let r = c.reading();
    assert_eq!(r.text(), "あんあい");
    assert!(r.has_n_omission_site());
    let sites = r.n_omission_sites_in(0..r.len());
    assert_eq!(sites.len(), 1);
    assert_eq!((sites[0].local_start, sites[0].local_len), (2, 1));
    assert_eq!(sites[0].replacement, "な");
    let (expanded, map, _) = apply_n_omission_sites(r.text(), &sites);
    assert_eq!(expanded, "あんない");
    assert_eq!(map, vec![0, 1, 2, 3]);

    // Explicit apostrophe `an'ai`, word-initial `namae`, post-`ん`/`っ` `anna` (`n'`/`nn+no`),
    // and reconverted `Reading::untyped` must NOT mark an omission site.
    let (mut c_apos, _) = typed("an'ai");
    assert!(!c_apos.reading().has_n_omission_site());
    let (mut c_init, _) = typed("namae");
    assert!(!c_init.reading().has_n_omission_site());
    let (mut c_triple, _) = typed("annnai");
    assert!(!c_triple.reading().has_n_omission_site());
    assert!(!Reading::untyped("うにょう").has_n_omission_site());
    assert!(!Reading::untyped("あんあい").has_n_omission_site());
}
