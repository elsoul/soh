//! Romaji-to-kana (contract section 4.3), observed through a session the way
//! a host sees it: the preedit after each key, and what Enter commits.

mod common;

use common::{enter_commits, preedit_of, Typist};
use soh_core::{Key, State};

fn assert_preedits(cases: &[(&str, &str)]) {
    for &(keys, expected) in cases {
        assert_eq!(preedit_of(keys), expected, "typing {keys:?}");
    }
}

#[test]
fn vowels_and_basic_syllables() {
    assert_preedits(&[
        ("a", "あ"),
        ("aiueo", "あいうえお"),
        ("kakikukeko", "かきくけこ"),
        ("sasisuseso", "さしすせそ"),
        ("tatituteto", "たちつてと"),
        ("naninuneno", "なにぬねの"),
        ("hahihuheho", "はひふへほ"),
        ("mamimumemo", "まみむめも"),
        ("yayuyo", "やゆよ"),
        ("rarirurero", "らりるれろ"),
        ("wawo", "わを"),
    ]);
}

#[test]
fn hepburn_and_kunrei_spellings_give_the_same_kana() {
    assert_preedits(&[
        ("shi", "し"),
        ("si", "し"),
        ("chi", "ち"),
        ("ti", "ち"),
        ("tsu", "つ"),
        ("tu", "つ"),
        ("fu", "ふ"),
        ("hu", "ふ"),
        ("ji", "じ"),
        ("zi", "じ"),
        ("sha", "しゃ"),
        ("sya", "しゃ"),
        ("shu", "しゅ"),
        ("syu", "しゅ"),
        ("sho", "しょ"),
        ("syo", "しょ"),
        ("cha", "ちゃ"),
        ("tya", "ちゃ"),
        ("chu", "ちゅ"),
        ("tyu", "ちゅ"),
        ("cho", "ちょ"),
        ("tyo", "ちょ"),
        ("ja", "じゃ"),
        ("zya", "じゃ"),
        ("jya", "じゃ"),
        ("ju", "じゅ"),
        ("zyu", "じゅ"),
        ("jyu", "じゅ"),
        ("jo", "じょ"),
        ("zyo", "じょ"),
        ("jyo", "じょ"),
    ]);
}

#[test]
fn voiced_and_semi_voiced_syllables() {
    assert_preedits(&[
        ("gagigugego", "がぎぐげご"),
        ("zazizuzezo", "ざじずぜぞ"),
        ("dadidudedo", "だぢづでど"),
        ("babibubebo", "ばびぶべぼ"),
        ("papipupepo", "ぱぴぷぺぽ"),
        ("vu", "ゔ"),
    ]);
}

#[test]
fn contracted_sounds() {
    assert_preedits(&[
        ("kyakyukyo", "きゃきゅきょ"),
        ("gyagyugyo", "ぎゃぎゅぎょ"),
        ("nyanyunyo", "にゃにゅにょ"),
        ("hyahyuhyo", "ひゃひゅひょ"),
        ("byabyubyo", "びゃびゅびょ"),
        ("pyapyupyo", "ぴゃぴゅぴょ"),
        ("myamyumyo", "みゃみゅみょ"),
        ("ryaryuryo", "りゃりゅりょ"),
        ("kyou", "きょう"),
        ("toukyou", "とうきょう"),
        ("henyo", "へにょ"),
        ("fa", "ふぁ"),
        ("fi", "ふぃ"),
        ("thi", "てぃ"),
        ("dhi", "でぃ"),
        ("she", "しぇ"),
        ("che", "ちぇ"),
        ("je", "じぇ"),
    ]);
}

#[test]
fn pending_romaji_stays_visible_at_the_end() {
    // Contract 4.3: `k` -> k, `ka` -> か, `kan` -> かn.
    assert_preedits(&[
        ("k", "k"),
        ("ka", "か"),
        ("kan", "かn"),
        ("ky", "ky"),
        ("kya", "きゃ"),
        ("sh", "sh"),
        ("ts", "ts"),
        ("xts", "xts"),
        ("kany", "かny"),
        ("kanya", "かにゃ"),
    ]);
}

#[test]
fn n_becomes_the_moraic_nasal() {
    assert_preedits(&[
        // `nn` and `n'`.
        ("kann", "かん"),
        ("kan'", "かん"),
        ("kan'i", "かんい"),
        ("kan'ya", "かんや"),
        // `nn` is consumed whole, so a following な-row kana needs its own n.
        ("konnnichiha", "こんにちは"),
        ("konnichiha", "こんいちは"),
        ("annnai", "あんない"),
        // n before a consonant other than n and y.
        ("shinbu", "しんぶ"),
        ("kanji", "かんじ"),
        ("nihongo", "にほんご"),
        ("kanpai", "かんぱい"),
        ("sanma", "さんま"),
        ("onsen", "おんせn"),
        // n before a vowel or y is not ん.
        ("kani", "かに"),
        ("kanyu", "かにゅ"),
    ]);
}

#[test]
fn a_trailing_n_becomes_the_moraic_nasal_when_the_reading_is_fixed() {
    // While composing the n is still pending...
    assert_eq!(preedit_of("shinbun"), "しんぶn");
    assert_eq!(preedit_of("hon"), "ほn");
    // ...and Enter commits it as ん.
    assert_eq!(enter_commits("shinbun"), "しんぶん");
    assert_eq!(enter_commits("hon"), "ほん");
    assert_eq!(enter_commits("n"), "ん");

    // Space fixes the reading the same way.
    let mut typist = Typist::new();
    typist.type_str("shinbun");
    let converting = typist.key(Key::Space);
    assert_eq!(converting.state, State::Converting);
    let candidates = typist.candidates();
    assert!(candidates.iter().all(|c| c.reading == "しんぶん"));
    assert_eq!(candidates[0].text, "しんぶん");
    // Returning to the composition keeps ん; it does not turn back into n.
    let back = typist.key(Key::Escape);
    assert_eq!(back.preedit, "しんぶん");
}

#[test]
fn n_before_a_character_that_is_not_romaji_is_also_the_moraic_nasal() {
    // Contract 4.3: n followed by anything other than a vowel, y or n is ん.
    // That covers punctuation, digits, uppercase letters and non-ASCII text,
    // not only consonants.
    assert_preedits(&[
        ("hon.", "ほん。"),
        ("hon,", "ほん、"),
        ("kon-", "こんー"),
        ("hon1", "ほん1"),
        ("honA", "ほんA"),
        ("hon!", "ほん！"),
        ("hon@", "ほん@"),
        ("honあ", "ほんあ"),
    ]);
}

#[test]
fn doubled_consonants_give_the_sokuon() {
    assert_preedits(&[
        ("kitte", "きって"),
        ("zasshi", "ざっし"),
        ("happa", "はっぱ"),
        ("itta", "いった"),
        ("gakkou", "がっこう"),
        ("kocchi", "こっち"),
        ("hyakka", "ひゃっか"),
        ("kk", "っk"),
        ("tt", "っt"),
        ("tta", "った"),
        ("ssha", "っしゃ"),
        ("jja", "っじゃ"),
        // n is the exception: nn is ん, never っ.
        ("anna", "あんあ"),
    ]);
}

#[test]
fn small_kana_use_an_x_or_l_prefix() {
    assert_preedits(&[
        ("xa", "ぁ"),
        ("la", "ぁ"),
        ("xi", "ぃ"),
        ("li", "ぃ"),
        ("xu", "ぅ"),
        ("lu", "ぅ"),
        ("xe", "ぇ"),
        ("le", "ぇ"),
        ("xo", "ぉ"),
        ("lo", "ぉ"),
        ("xtu", "っ"),
        ("ltu", "っ"),
        ("xtsu", "っ"),
        ("ltsu", "っ"),
        ("xya", "ゃ"),
        ("lyu", "ゅ"),
        ("xyo", "ょ"),
        ("kixya", "きゃ"),
        ("altu", "あっ"),
    ]);
}

#[test]
fn long_vowel_mark_and_punctuation() {
    assert_preedits(&[
        ("-", "ー"),
        (",", "、"),
        (".", "。"),
        ("ra-me", "らーめ"),
        ("posuta-", "ぽすたー"),
        ("posuta-wosuru", "ぽすたーをする"),
        ("hai,sou.", "はい、そう。"),
        ("ko-hi-", "こーひー"),
    ]);
}

#[test]
fn spellings_that_are_not_kana_stay_as_typed() {
    assert_preedits(&[
        ("q", "q"),
        ("qqq", "qqq"),
        ("kz", "kz"),
        ("kza", "kざ"),
        ("bcdfg", "bcdfg"),
        ("c", "c"),
        ("ca", "cあ"),
        ("kyz", "kyz"),
        ("ka1", "か1"),
        ("k1", "k1"),
        ("a'", "あ'"),
        ("ka@#", "か@#"),
        ("a\"b", "あ\"b"),
        ("x1", "x1"),
        ("sh1", "sh1"),
    ]);
    // Nothing is dropped: Enter commits every typed character.
    assert_eq!(enter_commits("kz"), "kz");
    assert_eq!(enter_commits("k"), "k");
    assert_eq!(enter_commits("xts"), "xts");
    assert_eq!(enter_commits("sh"), "sh");
    // A pending `n` that never got its vowel is ん, the rest stays as typed.
    assert_eq!(enter_commits("ny"), "んy");
    assert_eq!(preedit_of("nyk"), "んyk");
}

#[test]
fn every_keystroke_stays_visible_in_some_form() {
    // No key is silently dropped: each typed character either extends the
    // preedit or turns pending romaji into kana, so the preedit is never
    // empty and never shrinks to nothing while typing.
    for keys in [
        "kz", "qwrtp", "nnn", "xxx", "lll", "www", "yyy", "n'n'", "a-b,c.d",
    ] {
        let mut typist = Typist::new();
        for (index, c) in keys.chars().enumerate() {
            let seen = typist.char(c);
            assert!(seen.handled, "{keys:?}[{index}]");
            assert_eq!(seen.state, State::Composing, "{keys:?}[{index}]");
            assert!(!seen.preedit.is_empty(), "{keys:?}[{index}]");
        }
    }
}

#[test]
fn after_an_uppercase_letter_everything_is_kept_as_typed() {
    assert_preedits(&[
        ("A", "A"),
        ("NHK", "NHK"),
        ("Mac", "Mac"),
        ("GitHub", "GitHub"),
        ("README.md", "README.md"),
        ("Ka", "Ka"),
        ("kA", "kA"),
        ("Tokyo", "Tokyo"),
        ("SHI", "SHI"),
        // Digits and the symbols of the table too.
        ("A1-2,3.", "A1-2,3."),
        ("V(x)[y]/z~:;!?", "V(x)[y]/z~:;!?"),
        // What was typed before the uppercase letter does not change.
        ("aIu", "あIu"),
        ("kaMac", "かMac"),
        ("konMac", "こんMac"),
        ("hon.Mac.", "ほん。Mac."),
    ]);
    assert_eq!(enter_commits("NHK"), "NHK");
    assert_eq!(enter_commits("kyouhaMacwotukau"), "きょうはMacwotukau");

    // The mode ends with the composition, however it ends.
    let mut typist = Typist::new();
    typist.type_str("Mac");
    typist.key(Key::Enter);
    assert_eq!(typist.type_str("ka").preedit, "か");
    typist.key(Key::Escape);
    typist.type_str("Mac");
    typist.key(Key::Escape);
    assert_eq!(typist.type_str("ka").preedit, "か");
    typist.cancel();
    typist.type_str("Mac");
    typist.commit();
    assert_eq!(typist.type_str("ka").preedit, "か");
    typist.cancel();
    // Deleting the uppercase letter does not end it, and neither does going
    // through a conversion and back.
    typist.type_str("Ma");
    typist.key(Key::Backspace);
    typist.key(Key::Backspace);
    assert_eq!(typist.snapshot().state, State::Idle);
    assert_eq!(typist.type_str("ka").preedit, "か");
    typist.cancel();
    typist.type_str("aM");
    typist.key(Key::Backspace);
    assert_eq!(typist.type_str("ka").preedit, "あka");
    typist.key(Key::Space);
    typist.key(Key::Escape);
    assert_eq!(typist.type_str("ki").preedit, "あkaki");
    // A conversion that is committed by the next character starts afresh.
    typist.key(Key::Space);
    let next = typist.char('k');
    assert_eq!(next.commit, "あkaki");
    assert_eq!(typist.char('a').preedit, "か");
}

#[test]
fn loanword_spellings() {
    assert_preedits(&[
        ("fa", "ふぁ"),
        ("fi", "ふぃ"),
        ("fe", "ふぇ"),
        ("fo", "ふぉ"),
        ("she", "しぇ"),
        ("che", "ちぇ"),
        ("je", "じぇ"),
        ("thi", "てぃ"),
        ("dhi", "でぃ"),
        ("wi", "うぃ"),
        ("we", "うぇ"),
        ("va", "ゔぁ"),
        ("vi", "ゔぃ"),
        ("vu", "ゔ"),
        ("ve", "ゔぇ"),
        ("vo", "ゔぉ"),
        ("fairu", "ふぁいる"),
        ("chekku", "ちぇっく"),
        ("pa-thi-", "ぱーてぃー"),
    ]);
}

#[test]
fn the_hepburn_sokuon_tch() {
    assert_preedits(&[
        ("matcha", "まっちゃ"),
        ("tchi", "っち"),
        ("kotchi", "こっち"),
        // Until the `h` arrives the keys are shown as typed.
        ("mat", "まt"),
        ("matc", "まtc"),
        ("match", "まっch"),
    ]);
    assert_eq!(enter_commits("matc"), "まtc");
    assert_eq!(enter_commits("matcha"), "まっちゃ");
}

#[test]
fn digits_are_kept_and_start_a_composition() {
    assert_preedits(&[
        ("3", "3"),
        ("3nin", "3にn"),
        ("123", "123"),
        ("2026nen", "2026ねn"),
        ("ka1ki2", "か1き2"),
        ("n1", "ん1"),
    ]);
    assert_eq!(enter_commits("3nin"), "3にん");
    assert_eq!(enter_commits("123"), "123");
}

#[test]
fn the_symbols_of_the_table() {
    let rows = [
        (',', "、"),
        ('.', "。"),
        ('-', "ー"),
        ('!', "！"),
        ('?', "？"),
        ('(', "（"),
        (')', "）"),
        ('[', "「"),
        (']', "」"),
        ('/', "・"),
        ('~', "\u{301C}"),
        (':', "："),
        (';', "；"),
    ];
    for (key, symbol) in rows {
        // From idle the symbol starts a composition.
        let mut typist = Typist::new();
        let seen = typist.char(key);
        assert!(seen.handled, "{key:?}");
        assert_eq!(seen.state, State::Composing, "{key:?}");
        assert_eq!(seen.preedit, symbol, "{key:?}");
        assert_eq!(typist.key(Key::Enter).commit, symbol, "{key:?}");
        // After kana it is appended.
        assert_eq!(preedit_of(&format!("a{key}")), format!("あ{symbol}"));
    }
    assert_preedits(&[
        ("[hai]", "「はい」"),
        ("(a/i)", "（あ・い）"),
        ("e?un!", "え？うん！"),
        ("a~i", "あ\u{301C}い"),
    ]);
}

#[test]
fn symbols_outside_the_table_do_not_start_a_composition_but_are_kept_inside_one() {
    for c in [
        '@', '#', '"', '\'', '$', '%', '&', '*', '+', '=', '<', '>', '_', '`', '{', '|', '}', '^',
        '\\',
    ] {
        let mut typist = Typist::new();
        let before = typist.snapshot();
        let seen = typist.char(c);
        assert!(!seen.handled, "{c:?} is left to the application while idle");
        assert_eq!(seen, before, "{c:?}");
        typist.type_str("a");
        let seen = typist.char(c);
        assert!(seen.handled, "{c:?}");
        assert_eq!(seen.preedit, format!("あ{c}"), "{c:?}");
    }
    // Non-ASCII text is treated the same way.
    for c in ['あ', '漢', 'é', '１', '🍣', '\u{3000}'] {
        let mut typist = Typist::new();
        assert!(!typist.char(c).handled, "{c:?}");
        assert_eq!(typist.snapshot().state, State::Idle);
        typist.type_str("a");
        assert_eq!(typist.char(c).preedit, format!("あ{c}"), "{c:?}");
    }
}

#[test]
fn a_separator_typed_between_digits_stays_half_width() {
    assert_preedits(&[
        // Shown as the table symbol first...
        ("3.", "3。"),
        ("1,", "1、"),
        ("10:", "10："),
        ("3-", "3ー"),
        ("1/", "1・"),
        // ...and put back when a digit follows.
        ("3.5", "3.5"),
        ("1,000", "1,000"),
        ("1,000,000", "1,000,000"),
        ("10:30", "10:30"),
        ("3-5", "3-5"),
        ("1/2", "1/2"),
        ("3.14.15", "3.14.15"),
        ("yaku3.5", "やく3.5"),
        // Not after a digit, or not followed by one: the table symbol.
        (".5", "。5"),
        ("a.5", "あ。5"),
        ("3.a", "3。あ"),
        ("3..5", "3。。5"),
        ("ra-5", "らー5"),
        // Only these five separators.
        ("3!5", "3！5"),
        ("3~5", "3\u{301C}5"),
        ("3;5", "3；5"),
    ]);
    assert_eq!(enter_commits("3.5"), "3.5");
    assert_eq!(enter_commits("3."), "3。");
    // The check looks at what is before the caret when the digit is typed.
    let mut typist = Typist::new();
    typist.type_str("3.");
    typist.key(Key::Backspace);
    typist.type_str(".");
    assert_eq!(typist.type_str("5").preedit, "3.5");
}

#[test]
fn non_ascii_characters_are_kept_as_they_are_while_composing() {
    let mut typist = Typist::new();
    typist.type_str("ka");
    assert_eq!(typist.char('あ').preedit, "かあ");
    assert_eq!(typist.char('é').preedit, "かあé");
    assert_eq!(typist.char('k').preedit, "かあék");
    // A character outside the BMP ends the pending romaji and is kept; the
    // UTF-16 length counts it as two units.
    let seen = typist.char('🍣');
    assert_eq!(seen.preedit, "かあék🍣");
    assert_eq!(seen.preedit_len_utf16, 6);
    let seen = typist.char('𠮷');
    assert_eq!(seen.preedit, "かあék🍣𠮷");
    assert_eq!(seen.preedit_len_utf16, 8);
    assert_eq!(seen.caret_utf16, 8);
    // A combining mark is one more scalar value and one more unit.
    let seen = typist.char('\u{3099}');
    assert_eq!(seen.preedit_len_utf16, 9);
}

#[test]
fn backspace_removes_one_scalar_value_of_the_displayed_text() {
    let mut typist = Typist::new();

    // Pending romaji goes first, one keystroke at a time.
    typist.type_str("kan");
    assert_eq!(typist.key(Key::Backspace).preedit, "か");
    typist.type_str("ky");
    assert_eq!(typist.key(Key::Backspace).preedit, "かk");
    assert_eq!(typist.key(Key::Backspace).preedit, "か");
    let idle = typist.key(Key::Backspace);
    assert_eq!(idle.state, State::Idle);
    assert_eq!(idle.preedit, "");

    // A contracted sound is two scalar values: one Backspace removes ゃ.
    typist.type_str("kya");
    assert_eq!(typist.key(Key::Backspace).preedit, "き");
    typist.cancel();

    typist.type_str("kitte");
    assert_eq!(typist.key(Key::Backspace).preedit, "きっ");
    assert_eq!(typist.key(Key::Backspace).preedit, "き");
    typist.cancel();

    // A character outside the BMP is one scalar value (two UTF-16 units) and
    // is removed whole.
    typist.type_str("a");
    let seen = typist.char('𠮷');
    assert_eq!((seen.preedit.as_str(), seen.preedit_len_utf16), ("あ𠮷", 3));
    let seen = typist.key(Key::Backspace);
    assert_eq!((seen.preedit.as_str(), seen.preedit_len_utf16), ("あ", 1));

    // Typing continues normally after a Backspace.
    assert_eq!(typist.type_str("ka").preedit, "あか");
}

#[test]
fn dangling_lowercase_prefix_recombines_through_session() {
    // `ks` + Backspace + `a` -> か, and alphanumeric forms use `ka` / `ｋａ`.
    let mut typist = Typist::typed("ks");
    assert_eq!(typist.key(Key::Backspace).preedit, "k");
    assert_eq!(typist.char('a').preedit, "か");
    assert_eq!(typist.control('l').preedit, "ｋａ");
    assert_eq!(typist.control(':').preedit, "ka");

    // `ks` + `a` without Backspace keeps `kさ`.
    let mut typist = Typist::typed("ks");
    assert_eq!(typist.char('a').preedit, "kさ");

    // `k` + Right + `a` -> か.
    let mut typist = Typist::typed("k");
    typist.key(Key::Right);
    assert_eq!(typist.char('a').preedit, "か");

    // `kitt` + Left + Right + `e` -> きって.
    let mut typist = Typist::typed("kitt");
    typist.key(Key::Left);
    typist.key(Key::Right);
    assert_eq!(typist.char('e').preedit, "きって");
    assert_eq!(typist.control(':').preedit, "kitte");

    // `sh` + Left + Right + `a` -> しゃ.
    let mut typist = Typist::typed("sh");
    typist.key(Key::Left);
    typist.key(Key::Right);
    assert_eq!(typist.char('a').preedit, "しゃ");
    assert_eq!(typist.control(':').preedit, "sha");

    // `ny` + Left + End + `a` -> んや.
    let mut typist = Typist::typed("ny");
    typist.key(Key::Left);
    typist.key(Key::End);
    assert_eq!(typist.char('a').preedit, "んや");

    // `k` + Space + Escape + `a` -> か.
    let mut typist = Typist::typed("k");
    typist.key(Key::Space);
    typist.key(Key::Escape);
    assert_eq!(typist.char('a').preedit, "か");
    assert_eq!(typist.control('l').preedit, "ｋａ");
    assert_eq!(typist.control(':').preedit, "ka");

    // `xk` + Right + `a` -> xか (only `k` recombines).
    let mut typist = Typist::typed("xk");
    typist.key(Key::Right);
    assert_eq!(typist.char('a').preedit, "xか");

    // `kan` + Right + `a` -> かんあ (`ん` is kana, does not recombine).
    let mut typist = Typist::typed("kan");
    typist.key(Key::Right);
    assert_eq!(typist.char('a').preedit, "かんあ");

    // `aM` + Backspace + `ka` -> あka (as-typed mode preserved).
    let mut typist = Typist::typed("aM");
    typist.key(Key::Backspace);
    assert_eq!(typist.type_str("ka").preedit, "あka");

    // `k@` + `a` -> k@あ (symbol breaks suffix).
    let mut typist = Typist::typed("k@");
    assert_eq!(typist.char('a').preedit, "k@あ");

    // `k` + Right + `-` -> kー.
    let mut typist = Typist::typed("k");
    typist.key(Key::Right);
    assert_eq!(typist.char('-').preedit, "kー");
}
