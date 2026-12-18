use super::*;

#[test]
fn utf16_len_counts_code_units_not_bytes_or_scalars() {
    assert_eq!(utf16_len(""), 0);
    assert_eq!(utf16_len("abc"), 3);
    assert_eq!(utf16_len("かんじ"), 3);
    // U+20BB7 and U+1F363 need a surrogate pair each.
    assert_eq!(utf16_len("𠮷"), 2);
    assert_eq!(utf16_len("🍣"), 2);
    let name = "𠮷野家";
    assert_eq!(name.chars().count(), 3);
    assert_eq!(name.len(), 10);
    assert_eq!(utf16_len(name), 4);
    // A combining mark is its own code unit.
    assert_eq!(utf16_len("か\u{3099}"), 2);
}

#[test]
fn utf16_len_matches_the_standard_encoder() {
    for text in ["", "a", "ぽすたー", "𠮷野家", "🍣🍣", "e\u{301}", "A𠮷b🍣c"] {
        assert_eq!(utf16_len(text) as usize, text.encode_utf16().count());
    }
}

#[test]
fn katakana_and_hiragana_conversion() {
    assert_eq!(to_katakana("にほんご"), "ニホンゴ");
    assert_eq!(to_katakana("ぽすたーをする"), "ポスターヲスル");
    assert_eq!(to_katakana("へにょ"), "ヘニョ");
    assert_eq!(to_katakana("ゔぁ"), "ヴァ");
    assert_eq!(to_katakana("ぁゖ"), "ァヶ");
    assert_eq!(to_katakana("kあ1、。"), "kア1、。");
    assert_eq!(to_hiragana("ポスターヲスル"), "ぽすたーをする");
    assert_eq!(to_hiragana("ヴァヶ"), "ゔぁゖ");
    assert_eq!(to_hiragana("Macのキー1"), "Macのきー1");
    assert_eq!(
        kata_reading_to_hiragana("ゾウダイ\u{FF5E}ー"),
        "ぞうだい〜ー"
    );
    assert!(has_hiragana("3にん"));
    assert!(!has_hiragana("Mac。ー"));
    for with_kana in ["あ", "ア", "3にん", "ぽすたー", "ヽ", "ゝ", "Macの"] {
        assert!(has_kana(with_kana), "{with_kana}");
    }
    for without_kana in ["", "123", "Mac", "。", "ー", "3ー", "Mac。ー", "漢字", "〜"] {
        assert!(!has_kana(without_kana), "{without_kana}");
    }
}

#[test]
fn shared_kanji_pure_kana_and_mora_predicates() {
    assert!(is_kanji('増'));
    assert!(is_kanji('々'));
    assert!(!is_kanji('𠮷'));
    assert!(is_cjk_ideograph('増'));
    assert!(is_cjk_ideograph('𠮷'));
    assert!(is_cjk_ideograph('々'));
    assert!(is_kanji_numeral('三'));
    assert!(is_kanji_numeral('兆'));
    assert!(!is_kanji_numeral('京'));
    assert!(is_pure_kana("ワンオンワン"));
    assert!(is_pure_kana("えすでぃーじーず・ー"));
    assert!(!is_pure_kana("Web会議"));
    assert!(!is_pure_kana(""));
    assert_eq!(reading_mora_count("きょう"), 2);
    assert_eq!(reading_mora_count("ぞうだい"), 4);
    assert_eq!(reading_mora_count("ちゅうしょく"), 4);
}

#[test]
fn half_width_katakana_conversion() {
    assert_eq!(to_half_width_katakana("かんじ"), "ｶﾝｼﾞ");
    assert_eq!(to_half_width_katakana("へにょ"), "ﾍﾆｮ");
    assert_eq!(to_half_width_katakana("ぽすたー"), "ﾎﾟｽﾀｰ");
    assert_eq!(to_half_width_katakana("ゔぁっ"), "ｳﾞｧｯ");
    assert_eq!(to_half_width_katakana("3にん、「を」。"), "3ﾆﾝ､｢ｦ｣｡");
    assert_eq!(to_half_width_katakana("あ！？"), "ｱ!?");
    // No half-width form: kept as full-width katakana.
    assert_eq!(to_half_width_katakana("ゎゐ"), "ヮヰ");
}

#[test]
fn width_conversion() {
    assert_eq!(to_full_width("Mac 123!"), "Ｍａｃ\u{3000}１２３！");
    assert_eq!(to_full_width("かな"), "かな");
    assert_eq!(to_half_width("Ｍａｃ１２３"), "Mac123");
    assert_eq!(to_half_width("、。ー「」・〜！？（）：；"), ",.-[]/~!?():;");
    assert_eq!(to_half_width("かな漢字"), "かな漢字");
}

#[test]
fn kanji_numerals() {
    for (digits, number, each) in [
        ("0", Some("〇"), "〇"),
        ("3", Some("三"), "三"),
        ("10", Some("十"), "一〇"),
        ("11", Some("十一"), "一一"),
        ("123", Some("百二十三"), "一二三"),
        ("2026", Some("二千二十六"), "二〇二六"),
        ("1000", Some("千"), "一〇〇〇"),
        ("10000", Some("一万"), "一〇〇〇〇"),
        ("10500", Some("一万五百"), "一〇五〇〇"),
        ("100000000", Some("一億"), "一〇〇〇〇〇〇〇〇"),
        (
            "9999999999999999",
            Some("九千九百九十九兆九千九百九十九億九千九百九十九万九千九百九十九"),
            "九九九九九九九九九九九九九九九九",
        ),
        // Not a number written the usual way: digit by digit only.
        ("007", None, "〇〇七"),
        ("00", None, "〇〇"),
        (
            "10000000000000000",
            None,
            "一〇〇〇〇〇〇〇〇〇〇〇〇〇〇〇〇",
        ),
    ] {
        assert_eq!(kanji_number(digits).as_deref(), number, "{digits}");
        assert_eq!(kanji_digits(digits).as_deref(), Some(each), "{digits}");
    }
    for text in ["", "12a", "１２", "一"] {
        assert_eq!(kanji_number(text), None, "{text}");
        assert_eq!(kanji_digits(text), None, "{text}");
    }
}

#[test]
fn reading_classes() {
    let chars: Vec<char> = "ぽすたー3ーMac。@あ".chars().collect();
    use CharClass::*;
    assert_eq!(
        classify_reading(&chars),
        [Kana, Kana, Kana, Kana, Digit, Symbol, Literal, Literal, Literal, Symbol, Literal, Kana]
    );
    let chars: Vec<char> = "漢字カナ かなー1a。".chars().collect();
    assert_eq!(
        classify_surface(&chars),
        [Opaque, Opaque, Kana, Kana, Literal, Kana, Kana, Kana, Digit, Literal, Symbol]
    );
}

#[test]
fn emoji_surface_predicate_matches_emoji_and_rejects_normal_text() {
    for emoji in [
        "🍣",
        "🔥",
        "❤\u{FE0F}",
        "❤\u{FE0F}\u{200D}🔥",
        "🇯🇵",
        "#\u{FE0F}\u{20E3}",
        "0\u{FE0F}\u{20E3}",
        "©\u{FE0F}",
        "㊙\u{FE0F}",
        "➖\u{FE0F}",
        "〰\u{FE0F}",
        "⛅\u{FE0F}",
        "⛅",
        "✨",
        "⭐",
        "👨\u{200D}👩\u{200D}👧\u{200D}👦",
    ] {
        assert!(is_emoji_surface(emoji), "{emoji:?} should match");
    }
    for non_emoji in [
        "",
        "寿司",
        "すし",
        "スシ",
        "ｽｼ",
        "炎",
        "𠮷野家",
        "Mac",
        "123",
        "１２３",
        "。",
        "、",
        "ー",
        "！",
        "？",
        "〜",
        "\u{FF5E}",
        "★",
        "☆",
        "→",
        "※",
        "寿司🍣",
        "🔥炎",
        "A🔥",
        "🍣。",
    ] {
        assert!(!is_emoji_surface(non_emoji), "{non_emoji:?} must not match");
    }
}

#[test]
fn single_kanji_and_has_cjk_ideograph_match_bmp_and_sip() {
    assert_eq!(single_kanji_of("台"), Some('台'));
    assert_eq!(single_kanji_of("々"), Some('々'));
    assert_eq!(single_kanji_of("増台"), None);
    assert_eq!(single_kanji_of("あ"), None);
    assert_eq!(single_kanji_of(""), None);

    assert!(has_cjk_ideograph("増台"));
    assert!(has_cjk_ideograph("𠮷野家"));
    assert!(has_cjk_ideograph("日々"));
    assert!(!has_cjk_ideograph("かな・カタカナ 123"));
}
