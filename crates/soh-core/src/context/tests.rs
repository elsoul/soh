#![cfg(test)]
//! Unit tests for session work context, ephemeral vocabulary, and conversion bias.

use super::work::readings::looks_like_sino_on_yomi;
use super::*;
use crate::candidate::{SentencePath, Word};
use crate::dict::Dictionary;
use crate::learner::{PersonalLearner, PERSONAL_PAIR_BONUS};

impl AdaptationTable {
    fn preferred(&self, reading: &str) -> Option<&str> {
        self.entries
            .iter()
            .rev()
            .find(|(r, _)| r == reading)
            .map(|(_, s)| s.as_str())
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

impl WorkContext {
    fn scope_id(&self) -> Option<u64> {
        self.scope_id
    }
}

#[test]
fn session_features_validates_bits() {
    assert_eq!(SessionFeatures::from_bits(0), Some(SessionFeatures::NONE));
    assert_eq!(
        SessionFeatures::from_bits(1),
        Some(SessionFeatures::WORK_CONTEXT)
    );
    assert_eq!(
        SessionFeatures::from_bits(2),
        Some(SessionFeatures::SESSION_ADAPTATION)
    );
    assert_eq!(
        SessionFeatures::from_bits(4),
        Some(SessionFeatures::LM_RERANK)
    );
    assert_eq!(
        SessionFeatures::from_bits(8),
        Some(SessionFeatures::PERSONAL_LEARNING)
    );
    assert_eq!(
        SessionFeatures::from_bits(3),
        Some(SessionFeatures::WORK_CONTEXT | SessionFeatures::SESSION_ADAPTATION)
    );
    assert_eq!(SessionFeatures::from_bits(15), Some(SessionFeatures::ALL));
    for unknown in [16, 17, 32, 0x8000_0000, u32::MAX] {
        assert_eq!(SessionFeatures::from_bits(unknown), None, "{unknown:#x}");
    }
    assert!(!SessionFeatures::NONE.work_context());
    assert!(!SessionFeatures::NONE.session_adaptation());
    assert!(!SessionFeatures::NONE.lm_rerank());
    assert!(!SessionFeatures::NONE.personal_learning());
    assert!(SessionFeatures::WORK_CONTEXT.work_context());
    assert!(!SessionFeatures::WORK_CONTEXT.session_adaptation());
    assert!(!SessionFeatures::WORK_CONTEXT.lm_rerank());
    assert!(!SessionFeatures::WORK_CONTEXT.personal_learning());
    assert!(SessionFeatures::SESSION_ADAPTATION.session_adaptation());
    assert!(!SessionFeatures::SESSION_ADAPTATION.work_context());
    assert!(!SessionFeatures::SESSION_ADAPTATION.lm_rerank());
    assert!(!SessionFeatures::SESSION_ADAPTATION.personal_learning());
    assert!(SessionFeatures::LM_RERANK.lm_rerank());
    assert!(!SessionFeatures::LM_RERANK.work_context());
    assert!(!SessionFeatures::LM_RERANK.session_adaptation());
    assert!(!SessionFeatures::LM_RERANK.personal_learning());
    assert!(SessionFeatures::PERSONAL_LEARNING.personal_learning());
    assert!(!SessionFeatures::PERSONAL_LEARNING.work_context());
    assert!(!SessionFeatures::PERSONAL_LEARNING.session_adaptation());
    assert!(!SessionFeatures::PERSONAL_LEARNING.lm_rerank());
    assert!(SessionFeatures::ALL.work_context());
    assert!(SessionFeatures::ALL.session_adaptation());
    assert!(SessionFeatures::ALL.lm_rerank());
    assert!(SessionFeatures::ALL.personal_learning());
}

#[test]
fn trailing_suffix_truncates_on_utf8_boundaries() {
    assert_eq!(trailing_suffix("", 10, 10), "");
    assert_eq!(trailing_suffix("あいう", 9, 3), "あいう");
    // Byte bound tighter than char bound: 3 bytes per char -> keep last 1 char.
    assert_eq!(trailing_suffix("あいう", 5, 10), "う");
    assert_eq!(trailing_suffix("あいう", 6, 10), "いう");
    // Char bound tighter than byte bound.
    assert_eq!(trailing_suffix("abcdef", 100, 3), "def");
    // 4-byte emoji: 1024 emojis = 4096 bytes.
    let emojis = "🍣".repeat(1500);
    let cut = trailing_suffix(&emojis, MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS);
    assert_eq!(cut.len(), MAX_CONTEXT_BYTES);
    assert_eq!(cut.chars().count(), MAX_CONTEXT_CHARS);
    // 4-byte emoji with tight byte limit never splits a scalar.
    assert_eq!(trailing_suffix("🍣🔥🎉", 7, 10), "🎉");
    assert_eq!(trailing_suffix("🍣🔥🎉", 8, 10), "🔥🎉");
}

#[test]
fn content_term_and_kanji_stem_filters_exclude_function_words() {
    for excluded in [
        "", "は", "が", "を", "に", "の", "て", "で", "する", "いる", "ソ", "ー", "Mac", "123",
        "🍣",
    ] {
        assert!(!is_content_term(excluded), "{excluded:?} must be excluded");
    }
    for included in [
        "漢字",
        "打つ",
        "刷る",
        "損ね",
        "ソウ",
        "ポスター",
        "キー",
        "ソフラボ",
    ] {
        assert!(is_content_term(included), "{included:?} should be included");
    }

    assert_eq!(extract_kanji_stem("打つ"), Some("打"));
    assert_eq!(extract_kanji_stem("打っ"), Some("打"));
    assert_eq!(extract_kanji_stem("損ね"), Some("損"));
    assert_eq!(extract_kanji_stem("刷る"), Some("刷"));
    assert_eq!(extract_kanji_stem("新しい"), Some("新"));
    assert_eq!(extract_kanji_stem("気持ち"), Some("気持"));
    assert_eq!(extract_kanji_stem("日本語"), None);
    assert_eq!(extract_kanji_stem("する"), None);
    assert_eq!(extract_kanji_stem("ポスター"), None);
    assert_eq!(extract_kanji_stem("打ち込む"), None);
}

#[test]
fn work_context_deduplicates_and_respects_caps() {
    let dict = Dictionary::builtin();
    let view = dict.view();
    let repeated = "ポスターを刷る。".repeat(20);
    let ctx = WorkContext::extract(view, 7, &repeated);
    assert_eq!(ctx.scope_id(), Some(7));
    assert_eq!(ctx.terms.iter().filter(|t| *t == "刷る").count(), 1);
    assert_eq!(ctx.terms.iter().filter(|t| *t == "ポスター").count(), 1);
    assert!(!ctx.terms.iter().any(|t| t == "を"));
    assert_eq!(ctx.stems.iter().filter(|s| *s == "刷").count(), 1);

    // Distinct katakana OOV terms exceed MAX_EPHEMERAL_ENTRIES; closest
    // to the caret are retained and bounded by the cap.
    let mut many = String::new();
    for i in 0..50u32 {
        let a = char::from_u32('ア' as u32 + (i % 20)).unwrap();
        let b = char::from_u32('カ' as u32 + (i / 20)).unwrap();
        many.push(a);
        many.push(b);
        many.push('ン');
        many.push(' ');
    }
    let capped = WorkContext::extract(view, 9, &many);
    assert_eq!(capped.ephemeral.len(), MAX_EPHEMERAL_ENTRIES);
    assert!(capped.terms.len() <= MAX_CONTEXT_TERMS);
    // The very last term (closest to the caret) must be kept first.
    let last_a = char::from_u32('ア' as u32 + (49 % 20)).unwrap();
    let last_b = char::from_u32('カ' as u32 + (49 / 20)).unwrap();
    let last_surf = format!("{last_a}{last_b}ン");
    assert_eq!(capped.ephemeral[0].surface, last_surf);
}

#[test]
fn work_context_extracts_oov_katakana_and_kanji_compounds_on_builtin() {
    let dict = Dictionary::builtin();
    let view = dict.view();
    // On built-in dictionary, ソウ and ソフラボ are OOV katakana;
    // 漢字屋 is NOT in builtin while 漢字/家 or 医者漢字 -> test with built-in kanji:
    // Builtin has 漢字(かんじ) and 日本(にほん) -> 漢字日本 is an OOV compound!
    let ctx = WorkContext::extract(view, 1, "新しいIMEのソウとソフラボと漢字日本を開発");
    assert!(
        ctx.ephemeral
            .iter()
            .any(|e| e.reading == "そう" && e.surface == "ソウ"),
        "ephemeral={:?}",
        ctx.ephemeral
    );
    assert!(
        ctx.ephemeral
            .iter()
            .any(|e| e.reading == "そふらぼ" && e.surface == "ソフラボ"),
        "ephemeral={:?}",
        ctx.ephemeral
    );
    assert!(
        ctx.ephemeral
            .iter()
            .any(|e| e.reading == "かんじにほん" && e.surface == "漢字日本"),
        "ephemeral={:?}",
        ctx.ephemeral
    );
}

#[test]
fn adaptation_table_overwrites_and_evicts_lru() {
    let mut table = AdaptationTable::default();
    assert!(table.is_empty());
    table.record("そこね", "損ね");
    assert_eq!(table.preferred("そこね"), Some("損ね"));
    table.record("そこね", "底値");
    assert_eq!(table.preferred("そこね"), Some("底値"));
    assert_eq!(table.len(), 1);

    // Fill beyond MAX_ADAPTATION_ENTRIES and verify LRU eviction.
    for i in 0..MAX_ADAPTATION_ENTRIES {
        table.record(&format!("よみ{i}"), &format!("語{i}"));
    }
    assert_eq!(table.len(), MAX_ADAPTATION_ENTRIES);
    assert_eq!(table.preferred("そこね"), None);
    assert_eq!(table.preferred("よみ0"), Some("語0"));

    // Touching よみ0 moves it to MRU so よみ1 is evicted next.
    table.record("よみ0", "語0改");
    table.record("あたらしい", "新しい");
    assert_eq!(table.len(), MAX_ADAPTATION_ENTRIES);
    assert_eq!(table.preferred("よみ0"), Some("語0改"));
    assert_eq!(table.preferred("よみ1"), None);
    assert_eq!(table.preferred("あたらしい"), Some("新しい"));

    table.clear();
    assert!(table.is_empty());
}

#[test]
fn lm_left_context_stays_within_trailing_paragraph_and_bounds_utf8_chars() {
    let dict = Dictionary::builtin();
    let view = dict.view();

    assert_eq!(extract_lm_left_context(""), "");
    assert_eq!(extract_lm_left_context("前の段落の話。\n"), "");
    assert_eq!(
        extract_lm_left_context("前の段落。\r\n\t  詳細は"),
        "詳細は"
    );
    assert_eq!(extract_lm_left_context("前の段落。\n論文\x00を"), "論文を");
    // Preserves trailing particle/clause right up to the cursor.
    assert_eq!(
        extract_lm_left_context("私たちの発想と実装によるものであるという論文を"),
        "私たちの発想と実装によるものであるという論文を"
    );

    // Overlong paragraph keeps trailing MAX_LM_LEFT_CONTEXT_CHARS Unicode scalars.
    let long = format!("{}宇宙開発の採掘ミッションで珍しい", "あ".repeat(200));
    let bounded = extract_lm_left_context(&long);
    assert_eq!(bounded.chars().count(), MAX_LM_LEFT_CONTEXT_CHARS);
    assert!(bounded.ends_with("宇宙開発の採掘ミッションで珍しい"));

    // Pure-hiragana context still populates WorkContext::lm_left_context.
    let kana_only = WorkContext::extract(view, 7, "それでは");
    assert!(!kana_only.is_empty());
    assert_eq!(kana_only.lm_left_context(), Some("それでは"));

    // Trailing newline leaves lm_left_context as None (no cross-paragraph leak).
    let after_break = WorkContext::extract(view, 8, "ポスターを刷る\n");
    assert_eq!(after_break.lm_left_context(), None);
}

#[test]
fn passive_b2_skips_closed_class_aux_kanji_inflation_while_preserving_m3_adaptation() {
    let wc = WorkContext {
        scope_id: Some(1),
        terms: vec!["有る".to_owned(), "事".to_owned(), "漢字".to_owned()],
        subterms: Vec::new(),
        stems: vec!["有".to_owned()],
        ephemeral: Vec::new(),
        derived_oov: Vec::new(),
        lm_left_context: "有効な事".to_owned(),
    };
    let empty_adapt = AdaptationTable::default();
    let b2_only = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT,
        &wc,
        "",
        &empty_adapt,
        None,
        "ある",
    )
    .unwrap();
    let w_aru = crate::candidate::Word {
        reading: "ある".to_owned(),
        surface: "有る".to_owned(),
        left: 1,
        right: 1,
        cost: 3000,
        from_dictionary: true,
    };
    assert_eq!(
        b2_only.segment_bonus(
            None,
            None,
            "ある",
            "有る",
            std::slice::from_ref(&w_aru),
            true
        ),
        0,
        "passive B2 stem/term `有` must not inflate `ある -> 有る`"
    );
    let w_kanji = crate::candidate::Word {
        reading: "かんじ".to_owned(),
        surface: "漢字".to_owned(),
        left: 1,
        right: 1,
        cost: 3000,
        from_dictionary: true,
    };
    assert_eq!(
        b2_only.segment_bonus(None, None, "かんじ", "漢字", &[w_kanji], true),
        CONTEXT_EXACT_SEGMENT_BONUS,
        "content noun `漢字` still receives full B2 bonus"
    );

    // Explicit M3 session adaptation for `ある -> 有る` must still be honored.
    let mut adapt = AdaptationTable::default();
    adapt.record("ある", "有る");
    let with_m3 = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT | SessionFeatures::SESSION_ADAPTATION,
        &wc,
        "",
        &adapt,
        None,
        "ある",
    )
    .unwrap();
    assert_eq!(
        with_m3.segment_bonus(None, None, "ある", "有る", &[w_aru], true),
        ADAPTATION_BONUS
    );
}

#[test]
fn work_context_extracts_stage4_subterms_and_sibling_compound_readings_without_passive_b2_pollution(
) {
    use crate::candidate::{SentencePath, Word};
    use crate::dict::compile::{compile, Source};
    use crate::dict::{Dictionary, Image};

    let meta = "\
label\tcontext-subterm-sibling-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
    let entries = "\
こうせいじ\t恒星時\t1\t1\t3200
たいようじ\t太陽時\t1\t1\t3200
さ\t差\t1\t1\t2000
ひょうじ\t表示\t1\t1\t2000
こうせい\t構成\t1\t1\t2200
こうせい\t恒星\t1\t1\t4800
び\t日\t1\t1\t2400
うるう\t閏\t1\t1\t5000
うるうどし\t閏年\t1\t1\t4500
じゅんげつ\t閏月\t1\t1\t5200
げつ\t月\t1\t1\t1800
つき\t月\t1\t1\t2100
じゅん\t準\t1\t1\t3100
ねん\t年\t1\t1\t1800
とし\t年\t1\t1\t2200
";
    let connection = "2 2\n* * 150\n";
    let boundary = "* * 1\n";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection,
        boundary,
    })
    .expect("compile context test dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();

    let wc = WorkContext::extract(dict.view(), 42, "恒星時と太陽時の差および閏年表示");
    assert!(
        wc.subterms.iter().any(|s| s == "恒星"),
        "3-kanji compound `恒星時` should yield 2-kanji dictionary subterm `恒星`: {:?}",
        wc.subterms
    );
    assert!(
        wc.derived_oov
            .iter()
            .any(|e| e.surface == "閏年" && e.reading == "じゅんねん"),
        "sibling compound `閏月[じゅんげつ]` + `年[ねん]` should derive `閏年[じゅんねん]`: {:?}",
        wc.derived_oov
    );
    assert!(
        !wc.derived_oov
            .iter()
            .any(|e| e.reading == "じゅんとし" || e.reading == "じゅんつき"),
        "unattested hybrid on+kun readings `じゅんとし` / `じゅんつき` must not be synthesized: {:?}",
        wc.derived_oov
    );

    let empty_adapt = AdaptationTable::default();
    let bias = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT,
        &wc,
        "",
        &empty_adapt,
        None,
        "こうせいび",
    )
    .unwrap();

    // Subterms must NOT fire passive Stage-5/7 `segment_bonus` without LM validation...
    let w_kousei = Word {
        reading: "こうせい".into(),
        surface: "恒星".into(),
        left: 1,
        right: 1,
        cost: 4800,
        from_dictionary: true,
    };
    assert_eq!(
        bias.segment_bonus(
            None,
            None,
            "こうせい",
            "恒星",
            std::slice::from_ref(&w_kousei),
            true,
        ),
        0,
        "subterm `恒星` must not apply passive B2 segment_bonus outside Stage 4"
    );
    // ...but MUST be recognized for Stage-4 shortlist / Pass-2 probe admission.
    let base_path = SentencePath {
        cost: 4600,
        words: vec![Word {
            reading: "こうせいび".into(),
            surface: "構成比".into(),
            left: 1,
            right: 1,
            cost: 4600,
            from_dictionary: true,
        }],
        segments: std::iter::once(0..1).collect(),
    };
    let cand_path = SentencePath {
        cost: 7200,
        words: vec![
            w_kousei,
            Word {
                reading: "び".into(),
                surface: "日".into(),
                left: 1,
                right: 1,
                cost: 2400,
                from_dictionary: true,
            },
        ],
        segments: std::iter::once(0..2).collect(),
    };
    assert!(bias.path_introduces_context_subterm(&base_path, &cand_path));

    // Derived sibling OOV (`閏年[じゅんねん]`) must ALSO stay strictly Stage-4-only
    // (`segment_bonus == 0` and `path_introduces_exact_context_term == false`) even
    // though `閏年` itself is in `wc.terms` via `うるうどし -> 閏年`.
    let bias_j = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT,
        &wc,
        "",
        &empty_adapt,
        None,
        "じゅんねん",
    )
    .unwrap();
    let w_junnen_synth = Word {
        reading: "じゅんねん".into(),
        surface: "閏年".into(),
        left: 1,
        right: 1,
        cost: 5700,
        from_dictionary: false,
    };
    assert_eq!(
        bias_j.segment_bonus(
            None,
            None,
            "じゅんねん",
            "閏年",
            std::slice::from_ref(&w_junnen_synth),
            true,
        ),
        0,
        "derived_oov `閏年[じゅんねん]` must not receive passive Stage-5/7 B2 segment_bonus"
    );
    assert_eq!(
        bias_j.segment_bonus(None, None, "じゅんねん", "閏年", &[], true),
        0,
        "empty-word segment_bonus check on derived_oov `閏年[じゅんねん]` must also return 0"
    );
    let base_j = SentencePath {
        cost: 5900,
        words: vec![Word {
            reading: "じゅんねん".into(),
            surface: "準年".into(),
            left: 1,
            right: 1,
            cost: 5900,
            from_dictionary: true,
        }],
        segments: std::iter::once(0..1).collect(),
    };
    let cand_j = SentencePath {
        cost: 5700,
        words: vec![w_junnen_synth],
        segments: std::iter::once(0..1).collect(),
    };
    assert!(!bias_j.path_introduces_exact_context_term(&base_j, &cand_j));
    assert!(bias_j.path_introduces_context_subterm(&base_j, &cand_j));
}

#[test]
fn sino_on_yomi_and_chimera_surface_guards_preserve_colloquials() {
    assert!(looks_like_sino_on_yomi("じゅん"));
    assert!(looks_like_sino_on_yomi("ねん"));
    assert!(looks_like_sino_on_yomi("てき"));
    assert!(looks_like_sino_on_yomi("しき"));
    assert!(!looks_like_sino_on_yomi("とし"));
    assert!(!looks_like_sino_on_yomi("つき"));
    assert!(!looks_like_sino_on_yomi("かき"));

    assert!(is_shredded_katakana_chimera_surface("レビュわー"));
    assert!(is_shredded_katakana_chimera_surface("インタビューわー"));
    assert!(!is_shredded_katakana_chimera_surface("エモいー"));
    assert!(!is_shredded_katakana_chimera_surface("コピーするー"));
}

#[test]
fn context_window_192_and_symmetric_two_kanji_subcompound_anchoring() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    assert_eq!(MAX_LM_LEFT_CONTEXT_CHARS, 192);
    let long_para = "あ".repeat(220);
    let clipped = extract_lm_left_context(&long_para);
    assert_eq!(clipped.chars().count(), 192);

    let meta = "\
label\tsubcomp-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
    let entries = "\
こうせい\t恒星\t1\t1\t3200
かんそく\t観測\t1\t1\t2200
こうせいび\t構成比\t1\t1\t4200
こうせいび\t恒星日\t1\t1\t5800
たいようけいがいわくせい\t太陽系外惑星\t1\t1\t4000
たいよう\t太陽\t1\t1\t2500
わくせい\t惑星\t1\t1\t2800
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection: "2 2\n* * 150\n",
        boundary: "* * 1\n",
    })
    .expect("compile subcompound test dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let view = dict.view();

    // 1. 6-kanji compound (`太陽系外惑星`) extracts 2-kanji head/tail subterms (`太陽`, `惑星`).
    let wc6 = WorkContext::extract(view, 1, "太陽系外惑星の観測");
    assert!(wc6.subterms.iter().any(|s| s == "太陽"));
    assert!(wc6.subterms.iter().any(|s| s == "惑星"));

    // 2. 2-kanji context term (`恒星`) symmetrically anchors 3-kanji dictionary
    // compound (`恒星日`) for Stage-4 LM shortlist admission without Stage-5/7 B2 bonus.
    let wc = WorkContext::extract(view, 2, "恒星の観測");
    let empty_adapt = AdaptationTable::default();
    let bias = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT | SessionFeatures::LM_RERANK,
        &wc,
        "",
        &empty_adapt,
        None,
        "こうせいび",
    )
    .unwrap();
    let base_p = SentencePath {
        cost: 4_200,
        words: vec![Word {
            reading: "こうせいび".into(),
            surface: "構成比".into(),
            left: 1,
            right: 1,
            cost: 4_200,
            from_dictionary: true,
        }],
        segments: std::iter::once(0..1).collect(),
    };
    let cand_p = SentencePath {
        cost: 5_800,
        words: vec![Word {
            reading: "こうせいび".into(),
            surface: "恒星日".into(),
            left: 1,
            right: 1,
            cost: 5_800,
            from_dictionary: true,
        }],
        segments: std::iter::once(0..1).collect(),
    };
    assert!(!bias.path_introduces_exact_context_term(&base_p, &cand_p));
    assert!(bias.path_introduces_context_subterm(&base_p, &cand_p));
}

#[test]
fn passive_b2_and_explicit_m3_m4_signals_stay_isolated_across_session_features() {
    use crate::dict::compile::{compile, Source};
    use crate::dict::Image;

    let meta = "\
label\tfeature-isolation-test
bos_right_id\t0
eos_left_id\t0
unknown_kana\t1\t1\t9000\t2000
number\t1\t1\t900
literal\t1\t1\t900
symbol\t1\t1\t900
";
    let entries = "\
そこね\t底値\t1\t1\t3000
そこね\t損ね\t1\t1\t3000
かいてい\t海底\t1\t1\t3000
かいてい\t改訂\t1\t1\t3000
かいてい\t改定\t1\t1\t3000
さいしゅう\t最終\t1\t1\t2500
";
    let compiled = compile(&Source {
        meta,
        entries: &[entries],
        connection: "2 2\n* * 150\n",
        boundary: "* * 1\n",
    })
    .expect("compile isolation test dict");
    let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
    let view = dict.view();

    let wc = WorkContext {
        scope_id: Some(10),
        terms: vec!["底値".to_owned()],
        subterms: Vec::new(),
        stems: Vec::new(),
        ephemeral: vec![EphemeralEntry {
            reading: "そふらぼ".to_owned(),
            surface: "ソフラボ".to_owned(),
        }],
        derived_oov: Vec::new(),
        lm_left_context: "直近の相場は".to_owned(),
    };
    let mut adapt = AdaptationTable::default();
    adapt.record("そこね", "損ね");
    adapt.record("みらいご", "未来語");

    let learner = PersonalLearner::new();
    learner
        .record_explicit_choice(None, "かいてい", "改訂")
        .unwrap();
    learner
        .record_explicit_choice(Some("最終"), "かいてい", "改定")
        .unwrap();
    learner
        .record_explicit_choice(None, "しんぞうご", "新造語")
        .unwrap();

    let reading_all = "そこねとそふらぼとみらいごとしんぞうごとかいてい";
    let w_sokone_b2 = Word {
        reading: "そこね".into(),
        surface: "底値".into(),
        left: 1,
        right: 1,
        cost: 3_000,
        from_dictionary: true,
    };
    let w_sokone_m3 = Word {
        reading: "そこね".into(),
        surface: "損ね".into(),
        left: 1,
        right: 1,
        cost: 3_000,
        from_dictionary: true,
    };
    let w_kaitei_m4 = Word {
        reading: "かいてい".into(),
        surface: "改訂".into(),
        left: 1,
        right: 1,
        cost: 3_000,
        from_dictionary: true,
    };
    let w_kaitei_pair = Word {
        reading: "かいてい".into(),
        surface: "改定".into(),
        left: 1,
        right: 1,
        cost: 3_000,
        from_dictionary: true,
    };

    // 0. NONE and LM_RERANK alone emit no bias even when all session stores are populated.
    for flags in [SessionFeatures::NONE, SessionFeatures::LM_RERANK] {
        assert!(ConversionBias::from_session(
            flags,
            &wc,
            "直前",
            &adapt,
            Some(&learner),
            reading_all
        )
        .is_none());
    }

    // 1. WORK_CONTEXT only: passive B2 + ephemeral + B3-Ctx active; zero M3 or M4 leak.
    let b2 = ConversionBias::from_session(
        SessionFeatures::WORK_CONTEXT,
        &wc,
        "直前",
        &adapt,
        Some(&learner),
        reading_all,
    )
    .unwrap();
    assert!(b2.has_context());
    assert_eq!(b2.lm_left_context(), Some("直近の相場は"));
    assert_eq!(b2.adapted_surface("そこね"), None);
    assert!(b2.personal_preferred(view, None, "かいてい").is_none());
    assert!(b2.personal_oov_words(view, reading_all, false).is_empty());
    let b2_lm_extras = b2.extra_lattice_words_for_lm(view, reading_all);
    assert_eq!(b2_lm_extras.len(), 1);
    assert_eq!(b2_lm_extras[0].surface, "ソフラボ");
    assert_eq!(
        b2.segment_bonus(
            Some(view),
            None,
            "そこね",
            "底値",
            std::slice::from_ref(&w_sokone_b2),
            true
        ),
        CONTEXT_EXACT_SEGMENT_BONUS
    );
    assert_eq!(
        b2.segment_bonus(
            Some(view),
            None,
            "そこね",
            "損ね",
            std::slice::from_ref(&w_sokone_m3),
            true
        ),
        0
    );
    assert_eq!(
        b2.segment_bonus(
            Some(view),
            None,
            "かいてい",
            "改訂",
            std::slice::from_ref(&w_kaitei_m4),
            true
        ),
        0
    );

    // 2. SESSION_ADAPTATION only: explicit M3 active; zero B2, B3-Ctx, or M4 leak.
    let m3 = ConversionBias::from_session(
        SessionFeatures::SESSION_ADAPTATION,
        &wc,
        "直前",
        &adapt,
        Some(&learner),
        reading_all,
    )
    .unwrap();
    assert!(!m3.has_context());
    assert_eq!(m3.lm_left_context(), None);
    assert!(m3.ephemeral_entries().is_empty());
    assert_eq!(m3.adapted_surface("そこね"), Some("損ね"));
    assert!(m3.personal_preferred(view, None, "かいてい").is_none());
    let m3_oovs = m3.extra_lattice_words_for_lm(view, reading_all);
    assert_eq!(m3_oovs.len(), 1);
    assert_eq!(m3_oovs[0].surface, "未来語");
    assert_eq!(
        m3.segment_bonus(
            Some(view),
            None,
            "そこね",
            "底値",
            std::slice::from_ref(&w_sokone_b2),
            true
        ),
        0
    );
    assert_eq!(
        m3.segment_bonus(
            Some(view),
            None,
            "そこね",
            "損ね",
            std::slice::from_ref(&w_sokone_m3),
            true
        ),
        ADAPTATION_BONUS
    );
    assert_eq!(
        m3.segment_bonus(
            Some(view),
            None,
            "かいてい",
            "改訂",
            std::slice::from_ref(&w_kaitei_m4),
            true
        ),
        0
    );

    // 3. PERSONAL_LEARNING only: explicit M4 active; zero B2, B3-Ctx, or M3 leak.
    let m4 = ConversionBias::from_session(
        SessionFeatures::PERSONAL_LEARNING,
        &wc,
        "直前",
        &adapt,
        Some(&learner),
        reading_all,
    )
    .unwrap();
    assert!(!m4.has_context());
    assert_eq!(m4.lm_left_context(), None);
    assert_eq!(m4.adapted_surface("そこね"), None);
    let m4_oovs = m4.extra_lattice_words_for_lm(view, reading_all);
    assert_eq!(m4_oovs.len(), 1);
    assert_eq!(m4_oovs[0].surface, "新造語");
    assert_eq!(
        m4.segment_bonus(
            Some(view),
            None,
            "そこね",
            "底値",
            std::slice::from_ref(&w_sokone_b2),
            true
        ),
        0
    );
    assert_eq!(
        m4.segment_bonus(
            Some(view),
            None,
            "そこね",
            "損ね",
            std::slice::from_ref(&w_sokone_m3),
            true
        ),
        0
    );
    assert!(
        m4.segment_bonus(
            Some(view),
            None,
            "かいてい",
            "改訂",
            std::slice::from_ref(&w_kaitei_m4),
            true
        ) > 0
    );
    assert_eq!(
        m4.segment_bonus(
            Some(view),
            Some("最終"),
            "かいてい",
            "改定",
            std::slice::from_ref(&w_kaitei_pair),
            true
        ),
        PERSONAL_PAIR_BONUS
    );

    // 4. ALL combined: sentence_bonus_breakdown partitions B2 passive vs M3/M4 explicit cleanly.
    let all = ConversionBias::from_session(
        SessionFeatures::ALL,
        &wc,
        "直前",
        &adapt,
        Some(&learner),
        reading_all,
    )
    .unwrap();
    let two_seg_reading = "そこねかいてい";
    let base_two = SentencePath {
        cost: 6_000,
        words: vec![w_sokone_b2.clone(), w_kaitei_m4.clone()],
        segments: vec![0..1, 1..2],
    };
    let spans = segment_reading_spans(two_seg_reading, &base_two);
    let trans = base_right_transitions(view, two_seg_reading, &base_two);
    let bd =
        all.sentence_bonus_breakdown(view, two_seg_reading, &base_two, &base_two, &spans, &trans);
    assert_eq!(bd.b2_passive, CONTEXT_EXACT_SEGMENT_BONUS);
    assert!(bd.explicit_or_ephemeral > 0);
    assert_eq!(bd.b2_passive + bd.explicit_or_ephemeral, bd.total);
}
