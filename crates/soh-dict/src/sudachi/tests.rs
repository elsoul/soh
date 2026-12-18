use super::hygiene::split_csv_line;
use super::*;
use std::io::Cursor;

#[test]
fn csv_splitter_handles_quoted_commas_and_escaped_quotes() {
    let mut fields = Vec::new();
    assert!(split_csv_line(
        r#"web会議,5144,5144,9777,Web会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ,"ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ",*,A,"web/会議",*,*,*"#,
        &mut fields
    ));
    assert_eq!(fields[0], "web会議");
    assert_eq!(fields[4], "Web会議");
    assert_eq!(fields[11], "ウェブカイギ");
    assert_eq!(
        fields[12],
        "ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ"
    );
}

#[test]
fn filters_hygiene_hazards_and_preserves_collision_safe_tier1_tier2_tier3() {
    let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
ai推論,5145,5145,9920,AI推論,名詞,普通名詞,サ変可能,*,*,*,エーアイスイロン,
sdgs,5144,5144,5000,SDGs,名詞,普通名詞,一般,*,*,*,エスディージーズ,
1on1,5144,5144,9000,,名詞,普通名詞,一般,*,*,*,ワンオンワン,
web会議,5144,5144,9777,Web会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ,\"ウェブ会議,名詞,普通名詞,一般,*,*,*,ウェブカイギ\"
霊山寺,5146,5146,10500,霊山寺,名詞,固有名詞,一般,*,*,*,レイザンジ,霊山寺
京丹波,5147,5147,9219,京丹波,名詞,固有名詞,地名,一般,*,*,キョウタンバ,京丹波
神川中学校,4792,5146,15035,,名詞,固有名詞,一般,*,*,*,カミカワチュウガッコウ,
吉岡,5147,5147,10000,吉岡村,名詞,固有名詞,地名,一般,*,*,ヨシオカ,吉岡村
一擧,5144,5144,6754,一擧,名詞,普通名詞,一般,*,*,*,イッキョ,\"一挙,名詞,普通名詞,一般,*,*,*,イッキョ\"
subscription,5144,5144,5000,subscription,名詞,普通名詞,一般,*,*,*,サブスクリプション,
comment,5145,5145,5000,COMMENT,名詞,普通名詞,サ変可能,*,*,*,コメント,
2nd,5144,5144,3854,2nd,名詞,普通名詞,一般,*,*,*,セカンド,
命の奇跡,5146,5146,8000,命の奇跡,名詞,固有名詞,一般,*,*,*,イノチノキセキ,
一般の寡夫,5144,5144,12000,一般の寡夫,名詞,普通名詞,一般,*,*,*,イッパンノカフ,一般の寡夫
霊学,5144,5144,7000,霊学,名詞,普通名詞,一般,*,*,*,レイガッ,
クラブ関係者,5144,5144,8500,クラブ関係者,名詞,普通名詞,一般,*,*,*,クラブカンケイシャ,
水ナスビ,5144,5144,7840,,名詞,普通名詞,一般,*,*,*,ミズナス,
";
    let streamed = stream_sudachi_csv(
        Cursor::new(csv.as_bytes()),
        "sudachi-test.csv",
        SudachiTier::NotCore,
    )
    .unwrap();
    assert_eq!(streamed.sha256, crate::sha256::hex_digest(csv.as_bytes()));

    let mut existing_readings = HashMap::new();
    existing_readings.insert(
        "えすでぃーじーず".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: true,
            min_cost: 6_000,
            min_energy: 7_500,
        },
    );
    existing_readings.insert(
        "わんおんわん".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: true,
            min_cost: 6_200,
            min_energy: 7_700,
        },
    );
    existing_readings.insert(
        "うぇぶかいぎ".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: false,
            min_cost: 6_100,
            min_energy: 7_600,
        },
    );
    existing_readings.insert(
        "いっきょ".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: false,
            min_cost: 4_800,
            min_energy: 6_300,
        },
    );
    existing_readings.insert(
        "くらぶ".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: true,
            min_cost: 4_500,
            min_energy: 6_000,
        },
    );
    existing_readings.insert(
        "かんけいしゃ".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: false,
            min_cost: 4_800,
            min_energy: 6_300,
        },
    );
    existing_readings.insert(
        "きょう".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: false,
            min_cost: 3_100,
            min_energy: 4_600,
        },
    );
    existing_readings.insert(
        "たんば".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: false,
            min_cost: 5_200,
            min_energy: 6_700,
        },
    );
    existing_readings.insert(
        "かみかわ".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: false,
            min_cost: 4_836,
            min_energy: 6_336,
        },
    );
    existing_readings.insert(
        "ちゅうがっこう".to_owned(),
        ExistingReadingSummary {
            all_pure_kana: false,
            min_cost: 4_195,
            min_energy: 5_695,
        },
    );

    let mut existing_surfaces = HashMap::new();
    existing_surfaces.insert(
        "霊山寺".to_owned(),
        ExistingSurfaceSummary {
            min_cost: 7_200,
            min_energy: 9_100,
        },
    );

    let mut mozc_pair_costs = HashMap::new();
    mozc_pair_costs.insert(("くらぶ".to_owned(), "クラブ".to_owned()), 4_500);
    mozc_pair_costs.insert(("かんけいしゃ".to_owned(), "関係者".to_owned()), 4_800);
    mozc_pair_costs.insert(("きょう".to_owned(), "今日".to_owned()), 3_100);
    mozc_pair_costs.insert(("きょう".to_owned(), "京".to_owned()), 7_500);
    mozc_pair_costs.insert(("たんば".to_owned(), "丹波".to_owned()), 5_200);
    mozc_pair_costs.insert(("かみかわ".to_owned(), "上川".to_owned()), 4_836);
    mozc_pair_costs.insert(("かみかわ".to_owned(), "神川".to_owned()), 5_293);
    mozc_pair_costs.insert(("ちゅうがっこう".to_owned(), "中学校".to_owned()), 4_195);
    mozc_pair_costs.insert(("りょうぜんじ".to_owned(), "霊山寺".to_owned()), 7_200);
    mozc_pair_costs.insert(("うぇぶかいぎ".to_owned(), "ウェブ会議".to_owned()), 6_100);

    let mut pos_overhead = HashMap::new();
    pos_overhead.insert(SudachiPos::Noun, 1_500);
    pos_overhead.insert(SudachiPos::SahenNoun, 1_500);
    pos_overhead.insert(SudachiPos::ProperNoun, 1_900);
    pos_overhead.insert(SudachiPos::PlaceName, 1_900);

    let selected = select_collision_safe_entries(
        &[streamed.candidates],
        &existing_readings,
        &existing_surfaces,
        &mozc_pair_costs,
        &pos_overhead,
    );
    let pairs: Vec<(&str, &str)> = selected
        .iter()
        .map(|(r, s, _, _)| (r.as_str(), s.as_str()))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("うぇぶかいぎ", "Web会議"),
            ("えすでぃーじーず", "SDGs"),
            ("えーあいすいろん", "AI推論"),
            ("かみかわちゅうがっこう", "神川中学校"),
            ("きょうたんば", "京丹波"),
            ("れいざんじ", "霊山寺"),
            ("わんおんわん", "1on1"),
        ]
    );
    // Verify Tier-3 energy floors on `Web会議` and `霊山寺`.
    let web_cost = selected
        .iter()
        .find(|(_, s, _, _)| s == "Web会議")
        .unwrap()
        .3;
    assert!(i32::from(web_cost) + 1_500 >= 7_600 + 1_050);
    let reizan_cost = selected
        .iter()
        .find(|(_, s, _, _)| s == "霊山寺")
        .unwrap()
        .3;
    assert!(i32::from(reizan_cost) >= 7_200 + 1_000);
}

#[test]
fn heteronym_priors_penalize_kango_aliasing_without_poisoning_wago_or_monoreading() {
    let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
境,5142,5142,7013,境,名詞,普通名詞,一般,*,*,*,サカイ,境
境,5146,5146,10145,境,名詞,普通名詞,一般,*,*,*,キョウ,境
境界,5146,5146,4629,境界,名詞,普通名詞,一般,*,*,*,キョウカイ,境界
直,5146,5146,7237,直,名詞,普通名詞,一般,*,*,*,ジカ,直
直,5142,5142,9157,直,名詞,普通名詞,一般,*,*,*,アタイ,直
直後,5146,5146,4270,直後,名詞,普通名詞,一般,*,*,*,チョクゴ,直後
漁,5146,5146,7072,漁,名詞,普通名詞,一般,*,*,*,リョウ,漁
漁場,5146,5146,4509,漁場,名詞,普通名詞,一般,*,*,*,ギョバ,漁場
格,5146,5146,7518,格,名詞,普通名詞,一般,*,*,*,カク,格
格好,5146,5146,3525,格好,名詞,普通名詞,一般,*,*,*,カッコウ,格好
経,5146,5146,6320,経,名詞,普通名詞,一般,*,*,*,キョウ,経
経,5146,5146,7193,経,名詞,普通名詞,一般,*,*,*,ケイ,経
経緯,5146,5146,4376,経緯,名詞,普通名詞,一般,*,*,*,ケイイ,経緯
凶,5146,5146,7615,凶,名詞,普通名詞,一般,*,*,*,キョウ,凶
凶作,5146,5146,7384,凶作,名詞,普通名詞,一般,*,*,*,キョウサク,凶作
芋,5142,5142,7501,芋,名詞,普通名詞,一般,*,*,*,イモ,芋
芋虫,5142,5142,7380,芋虫,名詞,普通名詞,一般,*,*,*,イモムシ,芋虫
三,4964,4964,4000,三,名詞,数詞,*,*,*,*,サン,三
三日月,5142,5142,2000,三日月,名詞,普通名詞,一般,*,*,*,ミカヅキ,三日月
";
    let streamed = stream_sudachi_csv(csv.as_bytes(), "sudachi-small_lex.csv", SudachiTier::Small)
        .expect("stream synthetic small_lex");
    let mut pairs = HashSet::new();
    let mut nom_costs = HashMap::new();
    for (ch, rd, mc) in [
        ('境', "さかい", 5237i16),
        ('境', "きょう", 5563),
        ('直', "じか", 5440),
        ('漁', "りょう", 5743),
        ('格', "かく", 5166),
        ('経', "きょう", 5187),
        ('経', "けい", 5270),
        ('凶', "きょう", 5173),
        ('芋', "いも", 5069),
        ('三', "さん", 5100),
    ] {
        pairs.insert((ch, rd.to_owned()));
        nom_costs.insert((ch, rd.to_owned()), mc);
    }
    let priors = compute_1kanji_heteronym_priors(
        &streamed.single_kanji_standalone,
        &streamed.single_kanji_any,
        &streamed.lead_kanji_stats,
        &pairs,
        &nom_costs,
    );
    let delta_of = |ch: char, rd: &str| -> u16 {
        priors
            .iter()
            .find(|p| p.surface == ch && p.reading == rd)
            .map_or(0, |p| p.delta_cost)
    };
    assert_eq!(
        delta_of('境', "さかい"),
        0,
        "free native wago `境[さかい]` must not be penalized by compound `境界[きょうかい]`"
    );
    assert_eq!(
        delta_of('直', "じか"),
        0,
        "unambiguous primary standalone `直[じか]` must not be penalized by `直後[ちょくご]`"
    );
    assert_eq!(
        delta_of('漁', "りょう"),
        0,
        "unambiguous primary standalone `漁[りょう]` must not be penalized by `漁場[ぎょば]`"
    );
    assert_eq!(
        delta_of('格', "かく"),
        0,
        "unambiguous primary standalone `格[かく]` must not be penalized by `格好[かっこう]`"
    );
    assert_eq!(
        delta_of('境', "きょう"),
        3132,
        "bound Sino-Japanese `境[きょう]` receives exact standalone log-odds delta (`10145 - 7013`)"
    );
    assert_eq!(
        delta_of('経', "きょう"),
        1944,
        "ambiguous Sino-Japanese `経[きょう]` (`経[けい]=7193`, gap 873 < 1500) receives lead_gap delta against `経緯[けいい]`"
    );
    assert_eq!(
        delta_of('経', "けい"),
        0,
        "`経[けい]` matches dominant compound reading `経緯[けいい]` (`lead_gap == 0`, `sc - min_nom < 1500`)"
    );
    assert_eq!(
        delta_of('凶', "きょう"),
        0,
        "mono-reading `凶[きょう]` (`凶作[きょうさく]`, `lead_gap == 0`) must not receive reading-blind penalty"
    );
    assert_eq!(
        delta_of('芋', "いも"),
        0,
        "mono-reading `芋[いも]` (`芋虫[いもむし]`, `lead_gap == 0`) must not receive reading-blind penalty"
    );
    assert_eq!(
        delta_of('三', "さん"),
        0,
        "standard numeral `三[さん]` must remain exempt from cross-word lead_gap"
    );

    // Minimal 2-row CSV without any >= 3-mora witness row still preserves 2-mora wago `稲[いね]`.
    let tiny_csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
稲,5142,5142,7410,稲,名詞,普通名詞,一般,*,*,*,イネ,稲
稲作,5146,5146,4322,稲作,名詞,普通名詞,一般,*,*,*,イナサク,稲作
";
    let tiny = stream_sudachi_csv(
        tiny_csv.as_bytes(),
        "sudachi-small_lex.csv",
        SudachiTier::Small,
    )
    .expect("stream tiny 2-row small_lex");
    let tiny_pairs = HashSet::from([('稲', "いね".to_owned())]);
    let tiny_costs = HashMap::from([(('稲', "いね".to_owned()), 5244i16)]);
    let tiny_priors = compute_1kanji_heteronym_priors(
        &tiny.single_kanji_standalone,
        &tiny.single_kanji_any,
        &tiny.lead_kanji_stats,
        &tiny_pairs,
        &tiny_costs,
    );
    assert!(
        tiny_priors.is_empty(),
        "2-mora primary standalone `稲[いね]` must remain unpenalized even without >= 3-mora LeftId witnesses: {tiny_priors:?}"
    );
}

#[test]
fn general_noun_1kanji_cost_offsets_calibrate_compound_contaminated_readings() {
    let csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
頭,5142,5142,5817,頭,名詞,普通名詞,一般,*,*,*,アタマ,頭
頭,5142,5142,8384,頭,名詞,普通名詞,一般,*,*,*,カシラ,頭
頭,5146,5146,11097,頭,名詞,普通名詞,一般,*,*,*,ズ,頭
頭,-1,-1,-1,頭,名詞,普通名詞,一般,*,*,*,ツムリ,頭
車,5142,5142,6547,車,名詞,普通名詞,一般,*,*,*,クルマ,車
車,5854,5854,8762,車,接尾辞,名詞的,一般,*,*,*,シャ,車
氷,5142,5142,7400,氷,名詞,普通名詞,一般,*,*,*,コオリ,氷
境,5142,5142,7013,境,名詞,普通名詞,一般,*,*,*,サカイ,境
即,8,8,6692,即,副詞,*,*,*,*,*,ソク,即
三,4964,4964,4000,三,名詞,数詞,*,*,*,*,サン,三
三,4964,4964,9500,三,名詞,数詞,*,*,*,*,ミ,三
";
    let streamed = stream_sudachi_csv(csv.as_bytes(), "sudachi-small_lex.csv", SudachiTier::Small)
        .expect("stream synthetic small_lex");
    let mozc_1851 = HashMap::from([
        (('頭', "あたま".to_owned()), 4290i16),
        (('頭', "かしら".to_owned()), 4289),
        (('頭', "ず".to_owned()), 4487),
        (('頭', "つむり".to_owned()), 4493),
        (('車', "くるま".to_owned()), 3636),
        (('車', "しゃ".to_owned()), 3682),
        (('氷', "こおり".to_owned()), 4642),
        (('氷', "ひょう".to_owned()), 4748),
        (('境', "さかい".to_owned()), 5237),
        (('三', "み".to_owned()), 4500),
    ]);
    let offsets = compute_1kanji_general_noun_cost_offsets(
        &streamed.single_kanji_standalone,
        &streamed.lead_kanji_stats,
        &mozc_1851,
        &mozc_1851,
    );
    // A_nom: 頭[ず] (s_gap=5280, ref=4289, m_gap=198, target=3590 -> +3392)
    assert_eq!(offsets.get(&('頭', "ず".to_owned())), Some(&3_392));
    // B_aff: 車[しゃ] (s_gap=4015, ref=3636, m_gap=46, target=4015 -> +3969)
    assert_eq!(offsets.get(&('車', "しゃ".to_owned())), Some(&3_969));
    // C_dis: 頭[つむり] (disabled nominal, s_gap=7183, m_gap=204 -> capped +4600)
    assert_eq!(offsets.get(&('頭', "つむり".to_owned())), Some(&4_600));
    // C_una: 氷[ひょう] (unattested <=2-mora <=5200, s_gap=4500, m_gap=106 -> +2954)
    assert_eq!(offsets.get(&('氷', "ひょう".to_owned())), Some(&2_954));
    // Exemptions: primary readings, >=3-mora free wago, and numerals are untouched
    assert!(!offsets.contains_key(&('頭', "あたま".to_owned())));
    assert!(!offsets.contains_key(&('頭', "かしら".to_owned())));
    assert!(!offsets.contains_key(&('車', "くるま".to_owned())));
    assert!(!offsets.contains_key(&('境', "さかい".to_owned())));
    assert!(!offsets.contains_key(&('三', "み".to_owned())));
}

#[test]
fn admits_small_tier_short_pure_kanji_common_compounds_under_energy_guards() {
    let small_csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
増台,5133,5133,6518,,名詞,普通名詞,サ変可能,*,*,*,ゾウダイ,
容態,5146,5146,6152,,名詞,普通名詞,一般,*,*,*,ヨウタイ,
";
    let core_csv = "\
IndexForm,LeftId,RightId,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,ReadingForm,NormalizedForm
申請時期,5133,5150,6511,,名詞,普通名詞,一般,*,*,*,シンセイジキ,
クラブ関係者,5144,5144,8500,クラブ関係者,名詞,普通名詞,一般,*,*,*,クラブカンケイシャ,
";
    let small = stream_sudachi_csv(
        small_csv.as_bytes(),
        "sudachi-small_lex.csv",
        SudachiTier::Small,
    )
    .expect("stream small_lex");
    let core = stream_sudachi_csv(
        core_csv.as_bytes(),
        "sudachi-core_lex.csv",
        SudachiTier::Core,
    )
    .expect("stream core_lex");

    let existing_readings = HashMap::from([
        (
            "ぞうだい".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_756,
                min_energy: 6_256,
            },
        ),
        (
            "ぞう".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 2_962,
                min_energy: 4_462,
            },
        ),
        (
            "だい".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 2_506,
                min_energy: 4_006,
            },
        ),
        (
            "ようたい".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 6_285,
                min_energy: 7_785,
            },
        ),
        (
            "よう".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 2_600,
                min_energy: 4_100,
            },
        ),
        (
            "たい".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 2_700,
                min_energy: 4_200,
            },
        ),
        (
            "しんせい".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 4_200,
                min_energy: 5_700,
            },
        ),
        (
            "じき".to_owned(),
            ExistingReadingSummary {
                all_pure_kana: false,
                min_cost: 3_800,
                min_energy: 5_300,
            },
        ),
    ]);
    let existing_surfaces = HashMap::from([(
        "容態".to_owned(),
        ExistingSurfaceSummary {
            min_cost: 6_344,
            min_energy: 7_844,
        },
    )]);
    let mozc_pair_costs = HashMap::from([
        (("ぞうだい".to_owned(), "増大".to_owned()), 4_756i16),
        (("ぞう".to_owned(), "像".to_owned()), 2_962),
        (("ぞう".to_owned(), "増".to_owned()), 3_633),
        (("だい".to_owned(), "台".to_owned()), 2_506),
        (("よう".to_owned(), "容".to_owned()), 5_400),
        (("たい".to_owned(), "態".to_owned()), 5_500),
        (("ようだい".to_owned(), "容態".to_owned()), 6_344),
        (("しんせい".to_owned(), "申請".to_owned()), 4_900),
        (("じき".to_owned(), "時期".to_owned()), 3_800),
    ]);
    let pos_overhead = HashMap::from([(SudachiPos::Noun, 1_500), (SudachiPos::SahenNoun, 1_500)]);

    let selected = select_collision_safe_entries(
        &[small.candidates, core.candidates],
        &existing_readings,
        &existing_surfaces,
        &mozc_pair_costs,
        &pos_overhead,
    );
    let zoudai = selected
        .iter()
        .find(|(r, s, _, _)| r == "ぞうだい" && s == "増台")
        .expect("A-unit `増台` must be admitted");
    assert_eq!(zoudai.2, SudachiPos::SahenNoun);
    assert!(
        i32::from(zoudai.3) + 1_500 >= 6_256 + 1_100,
        "`増台` must obey Tier-3 reading energy floor above `増大`"
    );

    let youtai = selected
        .iter()
        .find(|(r, s, _, _)| r == "ようたい" && s == "容態")
        .expect("A-unit `容態[ようたい]` must be admitted");
    assert_eq!(youtai.2, SudachiPos::Noun);
    assert!(i32::from(youtai.3) + 1_500 >= 7_844 + 1_000);

    assert!(
        !selected.iter().any(|(_, s, _, _)| s == "申請時期"),
        "C-mode 4-kanji concatenation `申請時期` from `core_lex` must remain unmerged"
    );
}
