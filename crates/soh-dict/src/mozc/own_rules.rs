//! Own-rule constants, upstream relative file paths, and deterministic rule
//! manifest description ([`own_rules_with_ranking`]) hashed into dictionary labels.

use soh_core::dict::ranking::RankingConfig;

pub(super) const MACHI_SUFFIX_COST_OFFSET: i32 = -700;
pub(super) const HEN_SUFFIX_COST_OFFSET: i32 = 600;
pub(super) const NINATTE_VERB_COST_OFFSET: i32 = 1_400;
pub(super) const HEIKI_NA_ADJ_COST_OFFSET: i32 = -600;
pub(super) const KINOSEI_IDIOM_COST_OFFSET: i32 = -2_750;
pub(super) const HOKA_GAI_DEPENDENT_COST_OFFSET: i32 = 1_350;
pub(super) const SAISHINKA_VERBAL_NOUN_COST_OFFSET: i32 = -2_850;
pub(super) const SUUJIKAN_NOUN_COST_OFFSET: i32 = -2_500;
pub(super) const KE_CLAN_SUFFIX_COST_OFFSET: i32 = 1_300;
pub(super) const NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET: i32 = 3_000;
pub(super) const FULLWIDTH_PUNCT_MIRRORS: [(&str, &str); 2] = [("?", "？"), ("!", "！")];

pub const DICTIONARY_FILES: [&str; 10] = [
    "src/data/dictionary_oss/dictionary00.txt",
    "src/data/dictionary_oss/dictionary01.txt",
    "src/data/dictionary_oss/dictionary02.txt",
    "src/data/dictionary_oss/dictionary03.txt",
    "src/data/dictionary_oss/dictionary04.txt",
    "src/data/dictionary_oss/dictionary05.txt",
    "src/data/dictionary_oss/dictionary06.txt",
    "src/data/dictionary_oss/dictionary07.txt",
    "src/data/dictionary_oss/dictionary08.txt",
    "src/data/dictionary_oss/dictionary09.txt",
];
pub const ID_DEF: &str = "src/data/dictionary_oss/id.def";
pub const CONNECTION: &str = "src/data/dictionary_oss/connection_single_column.txt";
pub const FILTER: &str = "src/data/dictionary_oss/dictionary_filter.tsv";
pub const AUX: &str = "src/data/dictionary_oss/aux_dictionary.tsv";
pub const SEGMENTER: &str = "src/data/rules/segmenter.def";
pub const BOUNDARY: &str = "src/data/rules/boundary.def";
pub const USER_POS: &str = "src/data/rules/user_pos.def";
pub const MANUAL_FILES: [&str; 2] = [
    "src/data/dictionary_manual/places.tsv",
    "src/data/dictionary_manual/words.tsv",
];
pub const SYMBOL_DATA: &str = "src/data/symbol/symbol.tsv";
pub const EMOJI_DATA: &str = "src/data/emoji/emoji_data.tsv";

pub const SYMBOL_DICT_PRIMARY_COST: i16 = 30_600;
pub const SYMBOL_DICT_COST: i16 = 30_800;
pub const EMOJI_COST: i16 = 31_000;
pub const EMOJI_ZWJ_COST: i16 = 31_500;
pub const MAX_SUPPORTED_EMOJI_MAJOR_VERSION: u32 = 17;

pub const UNKNOWN_KANA_COST: i32 = 3_500;
pub const UNKNOWN_KANA_COST_PER_CHAR: i32 = 2_300;
pub const UNKNOWN_KANA_MAX_CHARS: u32 = 6;
pub const NUMBER_COST: i32 = 3_000;
pub const LITERAL_COST: i32 = 6_000;
pub const SYMBOL_COST: i32 = 3_000;
pub const PATH_COST_MARGIN: u32 = 7_000;

pub(super) const UNKNOWN_FEATURE: &str = "名詞,サ変接続,*,*,*,*,*";
pub(super) const GENERAL_NOUN_FEATURE: &str = "名詞,一般,*,*,*,*,*";
pub(super) const PARTICLE_HA_FEATURE: &str = "助詞,係助詞,*,*,*,*,は";
pub(super) const PARTICLE_GA_FEATURE: &str = "助詞,格助詞,一般,*,*,*,が";
pub(super) const ADNOMINAL_FEATURE_PREFIX: &str = "連体詞,";
pub(super) const NOUN_PREFIX_FEATURE_PREFIX: &str = "接頭詞,名詞接続,*,*,*,*,";
pub(super) const ADV_NOUN_FEATURE: &str = "名詞,副詞可能,*,*,*,*,*";
pub(super) const KYOU_ADV_NOUN_FEATURE: &str = "名詞,副詞可能,*,*,*,*,今日";
pub(super) const PERSON_SUFFIX_CAPABLE_FEATURE: &str = "名詞,接尾可能,人名,*,*,*,*";
pub(super) const NUMBER_FEATURE: &str = "名詞,数,アラビア数字,*,*,*,*";
pub(super) const SYMBOL_FEATURE: &str = "記号,一般,*,*,*,*,*";
pub(super) const COUNTER_FEATURE_PREFIX: &str = "名詞,接尾,助数詞";
pub(super) const EDGE_FEATURE_PREFIX: &str = "BOS/EOS";
pub(super) const FULLWIDTH_TILDE: char = '\u{FF5E}';
pub(super) const WAVE_DASH: &str = "\u{301C}";
pub(super) const ZWJ: char = '\u{200D}';

/// A description of everything this conversion decides on its own, hashed into
/// the dictionary label so distinct rule sets produce distinct names.
pub fn own_rules_with_ranking(ranking: Option<RankingConfig>) -> String {
    let ranking_line = match ranking {
        Some(cfg) => format!(
            "ranking: rerank_n={}, pair_bonus={}, pref_bonus={}, window={}, decompose={}, guard_te_aux={}, morphosyntax={} (w_invalid_hojo={}, w_bos_func={}, w_dangling_garu={}, w_mid_shujoshi={})\n",
            cfg.rerank_n,
            cfg.pair_bonus,
            cfg.pref_bonus,
            cfg.window,
            cfg.decompose,
            cfg.guard_te_aux,
            cfg.morphosyntax,
            cfg.w_invalid_hojo,
            cfg.w_bos_func,
            cfg.w_dangling_garu,
            cfg.w_mid_shujoshi,
        ),
        None => String::from("ranking: none\n"),
    };
    format!(
        "soh from-mozc rules 15\n\
         boundary.def folded into the connection costs of the sentence edges\n\
         unknown kana: {UNKNOWN_FEATURE}, cost {UNKNOWN_KANA_COST} + {UNKNOWN_KANA_COST_PER_CHAR} per character, \
         at most {UNKNOWN_KANA_MAX_CHARS} characters in one word\n\
         digits: {NUMBER_FEATURE}, cost {NUMBER_COST}\n\
         kept as typed: {UNKNOWN_FEATURE}, cost {LITERAL_COST}\n\
         symbol: {SYMBOL_FEATURE}, cost {SYMBOL_COST}\n\
         path cost margin: {PATH_COST_MARGIN}\n\
         no boundary between {NUMBER_FEATURE} and {COUNTER_FEATURE_PREFIX}\n\
         U+FF5E in a reading is written as U+301C\n\
         fullwidth romaji punctuation mirrored from ASCII: ?->？, !->！\n\
         symbol_tsv: {SYMBOL_FEATURE}, cost {SYMBOL_DICT_PRIMARY_COST}/{SYMBOL_DICT_COST}, hiragana and U+30FC readings only\n\
         emoji: {SYMBOL_FEATURE}, cost {EMOJI_COST} (ZWJ {EMOJI_ZWJ_COST}), hiragana and U+30FC readings only, max version E{MAX_SUPPORTED_EMOJI_MAJOR_VERSION}.x\n\
         suffix 待ち (名詞,接尾,一般): cost offset {MACHI_SUFFIX_COST_OFFSET}\n\
         suffix 編 (名詞,接尾,一般): cost offset +{HEN_SUFFIX_COST_OFFSET}\n\
         verb 担っ (になっ, 動詞,自立,五段・ワ行促音便,連用タ接続): cost offset +{NINATTE_VERB_COST_OFFSET}\n\
         na-adj 平気 (へいき, 名詞,形容動詞語幹): cost offset {HEIKI_NA_ADJ_COST_OFFSET}\n\
         idiom 気のせい (きのせい, 名詞,一般,気 -> 名詞,非自立,一般,せい): cost offset {KINOSEI_IDIOM_COST_OFFSET}\n\
         dependent heteronym 外 (ほか, 名詞,非自立,副詞可能,外): cost offset +{HOKA_GAI_DEPENDENT_COST_OFFSET}\n\
         verbal noun 最新化 (さいしんか, 名詞,一般 -> 名詞,接尾,サ変接続,化): cost offset {SAISHINKA_VERBAL_NOUN_COST_OFFSET}\n\
         temporal noun 数時間 (すうじかん, 名詞,一般): cost offset {SUUJIKAN_NOUN_COST_OFFSET}\n\
         clan suffix 家 (け, 名詞,接尾可能,人名): cost offset +{KE_CLAN_SUFFIX_COST_OFFSET}\n\
         adnominal-to-noun-prefix connection cap: 連体詞 -> productive 接頭詞,名詞接続 capped by は/が offset over 名詞,一般\n\
         adnominal-to-sahen & prenominal/mid-clause 今日 sparsity caps + きょう POS alignment: 連体詞 -> 名詞,サ変接続 capped by BOS offset; 連体詞/助詞,連体化/体言接続(形容詞・助動詞) -> 今日 capped by min(BOS offset over 名詞,一般, BOS offset over 名詞,副詞可能); 名詞,数(漢数字 place-value min)/一般/副詞可能/助数詞 -> 今日 gently capped (+0/+500/+700/+1450 over BOS offset) preserving 半分強/1時間強; hiragana きょう aligned to 名詞,副詞可能,今日 preserving BOS energy; 接頭詞,名詞接続 -> non-nominal floor +{NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET} (excluding お/ご/御/超 -> 動詞/形容詞); 接頭詞,数接続 -> 漢数字 place-value cap; 接頭詞,名詞接続,第 outgoing floor from 接頭詞,数接続; 人名 -> サ変・スル floor +4500 over 名詞,一般\n\
         sudachi: collision-safe non-redundant OOV, kana-only brand & energy-guarded Tier-3 secondary homophones/readings/proper & A-unit 2..=3-kanji common compounds (gap>=600, raw<=9500) + 1-kanji wago/unambiguous-primary-preserving standalone reading-prior table + compound-contaminated 1-kanji nominal secondary/affix unigram calibration (68% <=3400 / affix-or-disabled <=4600) + lexicalized 1-kanji bound-suffix BOS floor 6500 (Tier-1 7800..12000, Tier-2 +250, Tier-3 +1100/+1000/+1500)\n\
         {ranking_line}"
    )
}

#[cfg(test)]
pub fn own_rules() -> String {
    own_rules_with_ranking(None)
}
