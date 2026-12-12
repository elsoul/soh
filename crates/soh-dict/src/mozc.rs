//! Converts the Mozc OSS dictionary data into a Soh dictionary.
//!
//! Only the data is used: words with their context ids and costs, the
//! connection costs, and the rules for segment boundaries. No Mozc code runs
//! and none is linked. What each file means is taken from the upstream
//! scripts that build Mozc's own data set from the same text files
//! (`gen_filtered_dictionary.py`, `gen_aux_dictionary.py`,
//! `gen_connection_data.py`, `gen_segmenter_code.py`,
//! `gen_boundary_data.py`); the conversion below is written for the Soh
//! format and follows their results, not their code.
//!
//! Files read, relative to the directory that holds the upstream tree:
//!
//! ```text
//! src/data/dictionary_oss/dictionary00.txt .. dictionary09.txt
//!     reading, left id, right id, cost, surface (TAB separated; a sixth
//!     field marks a spelling correction and is ignored)
//! src/data/dictionary_oss/id.def
//!     "<id> <part of speech>"; the ids index the connection matrix
//! src/data/dictionary_oss/connection_single_column.txt
//!     the number of ids, then one cost per line for
//!     (right id of the word before) * ids + (left id of the word after)
//! src/data/dictionary_oss/dictionary_filter.tsv
//!     reading pattern, surface pattern: matching words are left out
//! src/data/dictionary_oss/aux_dictionary.tsv
//!     reading, surface, base reading, base surface, cost offset: a word
//!     added with the ids of the base word and its cost plus the offset
//! src/data/rules/segmenter.def
//!     pattern of the word before, pattern of the word after, true/false:
//!     whether a segment starts between them; the first matching line wins
//! src/data/rules/boundary.def
//!     PREFIX or SUFFIX, pattern, cost: added to a word that starts, or
//!     ends, the text being converted
//! src/data/dictionary_manual/places.tsv, words.tsv   (unless left out)
//!     reading, surface, part-of-speech name: a word added with the median
//!     cost of the words of that part of speech
//! src/data/rules/user_pos.def                         (with the two above)
//!     the part of speech each of those names stands for
//! src/data/emoji/emoji_data.tsv                       (unless left out)
//!     code point, emoji surface, space-separated readings, ... (TAB separated):
//!     entries with hiragana / prolonged-sound-mark readings added as symbols
//! ```
//!
//! What this conversion decides on its own, because the Soh core needs it
//! and the data does not say it (all of it is listed in the report the
//! command prints, and is part of the hash in the label):
//!
//! - The `boundary.def` costs are folded into the connection matrix: the
//!   PREFIX cost of a left id is added to the cost of following the sentence
//!   start, the SUFFIX cost of a right id to the cost of preceding the
//!   sentence end. That gives the same total as adding the cost to the first
//!   and to the last word of the text, as long as no word uses the id of the
//!   sentence edges, which is checked. (That the costs belong to the first
//!   and the last word of the text is how the comparison prototype of this
//!   project read them; the upstream source that applies them is not among
//!   the fetched files and was not checked here.) The core treats the start
//!   of a fixed segment and of what follows it as a sentence start, so the
//!   costs apply there too.
//! - The ids and costs of the words the core makes up: a run of kana no
//!   entry covers and a run of characters kept as typed use the upstream
//!   part of speech for unknown words; a run of digits uses the part of
//!   speech of Arabic numerals; a symbol uses the general symbol.
//! - One boundary rule is added: no segment starts between a run of digits
//!   and a counter suffix (`3人` is one segment). `segmenter.def` puts a
//!   boundary there.
//! - U+FF5E (fullwidth tilde) in a reading is written as U+301C (wave dash),
//!   which is what the core's romaji table produces for `~`; with U+FF5E the
//!   reading could never be typed. Surfaces are left as the data has them.
//! - Emoji entries from `emoji_data.tsv` get the general symbol part of
//!   speech and high costs ([`EMOJI_COST`], [`EMOJI_ZWJ_COST`] for ZWJ
//!   sequences), keeping normal Japanese words and phrases ahead of emoji
//!   while exact-reading lookup still offers every emoji for its reading.
//!   Only readings made solely of hiragana (`ぁ..=ゖ`, `ゝ`, `ゞ`) and `ー`
//!   (U+30FC) after U+FF5E normalization are kept, so digits and ASCII
//!   symbols are never polluted. Rows tagged with an unreleased future
//!   Unicode Emoji major version above [`MAX_SUPPORTED_EMOJI_MAJOR_VERSION`]
//!   (`E18.0`+) are skipped so unrenderable draft codepoints never appear as
//!   `[?]` tofu in candidate lists.
//! - Productive noun suffix `待ち` (`名詞,接尾,一般`) receives a small cost
//!   offset ([`MACHI_SUFFIX_COST_OFFSET`], `-700`) so verbal/general noun
//!   compounds (`アクティベーション待ち`, `起動待ち`, `デプロイ待ち`) outrank
//!   `街` (`名詞,一般`) even at sentence end (where `boundary.def` adds +700 vs
//!   +300), without penalizing standalone `まち → 街/町` (+1,594), `の + 街`
//!   (+3,578), or place-name `町/街`.
//! - Standalone noun suffix `編` (`名詞,接尾,一般`) receives a moderate cost
//!   calibration ([`HEN_SUFFIX_COST_OFFSET`], `+600`, moving raw `2786` to
//!   `3386`, still below the `名詞,接尾,一般` median of `4356`) so spurious
//!   `名詞 + 編に` attachments do not overwhelm `変` (`名詞,形容動詞語幹`) +
//!   `Soh-LM` in phrases like `ログイン変になってる` and `画面変になってる`,
//!   while preserving `ログイン編`, `東京編`, `ログイン編です`, and all
//!   pre-composed `基礎編`/`最終編`/`特別編` compounds.
//! - Excess sparsity penalties in `connection_single_column.txt` for
//!   `連体詞 -> 接頭詞,名詞接続` (productive descriptive/negative/degree/polite
//!   noun-forming prefixes such as `非`, `未`, `不`, `無`, `再`, `高`, `低`,
//!   `超`) are capped at `conn(連体詞, 名詞一般) + avg(は/が offset)`, restoring
//!   normal adnominal-to-noun attraction for compound nouns like `この非効率`,
//!   `この非効率的`, `この非効率性`, `その非効率`, and `この未対応` without
//!   raising any cost or penalizing valid words (`この日`, `日`, `効率`, `好み`).
//! - Fullwidth romaji-table sentence-closing punctuation (`？`, `！`) missing
//!   from Mozc OSS mirrors the exact POS and cost of its ASCII counterpart
//!   (`?`, `!`), eliminating the `NodeKind::Symbol` (`記号,一般`) distortion
//!   against `名詞,形容動詞語幹` and sentence-final particles before `？`/`！`
//!   while leaving parentheticals (`（`/`）`) untouched so `（漢字）` is not
//!   pulled toward furigana hiragana glosses.
//! - Verb conjugation `になっ -> 担っ` (`動詞,自立,五段・ワ行促音便,連用タ接続`)
//!   receives a cost calibration ([`NINATTE_VERB_COST_OFFSET`], `+1400`, moving
//!   raw `2600` to `4000`, still below hiragana `になっ` `4577` and the POS
//!   median `6141`) so bare/post-adverb `になってる`/`になってた`/`になってます`
//!   win even without LM while `役割を担ってる`/`責任を担ってる`/`一翼を担っている`/`担う`
//!   remain firmly ahead.
//! - Na-adjective stem `へいき -> 平気` (`名詞,形容動詞語幹`) receives a cost
//!   calibration ([`HEIKI_NA_ADJ_COST_OFFSET`], `-600`, moving raw `4277` to
//!   `3677`) while leaving `兵器` (`名詞,一般`, `4751`) untouched so `平気？`/
//!   `こうなってたけど平気？` win cleanly under `B0+P` without disturbing `X兵器`
//!   vs `Xへ行き` margins.
//! - Lexicalized idiom `きのせい -> 気のせい` (`名詞,一般,*,*,*,*,気` ->
//!   `名詞,非自立,一般,*,*,*,せい`) receives [`KINOSEI_IDIOM_COST_OFFSET`]
//!   (`-2750`, moving raw `5599` to `2849`, alongside `気づけ 2770`) to remove
//!   Mozc OSS's `left_id=1885` incoming-transition double-count (`BOS->1885 =
//!   4289` vs `BOS->名詞一般 = 1067`), preventing `きのせい`/`きのせいか？` from
//!   defaulting to archaic `気の所為` (`3964`) or `木のせいか？` and preventing
//!   `こいつがいたがきのせいか？` from collapsing across the clause boundary into
//!   `こいつが板垣のせいか？`, while leaving `木`, `板垣`, `この木のせいか？`,
//!   `桜の木のせいか？`, and standalone `板垣のせいか？` untouched.
//! - Secondary heteronym `ほか -> 外` under its single-entry dependent POS
//!   (`名詞,非自立,副詞可能,*,*,*,外`) receives [`HOKA_GAI_DEPENDENT_COST_OFFSET`]
//!   (`+1350`, moving raw `20` to `1370`), aligning it with the `+1,317`
//!   `名詞,一般` differential between `外(ほか)` (`5814`) and `他(ほか)` (`4497`)
//!   so `ほかでも`/`ほかです`/`ほかだけ`/`ほかこそ`/`ほかさえ`/`ほかばかり` do
//!   not default to `外〜` via Mozc OSS's sparse backoff transitions while
//!   preserving `思いの外`, `その他`, `そと -> 外`, and candidate-list `ほか -> 外`.
//! - Verbal-noun compound `さいしんか -> 最新化` (`名詞,一般` ->
//!   `名詞,接尾,サ変接続,*,*,*,化`) receives [`SAISHINKA_VERBAL_NOUN_COST_OFFSET`]
//!   (`-2850`, moving raw `7764` to `4914`, in line with peer `-化` entries
//!   `無効化 4553`, `有効化 5167`, and `自動化 5372`) so 1-token `最新化` beats
//!   both its fragmented 2-segment split `最新 + 化` (`6635`) and compositional
//!   `再 + 進化` (`3683`) on `最新化`/`最新化できる？` while preserving `これが最新か？`,
//!   `最新かどうか`, `最新か調べる`, and `再進化` in candidates and biological contexts.

use std::collections::{HashMap, HashSet};

use soh_core::dict::compile::{PartEntry, Parts};
use soh_core::dict::ranking::{
    PairPosition, RankingConfig, RankingPair, RankingParts, RankingPreference, MAX_WEIGHT, POS_ADJ,
    POS_ADJ_GARU, POS_AUX, POS_NOMINAL, POS_OTHER, POS_PART_CASE_TOPIC, POS_PART_CONJ,
    POS_PART_FINAL, POS_PROPER_NOUN, POS_SYMBOL, POS_VERB, POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED,
    POS_VERB_HOJO_POLITE,
};
use soh_core::dict::{Specials, WordClass};

use crate::pattern::Pattern;

/// Cost offset applied strictly to the productive noun suffix `待ち`
/// (`名詞,接尾,一般`). Resolves Mozc OSS's EOS-folded connection bias
/// (`+403` after `名詞,サ変接続`, `+570` after `名詞,一般`) toward `街`
/// (`名詞,一般`) in compounds like `アクティベーション待ち`, `ビルド待ち`, and
/// `デプロイ待ち`, while keeping standalone `まち → 街/町` (+1,594),
/// `の + 街` (+3,578), and place-name `町/街` (+121 / +2,613) firmly ahead.
const MACHI_SUFFIX_COST_OFFSET: i32 = -700;

/// Moderate cost calibration applied strictly to standalone suffix `編`
/// (`名詞,接尾,一般`, raw Mozc cost `2786` vs `1949` median `4356`). Prevents
/// spurious `名詞 + 編に` attachments (`画面編になってる`, `設定編になってる`,
/// `ログイン編になってる`) from swamping `変` (`名詞,形容動詞語幹`) + `Soh-LM`
/// by 1,600–1,700 points, while keeping `〇〇編` (`ログイン編`, `東京編`,
/// `ログイン編です`, and all pre-composed `基礎編`/`最終編`/`特別編`) firmly ahead.
const HEN_SUFFIX_COST_OFFSET: i32 = 600;

/// Cost calibration applied strictly to `になっ -> 担っ`
/// (`動詞,自立,*,*,五段・ワ行促音便,連用タ接続,*`, raw Mozc cost `2600` vs
/// POS median `6141` and hiragana `になっ` `4577`). Prevents bare/post-adverb
/// `になってる`/`になってた`/`になってます` from defaulting to `担ってる〜`
/// under `B0+P` (or segment resize) while preserving `役割を担ってる` (+1,148),
/// `責任を担ってる` (+1,148), `一翼を担っている` (+5,304), and `担う`.
const NINATTE_VERB_COST_OFFSET: i32 = 1_400;

/// Cost calibration applied strictly to na-adjective stem `へいき -> 平気`
/// (`名詞,形容動詞語幹,*,*,*,*,*`, raw Mozc cost `4277` -> `3677`, still above
/// `安心 3160` / `綺麗 3442` / `元気 2754`), leaving `兵器` (`名詞,一般`, `4751`)
/// untouched so `平気？`/`こうなってたけど平気？`/`これで平気` win under `B0+P`
/// without narrowing `X兵器` vs `Xへ行き` margins.
const HEIKI_NA_ADJ_COST_OFFSET: i32 = -600;

/// Cost calibration applied strictly to lexicalized idiom `きのせい -> 気のせい`
/// (`left = 名詞,一般,*,*,*,*,気`, `right = 名詞,非自立,一般,*,*,*,せい`, raw
/// Mozc cost `5599` -> `2849`, comparable to `気づけ 2770` under the same
/// `left_id`). Removes Mozc OSS's `+3,222` incoming-transition double-count on
/// `left = 名詞,一般,*,*,*,*,気` (`BOS -> 4289` vs `BOS -> 名詞,一般 = 1067`)
/// while leaving `木`, `板垣`, `この木のせいか？`, `桜の木のせいか？`, and
/// standalone `板垣のせいか？` untouched.
const KINOSEI_IDIOM_COST_OFFSET: i32 = -2_750;

/// Cost calibration applied strictly to dependent heteronym `ほか -> 外`
/// (`名詞,非自立,副詞可能,*,*,*,外`, raw Mozc cost `20` -> `1370`), restoring
/// the `+1,317` `名詞,一般` rarity differential between `外(ほか)` (`5814`) and
/// `他(ほか)` (`4497`) so `ほかでも`/`ほかです`/`ほかだけ` default to `他〜`
/// rather than `外〜` while preserving `思いの外`, `その他`, and `そと -> 外`.
const HOKA_GAI_DEPENDENT_COST_OFFSET: i32 = 1_350;

/// Cost calibration applied strictly to verbal-noun compound `さいしんか -> 最新化`
/// (`left = 名詞,一般,*,*,*,*,*`, `right = 名詞,接尾,サ変接続,*,*,*,化`, raw Mozc
/// cost `7764` -> `4914`, in line with peer `-化` entries `無効化 4553`,
/// `有効化 5167`, and `自動化 5372`). Ensures lexical `最新化` beats both its
/// fragmented 2-segment split `最新 (3570) + 化 (8) = 6635` and compositional
/// `再 (0) + 進化 (3649) = 3683` on `最新化`/`最新化できる？` while leaving `再進化`
/// untouched and preserving `これが最新か？`, `最新かどうか`, `最新か調べる`, and
/// biological `生物が再進化する`.
const SAISHINKA_VERBAL_NOUN_COST_OFFSET: i32 = -2_850;

/// Halfwidth sentence-closing punctuation entries present in Mozc OSS whose
/// fullwidth counterparts are emitted by Soh's romaji table
/// (`crates/soh-core/src/romaji.rs`) but absent from Mozc OSS, causing a
/// fallback to `NodeKind::Symbol` (`記号,一般`). Parentheses (`（`, `）`) are
/// intentionally excluded because Mozc's `記号,括弧開` (`2656`) favors
/// hiragana reading glosses (`漢字（ひらがな）`) over kanji nouns (`東京（日本）`).
const FULLWIDTH_PUNCT_MIRRORS: [(&str, &str); 2] = [("?", "？"), ("!", "！")];

/// The ten files of the base dictionary, in the order they are read.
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
/// The manually maintained additions, in the order they are read.
pub const MANUAL_FILES: [&str; 2] = [
    "src/data/dictionary_manual/places.tsv",
    "src/data/dictionary_manual/words.tsv",
];
/// Symbol readings and surfaces (`symbol.tsv`).
pub const SYMBOL_DATA: &str = "src/data/symbol/symbol.tsv";
/// Emoji readings and surfaces (`emoji_data.tsv`).
pub const EMOJI_DATA: &str = "src/data/emoji/emoji_data.tsv";

/// Cost of a primary (`GENERAL` / `OTHER`) symbol entry from `symbol.tsv`
/// (e.g. `€`, `£`, `¥`, `$`, `¢`, `℃`, `％`, `＠`). Placed just ahead of
/// [`SYMBOL_DICT_COST`] and [`EMOJI_COST`] so exact-reading lookup offers
/// currency, unit, and everyday symbols ahead of emoji without ever displacing
/// normal Japanese words or multi-word phrases at rank 1.
pub const SYMBOL_DICT_PRIMARY_COST: i16 = 30_600;
/// Cost of a standard (`SYMBOL` / `PARENTHESIS`) symbol entry from `symbol.tsv`
/// (e.g. `→`, `※`, `〒`, `±`, `×`, `÷`, `∞`, `★`, `○`, `♪`, `©`, `™`, `®`).
pub const SYMBOL_DICT_COST: i16 = 30_800;

/// Cost of a non-ZWJ emoji entry from `emoji_data.tsv`.
///
/// Kept above both the maximum single-word cost in the base dictionary (18271)
/// and the highest base conversion cost among all filtered emoji readings
/// (30722 across 4633 readings in Mozc OSS data; at 9500 an emoji beat normal
/// Japanese phrases such as `ときどきくもり` and `ちゃいろいくつ` on 651
/// readings). Exact-reading lookup in the core lists entries regardless of
/// `PATH_COST_MARGIN`, so emoji stay selectable for matching readings without
/// displacing normal words or phrases at rank 1. Provisional.
pub const EMOJI_COST: i16 = 31_000;
/// Cost of a ZWJ-joined emoji entry (contains U+200D, e.g. `❤️‍🔥`), placed
/// after non-ZWJ emoji for the same reading. Provisional.
pub const EMOJI_ZWJ_COST: i16 = 31_500;
/// Maximum finalized Unicode Emoji major version (`E<major>.<minor>`) imported
/// from column 7 of `emoji_data.tsv`. Unreleased future draft versions (`E18.0`+)
/// lack glyphs in OS emoji fonts and render as `[?]` tofu boxes.
pub const MAX_SUPPORTED_EMOJI_MAJOR_VERSION: u32 = 17;

/// Cost of a word made up from a run of kana no entry covers: this much for
/// the word, plus [`UNKNOWN_KANA_COST_PER_CHAR`] for every character.
///
/// The three values are chosen together so that:
/// - a short unknown reading stays as typed instead of being joined from
///   fragments (for 3 to 4 kana those fragments cost about 12000 to 15500 in
///   the data);
/// - the per-character slope stays above both ordinary words (about 1300 to
///   1500 per kana) and the connection delta of common particles next to an
///   unknown word (e.g. `は` up to ~1740, `も` up to ~2000), so an unknown
///   word does not absorb neighbouring particles or short words;
/// - real words of 2+ kana are still converted.
///
/// Seen on the synthetic examples listed in `crates/README.md`; provisional.
pub const UNKNOWN_KANA_COST: i32 = 3_500;
pub const UNKNOWN_KANA_COST_PER_CHAR: i32 = 2_300;
/// The longest run of kana made into one such word. A longer run takes
/// several of them, each with its own [`UNKNOWN_KANA_COST`], so one unknown
/// word cannot span a long phrase. Provisional.
pub const UNKNOWN_KANA_MAX_CHARS: u32 = 6;
/// Cost of a run of digits: the level of a single digit in the data.
/// Provisional, not measured.
pub const NUMBER_COST: i32 = 3_000;
/// Cost of a run of characters kept as typed. Nothing in the data competes
/// with such a run, so the value only has to be a plausible word cost.
/// Provisional, not measured.
pub const LITERAL_COST: i32 = 6_000;
/// Cost of a symbol no entry covers. Provisional, not measured.
pub const SYMBOL_COST: i32 = 3_000;
/// How much more than the cheapest conversion of a segment a conversion
/// joined from several words may cost and still be listed. The costs of the
/// data are 500 times the negative natural logarithm of a probability, so
/// 7000 is a factor of about a million. Provisional, not measured.
pub const PATH_COST_MARGIN: u32 = 7_000;

const UNKNOWN_FEATURE: &str = "名詞,サ変接続,*,*,*,*,*";
const GENERAL_NOUN_FEATURE: &str = "名詞,一般,*,*,*,*,*";
const PARTICLE_HA_FEATURE: &str = "助詞,係助詞,*,*,*,*,は";
const PARTICLE_GA_FEATURE: &str = "助詞,格助詞,一般,*,*,*,が";
const ADNOMINAL_FEATURE_PREFIX: &str = "連体詞,";
const NOUN_PREFIX_FEATURE_PREFIX: &str = "接頭詞,名詞接続,*,*,*,*,";
const NUMBER_FEATURE: &str = "名詞,数,アラビア数字,*,*,*,*";
const SYMBOL_FEATURE: &str = "記号,一般,*,*,*,*,*";
const COUNTER_FEATURE_PREFIX: &str = "名詞,接尾,助数詞";
const EDGE_FEATURE_PREFIX: &str = "BOS/EOS";
const FULLWIDTH_TILDE: char = '\u{FF5E}';
const WAVE_DASH: &str = "\u{301C}";
const ZWJ: char = '\u{200D}';

/// A description of everything this conversion decides on its own. It is
/// hashed into the label, so that two dictionaries made from the same files
/// with different rules have different names.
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
         adnominal-to-noun-prefix connection cap: 連体詞 -> productive 接頭詞,名詞接続 capped by は/が offset over 名詞,一般\n\
         sudachi: collision-safe non-redundant OOV, kana-only brand & energy-guarded Tier-3 secondary homophones/readings/proper compounds (Tier-1 7800..12000, Tier-2 +250, Tier-3 +1100/+1000/+1500)\n\
         {ranking_line}"
    )
}

#[cfg(test)]
pub fn own_rules() -> String {
    own_rules_with_ranking(None)
}

/// Optional ranking table texts and parameters compiled into `section::RANKING`.
#[derive(Clone, Debug, Default)]
pub struct RankingInputs {
    pub config: RankingConfig,
    pub pairs: Option<String>,
    pub preferences: Option<String>,
}

/// The text of the upstream files.
#[derive(Clone, Debug, Default)]
pub struct Inputs {
    pub id_def: String,
    pub connection: String,
    /// The base dictionary, one text per file of [`DICTIONARY_FILES`].
    pub dictionaries: Vec<String>,
    pub filter: String,
    pub aux: String,
    pub segmenter: String,
    pub boundary: String,
    /// `None` leaves the manually maintained additions out.
    pub manual: Option<ManualWords>,
    /// Optional Soh-maintained supplementary word lists (same `reading\tsurface\tpos`
    /// schema as `manual`, resolved via `user_pos.def`).
    pub extra_words: Option<ManualWords>,
    /// Optional pre-streamed Apache-2.0 `SudachiDict` candidate batches.
    pub sudachi: Option<SudachiInputs>,
    /// `None` leaves `symbol.tsv` out.
    pub symbols: Option<String>,
    /// `None` leaves `emoji_data.tsv` out.
    pub emoji: Option<String>,
    /// `None` leaves `section::RANKING` empty.
    pub ranking: Option<RankingInputs>,
}

#[derive(Clone, Debug, Default)]
pub struct ManualWords {
    pub user_pos: String,
    /// One text per file of [`MANUAL_FILES`].
    pub files: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct SudachiInputs {
    pub user_pos: String,
    pub batches: Vec<Vec<crate::sudachi::SudachiCandidate>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFile {
    IdDef,
    Connection,
    /// The dictionary text at this position.
    Dictionary(usize),
    Filter,
    Aux,
    Segmenter,
    Boundary,
    /// The manual text at this position.
    Manual(usize),
    /// The supplementary `--extra-words` text at this position.
    ExtraWords(usize),
    Sudachi,
    Symbols,
    Emoji,
    RankingPairs,
    RankingPreferences,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MozcErrorKind {
    /// The wrong number of fields on a line.
    FieldCount,
    /// A number that is absent, not a number, or out of range.
    BadNumber,
    /// The ids of `id.def` do not count up from 0, or its parts of speech
    /// are not in the order the upstream range rules rely on.
    BadIdOrder,
    /// The connection matrix does not have one cost per pair of ids.
    BadMatrixSize,
    /// A pattern this converter cannot read (see `pattern.rs`).
    BadPattern,
    /// A segmenter result that is not `true` or `false`, a boundary label
    /// that is not `PREFIX` or `SUFFIX`, or a pair position that is not
    /// `before`, `after`, or `either`.
    BadKeyword,
    /// A pattern of `segmenter.def` matches no part of speech.
    PatternMatchesNothing,
    /// A base word named by `aux_dictionary.tsv` is not in the dictionary.
    MissingBaseWord,
    /// A part-of-speech name of the manual words that `user_pos.def` and
    /// `id.def` do not resolve, or one no word of the dictionary has.
    UnknownPartOfSpeech,
    /// A part of speech this converter needs is not in `id.def`.
    MissingPartOfSpeech,
    /// A word uses the id of the sentence edges, so the boundary costs
    /// cannot be folded into the connection matrix.
    WordUsesEdgeId,
    /// A connection cost that leaves the 16-bit range after the boundary
    /// cost is added.
    CostOutOfRange,
    /// A required text field that is empty or contains a control character.
    BadText,
}

/// A problem in the input. `line` is 1-based; 0 means the file as a whole.
/// Carries no text of the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MozcError {
    pub file: InputFile,
    pub line: usize,
    pub kind: MozcErrorKind,
}

fn fail<T>(file: InputFile, line: usize, kind: MozcErrorKind) -> Result<T, MozcError> {
    Err(MozcError { file, line, kind })
}

/// What a conversion did, in numbers. Printed by the command.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub ids: usize,
    pub dictionary_lines: usize,
    pub filtered_out: usize,
    pub outside_matrix: usize,
    pub spelling_corrections: usize,
    pub aux_added: usize,
    pub manual_added: usize,
    pub manual_already_present: usize,
    pub extra_words_added: usize,
    pub extra_words_already_present: usize,
    pub sudachi_added: usize,
    pub symbols_added: usize,
    pub symbol_readings_skipped: usize,
    pub emoji_added: usize,
    pub emoji_readings_skipped: usize,
    pub ranking_pair_rows: usize,
    pub ranking_pref_rows: usize,
    pub morphosyntax_pos_classes: usize,
    pub entries: usize,
    pub segmenter_rules: usize,
    pub prefix_rules: usize,
    pub suffix_rules: usize,
    pub boundary_cells: usize,
    pub counter_cells_joined: usize,
    pub adnominal_prefix_cells_normalized: usize,
    /// Fullwidth romaji punctuation entries mirrored from ASCII Mozc entries.
    pub fullwidth_punct_mirrored: usize,
    /// Words whose reading had U+FF5E and got U+301C in its place.
    pub readings_rewritten: usize,
    pub unknown_id: u16,
    pub number_id: u16,
    pub symbol_id: u16,
}

/// Lines of a rule file that are not empty and not comments, with their
/// line numbers.
fn rule_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line.trim_end_matches('\r')))
        .filter(|(_, line)| !line.trim().is_empty() && !line.starts_with('#'))
}

fn parse_id_def(text: &str) -> Result<Vec<&str>, MozcError> {
    let file = InputFile::IdDef;
    let mut features: Vec<&str> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let content = raw.trim_end();
        if content.is_empty() {
            continue;
        }
        let Some((id, feature)) = content.split_once(' ') else {
            return fail(file, line, MozcErrorKind::FieldCount);
        };
        if id.parse::<usize>().ok() != Some(features.len()) {
            return fail(file, line, MozcErrorKind::BadIdOrder);
        }
        // The upstream segmenter rules are turned into ranges of ids over
        // the parts of speech in string order. With the ids in that order
        // already, matching each id on its own gives the same table.
        if features.last().is_some_and(|before| *before >= feature) {
            return fail(file, line, MozcErrorKind::BadIdOrder);
        }
        features.push(feature);
    }
    if features.is_empty() || features.len() > 0x1_0000 {
        return fail(file, 0, MozcErrorKind::BadIdOrder);
    }
    Ok(features)
}

fn parse_connection(text: &str, ids: usize) -> Result<Vec<i16>, MozcError> {
    let file = InputFile::Connection;
    let mut numbers = text.split_ascii_whitespace();
    if numbers.next().and_then(|n| n.parse::<usize>().ok()) != Some(ids) {
        return fail(file, 1, MozcErrorKind::BadMatrixSize);
    }
    let mut costs: Vec<i16> = Vec::with_capacity(ids * ids);
    for (index, number) in numbers.enumerate() {
        match number.parse::<i16>() {
            Ok(cost) => costs.push(cost),
            Err(_) => return fail(file, index + 2, MozcErrorKind::BadNumber),
        }
    }
    if costs.len() != ids * ids {
        return fail(file, 0, MozcErrorKind::BadMatrixSize);
    }
    // Upstream sets the cost between the two sentence edges to 0.
    if let Some(first) = costs.first_mut() {
        *first = 0;
    }
    Ok(costs)
}

/// Turns a rule pattern into a [`Pattern`]: `*` stands for one field.
fn field_pattern(text: &str) -> Option<Pattern> {
    Pattern::parse(&text.replace('*', "[^,]+")).ok()
}

/// The PREFIX cost of every left id and the SUFFIX cost of every right id.
fn parse_boundary_costs(
    text: &str,
    features: &[&str],
    report: &mut Report,
) -> Result<(Vec<u16>, Vec<u16>), MozcError> {
    let file = InputFile::Boundary;
    let mut prefix: Vec<(Pattern, u16)> = Vec::new();
    let mut suffix: Vec<(Pattern, u16)> = Vec::new();
    for (line, content) in rule_lines(text) {
        let fields: Vec<&str> = content.split_whitespace().collect();
        let (Some(label), Some(feature), Some(cost)) =
            (fields.first(), fields.get(1), fields.get(2))
        else {
            return fail(file, line, MozcErrorKind::FieldCount);
        };
        let Ok(cost) = cost.parse::<u16>() else {
            return fail(file, line, MozcErrorKind::BadNumber);
        };
        // The pattern must match from the start and end at a field border.
        let mut anchored = format!("^{}", feature.replace('*', "[^,]+"));
        if !anchored.ends_with(',') {
            anchored.push_str("(?:,|$)");
        }
        let Ok(pattern) = Pattern::parse(&anchored) else {
            return fail(file, line, MozcErrorKind::BadPattern);
        };
        match *label {
            "PREFIX" => prefix.push((pattern, cost)),
            "SUFFIX" => suffix.push((pattern, cost)),
            _ => return fail(file, line, MozcErrorKind::BadKeyword),
        }
    }
    report.prefix_rules = prefix.len();
    report.suffix_rules = suffix.len();
    let first_match = |rules: &[(Pattern, u16)], feature: &str| {
        rules
            .iter()
            .find(|(pattern, _)| pattern.matches_start(feature))
            .map_or(0, |(_, cost)| *cost)
    };
    let prefix_costs = features
        .iter()
        .map(|feature| first_match(&prefix, feature))
        .collect();
    let suffix_costs = features
        .iter()
        .map(|feature| first_match(&suffix, feature))
        .collect();
    Ok((prefix_costs, suffix_costs))
}

/// The boundary table of `segmenter.def`: for every (right id of the word
/// before, left id of the word after), whether a segment starts between
/// them.
fn parse_segmenter(
    text: &str,
    features: &[&str],
    report: &mut Report,
) -> Result<Vec<bool>, MozcError> {
    let file = InputFile::Segmenter;
    let ids = features.len();
    // For every id, which rules its part of speech satisfies on each side,
    // as a bit set over the rules.
    let mut results: Vec<bool> = Vec::new();
    let mut left_sides: Vec<Vec<u64>> = vec![Vec::new(); ids];
    let mut right_sides: Vec<Vec<u64>> = vec![Vec::new(); ids];
    for (line, content) in rule_lines(text) {
        let fields: Vec<&str> = content.split_whitespace().collect();
        let [before, after, result] = fields.as_slice() else {
            return fail(file, line, MozcErrorKind::FieldCount);
        };
        let result = match result.to_lowercase().as_str() {
            "true" => true,
            "false" => false,
            _ => return fail(file, line, MozcErrorKind::BadKeyword),
        };
        let rule = results.len();
        results.push(result);
        for (side, sides) in [(before, &mut left_sides), (after, &mut right_sides)] {
            let pattern = if *side == "*" {
                None
            } else {
                match field_pattern(side) {
                    Some(pattern) => Some(pattern),
                    None => return fail(file, line, MozcErrorKind::BadPattern),
                }
            };
            let mut matched_any = false;
            for (feature, bits) in features.iter().zip(sides.iter_mut()) {
                if rule.is_multiple_of(64) {
                    bits.push(0);
                }
                let matches = pattern
                    .as_ref()
                    .is_none_or(|pattern| pattern.matches_start(feature));
                if matches {
                    matched_any = true;
                    if let Some(word) = bits.last_mut() {
                        *word |= 1 << (rule % 64);
                    }
                }
            }
            if !matched_any {
                return fail(file, line, MozcErrorKind::PatternMatchesNothing);
            }
        }
    }
    report.segmenter_rules = results.len();

    let mut table = vec![true; ids * ids];
    let mut boundaries = 0usize;
    for (right, (before, row)) in left_sides.iter().zip(table.chunks_mut(ids)).enumerate() {
        for (left, (after, cell)) in right_sides.iter().zip(row.iter_mut()).enumerate() {
            // The sentence edges always start a segment.
            let decided = if right == 0 || left == 0 {
                true
            } else {
                before
                    .iter()
                    .zip(after)
                    .enumerate()
                    .find_map(|(word, (b, a))| {
                        let both = b & a;
                        (both != 0).then(|| word * 64 + both.trailing_zeros() as usize)
                    })
                    .and_then(|rule| results.get(rule).copied())
                    // No rule matched: a segment starts.
                    .unwrap_or(true)
            };
            *cell = decided;
            boundaries += usize::from(decided);
        }
    }
    report.boundary_cells = boundaries;
    Ok(table)
}

/// A word of the base dictionary that a later step refers to.
struct BaseWord<'a> {
    surface: &'a str,
    left: u16,
    right: u16,
    cost: i16,
}

struct ManualWord<'a> {
    file: InputFile,
    line: usize,
    reading: &'a str,
    surface: &'a str,
    id: u16,
    cost: Option<i16>,
}

/// The part-of-speech names of `user_pos.def` that stand for one part of
/// speech of `id.def` (the names without a conjugation), with that id.
fn parse_user_pos<'a>(text: &'a str, id_of: &HashMap<&str, u16>) -> HashMap<&'a str, u16> {
    let mut names = HashMap::new();
    for (_, content) in rule_lines(text) {
        let fields: Vec<&str> = content.split_whitespace().collect();
        let [name, _, conjugation, feature, ..] = fields.as_slice() else {
            continue;
        };
        if *conjugation != "*" {
            continue;
        }
        // `user_pos.def` leaves trailing `*` fields out; `id.def` has seven.
        let mut padded = (*feature).to_owned();
        while padded.split(',').count() < 7 {
            padded.push_str(",*");
        }
        if let Some(&id) = id_of.get(padded.as_str()) {
            names.entry(*name).or_insert(id);
        }
    }
    names
}

/// Own rule: the reading as the core can produce it. The data writes the
/// wave dash of a reading as U+FF5E; the core's romaji table gives U+301C.
fn typed_reading(reading: &str, report: &mut Report) -> String {
    if reading.contains(FULLWIDTH_TILDE) {
        report.readings_rewritten += 1;
        reading.replace(FULLWIDTH_TILDE, WAVE_DASH)
    } else {
        reading.to_owned()
    }
}

/// Own rule: accept only emoji readings composed solely of hiragana
/// (`ぁ..=ゖ`, `ゝ`, `ゞ`) and prolonged sound mark `ー` (U+30FC).
fn is_emoji_reading(reading: &str) -> bool {
    !reading.is_empty()
        && reading
            .chars()
            .all(|c| matches!(c, 'ぁ'..='ゖ' | 'ゝ' | 'ゞ' | 'ー'))
}

/// Own rule: accept unversioned `emoji_data.tsv` rows and finalized Unicode
/// Emoji versions up to `E{MAX_SUPPORTED_EMOJI_MAJOR_VERSION}.x`, rejecting
/// unreleased future draft tags (e.g. `E18.0`) that render as `[?]` tofu.
fn is_supported_emoji_version(version_field: Option<&str>) -> bool {
    let Some(raw) = version_field.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let Some(rest) = raw.strip_prefix('E') else {
        return true;
    };
    let major_str = rest.split('.').next().unwrap_or(rest);
    major_str
        .parse::<u32>()
        .is_ok_and(|major| major <= MAX_SUPPORTED_EMOJI_MAJOR_VERSION)
}

/// Own rule: productive descriptive/negative/degree/polite noun-forming
/// prefixes (`接頭詞,名詞接続`) whose compound nouns freely follow adnominals
/// (`この`/`その`/`あの`/`どの` ...). Determiner/quantifier/ordinal prefixes
/// (`各`, `同`, `当`, `本`, `全`, `第`, `約`, `次`, `子`, `もと`, `み`, `故`)
/// are intentionally excluded.
fn is_normalizable_noun_prefix(feature: &str) -> bool {
    let Some(base) = feature.strip_prefix(NOUN_PREFIX_FEATURE_PREFIX) else {
        return false;
    };
    matches!(
        base,
        "*" | "お"
            | "ご"
            | "御"
            | "不"
            | "低"
            | "元"
            | "再"
            | "初"
            | "前"
            | "古"
            | "大"
            | "小"
            | "新"
            | "最"
            | "未"
            | "無"
            | "被"
            | "要"
            | "超"
            | "長"
            | "非"
            | "高"
    )
}

/// Converts the upstream texts into the parts of a dictionary.
pub fn convert(inputs: &Inputs, label: &str) -> Result<(Parts, Report), MozcError> {
    use MozcErrorKind::*;
    let mut report = Report::default();

    let features = parse_id_def(&inputs.id_def)?;
    let ids = features.len();
    report.ids = ids;
    let id_of: HashMap<&str, u16> = features
        .iter()
        .enumerate()
        .map(|(id, feature)| (*feature, id as u16))
        .collect();
    let required = |feature: &str| {
        id_of.get(feature).copied().ok_or(MozcError {
            file: InputFile::IdDef,
            line: 0,
            kind: MissingPartOfSpeech,
        })
    };
    let unknown_id = required(UNKNOWN_FEATURE)?;
    let number_id = required(NUMBER_FEATURE)?;
    let symbol_id = required(SYMBOL_FEATURE)?;
    if !features
        .first()
        .is_some_and(|feature| feature.starts_with(EDGE_FEATURE_PREFIX))
    {
        return fail(InputFile::IdDef, 1, MissingPartOfSpeech);
    }
    report.unknown_id = unknown_id;
    report.number_id = number_id;
    report.symbol_id = symbol_id;

    let mut connection = parse_connection(&inputs.connection, ids)?;
    let (prefix_costs, suffix_costs) =
        parse_boundary_costs(&inputs.boundary, &features, &mut report)?;
    let mut boundary = parse_segmenter(&inputs.segmenter, &features, &mut report)?;

    // Fold the boundary costs into the row and the column of the sentence
    // edges (id 0 on both sides).
    let add = |cell: &mut i16, cost: u16| -> Result<(), MozcError> {
        let sum = i32::from(*cell) + i32::from(cost);
        *cell = i16::try_from(sum).map_err(|_| MozcError {
            file: InputFile::Boundary,
            line: 0,
            kind: CostOutOfRange,
        })?;
        Ok(())
    };
    for (left, &cost) in prefix_costs.iter().enumerate().skip(1) {
        if let Some(cell) = connection.get_mut(left) {
            add(cell, cost)?;
        }
    }
    for (right, &cost) in suffix_costs.iter().enumerate().skip(1) {
        if let Some(cell) = connection.get_mut(right * ids) {
            add(cell, cost)?;
        }
    }

    // Own rule: digits and a counter suffix after them are one segment.
    for (left, feature) in features.iter().enumerate() {
        if feature.starts_with(COUNTER_FEATURE_PREFIX) {
            if let Some(cell) = boundary.get_mut(usize::from(number_id) * ids + left) {
                report.counter_cells_joined += usize::from(*cell);
                *cell = false;
            }
        }
    }

    // Own rule: cap excess sparsity penalties in `連体詞 -> 接頭詞,名詞接続`
    // using each prefix's intrinsic offset over `名詞,一般` measured on `は`/`が`.
    if let (Some(&noun_id), Some(&ha_id), Some(&ga_id)) = (
        id_of.get(GENERAL_NOUN_FEATURE),
        id_of.get(PARTICLE_HA_FEATURE),
        id_of.get(PARTICLE_GA_FEATURE),
    ) {
        let noun_col = usize::from(noun_id);
        let ha_row = usize::from(ha_id) * ids;
        let ga_row = usize::from(ga_id) * ids;
        let rentai_rows: Vec<usize> = features
            .iter()
            .enumerate()
            .filter_map(|(id, f)| f.starts_with(ADNOMINAL_FEATURE_PREFIX).then_some(id))
            .collect();
        for (left, feature) in features.iter().enumerate() {
            if !is_normalizable_noun_prefix(feature) {
                continue;
            }
            let off_ha =
                i32::from(connection[ha_row + left]) - i32::from(connection[ha_row + noun_col]);
            let off_ga =
                i32::from(connection[ga_row + left]) - i32::from(connection[ga_row + noun_col]);
            let ref_offset = (off_ha + off_ga) / 2;
            for &right in &rentai_rows {
                let row = right * ids;
                let target = (i32::from(connection[row + noun_col]) + ref_offset)
                    .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                    as i16;
                if connection[row + left] > target {
                    connection[row + left] = target;
                    report.adnominal_prefix_cells_normalized += 1;
                }
            }
        }
    }

    // What the later steps need to know about the base dictionary.
    let mut filters: Vec<(Pattern, Pattern)> = Vec::new();
    for (index, raw) in inputs.filter.lines().enumerate() {
        let content = raw.trim_end_matches('\r');
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let Some((reading, surface)) = content.split_once('\t') else {
            return fail(InputFile::Filter, index + 1, FieldCount);
        };
        match (Pattern::parse(reading), Pattern::parse(surface)) {
            (Ok(reading), Ok(surface)) => filters.push((reading, surface)),
            _ => return fail(InputFile::Filter, index + 1, BadPattern),
        }
    }

    struct AuxRow<'a> {
        line: usize,
        reading: &'a str,
        surface: &'a str,
        base_reading: &'a str,
        base_surface: &'a str,
        offset: i32,
    }
    let mut aux_rows: Vec<AuxRow<'_>> = Vec::new();
    for (index, raw) in inputs.aux.lines().enumerate() {
        let content = raw.trim_end();
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = content.split('\t').collect();
        let [reading, surface, base_reading, base_surface, offset] = fields.as_slice() else {
            return fail(InputFile::Aux, index + 1, FieldCount);
        };
        let Ok(offset) = offset.parse::<i32>() else {
            return fail(InputFile::Aux, index + 1, BadNumber);
        };
        aux_rows.push(AuxRow {
            line: index + 1,
            reading,
            surface,
            base_reading,
            base_surface,
            offset,
        });
    }

    type WordGroup<'a> = (&'a Option<ManualWords>, fn(usize) -> InputFile);
    let mut manual_words: Vec<ManualWord<'_>> = Vec::new();
    let word_groups: [WordGroup<'_>; 2] = [
        (&inputs.manual, InputFile::Manual),
        (&inputs.extra_words, InputFile::ExtraWords),
    ];
    for (group_opt, make_file) in word_groups {
        let Some(group) = group_opt else {
            continue;
        };
        let names = parse_user_pos(&group.user_pos, &id_of);
        for (file, text) in group.files.iter().enumerate() {
            let input_file = make_file(file);
            for (index, raw) in text.lines().enumerate() {
                let content = raw.trim_end();
                if content.is_empty() || content.starts_with('#') {
                    continue;
                }
                let fields: Vec<&str> = content.split('\t').collect();
                let (reading, surface, name, explicit_cost) = match fields.as_slice() {
                    [reading, surface, name] => (*reading, *surface, *name, None),
                    [reading, surface, name, cost_str]
                        if matches!(input_file, InputFile::ExtraWords(_)) =>
                    {
                        let Ok(cost) = cost_str.parse::<i16>() else {
                            return fail(input_file, index + 1, BadNumber);
                        };
                        if cost < 0 {
                            return fail(input_file, index + 1, BadNumber);
                        }
                        (*reading, *surface, *name, Some(cost))
                    }
                    _ => return fail(input_file, index + 1, FieldCount),
                };
                let Some(&id) = names.get(name).or_else(|| id_of.get(name)) else {
                    return fail(input_file, index + 1, UnknownPartOfSpeech);
                };
                manual_words.push(ManualWord {
                    file: input_file,
                    line: index + 1,
                    reading,
                    surface,
                    id,
                    cost: explicit_cost,
                });
            }
        }
    }

    // Readings whose base words must be remembered, and parts of speech
    // whose costs must be collected.
    let mut watched: HashMap<&str, Vec<BaseWord<'_>>> = HashMap::new();
    for row in &aux_rows {
        watched.entry(row.reading).or_default();
        watched.entry(row.base_reading).or_default();
    }
    for word in &manual_words {
        watched.entry(word.reading).or_default();
    }
    let mut costs_of: HashMap<u16, Vec<i16>> = manual_words
        .iter()
        .map(|word| (word.id, Vec::new()))
        .collect();

    let suffix_general_id = id_of.get("名詞,接尾,一般,*,*,*,*").copied();
    let wa_godan_renyou_ta_id = id_of
        .get("動詞,自立,*,*,五段・ワ行促音便,連用タ接続,*")
        .copied();
    let na_adj_stem_id = id_of.get("名詞,形容動詞語幹,*,*,*,*,*").copied();
    let ki_lexical_noun_id = id_of.get("名詞,一般,*,*,*,*,気").copied();
    let sei_dep_noun_id = id_of.get("名詞,非自立,一般,*,*,*,せい").copied();
    let gai_dep_noun_id = id_of.get("名詞,非自立,副詞可能,*,*,*,外").copied();
    let general_noun_id = id_of.get(GENERAL_NOUN_FEATURE).copied();
    let ka_sahen_suffix_id = id_of.get("名詞,接尾,サ変接続,*,*,*,化").copied();
    let mut halfwidth_punct: Vec<(&'static str, u16, u16, i16)> = Vec::new();
    let mut existing_fullwidth_punct: HashSet<(String, String, u16, u16)> = HashSet::new();
    let mut entries: Vec<PartEntry> = Vec::new();
    for (file, text) in inputs.dictionaries.iter().enumerate() {
        let file = InputFile::Dictionary(file);
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.trim_end_matches('\r');
            if content.is_empty() {
                continue;
            }
            report.dictionary_lines += 1;
            let mut fields = content.split('\t');
            let (Some(reading), Some(left), Some(right), Some(cost), Some(surface)) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
            ) else {
                return fail(file, line, FieldCount);
            };
            if fields.next().is_some() {
                report.spelling_corrections += 1;
            }
            let (Ok(left), Ok(right), Ok(cost)) = (
                left.parse::<usize>(),
                right.parse::<usize>(),
                cost.parse::<i16>(),
            ) else {
                return fail(file, line, BadNumber);
            };
            if cost < 0 {
                return fail(file, line, BadNumber);
            }
            if left >= ids || right >= ids {
                // A part of speech without connection costs.
                report.outside_matrix += 1;
                continue;
            }
            if left == 0 || right == 0 {
                return fail(file, line, WordUsesEdgeId);
            }
            let (left, right) = (left as u16, right as u16);
            // Additions are decided against the dictionary before words are
            // filtered out, as upstream does.
            if let Some(words) = watched.get_mut(reading) {
                words.push(BaseWord {
                    surface,
                    left,
                    right,
                    cost,
                });
            }
            if left == right {
                if let Some(costs) = costs_of.get_mut(&left) {
                    costs.push(cost);
                }
            }
            if filters
                .iter()
                .any(|(r, s)| r.matches_all(reading) && s.matches_all(surface))
            {
                report.filtered_out += 1;
                continue;
            }
            let cost = if left == right && Some(left) == suffix_general_id {
                if reading == "まち" && surface == "待ち" {
                    (i32::from(cost) + MACHI_SUFFIX_COST_OFFSET).clamp(0, i32::from(i16::MAX))
                        as i16
                } else if reading == "へん" && surface == "編" {
                    (i32::from(cost) + HEN_SUFFIX_COST_OFFSET).clamp(0, i32::from(i16::MAX)) as i16
                } else {
                    cost
                }
            } else if left == right
                && Some(left) == wa_godan_renyou_ta_id
                && reading == "になっ"
                && surface == "担っ"
            {
                (i32::from(cost) + NINATTE_VERB_COST_OFFSET).clamp(0, i32::from(i16::MAX)) as i16
            } else if left == right
                && Some(left) == na_adj_stem_id
                && reading == "へいき"
                && surface == "平気"
            {
                (i32::from(cost) + HEIKI_NA_ADJ_COST_OFFSET).clamp(0, i32::from(i16::MAX)) as i16
            } else if Some(left) == ki_lexical_noun_id
                && Some(right) == sei_dep_noun_id
                && reading == "きのせい"
                && surface == "気のせい"
            {
                (i32::from(cost) + KINOSEI_IDIOM_COST_OFFSET).clamp(0, i32::from(i16::MAX)) as i16
            } else if left == right
                && Some(left) == gai_dep_noun_id
                && reading == "ほか"
                && surface == "外"
            {
                (i32::from(cost) + HOKA_GAI_DEPENDENT_COST_OFFSET).clamp(0, i32::from(i16::MAX))
                    as i16
            } else if Some(left) == general_noun_id
                && Some(right) == ka_sahen_suffix_id
                && reading == "さいしんか"
                && surface == "最新化"
            {
                (i32::from(cost) + SAISHINKA_VERBAL_NOUN_COST_OFFSET).clamp(0, i32::from(i16::MAX))
                    as i16
            } else {
                cost
            };
            if reading == surface {
                for &(ascii, fullwidth) in &FULLWIDTH_PUNCT_MIRRORS {
                    if reading == ascii {
                        halfwidth_punct.push((fullwidth, left, right, cost));
                    } else if reading == fullwidth {
                        existing_fullwidth_punct.insert((
                            fullwidth.to_owned(),
                            fullwidth.to_owned(),
                            left,
                            right,
                        ));
                    }
                }
            }
            entries.push(PartEntry {
                reading: typed_reading(reading, &mut report),
                surface: surface.to_owned(),
                left,
                right,
                cost,
            });
        }
    }
    for (fullwidth, left, right, cost) in halfwidth_punct {
        if existing_fullwidth_punct.insert((
            fullwidth.to_owned(),
            fullwidth.to_owned(),
            left,
            right,
        )) {
            entries.push(PartEntry {
                reading: fullwidth.to_owned(),
                surface: fullwidth.to_owned(),
                left,
                right,
                cost,
            });
            report.fullwidth_punct_mirrored += 1;
        }
    }

    let in_base = |reading: &str, surface: &str, left: u16, right: u16| {
        watched.get(reading).is_some_and(|words| {
            words
                .iter()
                .any(|word| word.surface == surface && word.left == left && word.right == right)
        })
    };
    let mut added: HashSet<(&str, &str, u16, u16)> = HashSet::new();
    for row in &aux_rows {
        let bases: Vec<&BaseWord<'_>> = watched
            .get(row.base_reading)
            .map(|words| {
                words
                    .iter()
                    .filter(|word| word.surface == row.base_surface)
                    .collect()
            })
            .unwrap_or_default();
        if bases.is_empty() {
            return fail(InputFile::Aux, row.line, MissingBaseWord);
        }
        for base in bases {
            if in_base(row.reading, row.surface, base.left, base.right) {
                continue;
            }
            let cost = (i32::from(base.cost) + row.offset).clamp(0, i32::from(i16::MAX));
            entries.push(PartEntry {
                reading: typed_reading(row.reading, &mut report),
                surface: row.surface.to_owned(),
                left: base.left,
                right: base.right,
                cost: cost as i16,
            });
            added.insert((row.reading, row.surface, base.left, base.right));
            report.aux_added += 1;
        }
    }

    for costs in costs_of.values_mut() {
        costs.sort_unstable();
    }
    for word in &manual_words {
        let is_extra = matches!(word.file, InputFile::ExtraWords(_));
        if in_base(word.reading, word.surface, word.id, word.id)
            || added.contains(&(word.reading, word.surface, word.id, word.id))
        {
            if is_extra {
                report.extra_words_already_present += 1;
            } else {
                report.manual_already_present += 1;
            }
            continue;
        }
        // Explicit cost when given by `--extra-words`, otherwise the median
        // cost of the words of the same part of speech.
        let cost = match word.cost {
            Some(c) => c,
            None => {
                let costs = costs_of.get(&word.id).map_or(&[][..], Vec::as_slice);
                let Some(&median) = costs.get(costs.len().saturating_sub(1) / 2) else {
                    return fail(word.file, word.line, UnknownPartOfSpeech);
                };
                median
            }
        };
        entries.push(PartEntry {
            reading: typed_reading(word.reading, &mut report),
            surface: word.surface.to_owned(),
            left: word.id,
            right: word.id,
            cost,
        });
        added.insert((word.reading, word.surface, word.id, word.id));
        if is_extra {
            report.extra_words_added += 1;
        } else {
            report.manual_added += 1;
        }
    }

    if let Some(sudachi) = &inputs.sudachi {
        use crate::sudachi::{
            is_pure_kana, select_collision_safe_entries, ExistingReadingSummary,
            ExistingSurfaceSummary, SudachiPos,
        };
        let names = parse_user_pos(&sudachi.user_pos, &id_of);
        let mut pos_boundary_overhead: HashMap<SudachiPos, i32> = HashMap::new();
        for spos in [
            SudachiPos::Noun,
            SudachiPos::SahenNoun,
            SudachiPos::NaAdjStem,
            SudachiPos::ProperNoun,
            SudachiPos::PlaceName,
        ] {
            let pos_name = spos.user_pos_name();
            if let Some(&id) = names.get(pos_name).or_else(|| id_of.get(pos_name)) {
                let uid = usize::from(id);
                let overhead = i32::from(connection[uid]) + i32::from(connection[uid * ids]);
                pos_boundary_overhead.insert(spos, overhead);
            }
        }
        let mut existing_readings: HashMap<String, ExistingReadingSummary> =
            HashMap::with_capacity(entries.len() / 2);
        let mut existing_surfaces: HashMap<String, ExistingSurfaceSummary> =
            HashMap::with_capacity(entries.len() / 2);
        let mut mozc_pair_costs: HashMap<(String, String), i16> =
            HashMap::with_capacity(entries.len() / 2);
        for e in &entries {
            let pure = is_pure_kana(&e.surface);
            let energy = i32::from(connection[usize::from(e.left)])
                + i32::from(e.cost)
                + i32::from(connection[usize::from(e.right) * ids]);
            existing_readings
                .entry(e.reading.clone())
                .and_modify(|sum| {
                    sum.all_pure_kana &= pure;
                    if e.cost < sum.min_cost {
                        sum.min_cost = e.cost;
                    }
                    if energy < sum.min_energy {
                        sum.min_energy = energy;
                    }
                })
                .or_insert(ExistingReadingSummary {
                    all_pure_kana: pure,
                    min_cost: e.cost,
                    min_energy: energy,
                });
            existing_surfaces
                .entry(e.surface.clone())
                .and_modify(|sum| {
                    if e.cost < sum.min_cost {
                        sum.min_cost = e.cost;
                    }
                    if energy < sum.min_energy {
                        sum.min_energy = energy;
                    }
                })
                .or_insert(ExistingSurfaceSummary {
                    min_cost: e.cost,
                    min_energy: energy,
                });
            mozc_pair_costs
                .entry((e.reading.clone(), e.surface.clone()))
                .and_modify(|prev| {
                    if e.cost < *prev {
                        *prev = e.cost;
                    }
                })
                .or_insert(e.cost);
        }
        let selected = select_collision_safe_entries(
            &sudachi.batches,
            &existing_readings,
            &existing_surfaces,
            &mozc_pair_costs,
            &pos_boundary_overhead,
        );
        for (reading, surface, spos, cost) in selected {
            if filters
                .iter()
                .any(|(r, s)| r.matches_all(&reading) && s.matches_all(&surface))
            {
                report.filtered_out += 1;
                continue;
            }
            let pos_name = spos.user_pos_name();
            let Some(&id) = names.get(pos_name).or_else(|| id_of.get(pos_name)) else {
                return fail(InputFile::Sudachi, 0, UnknownPartOfSpeech);
            };
            entries.push(PartEntry {
                reading: typed_reading(&reading, &mut report),
                surface,
                left: id,
                right: id,
                cost,
            });
            report.sudachi_added += 1;
        }
    }

    if let Some(symbols) = &inputs.symbols {
        let mut seen_symbol_pairs: HashSet<(String, String)> = entries
            .iter()
            .map(|e| (e.reading.clone(), e.surface.clone()))
            .collect();
        for (index, raw) in symbols.lines().enumerate() {
            let content = raw.trim_end_matches('\r');
            if content.trim().is_empty() || content.starts_with('#') || content.starts_with("POS\t")
            {
                continue;
            }
            let mut fields = content.split('\t');
            let (Some(_pos), Some(surface), Some(readings)) =
                (fields.next(), fields.next(), fields.next())
            else {
                return fail(InputFile::Symbols, index + 1, FieldCount);
            };
            let _desc = fields.next();
            let _add_desc = fields.next();
            let category = fields.next().unwrap_or("").trim();
            let surface = surface.trim();
            if surface.is_empty() {
                continue;
            }
            let is_primary = category
                .split_whitespace()
                .any(|c| matches!(c, "GENERAL" | "OTHER"));
            let cost = if is_primary {
                SYMBOL_DICT_PRIMARY_COST
            } else {
                SYMBOL_DICT_COST
            };
            for token in readings.split_whitespace() {
                let rewritten = token.contains(FULLWIDTH_TILDE);
                let reading = if rewritten {
                    token.replace(FULLWIDTH_TILDE, WAVE_DASH)
                } else {
                    token.to_owned()
                };
                if !is_emoji_reading(&reading) {
                    report.symbol_readings_skipped += 1;
                    continue;
                }
                if !seen_symbol_pairs.insert((reading.clone(), surface.to_owned())) {
                    continue;
                }
                if rewritten {
                    report.readings_rewritten += 1;
                }
                entries.push(PartEntry {
                    reading,
                    surface: surface.to_owned(),
                    left: symbol_id,
                    right: symbol_id,
                    cost,
                });
                report.symbols_added += 1;
            }
        }
    }

    if let Some(emoji) = &inputs.emoji {
        for (index, raw) in emoji.lines().enumerate() {
            let content = raw.trim_end_matches('\r');
            if content.trim().is_empty() || content.starts_with('#') {
                continue;
            }
            let mut fields = content.split('\t');
            let (Some(_codepoint), Some(surface), Some(readings)) =
                (fields.next(), fields.next(), fields.next())
            else {
                return fail(InputFile::Emoji, index + 1, FieldCount);
            };
            let unicode_version = fields.nth(3);
            let surface = surface.trim();
            if surface.is_empty() {
                continue;
            }
            if !is_supported_emoji_version(unicode_version) {
                report.emoji_readings_skipped += readings.split_whitespace().count();
                continue;
            }
            let cost = if surface.contains(ZWJ) {
                EMOJI_ZWJ_COST
            } else {
                EMOJI_COST
            };
            for token in readings.split_whitespace() {
                let rewritten = token.contains(FULLWIDTH_TILDE);
                let reading = if rewritten {
                    token.replace(FULLWIDTH_TILDE, WAVE_DASH)
                } else {
                    token.to_owned()
                };
                if !is_emoji_reading(&reading) {
                    report.emoji_readings_skipped += 1;
                    continue;
                }
                if rewritten {
                    report.readings_rewritten += 1;
                }
                entries.push(PartEntry {
                    reading,
                    surface: surface.to_owned(),
                    left: symbol_id,
                    right: symbol_id,
                    cost,
                });
                report.emoji_added += 1;
            }
        }
    }
    report.entries = entries.len();

    let ranking = match &inputs.ranking {
        Some(ranking_in) => Some(parse_ranking(ranking_in, &features, &mut report)?),
        None => None,
    };

    let unknown = WordClass {
        left: unknown_id,
        right: unknown_id,
        cost: UNKNOWN_KANA_COST,
    };
    let specials = Specials {
        bos_right: 0,
        eos_left: 0,
        unknown_kana: unknown,
        unknown_kana_per_char: UNKNOWN_KANA_COST_PER_CHAR,
        number: WordClass {
            left: number_id,
            right: number_id,
            cost: NUMBER_COST,
        },
        literal: WordClass {
            cost: LITERAL_COST,
            ..unknown
        },
        symbol: WordClass {
            left: symbol_id,
            right: symbol_id,
            cost: SYMBOL_COST,
        },
        path_cost_margin: PATH_COST_MARGIN,
        unknown_kana_max_chars: UNKNOWN_KANA_MAX_CHARS,
    };
    let parts = Parts {
        label: label.to_owned(),
        specials,
        right_count: ids,
        left_count: ids,
        connection,
        boundary,
        entries,
        ranking,
    };
    Ok((parts, report))
}

/// Maps one `id.def` feature string (`p1,p2,p3,p4,ctype,cform,base`) to its
/// compact System A morphosyntactic & nominal/proper-noun class (`0..=13`).
fn classify_pos_feature(feature: &str) -> u8 {
    let mut cols = feature.split(',');
    let p1 = cols.next().unwrap_or("");
    let p2 = cols.next().unwrap_or("");
    let _p3 = cols.next();
    let _p4 = cols.next();
    let _ctype = cols.next();
    let cform = cols.next().unwrap_or("");
    let base = cols.next().unwrap_or("");
    match p1 {
        "名詞" if p2 == "固有名詞" => POS_PROPER_NOUN,
        "名詞"
            if matches!(
                p2,
                "一般"
                    | "サ変接続"
                    | "形容動詞語幹"
                    | "副詞可能"
                    | "ナイ形容詞語幹"
                    | "代名詞"
                    | "非自立"
            ) =>
        {
            POS_NOMINAL
        }
        "動詞" if p2 == "非自立" => match base {
            "てる" | "ちゃう" | "じゃう" | "とく" | "どく" | "てく" => {
                POS_VERB_HOJO_CONTRACTED
            }
            "くださる" | "いただく" => POS_VERB_HOJO_POLITE,
            _ => POS_VERB_HOJO,
        },
        "動詞" => POS_VERB,
        "形容詞" if cform == "ガル接続" => POS_ADJ_GARU,
        "形容詞" => POS_ADJ,
        "助動詞" => POS_AUX,
        "助詞" => match p2 {
            "接続助詞" => POS_PART_CONJ,
            "終助詞" => POS_PART_FINAL,
            "格助詞" | "係助詞" | "副助詞" => POS_PART_CASE_TOPIC,
            _ => POS_OTHER,
        },
        "記号" => POS_SYMBOL,
        _ => POS_OTHER,
    }
}

fn check_ranking_text(file: InputFile, line: usize, text: &str) -> Result<(), MozcError> {
    if text.is_empty() || text.chars().any(char::is_control) {
        return fail(file, line, MozcErrorKind::BadText);
    }
    Ok(())
}

fn parse_ranking(
    inputs: &RankingInputs,
    features: &[&str],
    report: &mut Report,
) -> Result<RankingParts, MozcError> {
    use MozcErrorKind::*;
    let mut pairs = Vec::new();
    if let Some(text) = &inputs.pairs {
        let file = InputFile::RankingPairs;
        let mut saw_content = false;
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.trim_end_matches('\r');
            if content.trim().is_empty() || content.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = content.split('\t').collect();
            let first_content = !saw_content;
            saw_content = true;
            if first_content
                && fields.first() == Some(&"target_surface")
                && fields.get(1) == Some(&"target_reading")
            {
                continue;
            }
            let (
                Some(target_surface),
                Some(target_reading),
                Some(cue_surface),
                Some(cue_reading),
                Some(position),
                Some(weight),
            ) = (
                fields.first(),
                fields.get(1),
                fields.get(2),
                fields.get(3),
                fields.get(4),
                fields.get(5),
            )
            else {
                return fail(file, line, FieldCount);
            };
            for field in [target_surface, target_reading, cue_surface, cue_reading] {
                check_ranking_text(file, line, field)?;
            }
            let position = match *position {
                "before" => PairPosition::Before,
                "after" => PairPosition::After,
                "either" => PairPosition::Either,
                _ => return fail(file, line, BadKeyword),
            };
            let Ok(weight) = weight.parse::<u8>() else {
                return fail(file, line, BadNumber);
            };
            if weight == 0 || weight > MAX_WEIGHT {
                return fail(file, line, BadNumber);
            }
            pairs.push(RankingPair {
                target_surface: (*target_surface).to_owned(),
                target_reading: typed_reading(target_reading, report),
                cue_surface: (*cue_surface).to_owned(),
                cue_reading: typed_reading(cue_reading, report),
                position,
                weight,
            });
            report.ranking_pair_rows += 1;
        }
    }

    let mut preferences = Vec::new();
    if let Some(text) = &inputs.preferences {
        let file = InputFile::RankingPreferences;
        let mut saw_content = false;
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = raw.trim_end_matches('\r');
            if content.trim().is_empty() || content.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = content.split('\t').collect();
            let first_content = !saw_content;
            saw_content = true;
            if first_content
                && fields.first() == Some(&"surface")
                && fields.get(1) == Some(&"reading")
            {
                continue;
            }
            let (Some(surface), Some(reading), Some(weight)) =
                (fields.first(), fields.get(1), fields.get(2))
            else {
                return fail(file, line, FieldCount);
            };
            check_ranking_text(file, line, surface)?;
            check_ranking_text(file, line, reading)?;
            let Ok(weight) = weight.parse::<u8>() else {
                return fail(file, line, BadNumber);
            };
            if weight == 0 || weight > MAX_WEIGHT {
                return fail(file, line, BadNumber);
            }
            preferences.push(RankingPreference {
                surface: (*surface).to_owned(),
                reading: typed_reading(reading, report),
                weight,
            });
            report.ranking_pref_rows += 1;
        }
    }

    let pos_classes = if inputs.config.morphosyntax {
        let table: Vec<u8> = features.iter().map(|f| classify_pos_feature(f)).collect();
        report.morphosyntax_pos_classes = table.len();
        table
    } else {
        Vec::new()
    };

    Ok(RankingParts {
        config: inputs.config,
        pairs,
        preferences,
        pos_classes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use soh_core::dict::compile::build;
    use soh_core::{Dictionary, Engine, Image, Reading};

    // A made-up data set in the upstream formats. The parts of speech are
    // invented for the test, apart from the ones the converter looks for by
    // name. Everything below is synthetic.
    const ID_DEF: &str = "0 BOS/EOS,*,*,*,*,*,*\n\
        1 助詞,格助詞,*,*,*,*,が\n\
        2 助詞,格助詞,*,*,*,*,を\n\
        3 動詞,自立,*,*,*,基本形,*\n\
        4 名詞,サ変接続,*,*,*,*,*\n\
        5 名詞,一般,*,*,*,*,*\n\
        6 名詞,固有名詞,一般,*,*,*,*\n\
        7 名詞,接尾,助数詞,*,*,*,*\n\
        8 名詞,数,アラビア数字,*,*,*,*\n\
        9 記号,一般,*,*,*,*,*\n";

    fn connection() -> String {
        // 10 x 10, every cost 1000, except noun -> particle (0) and
        // particle -> verb (100).
        let mut text = String::from("10\n");
        for right in 0..10 {
            for left in 0..10 {
                let cost = match (right, left) {
                    (0, 0) => 777, // replaced by 0
                    (5 | 6, 1 | 2) => 0,
                    (1 | 2, 3) => 100,
                    (8, 7) => 50,
                    _ => 1000,
                };
                text.push_str(&format!("{cost}\n"));
            }
        }
        text
    }

    const SEGMENTER: &str = "# comment\n\
        名詞,数 名詞,接尾,助数詞 true\n\
        * ^助詞 false\n\
        ^助詞,格助詞,*,*,*,*,(が|を) ^動詞,自立 true\n\
        * * true\n";
    const BOUNDARY: &str = "# comment\n\
        PREFIX 助詞,格助詞 3000\n\
        PREFIX 助詞 9000\n\
        SUFFIX 名詞,(一般|固有名詞), 300\n\
        SUFFIX 動詞,自立,*,*,*,基本形 0\n";
    const DICTIONARY_A: &str = "ねこ\t5\t5\t2000\t猫\n\
        ねこ\t5\t5\t4000\t寝子\n\
        が\t1\t1\t100\tが\n\
        を\t2\t2\t100\tを\n\
        みる\t3\t3\t1500\t見る\n\
        みる\t3\t3\t1800\t観る\tSPELLING_CORRECTION\n";
    const DICTIONARY_B: &str = "にん\t7\t7\t1200\t人\n\
        ねこ\t5\t6\t5000\tネコ\n\
        いぬ\t5\t5\t2600\t犬\n\
        いぬ\t5\t5\t5200\t狗\n\
        とくべつ\t99\t99\t10\t特別\n";
    const FILTER: &str = "# reading\tsurface\nねこ?\t寝.*\n";
    const AUX: &str = "# reading\tsurface\tbase reading\tbase surface\toffset\n\
        にゃんこ\tにゃんこ\tねこ\t猫\t-5\n\
        ねこ\t猫\tねこ\t猫\t0\n";
    const USER_POS: &str = "# name\n\
        名詞\tNOUN\t*\t名詞,一般,*,*,*,*\t2500\n\
        固有名詞\tPROPER\t*\t名詞,固有名詞,一般,*,*,*\t1500\n\
        動詞一段\tVERB\t一段\t動詞,自立,*,*,一段,<cform>,*\t0\n";
    const MANUAL: &str = "# reading\tsurface\tpos\n\
        とり\t鳥\t名詞\n\
        ねこ\t猫\t名詞\n";

    fn inputs() -> Inputs {
        Inputs {
            id_def: ID_DEF.to_owned(),
            connection: connection(),
            dictionaries: vec![DICTIONARY_A.to_owned(), DICTIONARY_B.to_owned()],
            filter: FILTER.to_owned(),
            aux: AUX.to_owned(),
            segmenter: SEGMENTER.to_owned(),
            boundary: BOUNDARY.to_owned(),
            manual: Some(ManualWords {
                user_pos: USER_POS.to_owned(),
                files: vec![MANUAL.to_owned()],
            }),
            extra_words: None,
            sudachi: None,
            symbols: None,
            emoji: None,
            ranking: None,
        }
    }

    fn entry<'a>(parts: &'a Parts, reading: &str, surface: &str) -> Vec<&'a PartEntry> {
        parts
            .entries
            .iter()
            .filter(|entry| entry.reading == reading && entry.surface == surface)
            .collect()
    }

    #[test]
    fn words_are_filtered_and_added_as_upstream_builds_them() {
        let (parts, report) = convert(&inputs(), "test").unwrap();
        assert_eq!(report.ids, 10);
        assert_eq!(report.dictionary_lines, 11);
        // 寝子 matches the filter (reading ねこ?, surface 寝.*).
        assert_eq!(report.filtered_out, 1);
        assert!(entry(&parts, "ねこ", "寝子").is_empty());
        // 特別 has ids outside the matrix.
        assert_eq!(report.outside_matrix, 1);
        assert!(entry(&parts, "とくべつ", "特別").is_empty());
        // The sixth field does not keep a word out.
        assert_eq!(report.spelling_corrections, 1);
        assert_eq!(entry(&parts, "みる", "観る").len(), 1);

        // にゃんこ takes the ids of 猫 and its cost minus 5; the second aux
        // row names a word that exists and adds nothing.
        assert_eq!(report.aux_added, 1);
        let added = entry(&parts, "にゃんこ", "にゃんこ");
        assert_eq!((added[0].left, added[0].right, added[0].cost), (5, 5, 1995));
        assert_eq!(entry(&parts, "ねこ", "猫").len(), 1);

        // 鳥 gets the median cost of the nouns with ids (5, 5), filtered or
        // not: 2000, 2600, 4000, 5200 -> 2600. ネコ has ids (5, 6) and does
        // not count. 猫 exists already.
        assert_eq!(report.manual_already_present, 1);
        let bird = entry(&parts, "とり", "鳥");
        assert_eq!((bird[0].left, bird[0].right, bird[0].cost), (5, 5, 2600));
        assert_eq!(report.entries, parts.entries.len());
    }

    #[test]
    fn a_manual_word_needs_a_word_of_its_part_of_speech_for_its_cost() {
        // The made-up data has no word with ids (6, 6) to take a cost from.
        let mut inputs = inputs();
        if let Some(manual) = &mut inputs.manual {
            manual.files[0].push_str("そう\tSoh\t固有名詞\n");
        }
        assert_eq!(
            convert(&inputs, "test").err(),
            Some(MozcError {
                file: InputFile::Manual(0),
                line: 4,
                kind: MozcErrorKind::UnknownPartOfSpeech,
            })
        );
    }

    #[test]
    fn the_matrix_gets_the_boundary_costs_at_the_sentence_edges() {
        let (parts, report) = convert(&inputs(), "test").unwrap();
        assert_eq!((report.prefix_rules, report.suffix_rules), (2, 2));
        let cost = |right: usize, left: usize| parts.connection[right * 10 + left];
        assert_eq!(cost(0, 0), 0, "edge to edge is 0 whatever the file says");
        // After the sentence start: 1000 plus the PREFIX cost of the first
        // matching rule (the case particles 3000; nothing else matches).
        assert_eq!(cost(0, 1), 4000);
        assert_eq!(cost(0, 2), 4000);
        assert_eq!(cost(0, 5), 1000);
        // Before the sentence end: 1000 plus the SUFFIX cost.
        assert_eq!(cost(5, 0), 1300);
        assert_eq!(cost(6, 0), 1300);
        assert_eq!(cost(3, 0), 1000);
        assert_eq!(cost(4, 0), 1000);
        // Everything else is as written.
        assert_eq!(cost(5, 1), 0);
        assert_eq!(cost(1, 3), 100);
        assert_eq!(cost(8, 7), 50);
        assert_eq!(cost(4, 4), 1000);
    }

    #[test]
    fn the_first_matching_segmenter_rule_decides_and_the_edges_always_split() {
        let (parts, report) = convert(&inputs(), "test").unwrap();
        assert_eq!(report.segmenter_rules, 4);
        let starts = |right: usize, left: usize| parts.boundary[right * 10 + left];
        // `* ^助詞 false`: a particle joins the word before it.
        assert!(!starts(5, 1));
        assert!(!starts(3, 2));
        // A particle and a verb: the third rule.
        assert!(starts(1, 3));
        // No specific rule: the default.
        assert!(starts(5, 5));
        // The edges split, also where a rule would join.
        assert!(starts(0, 1));
        assert!(starts(5, 0));
        // Own rule: digits and a counter are joined although the first rule
        // of the file splits them.
        assert_eq!(report.counter_cells_joined, 1);
        assert!(!starts(8, 7));
        assert!(starts(5, 7));
    }

    #[test]
    fn the_converted_dictionary_converts_text() {
        let (parts, report) = convert(&inputs(), "made-up@test").unwrap();
        assert_eq!(
            (report.unknown_id, report.number_id, report.symbol_id),
            (4, 8, 9)
        );
        let compiled = build(parts).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.label(), "made-up@test");
        assert_eq!(dictionary.verify(), Ok(()));
        let engine = Engine::with_dictionary(dictionary);
        let shown = |text: &str| {
            let reading = Reading::untyped(text);
            let segments = engine.convert(&reading, 0..reading.len());
            let texts: Vec<&str> = segments
                .iter()
                .map(|segment| segment.candidates[0].surface.as_str())
                .collect();
            texts.join("|")
        };
        assert_eq!(shown("ねこがいぬをみる"), "猫が|犬を|見る");
        assert_eq!(shown("3にん"), "3人");
        assert_eq!(shown("にゃんこ"), "にゃんこ");
        assert_eq!(shown("とり"), "鳥");
    }

    #[test]
    fn problems_are_reported_by_file_line_and_kind() {
        use MozcErrorKind::*;
        let check = |change: &dyn Fn(&mut Inputs), file: InputFile, line: usize, kind| {
            let mut inputs = inputs();
            change(&mut inputs);
            assert_eq!(
                convert(&inputs, "test").err(),
                Some(MozcError { file, line, kind })
            );
        };
        check(
            &|i| i.id_def = i.id_def.replace("2 助詞", "7 助詞"),
            InputFile::IdDef,
            3,
            BadIdOrder,
        );
        check(
            &|i| i.id_def = i.id_def.replace("3 動詞,自立", "3 CCC,自立"),
            InputFile::IdDef,
            4,
            BadIdOrder,
        );
        check(
            &|i| i.id_def = i.id_def.replace("記号,一般", "記号,特殊"),
            InputFile::IdDef,
            0,
            MissingPartOfSpeech,
        );
        check(
            &|i| i.connection = i.connection.replacen("10\n", "9\n", 1),
            InputFile::Connection,
            1,
            BadMatrixSize,
        );
        check(
            &|i| i.connection.push_str("5\n"),
            InputFile::Connection,
            0,
            BadMatrixSize,
        );
        check(
            &|i| i.connection = i.connection.replacen("777", "x", 1),
            InputFile::Connection,
            2,
            BadNumber,
        );
        check(
            &|i| i.segmenter.push_str("* 動詞 maybe\n"),
            InputFile::Segmenter,
            6,
            BadKeyword,
        );
        check(
            &|i| i.segmenter.push_str("* 動詞{2} true\n"),
            InputFile::Segmenter,
            6,
            BadPattern,
        );
        check(
            &|i| i.segmenter.push_str("* 形容詞 true\n"),
            InputFile::Segmenter,
            6,
            PatternMatchesNothing,
        );
        check(
            &|i| i.boundary.push_str("MIDDLE 名詞 1\n"),
            InputFile::Boundary,
            6,
            BadKeyword,
        );
        check(
            &|i| i.boundary.push_str("PREFIX 名詞 70000\n"),
            InputFile::Boundary,
            6,
            BadNumber,
        );
        check(
            &|i| i.boundary.push_str("PREFIX 名詞,数 32000\n"),
            InputFile::Boundary,
            0,
            CostOutOfRange,
        );
        check(
            &|i| i.dictionaries[1].push_str("あ\t5\t5\t100\n"),
            InputFile::Dictionary(1),
            6,
            FieldCount,
        );
        check(
            &|i| i.dictionaries[0].push_str("あ\t5\t5\t-1\t亜\n"),
            InputFile::Dictionary(0),
            7,
            BadNumber,
        );
        check(
            &|i| i.dictionaries[0].push_str("あ\t0\t5\t1\t亜\n"),
            InputFile::Dictionary(0),
            7,
            WordUsesEdgeId,
        );
        check(
            &|i| i.filter.push_str("あ(\tい\n"),
            InputFile::Filter,
            3,
            BadPattern,
        );
        check(
            &|i| i.aux.push_str("あ\t亜\tない\t無い\t0\n"),
            InputFile::Aux,
            4,
            MissingBaseWord,
        );
        check(
            &|i| i.aux.push_str("あ\t亜\tねこ\t猫\n"),
            InputFile::Aux,
            4,
            FieldCount,
        );
        check(
            &|i| {
                if let Some(manual) = &mut i.manual {
                    manual.files[0].push_str("あ\t亜\t形容詞\n");
                }
            },
            InputFile::Manual(0),
            4,
            UnknownPartOfSpeech,
        );
        check(
            &|i| i.symbols = Some("POS\tCHAR\tReading\n記号\t€\n".to_owned()),
            InputFile::Symbols,
            2,
            FieldCount,
        );
        check(
            &|i| i.emoji = Some("# header\n\n1F525\t🔥\n".to_owned()),
            InputFile::Emoji,
            3,
            FieldCount,
        );
        check(
            &|i| {
                i.ranking = Some(RankingInputs {
                    pairs: Some("# header\n観る\tみる\t犬\tいぬ\tbefore\n".to_owned()),
                    ..RankingInputs::default()
                });
            },
            InputFile::RankingPairs,
            2,
            FieldCount,
        );
        check(
            &|i| {
                i.ranking = Some(RankingInputs {
                    pairs: Some("観る\tみる\t犬\tいぬ\tsideways\t1\n".to_owned()),
                    ..RankingInputs::default()
                });
            },
            InputFile::RankingPairs,
            1,
            BadKeyword,
        );
        check(
            &|i| {
                i.ranking = Some(RankingInputs {
                    pairs: Some("観る\tみる\t犬\tいぬ\tbefore\t4\n".to_owned()),
                    ..RankingInputs::default()
                });
            },
            InputFile::RankingPairs,
            1,
            BadNumber,
        );
        check(
            &|i| {
                i.ranking = Some(RankingInputs {
                    pairs: Some("\tみる\t犬\tいぬ\tbefore\t1\n".to_owned()),
                    ..RankingInputs::default()
                });
            },
            InputFile::RankingPairs,
            1,
            BadText,
        );
        check(
            &|i| {
                i.ranking = Some(RankingInputs {
                    preferences: Some("# header\n\n観る\tみる\t0\n".to_owned()),
                    ..RankingInputs::default()
                });
            },
            InputFile::RankingPreferences,
            3,
            BadNumber,
        );
        check(
            &|i| {
                i.ranking = Some(RankingInputs {
                    preferences: Some("観る\tみる\n".to_owned()),
                    ..RankingInputs::default()
                });
            },
            InputFile::RankingPreferences,
            1,
            FieldCount,
        );
    }

    #[test]
    fn leaving_the_manual_words_out() {
        let mut inputs = inputs();
        inputs.manual = None;
        let (parts, report) = convert(&inputs, "test").unwrap();
        assert_eq!(report.manual_added, 0);
        assert!(entry(&parts, "とり", "鳥").is_empty());
        assert_eq!(report.aux_added, 1);
    }

    #[test]
    fn fullwidth_tilde_in_readings_becomes_wave_dash_while_surfaces_stay_unchanged() {
        let mut inputs = inputs();
        // Base dictionary, aux dictionary and manual words all rewrite U+FF5E
        // in readings to U+301C, keeping surfaces as the data wrote them.
        inputs.dictionaries[0].push_str("\u{FF5E}\t9\t9\t1200\t\u{FF5E}\n");
        inputs.dictionaries[0].push_str("ま\u{FF5E}す\t5\t5\t1800\tま\u{FF5E}す\n");
        inputs
            .aux
            .push_str("で\u{FF5E}す\tで\u{FF5E}す\tねこ\t猫\t10\n");
        if let Some(manual) = &mut inputs.manual {
            manual.files[0].push_str("ね\u{FF5E}\tね\u{FF5E}\t名詞\n");
        }
        let (parts, report) = convert(&inputs, "tilde-test").unwrap();
        assert_eq!(report.readings_rewritten, 4);
        assert!(entry(&parts, "\u{FF5E}", "\u{FF5E}").is_empty());
        assert_eq!(entry(&parts, "\u{301C}", "\u{FF5E}").len(), 1);
        assert_eq!(entry(&parts, "ま\u{301C}す", "ま\u{FF5E}す").len(), 1);
        assert_eq!(entry(&parts, "で\u{301C}す", "で\u{FF5E}す").len(), 1);
        assert_eq!(entry(&parts, "ね\u{301C}", "ね\u{FF5E}").len(), 1);

        // Specials and own_rules reflect the provisional constants and rewrite rule.
        assert_eq!(parts.specials.unknown_kana.cost, UNKNOWN_KANA_COST);
        assert_eq!(
            parts.specials.unknown_kana_per_char,
            UNKNOWN_KANA_COST_PER_CHAR
        );
        assert_eq!(
            parts.specials.unknown_kana_max_chars,
            UNKNOWN_KANA_MAX_CHARS
        );
        assert_eq!(parts.specials.number.cost, NUMBER_COST);
        assert_eq!(parts.specials.literal.cost, LITERAL_COST);
        assert_eq!(parts.specials.symbol.cost, SYMBOL_COST);
        assert_eq!(parts.specials.path_cost_margin, PATH_COST_MARGIN);
        let rules = own_rules();
        assert!(rules.contains("U+FF5E in a reading is written as U+301C"));
        assert!(rules.contains(&format!(
            "cost {UNKNOWN_KANA_COST} + {UNKNOWN_KANA_COST_PER_CHAR} per character"
        )));
        assert!(rules.contains(&format!("at most {UNKNOWN_KANA_MAX_CHARS} characters")));

        // Converting a typed `~` reading (U+301C) finds the rewritten entry.
        let compiled = build(parts).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let engine = Engine::with_dictionary(dictionary);
        let reading = Reading::untyped("\u{301C}");
        let segments = engine.convert(&reading, 0..reading.len());
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].candidates[0].surface, "\u{FF5E}");
        // Reconversion reads the U+FF5E surface back to U+301C.
        assert_eq!(engine.reading_of("\u{FF5E}").as_deref(), Some("\u{301C}"));
    }

    #[test]
    fn emoji_data_filters_readings_assigns_symbol_id_and_orders_non_zwj_before_zwj() {
        let mut inputs = inputs();
        // Synthetic TSV: ZWJ entry deliberately precedes non-ZWJ for `ねこ` and
        // `ほのお` so candidate ordering proves cost separation rather than file order.
        inputs.emoji = Some(
            "# comment\n\
             \n\
             23 FE0F 20E3\t#️⃣\t# 0 ０ Cまーく ！ あ\u{FF5E} ネコ しゃーぷ\tNAME\n\
             0000\t   \tねこ\tEMPTY_SURFACE\n\
             1F408 200D 2B1B\t🐈\u{200D}⬛\t ねこ  にゃー \tZWJ_CAT\n\
             1F431\t🐱\tねこ ぁゖゝゞー\tCAT\n\
             2764 FE0F 200D 1F525\t❤\u{FE0F}\u{200D}🔥\tほのお\tZWJ_FIRE\n\
             1F525\t🔥\tほのお\tFIRE\n"
                .to_owned(),
        );
        let (parts, report) = convert(&inputs, "emoji-test").unwrap();
        assert_eq!(report.emoji_added, 7);
        assert_eq!(report.emoji_readings_skipped, 7);
        // Skipped U+FF5E emoji tokens must not inflate readings_rewritten.
        assert_eq!(report.readings_rewritten, 0);
        assert_eq!(report.entries, parts.entries.len());

        // Symbol id (9) and non-ZWJ vs ZWJ costs.
        let cat = entry(&parts, "ねこ", "🐱");
        assert_eq!(cat.len(), 1);
        assert_eq!((cat[0].left, cat[0].right, cat[0].cost), (9, 9, EMOJI_COST));
        let zwj_cat = entry(&parts, "ねこ", "🐈\u{200D}⬛");
        assert_eq!(zwj_cat.len(), 1);
        assert_eq!(
            (zwj_cat[0].left, zwj_cat[0].right, zwj_cat[0].cost),
            (9, 9, EMOJI_ZWJ_COST)
        );
        assert_eq!(entry(&parts, "ぁゖゝゞー", "🐱").len(), 1);
        assert_eq!(entry(&parts, "しゃーぷ", "#️⃣").len(), 1);
        // Non-hiragana / symbol / ASCII-mixed readings are dropped.
        for rejected in ["#", "0", "０", "Cまーく", "！", "あ\u{301C}", "ネコ"] {
            assert!(
                entry(&parts, rejected, "#️⃣").is_empty(),
                "rejected reading {rejected} must not be added"
            );
        }

        let rules = own_rules();
        assert!(rules.contains(&format!("cost {EMOJI_COST} (ZWJ {EMOJI_ZWJ_COST})")));

        let compiled = build(parts).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.verify(), Ok(()));
        let engine = Engine::with_dictionary(dictionary);

        // Normal word stays #1; exact-reading lookup offers non-ZWJ before ZWJ.
        let reading = Reading::untyped("ねこ");
        let segments = engine.convert(&reading, 0..reading.len());
        assert_eq!(segments.len(), 1);
        let surfaces: Vec<&str> = segments[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        assert_eq!(surfaces[0], "猫");
        let cat_pos = surfaces.iter().position(|&s| s == "🐱").unwrap();
        let zwj_pos = surfaces.iter().position(|&s| s == "🐈\u{200D}⬛").unwrap();
        assert!(cat_pos < zwj_pos, "{surfaces:?}");

        // Reading absent from base dictionary keeps hiragana #1, with non-ZWJ before ZWJ.
        let reading = Reading::untyped("ほのお");
        let segments = engine.convert(&reading, 0..reading.len());
        assert_eq!(segments.len(), 1);
        let surfaces: Vec<&str> = segments[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        assert_eq!(surfaces[0], "ほのお");
        let fire_pos = surfaces.iter().position(|&s| s == "🔥").unwrap();
        let zwj_fire_pos = surfaces
            .iter()
            .position(|&s| s == "❤\u{FE0F}\u{200D}🔥")
            .unwrap();
        assert!(fire_pos < zwj_fire_pos, "{surfaces:?}");

        // Sentence conversion stays intact without emoji intrusion.
        let reading = Reading::untyped("ねこがいぬをみる");
        let segments = engine.convert(&reading, 0..reading.len());
        let shown: Vec<&str> = segments
            .iter()
            .map(|s| s.candidates[0].surface.as_str())
            .collect();
        assert_eq!(shown, vec!["猫が", "犬を", "見る"]);
    }

    #[test]
    fn leaving_emoji_out_adds_no_emoji_entries() {
        let inputs = inputs();
        assert!(inputs.emoji.is_none());
        let (_, report) = convert(&inputs, "no-emoji").unwrap();
        assert_eq!(report.emoji_added, 0);
        assert_eq!(report.emoji_readings_skipped, 0);
    }

    #[test]
    fn ranking_tsvs_compile_into_v2_section_and_drive_pair_ranker() {
        let mut inputs = inputs();
        // In DICTIONARY_A: 見る costs 1500, 観る costs 1800 (gap 300).
        // Pair (観る, 犬, before, weight 1) with B=800 lifts 観る ahead of 見る for ねこがいぬをみる.
        inputs.ranking = Some(RankingInputs {
            config: RankingConfig::default(),
            pairs: Some(
                "# target_surface\ttarget_reading\tcue_surface\tcue_reading\tposition\tweight\tgroup\n\
                 観る\tみる\t犬\tいぬ\tbefore\t1\tsynthetic\n"
                    .to_owned(),
            ),
            preferences: Some(
                "# surface\treading\tweight\tnote\n\
                 猫\tねこ\t1\tsynthetic\n"
                    .to_owned(),
            ),
        });
        let (parts, report) = convert(&inputs, "ranked@test").unwrap();
        assert_eq!(report.ranking_pair_rows, 1);
        assert_eq!(report.ranking_pref_rows, 1);

        let compiled = build(parts).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.format_version(), 2);
        assert!(dictionary.has_ranking());
        assert_eq!(dictionary.verify(), Ok(()));
        let info = dictionary.ranking_info().unwrap();
        assert_eq!(info.version, 2);
        assert_eq!(info.word_count, 3);
        assert_eq!(info.pair_count, 1);
        assert_eq!(info.pos_class_count, 10);
        assert_eq!(info.config, RankingConfig::default());

        let engine = Engine::with_dictionary(dictionary);
        let reading = Reading::untyped("ねこがいぬをみる");
        let shown: Vec<String> = engine
            .convert(&reading, 0..reading.len())
            .into_iter()
            .map(|s| s.candidates[0].surface.clone())
            .collect();
        assert_eq!(shown, vec!["猫が", "犬を", "観る"]);

        let rules = own_rules_with_ranking(Some(RankingConfig::default()));
        assert!(rules.contains("soh from-mozc rules 15"));
        assert!(rules.contains("rerank_n=30, pair_bonus=800, pref_bonus=50, window=3"));
        assert!(rules.contains("morphosyntax=true"));
    }

    #[test]
    fn classify_pos_feature_covers_all_morphosyntax_and_nominal_classes() {
        assert_eq!(classify_pos_feature("BOS/EOS,*,*,*,*,*,*"), POS_OTHER);
        assert_eq!(classify_pos_feature("名詞,一般,*,*,*,*,*"), POS_NOMINAL);
        assert_eq!(classify_pos_feature("名詞,サ変接続,*,*,*,*,*"), POS_NOMINAL);
        assert_eq!(
            classify_pos_feature("名詞,形容動詞語幹,*,*,*,*,*"),
            POS_NOMINAL
        );
        assert_eq!(
            classify_pos_feature("名詞,非自立,副詞可能,*,*,*,外"),
            POS_NOMINAL
        );
        assert_eq!(classify_pos_feature("名詞,接尾,一般,*,*,*,*"), POS_OTHER);
        assert_eq!(
            classify_pos_feature("名詞,固有名詞,一般,*,*,*,*"),
            POS_PROPER_NOUN
        );
        assert_eq!(
            classify_pos_feature("名詞,数,アラビア数字,*,*,*,*"),
            POS_OTHER
        );
        assert_eq!(classify_pos_feature("接頭詞,名詞接続,*,*,*,*,*"), POS_OTHER);
        assert_eq!(
            classify_pos_feature("動詞,自立,*,*,五段・カ行イ音便,基本形,*"),
            POS_VERB
        );
        assert_eq!(
            classify_pos_feature("動詞,非自立,*,*,一段,連用形,いる"),
            POS_VERB_HOJO
        );
        for base in ["てる", "ちゃう", "じゃう", "とく", "どく", "てく"] {
            let feat = format!("動詞,非自立,*,*,一段,基本形,{base}");
            assert_eq!(
                classify_pos_feature(&feat),
                POS_VERB_HOJO_CONTRACTED,
                "{base}"
            );
        }
        for base in ["くださる", "いただく"] {
            let feat = format!("動詞,非自立,*,*,五段,連用形,{base}");
            assert_eq!(classify_pos_feature(&feat), POS_VERB_HOJO_POLITE, "{base}");
        }
        assert_eq!(
            classify_pos_feature("形容詞,自立,*,*,形容詞・イ段,基本形,*"),
            POS_ADJ
        );
        assert_eq!(
            classify_pos_feature("形容詞,自立,*,*,形容詞・イ段,ガル接続,*"),
            POS_ADJ_GARU
        );
        assert_eq!(
            classify_pos_feature("助動詞,*,*,*,特殊・ダ,連用形,だ"),
            POS_AUX
        );
        assert_eq!(
            classify_pos_feature("助詞,接続助詞,*,*,*,*,て"),
            POS_PART_CONJ
        );
        assert_eq!(
            classify_pos_feature("助詞,終助詞,*,*,*,*,よ"),
            POS_PART_FINAL
        );
        for p2 in ["格助詞", "係助詞", "副助詞"] {
            let feat = format!("助詞,{p2},*,*,*,*,*");
            assert_eq!(classify_pos_feature(&feat), POS_PART_CASE_TOPIC, "{p2}");
        }
        assert_eq!(classify_pos_feature("助詞,連体化,*,*,*,*,の"), POS_OTHER);
        assert_eq!(classify_pos_feature("記号,一般,*,*,*,*,*"), POS_SYMBOL);
    }

    #[test]
    fn ranking_tsvs_skip_uncommented_header_row_after_leading_comments() {
        let mut inputs = inputs();
        inputs.ranking = Some(RankingInputs {
            config: RankingConfig::default(),
            pairs: Some(
                "# Synthetic word pairs\n\
                 # Leading comment 2\n\
                 # Leading comment 3\n\
                 target_surface\ttarget_reading\tcue_surface\tcue_reading\tposition\tweight\tgroup\n\
                 観る\tみる\t犬\tいぬ\tbefore\t2\tsynthetic\n"
                    .to_owned(),
            ),
            preferences: Some(
                "# Synthetic word preferences\n\
                 # Leading comment 2\n\
                 # Leading comment 3\n\
                 \n\
                 surface\treading\tweight\tnote\n\
                 猫\tねこ\t1\tsynthetic\n"
                    .to_owned(),
            ),
        });
        let (parts, report) = convert(&inputs, "header@test").unwrap();
        assert_eq!(report.ranking_pair_rows, 1);
        assert_eq!(report.ranking_pref_rows, 1);
        let compiled = build(parts).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.verify(), Ok(()));
        assert_eq!(dictionary.ranking_info().unwrap().pair_count, 1);

        // A stray header row after data rows is still rejected with its line number.
        let mut bad = inputs.clone();
        if let Some(ranking) = &mut bad.ranking {
            ranking.pairs.as_mut().unwrap().push_str(
                "target_surface\ttarget_reading\tcue_surface\tcue_reading\tposition\tweight\n",
            );
        }
        assert_eq!(
            convert(&bad, "header-bad").err(),
            Some(MozcError {
                file: InputFile::RankingPairs,
                line: 6,
                kind: MozcErrorKind::BadKeyword,
            })
        );
    }

    #[test]
    fn extra_words_supports_median_and_explicit_costs_and_rejects_bad_cost() {
        let mut inp = inputs();
        let user_pos = inp.manual.as_ref().unwrap().user_pos.clone();
        inp.extra_words = Some(ManualWords {
            user_pos: user_pos.clone(),
            files: vec!["# Soh supplement test\n\
                 みたつ\t未達\t名詞\t5200\n\
                 ぬけもれ\t抜け漏れ\t名詞\n\
                 みたつ\t未達\t名詞\t5200\n"
                .to_owned()],
        });
        let (parts, report) = convert(&inp, "extra@test").unwrap();
        assert_eq!(report.extra_words_added, 2);
        assert_eq!(report.extra_words_already_present, 1);

        let compiled = build(parts).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dictionary.verify(), Ok(()));
        let view = dictionary.view();
        let key = view
            .find(soh_core::dict::IndexKind::Reading, "みたつ")
            .unwrap();
        let mut found_cost = None;
        view.for_each_entry(soh_core::dict::IndexKind::Reading, key, &mut |e| {
            if view.entry_surface(e) == "未達" {
                found_cost = Some(view.entry_class(e).unwrap().cost);
            }
        });
        assert_eq!(found_cost, Some(5200));

        // Negative explicit cost is rejected with InputFile::ExtraWords.
        let mut bad = inputs();
        bad.extra_words = Some(ManualWords {
            user_pos,
            files: vec!["みたつ\t未達\t名詞\t-1\n".to_owned()],
        });
        assert_eq!(
            convert(&bad, "extra@bad").err(),
            Some(MozcError {
                file: InputFile::ExtraWords(0),
                line: 1,
                kind: MozcErrorKind::BadNumber,
            })
        );
    }

    #[test]
    fn adnominal_to_productive_noun_prefix_normalizes_sparsity_penalty() {
        // Features in strictly sorted UTF-8 byte order (matching Mozc id.def).
        let id_def = "\
0 BOS/EOS,*,*,*,*,*,*
1 助詞,係助詞,*,*,*,*,は
2 助詞,格助詞,一般,*,*,*,が
3 名詞,サ変接続,*,*,*,*,*
4 名詞,一般,*,*,*,*,*
5 名詞,数,アラビア数字,*,*,*,*
6 名詞,非自立,副詞可能,*,*,*,日
7 接頭詞,名詞接続,*,*,*,*,各
8 接頭詞,名詞接続,*,*,*,*,非
9 記号,一般,*,*,*,*,*
10 連体詞,*,*,*,*,*,この
";
        let ids = 11usize;
        let mut matrix = vec![1000i16; ids * ids];
        // Normal noun attraction from この (10 -> 4): 343
        matrix[10 * ids + 4] = 343;
        // Particle offsets for 非 (8) vs 名詞一般 (4):
        // は (1): 4238 - 920 = +3318; が (2): 4632 - 1183 = +3449 -> avg = +3383
        matrix[ids + 4] = 920;
        matrix[ids + 8] = 4238;
        matrix[2 * ids + 4] = 1183;
        matrix[2 * ids + 8] = 4632;
        // Particle offsets for determiner prefix 各 (7): must NOT be normalized.
        matrix[ids + 7] = 3663;
        matrix[2 * ids + 7] = 4404;
        // Sparse Mozc penalties after この (10):
        matrix[10 * ids + 8] = 4781; // excessive (+1055 over 343 + 3383 = 3726)
        matrix[10 * ids + 7] = 5361; // determiner prefix — stays 5361
                                     // Competing path この -> 日 (6) -> 効率 (4):
        matrix[10 * ids + 6] = 2077;
        matrix[6 * ids + 4] = 1847;

        let mut conn_text = format!("{ids}\n");
        for c in &matrix {
            conn_text.push_str(&format!("{c}\n"));
        }
        let dict_text = "\
この\t10\t10\t0\tこの
ひこうりつてき\t8\t4\t4385\t非効率的
ひ\t6\t6\t20\t日
こうりつてき\t4\t4\t4285\t効率的
";
        let inp = Inputs {
            id_def: id_def.to_owned(),
            connection: conn_text,
            dictionaries: vec![dict_text.to_owned()],
            filter: String::new(),
            aux: String::new(),
            segmenter: "BOS/EOS *\ttrue\n* BOS/EOS\ttrue\n".to_owned(),
            boundary: String::new(),
            manual: None,
            extra_words: None,
            sudachi: None,
            symbols: None,
            emoji: None,
            ranking: None,
        };

        let (parts, report) = convert(&inp, "prefix-norm@test").unwrap();
        assert_eq!(report.adnominal_prefix_cells_normalized, 1);
        // `この -> 非` is capped at `343 + (3318 + 3449) / 2 = 3726`.
        assert_eq!(parts.connection[10 * ids + 8], 3726);
        // Determiner prefix `この -> 各` is intentionally untouched.
        assert_eq!(parts.connection[10 * ids + 7], 5361);

        let compiled = build(parts).unwrap();
        let dictionary = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let engine = Engine::with_dictionary(dictionary);

        // `この非効率的` now beats `この日効率的`, while `この日` stays intact.
        let r1 = Reading::untyped("このひこうりつてき");
        let s1: String = engine
            .convert(&r1, 0..r1.len())
            .into_iter()
            .map(|seg| seg.candidates[0].surface.clone())
            .collect();
        assert_eq!(s1, "この非効率的");

        let r2 = Reading::untyped("このひ");
        let s2: String = engine
            .convert(&r2, 0..r2.len())
            .into_iter()
            .map(|seg| seg.candidates[0].surface.clone())
            .collect();
        assert_eq!(s2, "この日");
    }

    #[test]
    fn hen_suffix_cost_offset_calibrates_only_suffix_general_hen() {
        let id_def = "\
0 BOS/EOS,*,*,*,*,*,*
1 名詞,サ変接続,*,*,*,*,*
2 名詞,一般,*,*,*,*,*
3 名詞,接尾,一般,*,*,*,*
4 名詞,数,アラビア数字,*,*,*,*
5 記号,一般,*,*,*,*,*
";
        let ids = 6usize;
        let mut conn_text = format!("{ids}\n");
        for _ in 0..(ids * ids) {
            conn_text.push_str("1000\n");
        }
        let dict_text = "\
へん\t3\t3\t2786\t編
へん\t2\t2\t5544\t編
へん\t3\t3\t4098\t片
";
        let inp = Inputs {
            id_def: id_def.to_owned(),
            connection: conn_text,
            dictionaries: vec![dict_text.to_owned()],
            filter: String::new(),
            aux: String::new(),
            segmenter: "BOS/EOS *\ttrue\n* BOS/EOS\ttrue\n".to_owned(),
            boundary: String::new(),
            manual: None,
            extra_words: None,
            sudachi: None,
            symbols: None,
            emoji: None,
            ranking: None,
        };
        let (parts, _) = convert(&inp, "hen-offset@test").unwrap();
        let cost_of = |left: u16, surf: &str| {
            parts
                .entries
                .iter()
                .find(|e| e.left == left && e.surface == surf)
                .map(|e| e.cost)
        };
        assert_eq!(cost_of(3, "編"), Some(2786 + HEN_SUFFIX_COST_OFFSET as i16));
        assert_eq!(cost_of(2, "編"), Some(5544));
        assert_eq!(cost_of(3, "片"), Some(4098));
    }

    #[test]
    fn v033_ninatte_heiki_and_fullwidth_punct_calibrations() {
        let id_def = "\
0 BOS/EOS,*,*,*,*,*,*
1 動詞,自立,*,*,五段・ワ行促音便,連用タ接続,*
2 名詞,サ変接続,*,*,*,*,*
3 名詞,一般,*,*,*,*,*
4 名詞,一般,*,*,*,*,気
5 名詞,形容動詞語幹,*,*,*,*,*
6 名詞,接尾,サ変接続,*,*,*,化
7 名詞,数,アラビア数字,*,*,*,*
8 名詞,非自立,一般,*,*,*,せい
9 名詞,非自立,副詞可能,*,*,*,外
10 接頭詞,名詞接続,*,*,*,*,再
11 記号,一般,*,*,*,*,*
12 記号,句点,*,*,*,*,!
13 記号,句点,*,*,*,*,?
14 記号,括弧閉,*,*,*,*,*
15 記号,括弧開,*,*,*,*,*
";
        let ids = 16usize;
        let mut conn_text = format!("{ids}\n");
        for _ in 0..(ids * ids) {
            conn_text.push_str("1000\n");
        }
        let dict_text = "\
になっ\t1\t1\t2600\t担っ
になっ\t1\t1\t4577\tになっ
へいき\t5\t5\t4277\t平気
へいき\t3\t3\t5097\t平気
へいき\t3\t3\t4751\t兵器
きのせい\t4\t8\t5599\t気のせい
きのせい\t4\t3\t3964\t気の所為
ほか\t9\t9\t20\t外
ほか\t3\t3\t5814\t外
そと\t3\t3\t4212\t外
さいしんか\t3\t6\t7764\t最新化
さいしんか\t10\t2\t5274\t再進化
!\t12\t12\t0\t!
?\t13\t13\t0\t?
)\t14\t14\t504\t)
(\t15\t15\t492\t(
";
        let inp = Inputs {
            id_def: id_def.to_owned(),
            connection: conn_text,
            dictionaries: vec![dict_text.to_owned()],
            filter: String::new(),
            aux: String::new(),
            segmenter: "BOS/EOS *\ttrue\n* BOS/EOS\ttrue\n".to_owned(),
            boundary: String::new(),
            manual: None,
            extra_words: None,
            sudachi: None,
            symbols: None,
            emoji: None,
            ranking: None,
        };
        let (parts, report) = convert(&inp, "v033-cal@test").unwrap();
        assert_eq!(report.fullwidth_punct_mirrored, 2);
        let cost_of = |reading: &str, left: u16, surf: &str| {
            parts
                .entries
                .iter()
                .find(|e| e.reading == reading && e.left == left && e.surface == surf)
                .map(|e| e.cost)
        };
        assert_eq!(
            cost_of("になっ", 1, "担っ"),
            Some(2600 + NINATTE_VERB_COST_OFFSET as i16)
        );
        assert_eq!(cost_of("になっ", 1, "になっ"), Some(4577));
        assert_eq!(
            cost_of("へいき", 5, "平気"),
            Some(4277 + HEIKI_NA_ADJ_COST_OFFSET as i16)
        );
        // General-noun `平気` and `兵器` remain untouched.
        assert_eq!(cost_of("へいき", 3, "平気"), Some(5097));
        assert_eq!(cost_of("へいき", 3, "兵器"), Some(4751));
        assert_eq!(
            cost_of("きのせい", 4, "気のせい"),
            Some(5599 + KINOSEI_IDIOM_COST_OFFSET as i16)
        );
        assert_eq!(cost_of("きのせい", 4, "気の所為"), Some(3964));
        assert_eq!(
            cost_of("ほか", 9, "外"),
            Some(20 + HOKA_GAI_DEPENDENT_COST_OFFSET as i16)
        );
        assert_eq!(cost_of("ほか", 3, "外"), Some(5814));
        assert_eq!(cost_of("そと", 3, "外"), Some(4212));
        assert_eq!(
            cost_of("さいしんか", 3, "最新化"),
            Some(7764 + SAISHINKA_VERBAL_NOUN_COST_OFFSET as i16)
        );
        // `再進化` remains completely untouched.
        assert_eq!(cost_of("さいしんか", 10, "再進化"), Some(5274));
        // Fullwidth closing punctuation mirrored with exact POS and cost;
        // parentheses are intentionally left unmirrored.
        assert_eq!(cost_of("！", 12, "！"), Some(0));
        assert_eq!(cost_of("？", 13, "？"), Some(0));
        assert_eq!(cost_of("）", 14, "）"), None);
        assert_eq!(cost_of("（", 15, "（"), None);
    }
}
