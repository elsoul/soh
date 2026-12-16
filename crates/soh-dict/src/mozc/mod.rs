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

mod calibrate;

use std::collections::{HashMap, HashSet};

use soh_core::dict::compile::{PartEntry, Parts};
use soh_core::dict::ranking::{
    HeteronymReadingPrior, PairPosition, RankingConfig, RankingPair, RankingParts,
    RankingPreference, MAX_WEIGHT,
};
use soh_core::dict::{Specials, WordClass};

use crate::pattern::Pattern;

use self::calibrate::{
    build_sudachi_1kanji_heteronym_priors, calibrate_sudachi_1kanji_general_noun_costs,
    classify_pos_feature, normalize_connection_and_boundary_own_rules, EntryCostCalibrationIds,
};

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

/// Cost calibration applied strictly to temporal duration noun `すうじかん -> 数時間`
/// (`名詞,一般,*,*,*,*,*`, raw Mozc cost `4963` -> `2463`, aligned with its
/// `接頭詞,数接続,数 -> 名詞,接尾,助数詞` counterpart `2308` without the `接頭詞` BOS
/// penalty) so `すうじかんきょう` converts to `数時間強` rather than `*数字環境` while
/// preserving `数時間強かかった` and `数字管理`.
const SUUJIKAN_NOUN_COST_OFFSET: i32 = -2_500;

/// Cost calibration applied strictly to bound clan-suffix `け -> 家`
/// (`名詞,接尾可能,人名,*,*,*,*`, raw Mozc cost `1368` -> `2668`, aligned with
/// its `名詞,接尾,一般` cost `2615`), compensating for `boundary.def` omitting a
/// `PREFIX` penalty on `名詞,接尾可能,人名` so standalone `け` converts to `毛`
/// while leaving standalone titles (`先生`, `選手`, `社長`) and clan suffixes
/// (`徳川家`, `源家`) intact.
const KE_CLAN_SUFFIX_COST_OFFSET: i32 = 1_300;

/// Minimum connection-cost margin above `conn(名詞,一般, next)` enforced on
/// morphosyntactically ungrammatical `接頭詞,名詞接続 -> 動詞/形容詞/助詞/助動詞`
/// transitions where Mozc's L1-regularized sparse CRF table left backoff values.
const NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET: i32 = 3_000;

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
const ADV_NOUN_FEATURE: &str = "名詞,副詞可能,*,*,*,*,*";
const KYOU_ADV_NOUN_FEATURE: &str = "名詞,副詞可能,*,*,*,*,今日";
const PERSON_SUFFIX_CAPABLE_FEATURE: &str = "名詞,接尾可能,人名,*,*,*,*";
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
         temporal noun 数時間 (すうじかん, 名詞,一般): cost offset {SUUJIKAN_NOUN_COST_OFFSET}\n\
         clan suffix 家 (け, 名詞,接尾可能,人名): cost offset +{KE_CLAN_SUFFIX_COST_OFFSET}\n\
         adnominal-to-noun-prefix connection cap: 連体詞 -> productive 接頭詞,名詞接続 capped by は/が offset over 名詞,一般\n\
         adnominal-to-sahen & mid-clause 今日 sparsity caps + きょう POS alignment: 連体詞 -> 名詞,サ変接続 capped by BOS offset; 名詞,数(漢数字 place-value min)/一般/副詞可能/助数詞 -> 今日 gently capped (+0/+500/+700/+1450 over BOS offset) preserving 半分強/1時間強; hiragana きょう aligned to 名詞,副詞可能,今日 preserving BOS energy; 接頭詞,名詞接続 -> non-nominal floor +{NOUN_PREFIX_NON_NOMINAL_CONN_FLOOR_OFFSET} (excluding お/ご/御/超 -> 動詞/形容詞); 接頭詞,数接続 -> 漢数字 place-value cap; 接頭詞,名詞接続,第 outgoing floor from 接頭詞,数接続; 人名 -> サ変・スル floor +4500 over 名詞,一般\n\
         sudachi: collision-safe non-redundant OOV, kana-only brand & energy-guarded Tier-3 secondary homophones/readings/proper compounds + 1-kanji wago/unambiguous-primary-preserving standalone reading-prior table + compound-contaminated 1-kanji nominal secondary/affix unigram calibration (68% <=3400 / affix-or-disabled <=4600) + lexicalized 1-kanji bound-suffix BOS floor 6500 (Tier-1 7800..12000, Tier-2 +250, Tier-3 +1100/+1000/+1500)\n\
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
    pub single_kanji_standalone: HashMap<(char, String), i32>,
    pub single_kanji_any: HashMap<(char, String), i32>,
    pub lead_kanji_stats: crate::sudachi::SudachiLeadKanjiStats,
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
    pub heteronym_priors: usize,
    pub sudachi_1kanji_general_nouns_calibrated: usize,
    pub entries: usize,
    pub segmenter_rules: usize,
    pub prefix_rules: usize,
    pub suffix_rules: usize,
    pub boundary_cells: usize,
    pub counter_cells_joined: usize,
    pub adnominal_prefix_cells_normalized: usize,
    pub sparsity_connection_cells_normalized: usize,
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

/// Converts the upstream texts into the parts of a dictionary.
#[cfg_attr(not(test), allow(dead_code))]
pub fn convert(inputs: &Inputs, label: &str) -> Result<(Parts, Report), MozcError> {
    let (parts, _priors, report) = convert_with_priors(inputs, label)?;
    Ok((parts, report))
}

/// Converts the upstream texts into dictionary [`Parts`] plus optional 1-kanji
/// standalone reading-prior deltas derived from `SudachiDict`.
pub fn convert_with_priors(
    inputs: &Inputs,
    label: &str,
) -> Result<(Parts, Vec<HeteronymReadingPrior>, Report), MozcError> {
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

    normalize_connection_and_boundary_own_rules(
        &features,
        &id_of,
        ids,
        number_id,
        unknown_id,
        &mut connection,
        &mut boundary,
        &mut report,
    );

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

    let cost_cal_ids = EntryCostCalibrationIds::resolve(&id_of, &connection);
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
            let (left, right, cost) =
                cost_cal_ids.calibrate_entry(reading, surface, left, right, cost);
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

    let heteronym_priors = build_sudachi_1kanji_heteronym_priors(
        inputs.sudachi.as_ref(),
        &entries,
        &features,
        &mut report,
    );
    calibrate_sudachi_1kanji_general_noun_costs(
        inputs.sudachi.as_ref(),
        id_of.get(GENERAL_NOUN_FEATURE).copied(),
        &mut entries,
        &mut connection,
        &features,
        &mut report,
    );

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
    Ok((parts, heteronym_priors, report))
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
mod tests;
