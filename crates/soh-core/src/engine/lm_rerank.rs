//! Whole-sentence language-model reranking, Bayesian same-POS heteronym reading
//! priors, unpunctuated clause-final virtual-period disambiguation, and
//! zero-cost first-order top-K segment recombination.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::candidate::{SentencePath, SentenceReranker, Word};
use crate::dict::{IndexKind, View};

use super::{LM_CTX_RERANK_ALPHA, LM_RERANK_ALPHA, LM_RERANK_BUDGET_MS, LM_RERANK_TOP_K};

/// Natural-log cost scale of Mozc/Soh dictionary unigram costs (`-500 * ln(p)`).
pub(super) const MOZC_COST_SCALE: f64 = 500.0;

/// Conservative LM interpolation weight (`alpha`) for single-segment (`1`-bunsetsu)
/// conversions whose entire `left_context` is an unanchored pure-hiragana discourse
/// filler/hedge (zero kanji/katakana/alphanumerics and no trailing case/adnominal
/// bridge particle, e.g. `"ちょ、なんか"`, `"なんか"`, `"あの、なんか"`).
/// Prevents unterminated bare-prefix noise from flipping close-cost primary
/// lexical nouns while still allowing strong multi-nat semantic shifts.
pub(super) const LM_WEAK_FILLER_SINGLE_SEG_ALPHA: f64 = 200.0;

/// True when `ctx` carries no lexical content-script anchor (zero kanji, zero
/// katakana, zero ASCII/fullwidth alphanumerics) and does not end with a
/// grammatical case or adnominal bridge particle (`の`, `を`, `に`, `へ`, `で`,
/// `と`, `が`, `から`, `まで`, `より`).
#[inline]
pub(super) fn is_weak_kana_filler_only_context(ctx: &str) -> bool {
    let trimmed = ctx.trim();
    if trimmed.is_empty() {
        return false;
    }
    if contains_kanji(trimmed)
        || trimmed.chars().any(|c| {
            crate::text::is_katakana(c)
                || matches!(c, '\u{FF66}'..='\u{FF9F}')
                || c.is_ascii_alphanumeric()
                || matches!(c, '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
        })
    {
        return false;
    }
    ![
        "から", "まで", "より", "の", "を", "に", "へ", "で", "と", "が",
    ]
    .iter()
    .any(|p| trimmed.ends_with(p))
}

/// Length- and context-calibrated LM interpolation weight (`alpha`):
/// - `1`-segment inputs conditioned solely on an unanchored pure-hiragana
///   discourse filler/hedge damp to [`LM_WEAK_FILLER_SINGLE_SEG_ALPHA`] (`200.0`).
/// - `1–2` segment phrases otherwise preserve conservative `280.0` (`no_ctx`) /
///   `350.0` (`ctx`) so short queries with minimal conditioning never hallucinate
///   rare unigrams.
/// - `3` segment clauses scale to `340.0` / `400.0`, and `4+` segment multi-clause
///   sentences scale to `400.0` / `450.0` (approaching [`MOZC_COST_SCALE`] = `500.0`)
///   so strong multi-clause causal semantic evidence is not drowned out by static
///   context-free Mozc unigram penalties.
#[inline]
pub(super) fn effective_lm_alpha(left_context: Option<&str>, base_segments: usize) -> f64 {
    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let has_ctx = active_ctx.is_some();
    if base_segments >= 4 {
        if has_ctx {
            450.0
        } else {
            400.0
        }
    } else if base_segments == 3 {
        if has_ctx {
            400.0
        } else {
            340.0
        }
    } else if let Some(ctx) = active_ctx {
        if base_segments <= 1 && is_weak_kana_filler_only_context(ctx) {
            LM_WEAK_FILLER_SINGLE_SEG_ALPHA
        } else {
            LM_CTX_RERANK_ALPHA
        }
    } else {
        LM_RERANK_ALPHA
    }
}

/// True when `w0` is a `>= 2`-character kanji-initial word whose first kanji
/// `c1` has a primary standalone nominal reading in `view` at least `500` Mozc
/// cost units (`1.0` nat) cheaper than any standalone nominal reading of `c1`
/// matching the reading prefix of `w0` (e.g. `体` in `体液[たいえき]`, whose
/// primary standalone reading is `からだ`, unlike `気` in `気道[きどう]`, whose
/// primary standalone reading is `き`).
fn is_leading_kanji_heteronym_mismatch(view: View<'_>, w0: &Word) -> bool {
    let mut chars = w0.surface.chars();
    let Some(c1) = chars.next() else {
        return false;
    };
    let Some(c2) = chars.next() else {
        return false;
    };
    if !is_kanji_char(c1) || !is_kanji_char(c2) {
        return false;
    }
    let mut c1_buf = [0u8; 4];
    let c1_str = c1.encode_utf8(&mut c1_buf);
    let Some(surface_key) = view.find(IndexKind::Surface, c1_str) else {
        return false;
    };
    let Some(ranking) = view.ranking() else {
        return false;
    };
    let specials = view.specials();
    let bos_right = specials.bos_right;
    let eos_left = specials.eos_left;
    let mut best_energy: Option<i64> = None;
    let mut prefix_energy: Option<i64> = None;
    view.for_each_entry(IndexKind::Surface, surface_key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        if ranking.pos_class(class.left) != crate::dict::ranking::POS_NOMINAL {
            return;
        }
        let energy = i64::from(view.connection(bos_right, class.left))
            .saturating_add(i64::from(class.cost))
            .saturating_add(i64::from(view.connection(class.right, eos_left)));
        best_energy = Some(best_energy.map_or(energy, |b| b.min(energy)));
        let r = view.entry_reading(entry);
        if !r.is_empty() && w0.reading.starts_with(r) {
            prefix_energy = Some(prefix_energy.map_or(energy, |p| p.min(energy)));
        }
    });
    let Some(best) = best_energy else {
        return false;
    };
    prefix_energy.is_none_or(|pe| pe.saturating_sub(best) >= 500)
}

/// Neutralizes sentence-initial SentencePiece dummy-prefix (`"▁"`) subword-hijack
/// asymmetry on context-free (`left_context == None` / whitespace-only) batches.
///
/// Triggers when a batch contains both a bare-`"▁"` candidate (`piece_chars == 0`,
/// e.g. `"▁" + "退役"`) and a `1`-kanji subword dummy-prefix hijack (`piece_chars == 1`
/// inside a `>= 2`-kanji word whose leading kanji's primary standalone reading
/// differs from the compound's reading prefix, e.g. `"▁体[からだ]" + "液"`),
/// while preserving whole-word `"▁{W}"` entries (`"▁起動"`) and primary-reading
/// prefixes (`"▁気" + "道"`).
pub(super) fn has_bos_subword_dummy_prefix_hijack<'a>(
    items: impl IntoIterator<Item = (&'a str, bool)>,
    reranker: &dyn SentenceReranker,
) -> bool {
    let mut saw_bare = false;
    let mut saw_subword_hijack = false;
    let mut checked: Vec<(&str, bool)> = Vec::with_capacity(12);
    for (s, eligible_hijack) in items {
        let head = match s.char_indices().nth(32) {
            Some((b, _)) => &s[..b],
            None => s,
        };
        if checked.contains(&(head, eligible_hijack)) {
            continue;
        }
        checked.push((head, eligible_hijack));
        let Some(piece_chars) = reranker.bos_dummy_prefix_content_chars(head) else {
            return false;
        };
        if piece_chars >= 2 && head.chars().take(2).all(is_kanji_char) {
            return false;
        }
        if piece_chars == 0 {
            saw_bare = true;
        } else if piece_chars == 1 && eligible_hijack {
            saw_subword_hijack = true;
        }
    }
    saw_bare && saw_subword_hijack
}

/// Surface-only counterpart of [`has_bos_subword_dummy_prefix_hijack`] for 2-way
/// Stage-5/7 override sanity checks (`veto.rs`), treating `piece_chars == 1` at
/// the start of a `>= 2`-kanji compound prefix as an eligible hijack contender.
pub(super) fn effective_scoring_left_context<'a>(
    left_context: Option<&'a str>,
    surfaces: &[&str],
    reranker: &dyn SentenceReranker,
) -> Option<&'a str> {
    if left_context.is_some_and(|c| !c.trim().is_empty()) {
        return left_context;
    }
    let items = surfaces.iter().map(|&s| {
        let two_kanji = s.chars().take(2).filter(|&c| is_kanji_char(c)).count() == 2;
        (s, two_kanji)
    });
    if has_bos_subword_dummy_prefix_hijack(items, reranker) {
        Some("。")
    } else {
        left_context
    }
}

/// Damping weight on the Bayesian same-POS reading-given-surface prior
/// `log P(reading | surface, left, right)` added to surface-only LM log-scores.
/// Half-damped (`0.5`) cancels false heteronym inflation (e.g. `けがし -> 汚し`
/// boosted by `よごし` on `これけがしそう`) while preserving genuine literary
/// context wins (`名誉を汚しそう`) and avoiding CRF feature over-sharpening.
pub(super) const LM_HETERONYM_PRIOR_GAMMA: f64 = 0.5;

/// Minimum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// clause-final kanji noun (e.g. `使用` +1,791, `仕様` +1,393, `思想` +1,918,
/// `以降` +2,398) that strongly dislikes terminating a Japanese sentence before
/// `。` despite Mozc's query-biased cheap `EOS` transition (`300`).
const UNPUNCTUATED_NOUN_PERIOD_GAP_MIN: i64 = 1_300;

/// Maximum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// finite hiragana predicate/auxiliary ending (e.g. `ます` -108, `です` +30,
/// `た` +437, `う` in `しよう`/`行こう` +589, `ない` +839, `そう` +907)
/// that cleanly terminates a Japanese clause while excluding incomplete
/// particles (`に` +2,648, `は` +3,379, `を` +3,409, `の` +12,828).
/// Maximum candidates admitted into the diverse prefix-tree-budgeted LM shortlist:
/// `13` on 1–2 segment phrases, `24` on 3–4 segment clauses, `32` on 5+ segment
/// clauses with `eff_chars <= 20`, and `40` on 5+ segment paragraphs with `eff_chars > 20`.
const MAX_DIVERSE_SHORTLIST_K_PARAGRAPH: usize = 40;
const MAX_DIVERSE_SHORTLIST_K_LONG: usize = 32;
const MAX_DIVERSE_SHORTLIST_K: usize = 24;
const MAX_DIVERSE_SHORTLIST_K_SHORT: usize = 13;

/// Base character budget floor for extra causal prefix-tree candidates beyond
/// [`LM_RERANK_TOP_K`] (scales proportionally with `base_char_len * max_k` on
/// long sentences so 50–120 char inputs are never choked back to `K = 8`).
const MAX_SHORTLIST_TREE_CHARS: usize = 720;

/// Static dictionary cost gap knees above which primary-reading non-fragmenting
/// lexical alternatives taper excess Mozc unigram rarity, offsetting unigram
/// double-counting between Mozc (`-500 ln P(w)`) and `Soh-LM`.
/// Short 1–2 segment inputs retain a higher static knee (`750`) because a
/// short context-free phrase provides limited intra-sentence conditioning,
/// whereas 3–4 and 5+ segment sentences provide full multi-clause syntactic context.
const STATIC_RARITY_TAPER_KNEE_SHORT: i64 = 750;
const STATIC_RARITY_TAPER_NUM_SHORT: i64 = 60;
const STATIC_RARITY_TAPER_KNEE_MULTI_CLAUSE: i64 = 450;
const STATIC_RARITY_TAPER_NUM_MULTI_CLAUSE: i64 = 52;
const STATIC_RARITY_TAPER_KNEE_SYN_DECOMP: i64 = 80;
const STATIC_RARITY_TAPER_NUM_SYN_DECOMP: i64 = 22;
const STATIC_RARITY_TAPER_KNEE_CTX: i64 = 650;
const STATIC_RARITY_TAPER_NUM_CTX: i64 = 50;
const STATIC_RARITY_TAPER_TAIL_KNEE: i64 = 1_400;
const STATIC_RARITY_TAPER_TAIL_NUM: i64 = 22;
const STATIC_RARITY_TAPER_DEN: i64 = 100;

/// Minimum net cost improvement (`net_delta <= -RECOMB_MIN_EDIT_GAIN`, ~0.51–0.64 nats)
/// required for an individual single-span edit to participate in unverified
/// multi-span first-order recombination, preventing marginal tie noise from
/// piggybacking onto clean single-edit winners.
const DIVERSE_PASS1_MAX_COST_GAP: i64 = 5_000;
const DIVERSE_EXTRA_SLOT_MAX_COST_GAP: i64 = 5_200;
const RECOMB_MIN_EDIT_GAIN: i64 = 75;

const UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX: i64 = 1_000;

pub(super) enum LmRerankOutcome {
    Skipped,
    TimedOut,
    Scored {
        scores: Vec<Option<f64>>,
        virtual_period: Option<u16>,
        bos_period_anchor: bool,
    },
}

pub(super) struct FactorizedOverride {
    pub(super) base_path_idx: usize,
    pub(super) replacements: Vec<(usize, String)>,
}

/// Exact production shortlist candidate metadata exposed for offline
/// decoder-matched distillation mining (`mine-nbest --v040-shortlist`).
#[derive(Clone, Debug, PartialEq)]
pub struct InspectedShortlistCandidate {
    /// Emitted candidate surface (without virtual period).
    pub surface: String,
    /// Exact surface passed to [`SentenceReranker`] (includes trailing `。`
    /// when unpunctuated clause-final virtual-period disambiguation fires).
    pub scoring_surface: String,
    /// Raw lattice Viterbi cost before `PairRanker` adjustments.
    pub lattice_cost: i64,
    /// `PairRanker` whole-sentence base cost before virtual-period / taper.
    pub raw_base_cost: i64,
    /// Effective base cost entering LM combination (after virtual-period gap
    /// shift and single-span static rarity tapering).
    pub effective_base_cost: i64,
    /// Scaled Bayesian same-POS heteronym reading-prior offset
    /// (`LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior <= 0.0`)
    /// added directly to the LM log-likelihood score in production.
    pub prior_offset: f64,
    /// True when this candidate splits a lexicalized base kana word into a
    /// secondary kanji heteronym (clamped to `<= base_adjusted` in production).
    pub splits_kana_heteronym: bool,
    /// `Some(((byte_start, byte_end), alt_surface))` when this candidate is a
    /// single-span edit relative to `candidates[0]`.
    pub single_span_edit: Option<((usize, usize), String)>,
}

/// Exact production LM shortlist snapshot for one `(reading, left_context)` input.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectedShortlist {
    /// Normalized `lm_left_context` (`<= MAX_LM_LEFT_CONTEXT_CHARS`, empty if none).
    pub lm_left_context: String,
    /// Exact reading string passed to [`SentenceReranker::score_candidates_with_reading`].
    pub scoring_reading: String,
    /// Active production interpolation scale (`LM_RERANK_ALPHA` or `LM_CTX_RERANK_ALPHA`).
    pub alpha: f64,
    /// True when unpunctuated clause-final virtual-period disambiguation fired.
    pub virtual_period: bool,
    /// Ordered shortlist candidates (`K <= MAX_DIVERSE_SHORTLIST_K`, index 0 is `P_0`).
    pub candidates: Vec<InspectedShortlistCandidate>,
}

pub(super) fn contains_kanji(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{3400}'..='\u{4DBF}'
                | '\u{4E00}'..='\u{9FFF}'
                | '\u{F900}'..='\u{FAFF}'
                | '\u{20000}'..='\u{2FA1F}'
                | '々'
        )
    })
}

pub(super) fn is_kanji_char(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

pub(super) fn is_hiragana_char(ch: char) -> bool {
    matches!(ch, '\u{3041}'..='\u{3096}' | 'ー')
}

pub(super) fn is_sentence_closing_punct(ch: char) -> bool {
    matches!(
        ch,
        '。' | '、'
            | '！'
            | '？'
            | '．'
            | '，'
            | '.'
            | ','
            | '!'
            | '?'
            | '…'
            | '」'
            | '』'
            | '）'
            | ')'
            | '】'
            | ']'
    )
}

/// Computes the relative reading log-odds
/// `log(P(w.reading | w.surface) / max_{r'} P(r' | w.surface)) <= 0`
/// for a single kanji dictionary word `word`.
///
/// For standalone common nominals (`POS_NOMINAL`) and single-kanji proper nouns
/// (`POS_PROPER_NOUN` with `surface.chars().count() == 1`, e.g. nanori `たすく -> 佐/右/将`),
/// compares the gauge-invariant boundary-folded CRF unigram energy
/// `conn(BOS, l) + cost + conn(r, EOS)` across all `POS_NOMINAL` (and, for 1-kanji
/// surfaces, `POS_PROPER_NOUN`) entries sharing `word.surface` so fine-grained
/// Mozc subcategories cannot hide secondary readings (e.g. `ほか -> 外`,
/// `ぴんふ -> 平和`, `ひとごと -> 人事`, `たすく -> 佐`), while keeping multi-kanji
/// proper nouns (`神戸`, `大和`), bound affixes (`接尾`/`接頭詞`), and
/// cross-conjugation verb stems isolated.
pub(super) fn word_heteronym_log_reading_prior(view: View<'_>, word: &Word) -> f64 {
    if !word.from_dictionary || word.surface == word.reading || !contains_kanji(&word.surface) {
        return 0.0;
    }
    let Some(surface_key) = view.find(IndexKind::Surface, &word.surface) else {
        return 0.0;
    };
    let specials = view.specials();
    let bos_right = specials.bos_right;
    let eos_left = specials.eos_left;
    let ranking = view.ranking();
    let is_single_char = word.surface.chars().count() == 1;
    let word_pos = ranking.as_ref().map(|r| r.pos_class(word.left));
    let word_is_nominal = word_pos == Some(crate::dict::ranking::POS_NOMINAL);
    let word_is_1char_proper =
        is_single_char && word_pos == Some(crate::dict::ranking::POS_PROPER_NOUN);

    let mut min_energy: Option<i64> = None;
    let mut target_energy: Option<i64> = None;
    view.for_each_entry(IndexKind::Surface, surface_key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        let same_pos = class.left == word.left && class.right == word.right;
        let entry_pos = ranking.as_ref().map(|r| r.pos_class(class.left));
        let both_nominal = (word_is_nominal
            && entry_pos == Some(crate::dict::ranking::POS_NOMINAL))
            || (word_is_1char_proper
                && matches!(
                    entry_pos,
                    Some(crate::dict::ranking::POS_NOMINAL | crate::dict::ranking::POS_PROPER_NOUN)
                ));
        if !same_pos && !both_nominal {
            return;
        }
        let energy = if both_nominal {
            i64::from(view.connection(bos_right, class.left))
                .saturating_add(i64::from(class.cost))
                .saturating_add(i64::from(view.connection(class.right, eos_left)))
        } else {
            i64::from(class.cost)
        };
        min_energy = Some(min_energy.map_or(energy, |m| m.min(energy)));
        if view.entry_reading(entry) == word.reading {
            target_energy = Some(target_energy.map_or(energy, |t| t.min(energy)));
        }
    });
    let Some(min_energy) = min_energy else {
        return 0.0;
    };
    let fallback_energy = if word_is_nominal || word_is_1char_proper {
        i64::from(view.connection(bos_right, word.left))
            .saturating_add(i64::from(word.cost))
            .saturating_add(i64::from(view.connection(word.right, eos_left)))
    } else {
        i64::from(word.cost)
    };
    let target_energy = target_energy.unwrap_or(fallback_energy);
    let delta = target_energy.saturating_sub(min_energy);
    if delta > 0 {
        -(delta as f64) / MOZC_COST_SCALE
    } else {
        0.0
    }
}

/// Computes the same-POS relative reading log-odds for a single-segment
/// `(reading, surface)` dictionary entry chosen under `(left_ctx, right_ctx)`.
/// Used by Stage 7 per-segment LM sanity checks when an override fell outside
/// the top-N lattice paths.
pub(super) fn surface_heteronym_log_reading_prior(
    view: View<'_>,
    reading: &str,
    surface: &str,
    left_ctx: Option<u16>,
    right_ctx: Option<u16>,
) -> f64 {
    if surface == reading || !contains_kanji(surface) {
        return 0.0;
    }
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return 0.0;
    };
    let mut best: Option<(i64, u16, u16, i32)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if view.entry_surface(entry) != surface {
            return;
        }
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        let lc = left_ctx.map_or(0, |l| i64::from(view.connection(l, class.left)));
        let rc = right_ctx.map_or(0, |r| i64::from(view.connection(class.right, r)));
        let total = lc.saturating_add(i64::from(class.cost)).saturating_add(rc);
        if best.is_none_or(|(prev_total, _, _, _)| total < prev_total) {
            best = Some((total, class.left, class.right, class.cost));
        }
    });
    let Some((_, left, right, cost)) = best else {
        return 0.0;
    };
    word_heteronym_log_reading_prior(
        view,
        &Word {
            reading: reading.to_owned(),
            surface: surface.to_owned(),
            left,
            right,
            cost,
            from_dictionary: true,
        },
    )
}

/// Computes the same-POS relative reading log-odds
/// `sum_w log(P(w.reading | w.surface, l, r) / max_{r'} P(r' | w.surface, l, r)) <= 0`
/// over all kanji dictionary words in `path`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn heteronym_log_reading_prior(view: View<'_>, path: &SentencePath) -> f64 {
    path.words
        .iter()
        .map(|word| word_heteronym_log_reading_prior(view, word))
        .sum()
}

type WordPriorBucketEntry = (Box<str>, Box<str>, u16, u16, i32, f64);

/// Conversion-scoped memoization cache for [`word_heteronym_log_reading_prior`].
///
/// Candidate paths within a conversion share 85–95% of their kanji dictionary
/// words; memoizing `(reading, surface, left, right, cost)` avoids repeated
/// 1.38M-entry `IndexKind::Surface` scans with zero heap allocation on hits
/// and exact `0.0`-ULP parity with [`heteronym_log_reading_prior`].
#[derive(Default)]
pub(super) struct WordPriorCache {
    buckets: HashMap<u64, Vec<WordPriorBucketEntry>>,
}

impl WordPriorCache {
    #[inline]
    pub(super) fn word_prior(&mut self, view: View<'_>, word: &Word) -> f64 {
        if !word.from_dictionary || word.surface == word.reading || !contains_kanji(&word.surface) {
            return 0.0;
        }
        let mut hasher = DefaultHasher::new();
        word.reading.hash(&mut hasher);
        word.surface.hash(&mut hasher);
        word.left.hash(&mut hasher);
        word.right.hash(&mut hasher);
        word.cost.hash(&mut hasher);
        let h = hasher.finish();
        if let Some(bucket) = self.buckets.get(&h) {
            if let Some(&(_, _, _, _, _, val)) = bucket.iter().find(|(r, s, l, ri, c, _)| {
                **r == word.reading
                    && **s == word.surface
                    && *l == word.left
                    && *ri == word.right
                    && *c == word.cost
            }) {
                return val;
            }
        }
        let val = word_heteronym_log_reading_prior(view, word);
        self.buckets.entry(h).or_default().push((
            word.reading.clone().into_boxed_str(),
            word.surface.clone().into_boxed_str(),
            word.left,
            word.right,
            word.cost,
            val,
        ));
        val
    }

    #[inline]
    pub(super) fn path_prior(&mut self, view: View<'_>, path: &SentencePath) -> f64 {
        path.words.iter().map(|w| self.word_prior(view, w)).sum()
    }
}

/// Precomputed reference-path metrics (`P_0`, `probe_center`, or `anchor`)
/// shared across Pass-1 shortlist selection & reranking, [`build_inspected_shortlist`],
/// and Pass-2/Pass-3 beam refinement.
pub(super) struct TaperRefPath<'a> {
    pub(super) path: &'a SentencePath,
    pub(super) reading: String,
    pub(super) words: Vec<(ReadingSpan, &'a str, &'a str)>,
    pub(super) prior: f64,
    pub(super) non_dict_words: usize,
    pub(super) kanji_words: usize,
}

impl<'a> TaperRefPath<'a> {
    pub(super) fn new(
        view: View<'_>,
        path: &'a SentencePath,
        prior_cache: &mut WordPriorCache,
    ) -> Self {
        let mut words = Vec::with_capacity(path.words.len());
        let mut reading = String::new();
        let mut pos = 0usize;
        let mut prior = 0.0f64;
        let mut non_dict_words = 0usize;
        let mut kanji_words = 0usize;
        for w in &path.words {
            let st = pos;
            pos += w.reading.len();
            reading.push_str(&w.reading);
            words.push(((st, pos), w.reading.as_str(), w.surface.as_str()));
            prior += prior_cache.word_prior(view, w);
            if !w.from_dictionary {
                non_dict_words += 1;
            }
            if contains_kanji(&w.surface) {
                kanji_words += 1;
            }
        }
        Self {
            path,
            reading,
            words,
            prior,
            non_dict_words,
            kanji_words,
        }
    }
}

/// Candidate-side parameters passed to [`compute_tapered_effective_base_cost`].
pub(super) struct TaperCandInput<'a> {
    pub(super) path: &'a SentencePath,
    pub(super) eff_cost: i64,
    pub(super) prior: f64,
    pub(super) edits: &'a [(ReadingSpan, String)],
    pub(super) splits_clamped: bool,
}

/// True when `cand` splits a multi-character lexicalized kana dictionary word
/// from `base` (e.g. `こんにちは`) across multiple words containing a
/// secondary-reading kanji heteronym (e.g. `今日(こんにち) + は`).
pub(super) fn splits_kana_word_into_secondary_heteronym(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    let mut b_pos = 0usize;
    for bw in &base.words {
        let b_start = b_pos;
        let b_end = b_pos + bw.reading.len();
        b_pos = b_end;
        if !bw.from_dictionary || bw.surface != bw.reading || bw.reading.chars().count() < 2 {
            continue;
        }
        let mut c_pos = 0usize;
        let mut exact_single = false;
        let mut has_secondary_heteronym = false;
        for cw in &cand.words {
            let c_start = c_pos;
            let c_end = c_pos + cw.reading.len();
            c_pos = c_end;
            if c_start == b_start && c_end == b_end {
                exact_single = true;
                break;
            }
            if c_end > b_start
                && c_start < b_end
                && word_heteronym_log_reading_prior(view, cw) < -0.5
            {
                has_secondary_heteronym = true;
            }
        }
        if !exact_single && has_secondary_heteronym {
            return true;
        }
    }
    false
}

/// True when `cand` splits an exact single-token `>= 4`-mora kana/mixed-kana
/// proper noun (`POS_PROPER_NOUN`, e.g. `さかなクン`, `ドラえもん`,
/// `きかんしゃトーマス`) from `base` into two or more fragments introducing
/// kanji (`魚 + くん`). Excludes Mozc entries ending with a trailing particle
/// (`アメリカや`, `ジョンは`) or `-づくり` (`カラダづくり`).
fn splits_proper_kana_entity_into_kanji(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    let Some(ranking) = view.ranking() else {
        return false;
    };
    let mut b_pos = 0usize;
    for bw in &base.words {
        let b_start = b_pos;
        let b_end = b_pos + bw.reading.len();
        b_pos = b_end;
        if !bw.from_dictionary
            || bw.left != bw.right
            || ranking.pos_class(bw.left) != crate::dict::ranking::POS_PROPER_NOUN
            || bw.reading.chars().count() < 4
            || bw.surface == bw.reading
            || contains_kanji(&bw.surface)
            || bw.surface.ends_with("づくり")
            || bw.surface.chars().next_back().is_some_and(|ch| {
                matches!(
                    ch,
                    'は' | 'が' | 'を' | 'に' | 'へ' | 'で' | 'と' | 'も' | 'の' | 'や' | 'か'
                )
            })
        {
            continue;
        }
        let mut c_pos = 0usize;
        let mut exact_single = false;
        let mut introduces_kanji = false;
        for cw in &cand.words {
            let c_start = c_pos;
            let c_end = c_pos + cw.reading.len();
            c_pos = c_end;
            if c_start == b_start && c_end == b_end {
                exact_single = true;
                break;
            }
            if c_end > b_start && c_start < b_end && contains_kanji(&cw.surface) {
                introduces_kanji = true;
            }
        }
        if !exact_single && introduces_kanji {
            return true;
        }
    }
    false
}

/// True when `base` ends with an unfinished clause-final compound particle
/// stem (`...につい` from `について`, or `...におい` from `において`) and `cand`
/// flips the trailing stem into a non-verb kanji noun (`...に対`, which aliases
/// the high-frequency heteronym prefix `...に対し(たいし)` in surface-only LMs).
fn flips_truncated_compound_particle_to_noun(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    if base.words.len() < 2 {
        return false;
    }
    let Some(base_last) = base.words.last() else {
        return false;
    };
    if !base_last.from_dictionary || base_last.surface != base_last.reading {
        return false;
    }
    let stem_reading = if base_last.reading == "につい" {
        "つい"
    } else if matches!(base_last.reading.as_str(), "つい" | "おい") {
        let prev = &base.words[base.words.len() - 2];
        if prev.reading == "に" && prev.surface == "に" {
            base_last.reading.as_str()
        } else {
            return false;
        }
    } else {
        return false;
    };
    let Some(cand_last) = cand.words.last() else {
        return false;
    };
    if cand_last.reading != stem_reading || !contains_kanji(&cand_last.surface) {
        return false;
    }
    let is_verb = view
        .ranking()
        .is_some_and(|r| r.pos_class(cand_last.left) == crate::dict::ranking::POS_VERB);
    !is_verb
}

/// Minimum `conn(r, 。) - conn(r, EOS)` gap identifying a relational/adverbial
/// nominal (`名詞,副詞可能`, e.g. `以降` +2,200, `以前` +2,200, `火曜` +2,200)
/// that cannot stand alone as a 1-word punctuated sentence `[BOS] X。`, while
/// staying strictly above substantive common/sahen/person nouns (`名詞,一般`
/// +1,902, `名詞,サ変接続` +1,834, `人名` +1,437).
const STANDALONE_RELATIONAL_NOUN_PERIOD_GAP_MIN: i64 = 2_100;

/// True when `base` (`P_0`) is a sentence-initial single-bunsetsu verb/adjective
/// predicate closed by `。` (`行こう。`, `通う。`, `よい。`) and `cand` collapses
/// the entire utterance into a bare relational/adverbial noun + `。` (`以降。`),
/// preventing 1-token vs 2-token subword length bias from turning a grammatical
/// standalone sentence into a dangling temporal fragment while preserving
/// unfinished left-clause continuations (`"2025年" + "いこう。" -> "2025年以降。"`).
fn flips_standalone_predicate_sentence_to_relational_noun(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    if super::veto::current_clause_left_context(left_context).is_some() {
        return false;
    }
    if base.words.len() < 2
        || cand.words.len() != 2
        || base
            .segments
            .first()
            .is_none_or(|seg| seg.end + 1 != base.words.len())
    {
        return false;
    }
    let (Some(base_first), Some(base_last), Some(cand_last)) =
        (base.words.first(), base.words.last(), cand.words.last())
    else {
        return false;
    };
    if base_last.surface != "。" || cand_last.surface != "。" {
        return false;
    }
    let base_pre = &base.words[base.words.len() - 2];
    let cand_word = &cand.words[0];
    if !base_first.from_dictionary || !base_pre.from_dictionary || !cand_word.from_dictionary {
        return false;
    }
    let Some(ranking) = view.ranking() else {
        return false;
    };
    let first_is_predicate = matches!(
        ranking.pos_class(base_first.left),
        crate::dict::ranking::POS_VERB | crate::dict::ranking::POS_ADJ
    );
    if !first_is_predicate || ranking.pos_class(cand_word.left) != crate::dict::ranking::POS_NOMINAL
    {
        return false;
    }
    let Some(period_left) = lookup_period_left_id(view) else {
        return false;
    };
    period_vs_eos_gap(view, base_pre.right, period_left) <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
        && period_vs_eos_gap(view, cand_word.right, period_left)
            >= STANDALONE_RELATIONAL_NOUN_PERIOD_GAP_MIN
}

/// True when `base` keeps colloquial hiragana `なん` immediately after
/// nominalizer `の`/`ん` and before a `だ`/`だった`/`だろ` copula (`…してたのなんだったんだろ`)
/// and `cand` inflates that exact reading span's `なん` into kanji `何`.
fn inflates_colloquial_no_nan_copula(base: &SentencePath, cand: &SentencePath) -> bool {
    let mut b_pos = 0usize;
    for (i, bw) in base.words.iter().enumerate() {
        let start = b_pos;
        let end = start + bw.reading.len();
        b_pos = end;
        if i == 0 || i + 1 >= base.words.len() || bw.reading != "なん" || bw.surface != "なん" {
            continue;
        }
        let prev = &base.words[i - 1];
        let next = &base.words[i + 1];
        if !(prev.surface.ends_with('の') || prev.surface == "ん")
            || !next.surface.starts_with('だ')
        {
            continue;
        }
        let mut c_pos = 0usize;
        for cw in &cand.words {
            let cs = c_pos;
            let ce = cs + cw.reading.len();
            c_pos = ce;
            if cs == start && ce == end && cw.reading == "なん" && cw.surface == "何" {
                return true;
            }
            if cs > start {
                break;
            }
        }
    }
    false
}

/// True when `cand` triggers a structural heteronym or lexicalized-proper-noun
/// split hazard relative to `base` (`P_0`) and must be clamped to `<= base_adjusted`.
pub(super) fn should_clamp_to_base_score(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    splits_kana_word_into_secondary_heteronym(view, base, cand)
        || splits_proper_kana_entity_into_kanji(view, base, cand)
        || flips_truncated_compound_particle_to_noun(view, base, cand)
        || inflates_colloquial_no_nan_copula(base, cand)
}

/// Context-aware extension of [`should_clamp_to_base_score`] that also guards
/// sentence-initial single-bunsetsu predicate+`。` utterances (`行こう。`) from
/// collapsing into bare relational nouns (`以降。`).
pub(super) fn should_clamp_to_base_score_with_context(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    should_clamp_to_base_score(view, base, cand)
        || flips_standalone_predicate_sentence_to_relational_noun(view, base, cand, left_context)
}

/// Converts a positive LM score deficit `(max_score - score) >= 0` into a
/// saturating integer lattice cost penalty.
#[inline]
pub(super) fn saturating_lm_penalty(diff: f64, alpha: f64) -> i64 {
    let scaled = (diff.max(0.0) * alpha).round();
    if scaled >= i64::MAX as f64 {
        i64::MAX
    } else {
        scaled as i64
    }
}

/// Evaluates LM-reranked effective costs over an ordered subset of `paths`
/// (`subset_indices[0]` must be the base-cost leader of the subset), applying
/// Bayesian heteronym reading priors, the lexicalized kana-word split guard
/// (`こんにちは` vs `今日+は`), and the sentence-initial predicate-period
/// relational-noun clamp (`行こう。` vs `以降。`), and returns
/// `(best_rank_in_subset, best_adjusted_score)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_subset_with_lm(
    view: View<'_>,
    paths: &[SentencePath],
    base_costs: &[i64],
    subset_indices: &[usize],
    batch_indices: &[usize],
    batch_scores: &[f32],
    alpha: f64,
    left_context: Option<&str>,
) -> (usize, f64) {
    debug_assert!(!subset_indices.is_empty());
    debug_assert_eq!(subset_indices.len(), batch_indices.len());

    let mut adjusted: Vec<f64> = subset_indices
        .iter()
        .zip(batch_indices.iter())
        .map(|(&path_idx, &b_idx)| {
            f64::from(batch_scores[b_idx])
                + LM_HETERONYM_PRIOR_GAMMA * heteronym_log_reading_prior(view, &paths[path_idx])
        })
        .collect();
    let base_adj = adjusted[0];
    let base_path = &paths[subset_indices[0]];
    for (rank, &path_idx) in subset_indices.iter().enumerate().skip(1) {
        if should_clamp_to_base_score_with_context(view, base_path, &paths[path_idx], left_context)
        {
            adjusted[rank] = adjusted[rank].min(base_adj);
        }
    }
    let max_adj = adjusted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut best_rank = 0usize;
    let mut best_cost = i64::MAX;
    for (rank, (&path_idx, &adj)) in subset_indices.iter().zip(adjusted.iter()).enumerate() {
        let penalty = saturating_lm_penalty(max_adj - adj, alpha);
        let eff = base_costs[path_idx].saturating_add(penalty);
        if eff < best_cost {
            best_cost = eff;
            best_rank = rank;
        }
    }
    (best_rank, adjusted[best_rank])
}

/// Looks up the dictionary's lowest-cost left-context ID for the Japanese
/// sentence-final period (`。`). Returns `None` on minimal synthetic
/// dictionaries that contain no `。` entry.
fn lookup_period_left_id(view: View<'_>) -> Option<u16> {
    let key = view.find(IndexKind::Reading, "。")?;
    let mut best: Option<(i32, u16)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if view.entry_surface(entry) == "。" {
            if let Some(cls) = view.entry_class(entry) {
                if best.is_none_or(|(best_cost, _)| cls.cost < best_cost) {
                    best = Some((cls.cost, cls.left));
                }
            }
        }
    });
    best.map(|(_, left)| left)
}

/// True when `cand` decomposes a single specialized `>= 5`-mora kanji compound
/// noun in `base` (e.g. `高角砲` [`こうかくほう`, cost `7,578`], `航空法` [`6,885`])
/// into a `2..=3`-word adnominal predicate + formal-noun clause (`こう + 書く + ほう/方`,
/// `こう + 食う + ほう/方`, etc.) across `>= 2` bunsetsu.
///
/// In Japanese syntax, an adnominal predicate clause headed by a formal noun /
/// nominalizer (`ほう`/`方`, `こと`/`事`, `とき`/`時`, `もの`/`物`, `ため`, `わけ`/`訳`,
/// `よう`/`様`, `ところ`/`所`, `はず`) occupies the exact same external case-particle
/// slot (`〜が`/`〜は`/`〜を`/`〜に`) as a single lexical noun, yet pays 2 extra
/// inter-bunsetsu CRF transitions (`+2,400..+3,200` raw cost). Requiring a
/// `>= 2`-mora predicate and a formal-noun head cleanly rescues clause
/// decompositions without splitting ordinary multi-kanji nouns (e.g. `体育館`).
pub(super) fn is_syntactic_compound_decomposition(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    const FORMAL_NOUN_HEADS: &[(&str, &str)] = &[
        ("ほう", "ほう"),
        ("ほう", "方"),
        ("よう", "よう"),
        ("こと", "こと"),
        ("もの", "もの"),
        ("ため", "ため"),
        ("わけ", "わけ"),
        ("はず", "はず"),
        ("とき", "とき"),
        ("ところ", "ところ"),
    ];

    if cand.words.len() <= base.words.len() || cand.segments.len() < base.segments.len() {
        return false;
    }
    let Some(ranking) = view.ranking() else {
        return false;
    };
    let mut l_common = 0usize;
    while l_common < base.words.len()
        && l_common < cand.words.len()
        && base.words[l_common] == cand.words[l_common]
    {
        l_common += 1;
    }
    let mut r_common = 0usize;
    while r_common < base.words.len().saturating_sub(l_common)
        && r_common < cand.words.len().saturating_sub(l_common)
        && base.words[base.words.len() - 1 - r_common]
            == cand.words[cand.words.len() - 1 - r_common]
    {
        r_common += 1;
    }
    let b_slice = &base.words[l_common..base.words.len() - r_common];
    let c_slice = &cand.words[l_common..cand.words.len() - r_common];
    if b_slice.len() != 1 || !(2..=3).contains(&c_slice.len()) {
        return false;
    }
    let bw = &b_slice[0];

    // Pattern B: Adnominal predicate (`超えてる`, `いける`, `ある`, `終わった`)
    // immediately followed by an independent adjective (`切ない`) that un-fuses
    // into `[quotative/formal nominal or suffix (説/方/事/訳/筈) + hiragana predicate (ない/ある)]`.
    // Note: bound suffixes (`名詞,接尾`, e.g. `〜説` in `超えてる説 | ないの？`)
    // shift the bunsetsu boundary rightward (`cand.segments.len() == base.segments.len()`)
    // and map to `POS_OTHER` in `RankingView`.
    if l_common >= 1 && c_slice.len() == 2 && bw.from_dictionary && bw.reading.chars().count() >= 4
    {
        let prev = &base.words[l_common - 1];
        let prev_is_adnominal_pred = matches!(
            ranking.pos_class(prev.right),
            crate::dict::ranking::POS_VERB
                | crate::dict::ranking::POS_VERB_HOJO
                | crate::dict::ranking::POS_VERB_HOJO_CONTRACTED
                | crate::dict::ranking::POS_VERB_HOJO_POLITE
                | crate::dict::ranking::POS_AUX
        );
        let bw_is_adj = ranking.pos_class(bw.left) == crate::dict::ranking::POS_ADJ;
        let cw0 = &c_slice[0];
        let cw1 = &c_slice[1];
        let cw0_is_primary_nom_or_suffix = cw0.from_dictionary
            && contains_kanji(&cw0.surface)
            && cw0.cost <= 7_200
            && matches!(
                ranking.pos_class(cw0.left),
                crate::dict::ranking::POS_NOMINAL | crate::dict::ranking::POS_OTHER
            )
            && word_heteronym_log_reading_prior(view, cw0) >= -0.2;
        let cw1_is_hira_pred = cw1.from_dictionary
            && !contains_kanji(&cw1.surface)
            && matches!(
                ranking.pos_class(cw1.left),
                crate::dict::ranking::POS_ADJ | crate::dict::ranking::POS_AUX
            );
        if prev_is_adnominal_pred && bw_is_adj && cw0_is_primary_nom_or_suffix && cw1_is_hira_pred {
            return true;
        }
    }

    if cand.segments.len() <= base.segments.len() {
        return false;
    }

    if !bw.from_dictionary
        || !contains_kanji(&bw.surface)
        || bw.reading.chars().count() < 5
        || bw.cost < 6_500
    {
        return false;
    }
    let Some(head) = c_slice.last() else {
        return false;
    };
    if !FORMAL_NOUN_HEADS
        .iter()
        .any(|&(r, s)| head.reading == r && head.surface == s)
    {
        return false;
    }
    let mut has_predicate = false;
    let mut kanji_count = 0usize;
    for cw in &c_slice[..c_slice.len() - 1] {
        if !cw.from_dictionary || cw.cost > 4_800 {
            return false;
        }
        let pc = ranking.pos_class(cw.left);
        if pc == crate::dict::ranking::POS_PROPER_NOUN {
            return false;
        }
        if matches!(
            pc,
            crate::dict::ranking::POS_VERB | crate::dict::ranking::POS_ADJ
        ) && cw.reading.chars().count() >= 2
        {
            has_predicate = true;
        }
        if contains_kanji(&cw.surface) {
            kanji_count += 1;
        }
    }
    if contains_kanji(&head.surface) {
        kanji_count += 1;
    }
    has_predicate && kanji_count <= 2
}

pub(super) fn period_vs_eos_gap(view: View<'_>, right: u16, period_left: u16) -> i64 {
    let eos_left = view.specials().eos_left;
    i64::from(view.connection(right, period_left)) - i64::from(view.connection(right, eos_left))
}

/// Returns the dictionary's left-context ID for `。` when an unpunctuated
/// multi-word conversion pits a base-rank-1 non-final kanji noun (`gap >= 1_300`)
/// against a competing finite hiragana predicate/auxiliary (`gap <= 1_000`).
fn unpunctuated_clause_final_period_id(
    view: View<'_>,
    paths: &[SentencePath],
    top_k: &[usize],
) -> Option<u16> {
    let base_path = &paths[top_k[0]];
    if base_path.words.len() < 2 {
        return None;
    }
    let base_last = base_path.words.last()?;
    if !base_last.from_dictionary {
        return None;
    }
    let base_last_char = base_last.surface.chars().next_back()?;
    if is_sentence_closing_punct(base_last_char) {
        return None;
    }
    if !base_last.surface.chars().any(is_kanji_char) {
        return None;
    }

    let period_left = lookup_period_left_id(view)?;
    if period_vs_eos_gap(view, base_last.right, period_left) < UNPUNCTUATED_NOUN_PERIOD_GAP_MIN {
        return None;
    }

    let ranking = view.ranking();
    let has_competing_predicate = top_k.iter().skip(1).any(|&idx| {
        let p = &paths[idx];
        if p.words.len() < 2 {
            return false;
        }
        let Some(last) = p.words.last() else {
            return false;
        };
        let is_particle = ranking.as_ref().is_some_and(|r| {
            matches!(
                r.pos_class(last.right),
                crate::dict::ranking::POS_PART_CONJ
                    | crate::dict::ranking::POS_PART_CASE_TOPIC
                    | crate::dict::ranking::POS_PART_FINAL
            )
        });
        !is_particle
            && last.from_dictionary
            && !last.surface.is_empty()
            && last.surface.chars().all(is_hiragana_char)
            && period_vs_eos_gap(view, last.right, period_left)
                <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
    });

    has_competing_predicate.then_some(period_left)
}

pub(super) type ReadingSpan = (usize, usize);

/// Decomposes the difference between `base` and `cand` into minimal disjoint
/// reading-byte spans `((byte_start, byte_end), cand_sub_surface)` separated by
/// unchanged aligned base words.
///
/// Works uniformly across single-word homophones, intra-bunsetsu compound
/// variations, and cross-bunsetsu resegmentations.
pub(super) fn extract_disjoint_word_span_edits(
    base_words: &[((usize, usize), &str, &str)],
    cand: &SentencePath,
) -> Vec<(ReadingSpan, String)> {
    let mut cand_words: Vec<((usize, usize), &str, &str)> = Vec::with_capacity(cand.words.len());
    let mut pos = 0usize;
    for w in &cand.words {
        let start = pos;
        pos += w.reading.len();
        cand_words.push(((start, pos), w.reading.as_str(), w.surface.as_str()));
    }

    let mut edits: Vec<(ReadingSpan, String)> = Vec::new();
    let mut bi = 0usize;
    let mut ci = 0usize;
    while bi < base_words.len() && ci < cand_words.len() {
        if base_words[bi] == cand_words[ci] {
            bi += 1;
            ci += 1;
            continue;
        }
        let span_start = base_words[bi].0 .0.min(cand_words[ci].0 .0);
        let mut b_end = base_words[bi].0 .1;
        let mut c_end = cand_words[ci].0 .1;
        let mut surf = String::from(cand_words[ci].2);
        bi += 1;
        ci += 1;
        // Advance both sides until reading offsets re-synchronize, then extend if
        // the immediately following aligned word is not identical.
        loop {
            while b_end != c_end {
                if b_end < c_end && bi < base_words.len() {
                    b_end = base_words[bi].0 .1;
                    bi += 1;
                } else if c_end < b_end && ci < cand_words.len() {
                    surf.push_str(cand_words[ci].2);
                    c_end = cand_words[ci].0 .1;
                    ci += 1;
                } else {
                    break;
                }
            }
            if bi < base_words.len() && ci < cand_words.len() && base_words[bi] != cand_words[ci] {
                b_end = base_words[bi].0 .1;
                surf.push_str(cand_words[ci].2);
                c_end = cand_words[ci].0 .1;
                bi += 1;
                ci += 1;
            } else {
                break;
            }
        }
        edits.push(((span_start, c_end.max(b_end)), surf));
    }
    if bi < base_words.len() || ci < cand_words.len() {
        let span_start = base_words
            .get(bi)
            .map(|w| w.0 .0)
            .or_else(|| cand_words.get(ci).map(|w| w.0 .0))
            .unwrap_or(pos);
        let mut surf = String::new();
        let mut end = pos;
        for w in &cand_words[ci..] {
            surf.push_str(w.2);
            end = end.max(w.0 .1);
        }
        for w in &base_words[bi..] {
            end = end.max(w.0 .1);
        }
        edits.push(((span_start, end), surf));
    }
    edits
}

/// True when an edit inflates a standard hiragana functional/auxiliary word into
/// a heavy kanji variant (`いる -> 居る`, `こと -> 事`, `もの -> 物`, `ため -> 為`, etc.).
/// Kept strictly one-directional so `Soh-LM` can still normalize over-kanjified
/// base paths (`事 -> こと`, `為 -> ため`, `居る -> いる`) back into natural hiragana.
pub(super) fn is_auxiliary_kanji_inflation(
    base_reading_slice: &str,
    base_surf: &str,
    cand_surf: &str,
) -> bool {
    matches!(
        (base_reading_slice, base_surf, cand_surf),
        ("ある", "ある", "有る")
            | ("あった", "あった", "有った")
            | ("あって", "あって", "有って")
            | ("いる", "いる", "居る")
            | ("いた", "いた", "居た")
            | ("いて", "いて", "居て")
            | ("こと", "こと", "事")
            | ("もの", "もの", "物")
            | ("ため", "ため", "為")
            | ("うち", "うち", "内")
            | ("もらう", "もらう", "貰う")
            | ("もらって", "もらって", "貰って")
            | ("できる", "できる", "出来る")
            | ("できた", "できた", "出来た")
            | ("ない", "ない", "無い")
            | ("などなど", "などなど", "等など")
            | ("の", "の", "之")
            | ("の", "の", "ノ")
    )
}

/// True when `words[k]` is a strictly interior (`0 < k < words.len() - 1`)
/// dictionary hiragana grammatical particle attached to a preceding non-adnominal
/// word (`は/が/を/に/へ/で/と/も/の/や/か/から/まで/より`).
///
/// Excludes positions immediately following adnominal `の`/`な`/`この`/`その` so
/// legitimate post-genitive nouns (`木の葉`, `卵の殻`) are still probed freely.
pub(super) fn is_interior_attached_grammatical_particle(
    view: View<'_>,
    words: &[Word],
    k: usize,
) -> bool {
    if k == 0 || k + 1 >= words.len() {
        return false;
    }
    let w = &words[k];
    if !w.from_dictionary || w.surface != w.reading {
        return false;
    }
    if !matches!(
        w.reading.as_str(),
        "は" | "が"
            | "を"
            | "に"
            | "へ"
            | "で"
            | "と"
            | "も"
            | "の"
            | "や"
            | "か"
            | "から"
            | "まで"
            | "より"
    ) {
        return false;
    }
    let prev = &words[k - 1];
    if matches!(
        prev.surface.as_str(),
        "の" | "な" | "この" | "その" | "あの" | "どの" | "わが" | "我が"
    ) {
        return false;
    }
    view.ranking().is_some_and(|r| {
        matches!(
            r.pos_class(w.left),
            crate::dict::ranking::POS_PART_CASE_TOPIC
                | crate::dict::ranking::POS_PART_CONJ
                | crate::dict::ranking::POS_PART_FINAL
        )
    })
}

/// True when `cand` replaces a standalone interior grammatical particle of `base`
/// 1-for-1 on the exact same reading byte span with a non-hiragana content word
/// (`は -> 派`, `に -> 荷/2`, `が -> 画`), without changing surrounding word
/// boundaries. Boundary-crossing merges (`お+馬 -> 牡馬`, `だふ+と -> ダフト`)
/// have different reading spans and return `false`.
pub(super) fn corrupts_interior_particle_to_content_word(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    if base.words.len() < 3 {
        return false;
    }
    let mut b_pos = 0usize;
    for (k, bw) in base.words.iter().enumerate() {
        let b_start = b_pos;
        let b_end = b_start + bw.reading.len();
        b_pos = b_end;
        if !is_interior_attached_grammatical_particle(view, &base.words, k) {
            continue;
        }
        let mut c_pos = 0usize;
        for cw in &cand.words {
            let c_start = c_pos;
            let c_end = c_start + cw.reading.len();
            c_pos = c_end;
            if c_start == b_start && c_end == b_end && cw.surface != bw.surface {
                return true;
            }
            if c_start > b_start {
                break;
            }
        }
    }
    false
}

/// True when `cand` replaces a pure-Japanese span of `base` with an English/Latin
/// word containing lowercase ASCII letters (`ワード -> Word`) that does not appear
/// anywhere in `left_context` (case-insensitive). Uppercase acronyms (`AI`, `PC`,
/// `SNS`, `OS`, `URL`) have no ASCII lowercase letters and return `false`.
fn introduces_unprompted_lowercase_ascii_word(
    base: &SentencePath,
    cand: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    let mut base_ascii_spans: Vec<(usize, usize, bool)> = Vec::with_capacity(base.words.len());
    let mut b_pos = 0usize;
    for bw in &base.words {
        let s = b_pos;
        b_pos += bw.reading.len();
        let has_ascii = bw.surface.chars().any(|c| c.is_ascii_alphabetic());
        base_ascii_spans.push((s, b_pos, has_ascii));
    }
    let ctx_lower = left_context.map(|c| c.to_ascii_lowercase());
    let mut c_pos = 0usize;
    for cw in &cand.words {
        let cs = c_pos;
        let ce = cs + cw.reading.len();
        c_pos = ce;
        if !cw.surface.chars().any(|c| c.is_ascii_lowercase()) {
            continue;
        }
        let base_had_ascii = base_ascii_spans
            .iter()
            .any(|&(bs, be, has_a)| has_a && cs < be && bs < ce);
        if base_had_ascii {
            continue;
        }
        let prompted = ctx_lower
            .as_deref()
            .is_some_and(|cl| cl.contains(&cw.surface.to_ascii_lowercase()));
        if !prompted {
            return true;
        }
    }
    false
}

fn is_unprompted_lowercase_ascii_in_cand(
    p0_path: &SentencePath,
    cand_path: &SentencePath,
    left_context: Option<&str>,
) -> bool {
    introduces_unprompted_lowercase_ascii_word(p0_path, cand_path, left_context)
}

/// Shared effective base-cost static rarity tapering used identically across
/// Pass-1 shortlist selection & reranking, [`build_inspected_shortlist`], and
/// Pass-2/Pass-3 beam refinement (`try_refine_stage4_beam`).
pub(super) fn compute_tapered_effective_base_cost(
    view: View<'_>,
    ref_path: &TaperRefPath<'_>,
    p0_eff_cost: i64,
    max_ref_words: usize,
    probe_center_opt: Option<&SentencePath>,
    cand: TaperCandInput<'_>,
    left_context: Option<&str>,
) -> i64 {
    let p0_path = ref_path.path;
    let p0_reading = ref_path.reading.as_str();
    let p0_prior = ref_path.prior;
    let p0_non_dict_words = ref_path.non_dict_words;
    let p0_kanji_words = ref_path.kanji_words;
    let cand_path = cand.path;
    let cand_eff_cost = cand.eff_cost;
    let cand_prior = cand.prior;
    let cand_edits = cand.edits;
    let splits_clamped = cand.splits_clamped;
    let edit_count = cand_edits.len();
    if splits_clamped || edit_count == 0 {
        return cand_eff_cost;
    }
    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let multi_clause = p0_path.segments.len() >= 3;
    let max_taper_edits = if multi_clause {
        (p0_path.segments.len() - 1).clamp(2, 4)
    } else {
        1
    };
    if edit_count > max_taper_edits {
        return cand_eff_cost;
    }
    let has_context_for_taper = active_ctx.is_some() || p0_path.words.len() >= 2;
    if !has_context_for_taper || cand_prior < p0_prior - 0.5 {
        return cand_eff_cost;
    }
    if corrupts_interior_particle_to_content_word(view, p0_path, cand_path) {
        return cand_eff_cost;
    }
    let syn_decomp = (edit_count == 1
        && is_syntactic_compound_decomposition(view, p0_path, cand_path))
        || probe_center_opt
            .is_some_and(|pc| is_syntactic_compound_decomposition(view, pc, cand_path));
    let prompted_ctx_compound = active_ctx.is_some_and(|ctx| {
        let p0_full = p0_path.surface();
        cand_edits.iter().any(|(_, s)| {
            s.chars().count() >= 2
                && s.chars().any(is_kanji_char)
                && !p0_full.contains(s)
                && ctx.contains(s)
        }) || cand_path.words.iter().any(|w| {
            w.from_dictionary
                && w.surface.chars().count() >= 2
                && w.surface.chars().all(is_kanji_char)
                && !p0_full.contains(&w.surface)
                && ctx.contains(&w.surface)
        })
    });
    let allow_plus_one_decomp = true;
    let single_edit_four_mora = edit_count == 1
        && cand_edits.first().is_some_and(|((s, e), _)| {
            p0_reading
                .get(*s..*e)
                .is_some_and(|sl| sl.chars().count() >= 4)
        });
    let max_decomp_segs = p0_path.segments.len()
        + usize::from(
            (multi_clause || prompted_ctx_compound)
                && (single_edit_four_mora || probe_center_opt.is_some()),
        );
    let max_extra_words = if probe_center_opt.is_some() && multi_clause {
        2
    } else {
        1
    };
    let merges_into_oov_katakana = cand_path.words.len() < max_ref_words;
    let cand_non_dict_words = cand_path
        .words
        .iter()
        .filter(|w| {
            !w.from_dictionary
                && !(merges_into_oov_katakana
                    && w.surface.chars().count() >= 3
                    && w.surface.chars().all(crate::text::is_katakana))
                && !active_ctx.is_some_and(|ctx| {
                    w.surface.chars().count() >= 2
                        && w.surface.chars().any(is_kanji_char)
                        && ctx.contains(&w.surface)
                })
        })
        .count();
    let non_fragmenting = cand_non_dict_words <= p0_non_dict_words
        && (cand_path.words.len() <= max_ref_words
            || syn_decomp
            || (allow_plus_one_decomp
                && cand_path.words.len() <= max_ref_words + max_extra_words
                && cand_path.segments.len() <= max_decomp_segs
                && (cand_path
                    .words
                    .iter()
                    .filter(|w| contains_kanji(&w.surface))
                    .count()
                    <= p0_kanji_words
                    || !shreds_kanji_compound_with_context(view, p0_path, cand_path, active_ctx))));
    if !non_fragmenting {
        return cand_eff_cost;
    }
    let eff_multi_clause = multi_clause || (syn_decomp && cand_path.segments.len() >= 3);
    let has_substantive_ctx = active_ctx
        .is_some_and(|ctx| p0_path.segments.len() >= 2 || !is_weak_kana_filler_only_context(ctx));
    let (base_knee, num) = if syn_decomp {
        (
            STATIC_RARITY_TAPER_KNEE_SYN_DECOMP,
            STATIC_RARITY_TAPER_NUM_SYN_DECOMP,
        )
    } else if eff_multi_clause {
        (
            STATIC_RARITY_TAPER_KNEE_MULTI_CLAUSE,
            STATIC_RARITY_TAPER_NUM_MULTI_CLAUSE,
        )
    } else if has_substantive_ctx {
        (STATIC_RARITY_TAPER_KNEE_CTX, STATIC_RARITY_TAPER_NUM_CTX)
    } else {
        (
            STATIC_RARITY_TAPER_KNEE_SHORT,
            STATIC_RARITY_TAPER_NUM_SHORT,
        )
    };
    let eff_edits = if syn_decomp { 1i64 } else { edit_count as i64 };
    let knee = base_knee.saturating_mul(eff_edits);
    let raw_gap = cand_eff_cost.saturating_sub(p0_eff_cost);
    let lattice_gap = cand_path.cost.saturating_sub(p0_path.cost).max(0);
    let static_part = raw_gap.min(lattice_gap);
    if static_part <= knee {
        return cand_eff_cost;
    }
    let pair_part = raw_gap - static_part;
    let allow_deep_tail = (eff_multi_clause || has_substantive_ctx)
        && !is_unprompted_lowercase_ascii_in_cand(p0_path, cand_path, left_context);
    let tail_knee = STATIC_RARITY_TAPER_TAIL_KNEE.saturating_mul(eff_edits);
    let tapered_static = if allow_deep_tail && static_part > tail_knee && tail_knee > knee {
        let mid = ((tail_knee - knee) * num) / STATIC_RARITY_TAPER_DEN;
        let tail =
            ((static_part - tail_knee) * STATIC_RARITY_TAPER_TAIL_NUM) / STATIC_RARITY_TAPER_DEN;
        knee + mid + tail
    } else {
        let excess = static_part - knee;
        knee + (excess * num) / STATIC_RARITY_TAPER_DEN
    };
    p0_eff_cost.saturating_add(tapered_static.saturating_add(pair_part))
}

fn marginal_tree_chars(admitted: &[Vec<char>], cand_chars: &[char]) -> usize {
    let mut best_lcp = 0usize;
    for prev in admitted {
        let lcp = prev
            .iter()
            .zip(cand_chars.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp > best_lcp {
            best_lcp = lcp;
        }
    }
    cand_chars.len().saturating_sub(best_lcp).max(1)
}

/// Maps each segment's word-index range on `base_path` to its reading byte span.
fn segment_reading_byte_ranges(
    segments: &[std::ops::Range<usize>],
    base_words: &[(ReadingSpan, &str, &str)],
) -> Vec<(usize, usize)> {
    segments
        .iter()
        .map(|seg_w_range| {
            if seg_w_range.start < seg_w_range.end && seg_w_range.end <= base_words.len() {
                (
                    base_words[seg_w_range.start].0 .0,
                    base_words[seg_w_range.end - 1].0 .1,
                )
            } else {
                (0, 0)
            }
        })
        .collect()
}

/// Builds a diverse, prefix-tree-budgeted LM shortlist starting with `order[0]`:
/// 1. Never admits fewer than [`LM_RERANK_TOP_K`] candidates when `order.len() >= 8`,
///    preserving full baseline recall on long sentences.
/// 2. Admits active-bias-boosted candidates (`B2`/`M3`/`M4`) and top overall
///    `PairRanker` runners-up first, then promotes each distinct lexical
///    morpheme span's #1 contender ahead of redundant multi-span cross-products
///    and low-value auxiliary orthographic toggles (`居る`/`事`/`為`), expanding up to
///    [`MAX_DIVERSE_SHORTLIST_K`] candidates while unique prefix-tree chars stay
///    within [`MAX_SHORTLIST_TREE_CHARS`].
fn compute_shortlist_sort_costs(
    view: View<'_>,
    paths: &[SentencePath],
    base_costs: &[i64],
    left_context: Option<&str>,
    enable_recombination: bool,
    prior_cache: &mut WordPriorCache,
) -> Vec<i64> {
    if !enable_recombination || paths.len() <= LM_RERANK_TOP_K || base_costs.len() != paths.len() {
        return base_costs.to_vec();
    }
    let Some((p0_idx, &p0_cost)) = base_costs
        .iter()
        .enumerate()
        .min_by_key(|&(idx, &c)| (c, idx))
    else {
        return base_costs.to_vec();
    };
    let p0_path = &paths[p0_idx];
    let p0_char_count: usize = p0_path
        .words
        .iter()
        .map(|w| w.reading.chars().count())
        .sum();
    let left_ctx_chars = left_context
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map_or(0, |c| c.chars().count());
    let allow_ctx_short_sort = left_ctx_chars >= 12 && p0_char_count >= 4;
    if !allow_ctx_short_sort && (p0_path.segments.len() < 3 || p0_char_count < 21) {
        return base_costs.to_vec();
    }
    let p0_ref = TaperRefPath::new(view, p0_path, prior_cache);
    let mut sort_costs = base_costs.to_vec();
    for (idx, cp) in paths.iter().enumerate() {
        if idx == p0_idx || base_costs[idx] <= p0_cost {
            continue;
        }
        if base_costs[idx].saturating_sub(p0_cost) > 7_500 {
            continue;
        }
        if should_clamp_to_base_score_with_context(view, p0_path, cp, left_context) {
            continue;
        }
        let prior = prior_cache.path_prior(view, cp);
        let edits = extract_disjoint_word_span_edits(&p0_ref.words, cp);
        let tapered = compute_tapered_effective_base_cost(
            view,
            &p0_ref,
            p0_cost,
            p0_path.words.len(),
            None,
            TaperCandInput {
                path: cp,
                eff_cost: base_costs[idx],
                prior,
                edits: &edits,
                splits_clamped: false,
            },
            left_context,
        );
        sort_costs[idx] = tapered.max(p0_cost.saturating_add(1));
    }
    sort_costs
}

struct ShortlistSelectArgs<'a> {
    paths: &'a [SentencePath],
    raw_base_costs: &'a [i64],
    base_costs: &'a [i64],
    order: &'a [usize],
    enable_diversity: bool,
    bias_priority: &'a [usize],
    left_context: Option<&'a str>,
}

fn select_diverse_lm_shortlist(view: View<'_>, args: ShortlistSelectArgs<'_>) -> Vec<usize> {
    let ShortlistSelectArgs {
        paths,
        raw_base_costs,
        base_costs,
        order,
        enable_diversity,
        bias_priority,
        left_context,
    } = args;
    if !enable_diversity || order.len() <= LM_RERANK_TOP_K {
        return order[..order.len().min(LM_RERANK_TOP_K)].to_vec();
    }
    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let base_idx = order[0];
    let base_path = &paths[base_idx];
    let base_cost = base_costs[base_idx];
    let raw_base_cost = raw_base_costs.get(base_idx).copied().unwrap_or(base_cost);
    let base_non_dict_words = base_path
        .words
        .iter()
        .filter(|w| !w.from_dictionary)
        .count();

    let mut base_words: Vec<((usize, usize), &str, &str)> =
        Vec::with_capacity(base_path.words.len());
    let mut base_word_span_set: HashSet<ReadingSpan> =
        HashSet::with_capacity(base_path.words.len());
    let mut base_reading = String::new();
    let mut b_pos = 0usize;
    for w in &base_path.words {
        let start = b_pos;
        b_pos += w.reading.len();
        base_reading.push_str(&w.reading);
        base_words.push(((start, b_pos), w.reading.as_str(), w.surface.as_str()));
        base_word_span_set.insert((start, b_pos));
    }

    let mut base_surface_by_span: HashMap<ReadingSpan, String> = HashMap::new();
    for i in 0..base_words.len() {
        let mut s = String::new();
        let start = base_words[i].0 .0;
        for item in &base_words[i..(i + 3).min(base_words.len())] {
            s.push_str(item.2);
            base_surface_by_span.insert((start, item.0 .1), s.clone());
        }
    }

    type SpanEdit = (ReadingSpan, String);
    type RankedCandEdits = (usize, Vec<SpanEdit>, bool, bool);

    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, &base_words);
    let base_char_count: usize = base_path
        .words
        .iter()
        .map(|w| w.reading.chars().count())
        .sum();
    let p0_full_surf = base_path.surface();
    let cand_edits: Vec<RankedCandEdits> = order[1..]
        .iter()
        .map(|&idx| {
            let cp = &paths[idx];
            let edits = extract_disjoint_word_span_edits(&base_words, cp);
            let is_particle_corrupt =
                corrupts_interior_particle_to_content_word(view, base_path, cp);
            let is_aux_only = is_particle_corrupt
                || (edits.len() == 1 && {
                    let (span, ref c_surf) = edits[0];
                    let r_slice = base_reading.get(span.0..span.1).unwrap_or("");
                    let b_surf = base_surface_by_span.get(&span).map_or("", String::as_str);
                    is_auxiliary_kanji_inflation(r_slice, b_surf, c_surf)
                });
            let merges_words = cp.words.len() < base_path.words.len();
            let cand_non_dict = cp
                .words
                .iter()
                .filter(|w| {
                    !w.from_dictionary
                        && !(merges_words
                            && w.surface.chars().count() >= 3
                            && w.surface.chars().all(crate::text::is_katakana))
                })
                .count();
            let valid_multi_seg_decomp = ((base_path.segments.len() >= 3 && base_char_count >= 21)
                || (active_ctx.is_some_and(|c| c.chars().count() >= 15) && base_char_count >= 5))
                && cp.words.len() != base_path.words.len()
                && !shreds_kanji_compound_with_context(view, base_path, cp, active_ctx);
            let is_clean_lexical = !is_aux_only
                && edits.len() == 1
                && cand_non_dict <= base_non_dict_words
                && ((cp.words.len() == base_path.words.len()
                    && base_word_span_set.contains(&edits[0].0))
                    || merges_words
                    || is_syntactic_compound_decomposition(view, base_path, cp)
                    || valid_multi_seg_decomp
                    || active_ctx.is_some_and(|ctx| {
                        cp.words.iter().any(|w| {
                            w.from_dictionary
                                && w.surface.chars().count() >= 2
                                && w.surface.chars().all(is_kanji_char)
                                && !p0_full_surf.contains(&w.surface)
                                && ctx.contains(&w.surface)
                        })
                    }));
            (idx, edits, is_aux_only, is_clean_lexical)
        })
        .collect();

    let mut available_intra_seg_single_edits: HashSet<(ReadingSpan, String)> = HashSet::new();
    for &(idx, ref edits, is_aux_only, _) in &cand_edits {
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if !is_aux_only && edits.len() == 1 && raw_gap <= 5_800 {
            let (e_start, e_end) = edits[0].0;
            if e_start < e_end
                && seg_byte_ranges.iter().any(|&(s_start, s_end)| {
                    s_start <= e_start && e_end <= s_end && s_start < s_end
                })
            {
                available_intra_seg_single_edits.insert(edits[0].clone());
            }
        }
    }

    let left_ctx_chars = active_ctx.map_or(0, |c| c.chars().count());
    let eff_chars = base_char_count.saturating_add(left_ctx_chars.div_ceil(2));
    let mut selected: Vec<usize> = Vec::with_capacity(MAX_DIVERSE_SHORTLIST_K_PARAGRAPH);
    selected.push(base_idx);
    let mut admitted_flag = vec![false; paths.len()];
    admitted_flag[base_idx] = true;
    let mut admitted_chars: Vec<Vec<char>> = vec![base_path.surface().chars().collect()];
    let base_char_len = admitted_chars[0].len();
    let max_k = if base_path.segments.len() >= 5 && eff_chars > 20 {
        MAX_DIVERSE_SHORTLIST_K_PARAGRAPH
    } else if base_path.segments.len() >= 5
        || (base_path.segments.len() >= 3 && eff_chars > 20 && left_ctx_chars >= 12)
    {
        MAX_DIVERSE_SHORTLIST_K_LONG
    } else if base_path.segments.len() >= 3 {
        MAX_DIVERSE_SHORTLIST_K
    } else if left_ctx_chars >= 12 && eff_chars > 20 {
        20
    } else {
        MAX_DIVERSE_SHORTLIST_K_SHORT
    };
    let max_per_span = if base_path.segments.len() >= 5 && eff_chars > 20 {
        6
    } else if eff_chars > 20 && left_ctx_chars >= 12 {
        5
    } else {
        4
    };
    let max_tree_chars = MAX_SHORTLIST_TREE_CHARS.max(base_char_len.saturating_mul(max_k * 3 / 4));
    let mut tree_chars = base_char_len;
    let mut span_counts: HashMap<ReadingSpan, usize> = HashMap::new();
    let mut decomp_span_counts: HashMap<ReadingSpan, usize> = HashMap::new();
    let mut covered_edits: HashSet<(ReadingSpan, String)> = HashSet::new();
    let is_multi_seg_span_decomp = |idx: usize, edits: &[(ReadingSpan, String)]| -> bool {
        edits.len() == 1
            && (is_syntactic_compound_decomposition(view, base_path, &paths[idx])
                || ((base_path.segments.len() >= 3 && base_char_count >= 21
                    || (active_ctx.is_some_and(|c| c.chars().count() >= 15)
                        && base_char_count >= 5))
                    && paths[idx].words.len() != base_path.words.len()
                    && !shreds_kanji_compound_with_context(
                        view,
                        base_path,
                        &paths[idx],
                        active_ctx,
                    )))
    };

    let admit = |idx: usize,
                 edits: &[(ReadingSpan, String)],
                 selected: &mut Vec<usize>,
                 admitted_flag: &mut [bool],
                 admitted_chars: &mut Vec<Vec<char>>,
                 tree_chars: &mut usize,
                 span_counts: &mut HashMap<ReadingSpan, usize>,
                 decomp_span_counts: &mut HashMap<ReadingSpan, usize>,
                 covered_edits: &mut HashSet<(ReadingSpan, String)>| {
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(admitted_chars, &c_chars);
        selected.push(idx);
        admitted_flag[idx] = true;
        *tree_chars += added;
        admitted_chars.push(c_chars);
        if edits.len() == 1 {
            let (e_start, e_end) = edits[0].0;
            *span_counts.entry((e_start, e_end)).or_insert(0) += 1;
            if is_multi_seg_span_decomp(idx, edits) {
                *decomp_span_counts.entry((e_start, e_end)).or_insert(0) += 1;
            }
            if e_start < e_end
                && seg_byte_ranges.iter().any(|&(s_start, s_end)| {
                    s_start <= e_start && e_end <= s_end && s_start < s_end
                })
            {
                covered_edits.insert(edits[0].clone());
            }
        }
    };

    // 1. Admit top active-bias-boosted candidates (`B2`/`M3`/`M4` from natural
    // lattice paths) upfront.
    for &b_idx in bias_priority {
        if b_idx < paths.len() && !admitted_flag[b_idx] && selected.len() < max_k {
            if let Some((_, edits, _, _)) = cand_edits.iter().find(|&&(i, _, _, _)| i == b_idx) {
                admit(
                    b_idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    // 2. Superset core (`<= LM_RERANK_TOP_K = 8`): admit the top `PairRanker`
    // contenders in `base_costs` order while skipping ONLY redundant multi-span
    // cross-products (whose single-span components are already admitted and thus
    // covered by recombination) and pure auxiliary kanji inflations when other
    // candidates exist. Guarantees strict recall superset over flat `Top-8`.
    for &(idx, ref edits, is_aux_only, _) in &cand_edits {
        if selected.len() >= LM_RERANK_TOP_K {
            break;
        }
        if admitted_flag[idx] || is_aux_only {
            continue;
        }
        if edits.len() >= 2
            && edits
                .iter()
                .all(|e| covered_edits.contains(e) || available_intra_seg_single_edits.contains(e))
        {
            continue;
        }
        admit(
            idx,
            edits,
            &mut selected,
            &mut admitted_flag,
            &mut admitted_chars,
            &mut tree_chars,
            &mut span_counts,
            &mut decomp_span_counts,
            &mut covered_edits,
        );
    }

    // 3a. Pass 1a (Clean Lexical Morpheme Breadth): admit every untouched clean
    // single-word / compound-merge / syntactic-decomp span's #1 contender first
    // so boundary-shredding/katakana spans cannot starve real content homophones.
    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx] || is_aux_only || !is_clean_lexical || selected.len() >= max_k {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if raw_gap > 5_800 && !is_multi_seg_span_decomp(idx, edits) {
            continue;
        }
        if base_costs[idx].saturating_sub(base_cost) > DIVERSE_PASS1_MAX_COST_GAP {
            break;
        }
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0 {
            let c_chars: Vec<char> = paths[idx].surface().chars().collect();
            let added = marginal_tree_chars(&admitted_chars, &c_chars);
            if selected.len() < LM_RERANK_TOP_K || tree_chars + added <= max_tree_chars {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    // 3b. Pass 1b (Close-Cost Clean Homophone Depth): admit close-cost (`raw_gap <= 2_800`)
    // secondary homophones on clean lexical spans (up to `max_per_span.min(5)`) BEFORE
    // exploratory multi-word resegmentations consume the remaining shortlist slots.
    let close_homophone_cap = max_per_span.min(5);
    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx] || is_aux_only || !is_clean_lexical || selected.len() >= max_k {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if raw_gap > 2_800 {
            continue;
        }
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) >= close_homophone_cap {
            continue;
        }
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&admitted_chars, &c_chars);
        if selected.len() < LM_RERANK_TOP_K || tree_chars + added <= max_tree_chars {
            admit(
                idx,
                edits,
                &mut selected,
                &mut admitted_flag,
                &mut admitted_chars,
                &mut tree_chars,
                &mut span_counts,
                &mut decomp_span_counts,
                &mut covered_edits,
            );
        }
    }

    // 3c. Pass 1c (Close-Cost Exploratory Resegmentation Breadth): admit untouched
    // multi-word resegmentation spans within a bounded raw-cost margin (`<= 4_200`)
    // so genuine boundary shifts are probed without `+5,000..+7,500` katakana/ateji noise.
    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx]
            || is_aux_only
            || is_clean_lexical
            || edits.len() != 1
            || selected.len() >= max_k
        {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        if raw_gap > 4_200 {
            continue;
        }
        if base_costs[idx].saturating_sub(base_cost) > DIVERSE_PASS1_MAX_COST_GAP {
            break;
        }
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0 {
            let c_chars: Vec<char> = paths[idx].surface().chars().collect();
            let added = marginal_tree_chars(&admitted_chars, &c_chars);
            if selected.len() < LM_RERANK_TOP_K || tree_chars + added <= max_tree_chars {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    // 4a. Pass 2a (Single-span depth in remaining slots up to `max_k`): admit
    // secondary single-span lexical contenders FIRST (populating `covered_edits`)
    // so redundant 2-edit cross-products never starve single-clause homophones.
    for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
        if admitted_flag[idx] || selected.len() >= max_k || edits.len() != 1 {
            continue;
        }
        if is_aux_only && selected.len() >= LM_RERANK_TOP_K {
            continue;
        }
        let decomp_ok = is_multi_seg_span_decomp(idx, edits)
            && decomp_span_counts.get(&edits[0].0).copied().unwrap_or(0) < 2;
        if span_counts.get(&edits[0].0).copied().unwrap_or(0) >= max_per_span && !decomp_ok {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        let max_raw = if decomp_ok {
            6_800
        } else if is_clean_lexical {
            5_800
        } else {
            4_400
        };
        let gap = base_costs[idx].saturating_sub(base_cost);
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&admitted_chars, &c_chars);
        let allow = if selected.len() < LM_RERANK_TOP_K {
            true
        } else {
            raw_gap <= max_raw
                && gap <= DIVERSE_EXTRA_SLOT_MAX_COST_GAP
                && tree_chars + added <= max_tree_chars
        };
        if allow {
            admit(
                idx,
                edits,
                &mut selected,
                &mut admitted_flag,
                &mut admitted_chars,
                &mut tree_chars,
                &mut span_counts,
                &mut decomp_span_counts,
                &mut covered_edits,
            );
        }
    }

    // 4b. Pass 2b (Uncovered multi-span & cross-segment paths in remaining slots):
    for &(idx, ref edits, is_aux_only, _) in &cand_edits {
        if admitted_flag[idx] || selected.len() >= max_k || edits.len() == 1 {
            continue;
        }
        if is_aux_only && selected.len() >= LM_RERANK_TOP_K {
            continue;
        }
        if edits.len() >= 2 && edits.iter().all(|e| covered_edits.contains(e)) {
            continue;
        }
        let raw_gap = raw_base_costs
            .get(idx)
            .copied()
            .unwrap_or(base_costs[idx])
            .saturating_sub(raw_base_cost);
        let gap = base_costs[idx].saturating_sub(base_cost);
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&admitted_chars, &c_chars);
        let allow = if selected.len() < LM_RERANK_TOP_K {
            true
        } else {
            raw_gap <= 5_200
                && gap <= DIVERSE_EXTRA_SLOT_MAX_COST_GAP
                && tree_chars + added <= max_tree_chars
        };
        if allow {
            admit(
                idx,
                edits,
                &mut selected,
                &mut admitted_flag,
                &mut admitted_chars,
                &mut tree_chars,
                &mut span_counts,
                &mut decomp_span_counts,
                &mut covered_edits,
            );
        }
    }

    // 4c. Pass 2c (Close-cost deep single-span homophones up to 7..10 per span in
    // any remaining slots AFTER uncovered multi-span paths have been admitted):
    if selected.len() < max_k {
        let pass2c_max_raw_gap = if base_path.segments.len() >= 5 || left_ctx_chars >= 15 {
            4_800
        } else {
            3_000
        };
        let pass2c_span_cap = if left_ctx_chars >= 15 && base_path.segments.len() <= 2 {
            10
        } else {
            7
        };
        for &(idx, ref edits, is_aux_only, is_clean_lexical) in &cand_edits {
            if admitted_flag[idx]
                || is_aux_only
                || !is_clean_lexical
                || selected.len() >= max_k
                || edits.len() != 1
            {
                continue;
            }
            if span_counts.get(&edits[0].0).copied().unwrap_or(0) >= pass2c_span_cap {
                continue;
            }
            let raw_gap = raw_base_costs
                .get(idx)
                .copied()
                .unwrap_or(base_costs[idx])
                .saturating_sub(raw_base_cost);
            let c_chars: Vec<char> = paths[idx].surface().chars().collect();
            let added = marginal_tree_chars(&admitted_chars, &c_chars);
            if raw_gap <= pass2c_max_raw_gap && tree_chars + added <= max_tree_chars {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    // 5. Pass 3: Always guarantee at least `LM_RERANK_TOP_K` candidates when available.
    if selected.len() < LM_RERANK_TOP_K {
        for &(idx, ref edits, _, _) in &cand_edits {
            if selected.len() >= LM_RERANK_TOP_K {
                break;
            }
            if !admitted_flag[idx] {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut decomp_span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    selected[1..].sort_by_key(|&idx| (base_costs[idx], idx));
    selected
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn apply_lm_rerank(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
) -> LmRerankOutcome {
    apply_lm_rerank_factorized(view, base_costs, paths, reranker, left_context, false).0
}

/// Applies local LM log-likelihood penalties (with Bayesian same-POS heteronym
/// reading-prior correction) to the top [`LM_RERANK_TOP_K`] base-ranked
/// whole-sentence paths, floors unscored paths outside top-K above the best
/// scored top-K path, and performs zero-extra-latency first-order
/// recombination over non-overlapping improving single-segment neighbors
/// already present inside top-K when their combined gain beats every flat
/// top-K whole-sentence path.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn apply_lm_rerank_factorized(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    apply_lm_rerank_factorized_with_bias(
        view,
        base_costs,
        paths,
        reranker,
        left_context,
        enable_recombination,
        &[],
    )
}

pub(super) fn apply_lm_rerank_factorized_with_bias(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
    bias_priority: &[usize],
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    apply_lm_rerank_factorized_with_bias_and_budget(
        view,
        base_costs,
        paths,
        reranker,
        left_context,
        enable_recombination,
        bias_priority,
        LM_RERANK_BUDGET_MS,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_lm_rerank_factorized_with_bias_and_budget(
    view: View<'_>,
    base_costs: &mut [i64],
    paths: &[SentencePath],
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    enable_recombination: bool,
    bias_priority: &[usize],
    budget_ms: u32,
) -> (LmRerankOutcome, Option<FactorizedOverride>) {
    if paths.len() <= 1 || base_costs.len() != paths.len() {
        return (LmRerankOutcome::Skipped, None);
    }
    let mut prior_cache = WordPriorCache::default();
    let sort_costs = compute_shortlist_sort_costs(
        view,
        paths,
        base_costs,
        left_context,
        enable_recombination,
        &mut prior_cache,
    );
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&idx| (sort_costs[idx], idx));
    let shortlist = select_diverse_lm_shortlist(
        view,
        ShortlistSelectArgs {
            paths,
            raw_base_costs: base_costs,
            base_costs: &sort_costs,
            order: &order,
            enable_diversity: enable_recombination,
            bias_priority,
            left_context,
        },
    );
    let top_k = shortlist.as_slice();
    let k = top_k.len();
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let mut orig_base_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();
    let base_reading: String = base_path.words.iter().map(|w| w.reading.as_str()).collect();

    let virtual_period = unpunctuated_clause_final_period_id(view, paths, top_k);
    let scoring_reading_owned = if virtual_period.is_some() {
        format!("{base_reading}。")
    } else {
        String::new()
    };
    let scoring_reading = if virtual_period.is_some() {
        scoring_reading_owned.as_str()
    } else {
        base_reading.as_str()
    };
    let scoring_surfaces: Vec<String> = if virtual_period.is_some() {
        owned_surfaces.iter().map(|s| format!("{s}。")).collect()
    } else {
        Vec::new()
    };
    let surface_refs: Vec<&str> = if virtual_period.is_some() {
        scoring_surfaces.iter().map(String::as_str).collect()
    } else {
        owned_surfaces.iter().map(String::as_str).collect()
    };
    let alpha = effective_lm_alpha(left_context, base_path.segments.len());
    let bos_period_anchor = if left_context.is_none_or(|c| c.trim().is_empty()) {
        let mut probe_items: Vec<(&str, bool)> = Vec::with_capacity(surface_refs.len() + 16);
        let mut w0_mismatch_cache: Vec<(&str, &str, bool)> = Vec::with_capacity(12);
        let mut check_path_w0 = |idx: usize| -> bool {
            let Some(w0) = paths[idx].words.first() else {
                return false;
            };
            if let Some(&(_, _, res)) = w0_mismatch_cache
                .iter()
                .find(|&&(r, s, _)| r == w0.reading && s == w0.surface)
            {
                return res;
            }
            let res = is_leading_kanji_heteronym_mismatch(view, w0);
            w0_mismatch_cache.push((w0.reading.as_str(), w0.surface.as_str(), res));
            res
        };
        for (&s, &idx) in surface_refs.iter().zip(top_k.iter()) {
            probe_items.push((s, check_path_w0(idx)));
        }
        has_bos_subword_dummy_prefix_hijack(probe_items, reranker)
    } else {
        false
    };
    let scoring_left_ctx = if bos_period_anchor {
        Some("。")
    } else {
        left_context
    };
    let scores = reranker.score_candidates_with_reading(
        scoring_left_ctx,
        scoring_reading,
        &surface_refs,
        budget_ms,
    );
    let Some(scores) = scores else {
        return (LmRerankOutcome::TimedOut, None);
    };
    if scores.len() != k || !scores.iter().all(|s| s.is_finite()) {
        return (LmRerankOutcome::TimedOut, None);
    }

    if let Some(period_left) = virtual_period {
        let all_gaps: Vec<i64> = paths
            .iter()
            .map(|p| {
                p.words
                    .last()
                    .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left))
            })
            .collect();
        let min_gap = top_k
            .iter()
            .filter_map(|&idx| all_gaps.get(idx).copied())
            .min()
            .unwrap_or(0);
        for (idx, &gap) in all_gaps.iter().enumerate() {
            let delta = gap.saturating_sub(min_gap).max(0);
            base_costs[idx] = base_costs[idx].saturating_add(delta);
        }
        for (rank, &idx) in top_k.iter().enumerate() {
            orig_base_costs[rank] = base_costs[idx];
        }
    }

    let base_ref = TaperRefPath::new(view, base_path, &mut prior_cache);
    let mut priors: Vec<f64> = Vec::with_capacity(top_k.len());
    priors.push(base_ref.prior);
    for &idx in &top_k[1..] {
        priors.push(prior_cache.path_prior(view, &paths[idx]));
    }
    let mut adjusted_scores: Vec<f64> = scores
        .iter()
        .zip(priors.iter())
        .map(|(&score, &prior)| f64::from(score) + LM_HETERONYM_PRIOR_GAMMA * prior)
        .collect();
    let base_adjusted = adjusted_scores[0];
    let p0_orig = orig_base_costs[0];
    let base_kanji_words = base_ref.kanji_words;
    let base_words = &base_ref.words;
    let topk_edits: Vec<Vec<(ReadingSpan, String)>> = if enable_recombination {
        top_k
            .iter()
            .enumerate()
            .map(|(rank, &idx)| {
                if rank == 0 {
                    Vec::new()
                } else {
                    extract_disjoint_word_span_edits(base_words, &paths[idx])
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let best_kanji_predicate_adjusted: Option<f64> = virtual_period
        .filter(|_| base_kanji_words >= 2)
        .and_then(|period_left| {
            top_k
                .iter()
                .enumerate()
                .skip(1)
                .filter(|&(_, &c_idx)| {
                    let p = &paths[c_idx];
                    p.words.iter().any(|w| contains_kanji(&w.surface))
                        && p.words.last().is_some_and(|w| {
                            period_vs_eos_gap(view, w.right, period_left)
                                <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
                        })
                })
                .map(|(r, _)| adjusted_scores[r])
                .fold(None, |acc: Option<f64>, s| {
                    Some(acc.map_or(s, |a| a.max(s)))
                })
        });

    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        if let Some(cap) = best_kanji_predicate_adjusted {
            if !paths[idx].words.iter().any(|w| contains_kanji(&w.surface)) {
                adjusted_scores[rank] = adjusted_scores[rank].min(cap);
            }
        }
        let splits_kana =
            should_clamp_to_base_score_with_context(view, base_path, &paths[idx], left_context);
        if splits_kana {
            adjusted_scores[rank] = adjusted_scores[rank].min(base_adjusted);
        } else if enable_recombination {
            let edits_slice = topk_edits.get(rank).map_or(&[][..], Vec::as_slice);
            let tapered = compute_tapered_effective_base_cost(
                view,
                &base_ref,
                p0_orig,
                base_path.words.len(),
                None,
                TaperCandInput {
                    path: &paths[idx],
                    eff_cost: orig_base_costs[rank],
                    prior: priors[rank],
                    edits: edits_slice,
                    splits_clamped: false,
                },
                left_context,
            );
            if tapered != orig_base_costs[rank] {
                orig_base_costs[rank] = tapered;
                base_costs[idx] = tapered;
            }
        }
    }
    let max_score = adjusted_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut scored_by_path: Vec<Option<f64>> = vec![None; paths.len()];
    let mut best_topk = i64::MAX;
    let mut best_normal_rank = 0usize;
    for (rank, (&idx, &score)) in top_k.iter().zip(adjusted_scores.iter()).enumerate() {
        scored_by_path[idx] = Some(score);
        let lm_penalty = saturating_lm_penalty(max_score - score, alpha);
        base_costs[idx] = base_costs[idx].saturating_add(lm_penalty);
        if base_costs[idx] < best_topk {
            best_topk = base_costs[idx];
            best_normal_rank = rank;
        }
    }
    let winner_orig = orig_base_costs[best_normal_rank];
    let zero_point_shift = best_topk.saturating_sub(winner_orig).max(0);
    let floor = best_topk.saturating_add(1);
    for (j, cost) in base_costs.iter_mut().enumerate() {
        if scored_by_path[j].is_none() {
            *cost = cost.saturating_add(zero_point_shift).max(floor);
        }
    }

    if !enable_recombination {
        return (
            LmRerankOutcome::Scored {
                scores: scored_by_path,
                virtual_period,
                bos_period_anchor,
            },
            None,
        );
    }

    // Zero-cost first-order factorized recombination across strictly
    // non-overlapping single-span morpheme neighbors (both across segments and
    // within multi-word compound segments) already scored inside `top_k`.
    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, base_words);

    struct SpanEdit {
        start: usize,
        end: usize,
        seg_idx: usize,
        net_delta: i64,
        alt_surf: String,
    }

    let p0_orig_cost = orig_base_costs[0];
    let mut candidate_edits: Vec<SpanEdit> = Vec::new();
    for (rank, edits) in topk_edits.into_iter().enumerate().skip(1) {
        if edits.len() != 1 {
            continue;
        }
        let ((e_start, e_end), alt_surf) = edits.into_iter().next().unwrap();
        let Some(seg_idx) = seg_byte_ranges
            .iter()
            .position(|&(s_start, s_end)| s_start <= e_start && e_start < e_end && e_end <= s_end)
        else {
            continue;
        };
        let delta_cost = orig_base_costs[rank].saturating_sub(p0_orig_cost);
        let delta_lm = adjusted_scores[rank] - base_adjusted;
        let net_delta = delta_cost.saturating_sub((delta_lm * alpha).round() as i64);
        if net_delta <= -RECOMB_MIN_EDIT_GAIN {
            candidate_edits.push(SpanEdit {
                start: e_start,
                end: e_end,
                seg_idx,
                net_delta,
                alt_surf,
            });
        }
    }

    // Greedily pick strongest non-overlapping span edits (`net_delta` most negative first).
    candidate_edits.sort_by(|a, b| {
        a.net_delta
            .cmp(&b.net_delta)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });
    let mut chosen_edits: Vec<SpanEdit> = Vec::new();
    for ed in candidate_edits {
        let overlaps = chosen_edits
            .iter()
            .any(|c| ed.start < c.end && c.start < ed.end);
        if !overlaps {
            chosen_edits.push(ed);
        }
    }

    let factorized = if chosen_edits.len() >= 2 {
        let best_normal_gain = orig_base_costs[best_normal_rank]
            .saturating_sub(p0_orig_cost)
            .saturating_sub(
                ((adjusted_scores[best_normal_rank] - base_adjusted) * alpha).round() as i64,
            );
        let recomb_gain: i64 = chosen_edits
            .iter()
            .fold(0i64, |acc, ed| acc.saturating_add(ed.net_delta));
        if recomb_gain < best_normal_gain {
            chosen_edits.sort_by_key(|ed| ed.start);
            let mut replacements: Vec<(usize, String)> = Vec::new();
            let mut recombined_surface = String::new();
            for (seg_idx, w_range) in base_path.segments.iter().enumerate() {
                let w_end_bound = w_range.end.min(base_words.len());
                if w_range.start >= w_end_bound {
                    continue;
                }
                let has_edit = chosen_edits.iter().any(|ed| ed.seg_idx == seg_idx);
                if !has_edit {
                    for &(_, _, w_surf) in &base_words[w_range.start..w_end_bound] {
                        recombined_surface.push_str(w_surf);
                    }
                    continue;
                }
                let mut seg_surf = String::new();
                let mut wi = w_range.start;
                while wi < w_end_bound {
                    let (w_start, _w_end) = base_words[wi].0;
                    if let Some(ed) = chosen_edits
                        .iter()
                        .find(|ed| ed.seg_idx == seg_idx && ed.start == w_start)
                    {
                        seg_surf.push_str(&ed.alt_surf);
                        let prev_wi = wi;
                        while wi < w_end_bound && base_words[wi].0 .1 <= ed.end {
                            wi += 1;
                        }
                        if wi == prev_wi {
                            wi += 1;
                        }
                    } else {
                        seg_surf.push_str(base_words[wi].2);
                        wi += 1;
                    }
                }
                recombined_surface.push_str(&seg_surf);
                replacements.push((seg_idx, seg_surf));
            }
            if owned_surfaces.iter().any(|s| s == &recombined_surface) {
                None
            } else {
                Some(FactorizedOverride {
                    base_path_idx: base_idx,
                    replacements,
                })
            }
        } else {
            None
        }
    } else {
        None
    };

    (
        LmRerankOutcome::Scored {
            scores: scored_by_path,
            virtual_period,
            bos_period_anchor,
        },
        factorized,
    )
}

/// True when `cand` splits any aligned kanji-bearing word span of `base` into
/// strictly more words AND strictly more kanji-bearing words than `base` had on
/// that span (e.g. `開放 -> 開 + 放`). Converting a pure-kana span (`0` kanji in
/// `base`) into dictionary words, or forming a compound/sub-compound explicitly
/// attested in `active_ctx` (e.g. `準年 -> 閏+年` under `閏年表示`, or
/// `構成比 -> 恒星+日` under `恒星時`), is NOT compound shredding.
#[allow(dead_code)]
pub(super) fn shreds_kanji_compound(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    shreds_kanji_compound_with_context(view, base, cand, None)
}

pub(super) fn shreds_kanji_compound_with_context(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
    active_ctx: Option<&str>,
) -> bool {
    let ranking = view.ranking();
    let base_total_chars: usize = base.words.iter().map(|w| w.reading.chars().count()).sum();
    let mut bi = 0usize;
    let mut ci = 0usize;
    while bi < base.words.len() && ci < cand.words.len() {
        if base.words[bi] == cand.words[ci] {
            bi += 1;
            ci += 1;
            continue;
        }
        let b_start = bi;
        let c_start = ci;
        let mut b_bytes = base.words[bi].reading.len();
        let mut c_bytes = cand.words[ci].reading.len();
        bi += 1;
        ci += 1;
        while b_bytes != c_bytes {
            if b_bytes < c_bytes && bi < base.words.len() {
                b_bytes += base.words[bi].reading.len();
                bi += 1;
            } else if c_bytes < b_bytes && ci < cand.words.len() {
                c_bytes += cand.words[ci].reading.len();
                ci += 1;
            } else {
                return true;
            }
        }
        let b_kanji = base.words[b_start..bi]
            .iter()
            .filter(|w| contains_kanji(&w.surface))
            .count();
        let c_kanji = cand.words[c_start..ci]
            .iter()
            .filter(|w| contains_kanji(&w.surface))
            .count();
        if b_kanji > 0 && c_kanji > b_kanji && (ci - c_start) > (bi - b_start) {
            let prompted = active_ctx.is_some_and(|ctx| {
                let span_surf: String = cand.words[c_start..ci]
                    .iter()
                    .map(|w| w.surface.as_str())
                    .collect();
                (span_surf.chars().count() >= 2 && ctx.contains(&span_surf))
                    || cand.words[c_start..ci].iter().any(|w| {
                        w.from_dictionary
                            && w.surface.chars().count() >= 2
                            && w.surface.chars().all(is_kanji_char)
                            && ctx.contains(&w.surface)
                    })
            });
            let b_span_chars: usize = base.words[b_start..bi]
                .iter()
                .map(|w| w.surface.chars().count())
                .sum();
            let all_multi_kanji_compounds = b_span_chars >= 6
                && cand.words[c_start..ci].iter().all(|w| {
                    w.from_dictionary
                        && (!contains_kanji(&w.surface) || w.surface.chars().count() >= 2)
                });
            let max_allowed_segs = base.segments.len() + usize::from(all_multi_kanji_compounds);
            let non_shredding_composed = ((base.segments.len() >= 3 && base_total_chars >= 21)
                || (active_ctx.is_some_and(|c| c.chars().count() >= 15) && base_total_chars >= 5))
                && b_span_chars >= 3
                && cand.segments.len() <= max_allowed_segs
                && cand.words[c_start..ci].iter().all(|w| w.from_dictionary)
                && cand.words[c_start..ci]
                    .iter()
                    .any(|w| contains_kanji(&w.surface) && w.surface.chars().count() >= 2)
                && cand.words[c_start..ci].iter().all(|w| {
                    !contains_kanji(&w.surface)
                        || w.surface.chars().count() >= 2
                        || (ranking.as_ref().is_some_and(|r| {
                            !matches!(
                                r.pos_class(w.left),
                                crate::dict::ranking::POS_NOMINAL
                                    | crate::dict::ranking::POS_PROPER_NOUN
                            )
                        }) && word_heteronym_log_reading_prior(view, w) >= -0.4)
                });
            if !prompted && !non_shredding_composed {
                return true;
            }
        }
    }
    false
}

/// Builds an exact production [`InspectedShortlist`] snapshot matching
/// [`apply_lm_rerank_factorized_with_bias`] without invoking an LM.
pub(super) fn build_inspected_shortlist(
    view: View<'_>,
    base_costs: &[i64],
    paths: &[SentencePath],
    left_context: Option<&str>,
    enable_recombination: bool,
    bias_priority: &[usize],
) -> Option<InspectedShortlist> {
    if paths.len() <= 1 || base_costs.len() != paths.len() {
        return None;
    }
    let mut prior_cache = WordPriorCache::default();
    let sort_costs = compute_shortlist_sort_costs(
        view,
        paths,
        base_costs,
        left_context,
        enable_recombination,
        &mut prior_cache,
    );
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&idx| (sort_costs[idx], idx));
    let shortlist = select_diverse_lm_shortlist(
        view,
        ShortlistSelectArgs {
            paths,
            raw_base_costs: base_costs,
            base_costs: &sort_costs,
            order: &order,
            enable_diversity: enable_recombination,
            bias_priority,
            left_context,
        },
    );
    let top_k = shortlist.as_slice();
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let raw_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let mut eff_costs = raw_costs.clone();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();
    let base_reading: String = base_path.words.iter().map(|w| w.reading.as_str()).collect();

    let virtual_period = unpunctuated_clause_final_period_id(view, paths, top_k);
    let scoring_reading = if virtual_period.is_some() {
        format!("{base_reading}。")
    } else {
        base_reading
    };
    let scoring_surfaces: Vec<String> = if virtual_period.is_some() {
        owned_surfaces.iter().map(|s| format!("{s}。")).collect()
    } else {
        owned_surfaces.clone()
    };

    if let Some(period_left) = virtual_period {
        let top_gaps: Vec<i64> = top_k
            .iter()
            .map(|&idx| {
                paths[idx]
                    .words
                    .last()
                    .map_or(0, |w| period_vs_eos_gap(view, w.right, period_left))
            })
            .collect();
        let min_gap = top_gaps.iter().copied().min().unwrap_or(0);
        for (rank, &gap) in top_gaps.iter().enumerate() {
            let delta = gap.saturating_sub(min_gap).max(0);
            eff_costs[rank] = eff_costs[rank].saturating_add(delta);
        }
    }

    let base_ref = TaperRefPath::new(view, base_path, &mut prior_cache);
    let mut priors: Vec<f64> = Vec::with_capacity(top_k.len());
    priors.push(base_ref.prior);
    for &idx in &top_k[1..] {
        priors.push(prior_cache.path_prior(view, &paths[idx]));
    }
    let p0_orig = eff_costs[0];
    let topk_edits: Vec<Vec<(ReadingSpan, String)>> = if enable_recombination {
        top_k
            .iter()
            .enumerate()
            .map(|(rank, &idx)| {
                if rank == 0 {
                    Vec::new()
                } else {
                    extract_disjoint_word_span_edits(&base_ref.words, &paths[idx])
                }
            })
            .collect()
    } else {
        vec![Vec::new(); top_k.len()]
    };

    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let mut splits_flags = vec![false; top_k.len()];
    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        let splits_kana =
            should_clamp_to_base_score_with_context(view, base_path, &paths[idx], left_context);
        splits_flags[rank] = splits_kana;
        if !splits_kana && enable_recombination {
            let edits_slice = topk_edits.get(rank).map_or(&[][..], Vec::as_slice);
            eff_costs[rank] = compute_tapered_effective_base_cost(
                view,
                &base_ref,
                p0_orig,
                base_path.words.len(),
                None,
                TaperCandInput {
                    path: &paths[idx],
                    eff_cost: eff_costs[rank],
                    prior: priors[rank],
                    edits: edits_slice,
                    splits_clamped: false,
                },
                left_context,
            );
        }
    }

    let alpha = effective_lm_alpha(left_context, base_path.segments.len());
    let candidates = top_k
        .iter()
        .enumerate()
        .map(|(rank, &idx)| {
            let single_span_edit = topk_edits
                .get(rank)
                .filter(|e| e.len() == 1)
                .and_then(|e| e.first().cloned());
            InspectedShortlistCandidate {
                surface: owned_surfaces[rank].clone(),
                scoring_surface: scoring_surfaces[rank].clone(),
                lattice_cost: paths[idx].cost,
                raw_base_cost: raw_costs[rank],
                effective_base_cost: eff_costs[rank],
                prior_offset: LM_HETERONYM_PRIOR_GAMMA * priors[rank],
                splits_kana_heteronym: splits_flags[rank],
                single_span_edit,
            }
        })
        .collect();

    Some(InspectedShortlist {
        lm_left_context: active_ctx.unwrap_or("").to_owned(),
        scoring_reading,
        alpha,
        virtual_period: virtual_period.is_some(),
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_kana_filler_context_damps_only_single_segment_unanchored_hedges() {
        assert!(is_weak_kana_filler_only_context("ちょ、なんか"));
        assert!(is_weak_kana_filler_only_context("なんか"));
        assert!(is_weak_kana_filler_only_context("あの、なんか"));
        assert!(is_weak_kana_filler_only_context("えっと、"));

        // Content scripts (kanji, katakana, ASCII/fullwidth alphanumerics) or
        // trailing case/adnominal bridge particles are NOT weak filler contexts.
        assert!(!is_weak_kana_filler_only_context("メールの"));
        assert!(!is_weak_kana_filler_only_context("仮面ライダーに"));
        assert!(!is_weak_kana_filler_only_context("ヒーローに"));
        assert!(!is_weak_kana_filler_only_context(
            "さっき送ったんだけど。ちょ、なんか"
        ));
        assert!(!is_weak_kana_filler_only_context("きのうの"));
        assert!(!is_weak_kana_filler_only_context("これに"));
        assert!(!is_weak_kana_filler_only_context("PR123"));
        assert!(!is_weak_kana_filler_only_context("𠮷の"));
        assert!(!is_weak_kana_filler_only_context("ﾃｽﾄ"));
        assert!(!is_weak_kana_filler_only_context(""));

        assert_eq!(
            effective_lm_alpha(Some("ちょ、なんか"), 1),
            LM_WEAK_FILLER_SINGLE_SEG_ALPHA
        );
        // Multi-segment inputs and substantive/case-bridged 1-segment inputs keep full alpha.
        assert_eq!(
            effective_lm_alpha(Some("ちょ、なんか"), 2),
            LM_CTX_RERANK_ALPHA
        );
        assert_eq!(effective_lm_alpha(Some("メールの"), 1), LM_CTX_RERANK_ALPHA);
        assert_eq!(effective_lm_alpha(Some("きのうの"), 1), LM_CTX_RERANK_ALPHA);
        assert_eq!(effective_lm_alpha(None, 1), LM_RERANK_ALPHA);
    }
}
