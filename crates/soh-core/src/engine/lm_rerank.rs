//! Whole-sentence language-model reranking, Bayesian same-POS heteronym reading
//! priors, unpunctuated clause-final virtual-period disambiguation, and
//! zero-cost first-order top-K segment recombination.

use std::collections::{HashMap, HashSet};

use crate::candidate::{SentencePath, SentenceReranker, Word};
use crate::dict::{IndexKind, View};

use super::{LM_CTX_RERANK_ALPHA, LM_RERANK_ALPHA, LM_RERANK_BUDGET_MS, LM_RERANK_TOP_K};

/// Natural-log cost scale of Mozc/Soh dictionary unigram costs (`-500 * ln(p)`).
pub(super) const MOZC_COST_SCALE: f64 = 500.0;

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
/// Maximum candidates admitted into the diverse prefix-tree-budgeted LM shortlist.
const MAX_DIVERSE_SHORTLIST_K: usize = 16;

/// Target character budget for extra causal prefix-tree candidates beyond
/// [`LM_RERANK_TOP_K`].
const MAX_SHORTLIST_TREE_CHARS: usize = 360;

/// Static dictionary cost gap knees above which primary-reading non-fragmenting
/// lexical alternatives taper excess Mozc unigram rarity, offsetting unigram
/// double-counting between Mozc (`-500 ln P(w)`) and `Soh-LM`.
/// Short 1–2 segment inputs retain a higher static knee (`750`) because a
/// short context-free phrase provides limited intra-sentence conditioning,
/// whereas 3+ segment sentences provide full multi-clause syntactic context.
const STATIC_RARITY_TAPER_KNEE_SHORT: i64 = 750;
const STATIC_RARITY_TAPER_NUM_SHORT: i64 = 60;
const STATIC_RARITY_TAPER_KNEE_MULTI_CLAUSE: i64 = 450;
const STATIC_RARITY_TAPER_NUM_MULTI_CLAUSE: i64 = 52;
const STATIC_RARITY_TAPER_KNEE_CTX: i64 = 850;
const STATIC_RARITY_TAPER_NUM_CTX: i64 = 55;
const STATIC_RARITY_TAPER_DEN: i64 = 100;

/// Minimum net cost improvement (`net_delta <= -RECOMB_MIN_EDIT_GAIN`, ~0.51–0.64 nats)
/// required for an individual single-span edit to participate in unverified
/// multi-span first-order recombination, preventing marginal tie noise from
/// piggybacking onto clean single-edit winners.
const DIVERSE_PASS1_MAX_COST_GAP: i64 = 3_400;
const DIVERSE_EXTRA_SLOT_MAX_COST_GAP: i64 = 4_000;
const RECOMB_MIN_EDIT_GAIN: i64 = 75;

const UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX: i64 = 1_000;

pub(super) enum LmRerankOutcome {
    Skipped,
    TimedOut,
    Scored {
        scores: Vec<Option<f64>>,
        virtual_period: Option<u16>,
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
/// For standalone common nominals (`POS_NOMINAL`), compares the gauge-invariant
/// boundary-folded CRF unigram energy `conn(BOS, l) + cost + conn(r, EOS)`
/// across all `POS_NOMINAL` entries sharing `word.surface` so fine-grained
/// Mozc nominal subcategories (`名詞,一般` vs `名詞,サ変接続` / `形容動詞語幹` /
/// `副詞可能` / `非自立`) cannot hide secondary readings (e.g. `ほか -> 外`,
/// `ぴんふ -> 平和`, `ひとごと -> 人事`), while excluding bound affixes
/// (`接尾`/`接頭詞`), proper nouns (`固有名詞`), and cross-conjugation verb stems.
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
    let word_is_nominal = ranking
        .as_ref()
        .is_some_and(|r| r.pos_class(word.left) == crate::dict::ranking::POS_NOMINAL);

    let mut min_energy: Option<i64> = None;
    let mut target_energy: Option<i64> = None;
    view.for_each_entry(IndexKind::Surface, surface_key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        let same_pos = class.left == word.left && class.right == word.right;
        let both_nominal = word_is_nominal
            && ranking
                .as_ref()
                .is_some_and(|r| r.pos_class(class.left) == crate::dict::ranking::POS_NOMINAL);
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
    let fallback_energy = if word_is_nominal {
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
pub(super) fn heteronym_log_reading_prior(view: View<'_>, path: &SentencePath) -> f64 {
    path.words
        .iter()
        .map(|word| word_heteronym_log_reading_prior(view, word))
        .sum()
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
                && word_heteronym_log_reading_prior(view, cw) < 0.0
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
/// both Bayesian heteronym reading priors and the lexicalized kana-word split
/// guard (`こんにちは` vs `今日+は`), and returns `(best_rank_in_subset, best_adjusted_score)`.
pub(super) fn score_subset_with_lm(
    view: View<'_>,
    paths: &[SentencePath],
    base_costs: &[i64],
    subset_indices: &[usize],
    batch_indices: &[usize],
    batch_scores: &[f32],
    alpha: f64,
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
        if splits_kana_word_into_secondary_heteronym(view, base_path, &paths[path_idx]) {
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

type ReadingSpan = (usize, usize);

/// Decomposes the difference between `base` and `cand` into minimal disjoint
/// reading-byte spans `((byte_start, byte_end), cand_sub_surface)` separated by
/// unchanged aligned base words.
///
/// Works uniformly across single-word homophones, intra-bunsetsu compound
/// variations, and cross-bunsetsu resegmentations.
fn extract_disjoint_word_span_edits(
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
fn is_auxiliary_kanji_inflation(
    base_reading_slice: &str,
    base_surf: &str,
    cand_surf: &str,
) -> bool {
    matches!(
        (base_reading_slice, base_surf, cand_surf),
        ("いる", "いる", "居る")
            | ("いた", "いた", "居た")
            | ("いて", "いて", "居て")
            | ("こと", "こと", "事")
            | ("もの", "もの", "物")
            | ("ため", "ため", "為")
            | ("もらう", "もらう", "貰う")
            | ("もらって", "もらって", "貰って")
            | ("できる", "できる", "出来る")
            | ("できた", "できた", "出来た")
            | ("ない", "ない", "無い")
    )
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
fn select_diverse_lm_shortlist(
    paths: &[SentencePath],
    base_costs: &[i64],
    order: &[usize],
    enable_diversity: bool,
    bias_priority: &[usize],
) -> Vec<usize> {
    if !enable_diversity || order.len() <= LM_RERANK_TOP_K {
        return order[..order.len().min(LM_RERANK_TOP_K)].to_vec();
    }
    let base_idx = order[0];
    let base_path = &paths[base_idx];
    let base_cost = base_costs[base_idx];

    let mut base_words: Vec<((usize, usize), &str, &str)> =
        Vec::with_capacity(base_path.words.len());
    let mut base_reading = String::new();
    let mut b_pos = 0usize;
    for w in &base_path.words {
        let start = b_pos;
        b_pos += w.reading.len();
        base_reading.push_str(&w.reading);
        base_words.push(((start, b_pos), w.reading.as_str(), w.surface.as_str()));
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
    type RankedCandEdits = (usize, Vec<SpanEdit>, bool);

    let cand_edits: Vec<RankedCandEdits> = order[1..]
        .iter()
        .map(|&idx| {
            let edits = extract_disjoint_word_span_edits(&base_words, &paths[idx]);
            let is_aux_only = edits.len() == 1 && {
                let (span, ref c_surf) = edits[0];
                let r_slice = base_reading.get(span.0..span.1).unwrap_or("");
                let b_surf = base_surface_by_span.get(&span).map_or("", String::as_str);
                is_auxiliary_kanji_inflation(r_slice, b_surf, c_surf)
            };
            (idx, edits, is_aux_only)
        })
        .collect();

    let mut selected: Vec<usize> = Vec::with_capacity(MAX_DIVERSE_SHORTLIST_K);
    selected.push(base_idx);
    let mut admitted_flag = vec![false; paths.len()];
    admitted_flag[base_idx] = true;
    let mut admitted_chars: Vec<Vec<char>> = vec![base_path.surface().chars().collect()];
    let base_char_len = admitted_chars[0].len();
    let max_k = if base_char_len >= 46 {
        9
    } else if base_char_len >= 34 {
        12
    } else {
        MAX_DIVERSE_SHORTLIST_K
    };
    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, &base_words);
    let mut tree_chars = base_char_len;
    let mut span_counts: HashMap<ReadingSpan, usize> = HashMap::new();
    let mut covered_edits: HashSet<(ReadingSpan, String)> = HashSet::new();

    let admit = |idx: usize,
                 edits: &[(ReadingSpan, String)],
                 selected: &mut Vec<usize>,
                 admitted_flag: &mut [bool],
                 admitted_chars: &mut Vec<Vec<char>>,
                 tree_chars: &mut usize,
                 span_counts: &mut HashMap<ReadingSpan, usize>,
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
            if let Some((_, edits, _)) = cand_edits.iter().find(|&&(i, _, _)| i == b_idx) {
                admit(
                    b_idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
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
    for &(idx, ref edits, is_aux_only) in &cand_edits {
        if selected.len() >= LM_RERANK_TOP_K {
            break;
        }
        if admitted_flag[idx] || is_aux_only {
            continue;
        }
        if edits.len() >= 2 && edits.iter().all(|e| covered_edits.contains(e)) {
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
            &mut covered_edits,
        );
    }

    // 3. Pass 1 (Clause/Morpheme Breadth in slots `8..max_k`): admit every remaining
    // untouched lexical span's #1 single-span confusion-set probe within
    // `DIVERSE_PASS1_MAX_COST_GAP` and `MAX_SHORTLIST_TREE_CHARS`.
    for &(idx, ref edits, is_aux_only) in &cand_edits {
        if admitted_flag[idx] || is_aux_only || selected.len() >= max_k {
            continue;
        }
        if base_costs[idx].saturating_sub(base_cost) > DIVERSE_PASS1_MAX_COST_GAP {
            break;
        }
        if edits.len() == 1 && span_counts.get(&edits[0].0).copied().unwrap_or(0) == 0 {
            let c_chars: Vec<char> = paths[idx].surface().chars().collect();
            let added = marginal_tree_chars(&admitted_chars, &c_chars);
            if selected.len() < LM_RERANK_TOP_K || tree_chars + added <= MAX_SHORTLIST_TREE_CHARS {
                admit(
                    idx,
                    edits,
                    &mut selected,
                    &mut admitted_flag,
                    &mut admitted_chars,
                    &mut tree_chars,
                    &mut span_counts,
                    &mut covered_edits,
                );
            }
        }
    }

    // 4. Pass 2 (Depth & Resegmentations in remaining slots up to `max_k`):
    // secondary single-span lexical contenders (up to 4 per span) & uncovered
    // multi-span/resegmentation paths within `MAX_SHORTLIST_TREE_CHARS`.
    for &(idx, ref edits, is_aux_only) in &cand_edits {
        if admitted_flag[idx] || selected.len() >= max_k {
            continue;
        }
        if is_aux_only && selected.len() >= LM_RERANK_TOP_K {
            continue;
        }
        if edits.len() == 1 && span_counts.get(&edits[0].0).copied().unwrap_or(0) >= 4 {
            continue;
        }
        if edits.len() >= 2 && edits.iter().all(|e| covered_edits.contains(e)) {
            continue;
        }
        let gap = base_costs[idx].saturating_sub(base_cost);
        let c_chars: Vec<char> = paths[idx].surface().chars().collect();
        let added = marginal_tree_chars(&admitted_chars, &c_chars);
        let allow = if selected.len() < LM_RERANK_TOP_K {
            true
        } else {
            gap <= DIVERSE_EXTRA_SLOT_MAX_COST_GAP && tree_chars + added <= MAX_SHORTLIST_TREE_CHARS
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
                &mut covered_edits,
            );
        }
    }

    // 5. Pass 3: Always guarantee at least `LM_RERANK_TOP_K` candidates when available.
    if selected.len() < LM_RERANK_TOP_K {
        for &(idx, ref edits, _) in &cand_edits {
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
    if paths.len() <= 1 || base_costs.len() != paths.len() {
        return (LmRerankOutcome::Skipped, None);
    }
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&idx| (base_costs[idx], idx));
    let shortlist = select_diverse_lm_shortlist(
        paths,
        base_costs,
        &order,
        enable_recombination,
        bias_priority,
    );
    let top_k = shortlist.as_slice();
    let k = top_k.len();
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let mut orig_base_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();
    let base_reading: String = base_path
        .words
        .iter()
        .map(|w| w.reading.as_str())
        .collect();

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
    let alpha = match left_context {
        Some(ctx) if !ctx.is_empty() => LM_CTX_RERANK_ALPHA,
        _ => LM_RERANK_ALPHA,
    };
    let scores = reranker.score_candidates_with_reading(
        left_context,
        scoring_reading,
        &surface_refs,
        LM_RERANK_BUDGET_MS,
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

    let priors: Vec<f64> = top_k
        .iter()
        .map(|&idx| heteronym_log_reading_prior(view, &paths[idx]))
        .collect();
    let mut adjusted_scores: Vec<f64> = scores
        .iter()
        .zip(priors.iter())
        .map(|(&score, &prior)| f64::from(score) + LM_HETERONYM_PRIOR_GAMMA * prior)
        .collect();
    let base_adjusted = adjusted_scores[0];
    let p0_orig = orig_base_costs[0];
    let base_kanji_words = base_path
        .words
        .iter()
        .filter(|w| contains_kanji(&w.surface))
        .count();
    let mut base_words: Vec<((usize, usize), &str, &str)> =
        Vec::with_capacity(base_path.words.len());
    let mut b_pos = 0usize;
    for w in &base_path.words {
        let start = b_pos;
        b_pos += w.reading.len();
        base_words.push(((start, b_pos), w.reading.as_str(), w.surface.as_str()));
    }
    let topk_edits: Vec<Vec<(ReadingSpan, String)>> = if enable_recombination {
        top_k
            .iter()
            .enumerate()
            .map(|(rank, &idx)| {
                if rank == 0 {
                    Vec::new()
                } else {
                    extract_disjoint_word_span_edits(&base_words, &paths[idx])
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let multi_clause = base_path.segments.len() >= 3;
    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        let splits_kana = splits_kana_word_into_secondary_heteronym(view, base_path, &paths[idx]);
        let edit_count = topk_edits.get(rank).map_or(0, Vec::len);
        let is_taper_edit = edit_count == 1
            || (edit_count == 2 && multi_clause)
            || (edit_count == 3 && base_path.segments.len() >= 4);
        let allow_plus_one_decomp = active_ctx.is_none() || multi_clause;
        let non_fragmenting = paths[idx].words.len() <= base_path.words.len()
            || (allow_plus_one_decomp
                && edit_count == 1
                && paths[idx].words.len() == base_path.words.len() + 1
                && paths[idx].segments.len() <= base_path.segments.len()
                && paths[idx]
                    .words
                    .iter()
                    .filter(|w| contains_kanji(&w.surface))
                    .count()
                    <= base_kanji_words);
        let has_context_for_taper = active_ctx.is_some() || base_path.words.len() >= 2;
        if splits_kana {
            adjusted_scores[rank] = adjusted_scores[rank].min(base_adjusted);
        } else if enable_recombination
            && is_taper_edit
            && has_context_for_taper
            && priors[rank] >= priors[0] - 0.5
            && non_fragmenting
        {
            let (base_knee, num) = if multi_clause {
                (
                    STATIC_RARITY_TAPER_KNEE_MULTI_CLAUSE,
                    STATIC_RARITY_TAPER_NUM_MULTI_CLAUSE,
                )
            } else if active_ctx.is_some() {
                (STATIC_RARITY_TAPER_KNEE_CTX, STATIC_RARITY_TAPER_NUM_CTX)
            } else {
                (
                    STATIC_RARITY_TAPER_KNEE_SHORT,
                    STATIC_RARITY_TAPER_NUM_SHORT,
                )
            };
            let knee = base_knee.saturating_mul(edit_count as i64);
            let raw_gap = orig_base_costs[rank].saturating_sub(p0_orig);
            let lattice_gap = paths[idx].cost.saturating_sub(base_path.cost).max(0);
            let static_part = raw_gap.min(lattice_gap);
            if static_part > knee {
                let pair_part = raw_gap - static_part;
                let excess = static_part - knee;
                let tapered_static = knee + (excess * num) / STATIC_RARITY_TAPER_DEN;
                orig_base_costs[rank] =
                    p0_orig.saturating_add(tapered_static.saturating_add(pair_part));
                base_costs[idx] = orig_base_costs[rank];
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
            },
            None,
        );
    }

    // Zero-cost first-order factorized recombination across strictly
    // non-overlapping single-span morpheme neighbors (both across segments and
    // within multi-word compound segments) already scored inside `top_k`.
    let seg_byte_ranges = segment_reading_byte_ranges(&base_path.segments, &base_words);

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
        },
        factorized,
    )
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
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by_key(|&idx| (base_costs[idx], idx));
    let shortlist = select_diverse_lm_shortlist(
        paths,
        base_costs,
        &order,
        enable_recombination,
        bias_priority,
    );
    let top_k = shortlist.as_slice();
    let base_idx = top_k[0];
    let base_path = &paths[base_idx];

    let raw_costs: Vec<i64> = top_k.iter().map(|&idx| base_costs[idx]).collect();
    let mut eff_costs = raw_costs.clone();
    let owned_surfaces: Vec<String> = top_k.iter().map(|&idx| paths[idx].surface()).collect();
    let base_reading: String = base_path
        .words
        .iter()
        .map(|w| w.reading.as_str())
        .collect();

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

    let priors: Vec<f64> = top_k
        .iter()
        .map(|&idx| heteronym_log_reading_prior(view, &paths[idx]))
        .collect();
    let p0_orig = eff_costs[0];
    let base_kanji_words = base_path
        .words
        .iter()
        .filter(|w| contains_kanji(&w.surface))
        .count();
    let mut base_words: Vec<((usize, usize), &str, &str)> =
        Vec::with_capacity(base_path.words.len());
    let mut b_pos = 0usize;
    for w in &base_path.words {
        let start = b_pos;
        b_pos += w.reading.len();
        base_words.push(((start, b_pos), w.reading.as_str(), w.surface.as_str()));
    }
    let topk_edits: Vec<Vec<(ReadingSpan, String)>> = if enable_recombination {
        top_k
            .iter()
            .enumerate()
            .map(|(rank, &idx)| {
                if rank == 0 {
                    Vec::new()
                } else {
                    extract_disjoint_word_span_edits(&base_words, &paths[idx])
                }
            })
            .collect()
    } else {
        vec![Vec::new(); top_k.len()]
    };

    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let multi_clause = base_path.segments.len() >= 3;
    let mut splits_flags = vec![false; top_k.len()];
    for (rank, &idx) in top_k.iter().enumerate().skip(1) {
        let splits_kana = splits_kana_word_into_secondary_heteronym(view, base_path, &paths[idx]);
        splits_flags[rank] = splits_kana;
        let edit_count = topk_edits.get(rank).map_or(0, Vec::len);
        let is_taper_edit = edit_count == 1
            || (edit_count == 2 && multi_clause)
            || (edit_count == 3 && base_path.segments.len() >= 4);
        let allow_plus_one_decomp = active_ctx.is_none() || multi_clause;
        let non_fragmenting = paths[idx].words.len() <= base_path.words.len()
            || (allow_plus_one_decomp
                && edit_count == 1
                && paths[idx].words.len() == base_path.words.len() + 1
                && paths[idx].segments.len() <= base_path.segments.len()
                && paths[idx]
                    .words
                    .iter()
                    .filter(|w| contains_kanji(&w.surface))
                    .count()
                    <= base_kanji_words);
        let has_context_for_taper = active_ctx.is_some() || base_path.words.len() >= 2;
        if !splits_kana
            && enable_recombination
            && is_taper_edit
            && has_context_for_taper
            && priors[rank] >= priors[0] - 0.5
            && non_fragmenting
        {
            let (base_knee, num) = if multi_clause {
                (
                    STATIC_RARITY_TAPER_KNEE_MULTI_CLAUSE,
                    STATIC_RARITY_TAPER_NUM_MULTI_CLAUSE,
                )
            } else if active_ctx.is_some() {
                (STATIC_RARITY_TAPER_KNEE_CTX, STATIC_RARITY_TAPER_NUM_CTX)
            } else {
                (
                    STATIC_RARITY_TAPER_KNEE_SHORT,
                    STATIC_RARITY_TAPER_NUM_SHORT,
                )
            };
            let knee = base_knee.saturating_mul(edit_count as i64);
            let raw_gap = eff_costs[rank].saturating_sub(p0_orig);
            let lattice_gap = paths[idx].cost.saturating_sub(base_path.cost).max(0);
            let static_part = raw_gap.min(lattice_gap);
            if static_part > knee {
                let pair_part = raw_gap - static_part;
                let excess = static_part - knee;
                let tapered_static = knee + (excess * num) / STATIC_RARITY_TAPER_DEN;
                eff_costs[rank] = p0_orig.saturating_add(tapered_static.saturating_add(pair_part));
            }
        }
    }

    let alpha = if active_ctx.is_some() {
        LM_CTX_RERANK_ALPHA
    } else {
        LM_RERANK_ALPHA
    };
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
