//! Bayesian same-POS heteronym reading priors (`WordPriorCache`), static rarity
//! tapering (`TaperRefPath`), and morphosyntactic clamping guards shared across
//! Stage-4 Pass 1, Pass 2/3 beam refinement, Stage 5/7 vetoes, and stray-typo recovery.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::candidate::{SentencePath, Word};
use crate::dict::{IndexKind, View};

use super::scoring_ctx::{
    contains_kanji, is_kanji_char, is_weak_kana_filler_only_context, lookup_period_left_id,
    period_vs_eos_gap, UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX,
};

/// Natural-log cost scale of Mozc/Soh dictionary unigram costs (`-500 * ln(p)`).
pub(super) const MOZC_COST_SCALE: f64 = 500.0;

/// Damping weight on the Bayesian same-POS reading-given-surface prior
/// `log P(reading | surface, left, right)` added to surface-only LM log-scores.
pub(super) const LM_HETERONYM_PRIOR_GAMMA: f64 = 0.5;

/// Static dictionary cost gap knees above which primary-reading non-fragmenting
/// lexical alternatives taper excess Mozc unigram rarity.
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

/// Minimum `conn(r, 。) - conn(r, EOS)` gap identifying a relational/adverbial
/// nominal (`名詞,副詞可能`, e.g. `以降` +2,200, `以前` +2,200, `火曜` +2,200)
/// that cannot stand alone as a 1-word punctuated sentence `[BOS] X。`.
const STANDALONE_RELATIONAL_NOUN_PERIOD_GAP_MIN: i64 = 2_100;

pub(super) type ReadingSpan = (usize, usize);

/// Computes the relative reading log-odds
/// `log(P(w.reading | w.surface) / max_{r'} P(r' | w.surface)) <= 0`
/// for a single kanji dictionary word `word`.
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

/// Computes the same-POS relative reading log-odds over all kanji dictionary words in `path`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn heteronym_log_reading_prior(view: View<'_>, path: &SentencePath) -> f64 {
    path.words
        .iter()
        .map(|word| word_heteronym_log_reading_prior(view, word))
        .sum()
}

type WordPriorBucketEntry = (Box<str>, Box<str>, u16, u16, i32, f64);

/// Conversion-scoped memoization cache for [`word_heteronym_log_reading_prior`].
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
/// shared across Pass-1 shortlist selection & reranking, shortlist inspection,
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
/// secondary-reading kanji heteronym (`今日(こんにち) + は`).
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
/// proper noun (`POS_PROPER_NOUN`, e.g. `さかなクン`, `ドラえもん`) into fragments
/// introducing kanji (`魚 + くん`).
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
/// stem (`...につい`, `...におい`) and `cand` flips the trailing stem into a
/// non-verb kanji noun (`...に対`).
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

/// True when `base` (`P_0`) is a sentence-initial single-bunsetsu verb/adjective
/// predicate closed by `。` (`行こう。`, `通う。`, `よい。`) and `cand` collapses
/// the entire utterance into a bare relational/adverbial noun + `。` (`以降。`).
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

/// Context-aware extension of [`should_clamp_to_base_score`].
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

/// Evaluates LM-reranked effective costs over an ordered subset of `paths`.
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

/// True when `cand` decomposes a single specialized `>= 5`-mora kanji compound
/// noun in `base` into a `2..=3`-word adnominal predicate + formal-noun clause.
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

/// Decomposes the difference between `base` and `cand` into minimal disjoint
/// reading-byte spans `((byte_start, byte_end), cand_sub_surface)`.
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
/// a heavy kanji variant (`いる -> 居る`, `こと -> 事`, `もの -> 物`, `ため -> 為`).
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
/// dictionary hiragana grammatical particle attached to a preceding non-adnominal word.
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
/// 1-for-1 on the exact same reading byte span with a non-hiragana content word.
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

/// Shared effective base-cost static rarity tapering used identically across
/// Pass-1 shortlist selection & reranking, shortlist inspection, and Pass-2/3 beam.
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
            || (cand_path.words.len() <= max_ref_words + max_extra_words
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
        && !introduces_unprompted_lowercase_ascii_word(p0_path, cand_path, left_context);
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

/// True when `cand` splits any aligned kanji-bearing word span of `base` into
/// strictly more words AND strictly more kanji-bearing words than `base`.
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
