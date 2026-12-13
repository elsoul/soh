//! Candidates of one segment and the two interfaces that produce and order
//! them.
//!
//! Generation and ranking are separate on purpose (contract section 4.2):
//! a generator decides which surfaces exist for a segment's reading and where
//! they come from; a ranker only orders what was generated. A ranker receives
//! the candidates read-only and answers with a permutation, so it cannot add,
//! remove or rewrite a candidate.
//!
//! A ranker may also look beyond one segment. It can ask for the best few
//! paths over the whole reading and for the words behind every candidate
//! ([`Ranker::needs`]), choose which of those paths the conversion shows
//! ([`Ranker::choose_sentence`]), and see the chosen path and the position of
//! the segment in it when it orders a segment's candidates
//! ([`SegmentRequest::sentence`]). The M2 reference ranker uses none of this;
//! the hooks are where a later ranker that knows which words go together is
//! plugged in.

use std::ops::Range;

use crate::dict::Dictionary;
use crate::text::{
    has_kana, is_emoji_surface, to_full_width, to_half_width, to_half_width_katakana, to_katakana,
};

/// Where a candidate came from. Mirrors `SOH_CANDIDATE_SOURCE_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CandidateSource {
    /// One dictionary entry covers the whole reading of the segment.
    BaseVocabulary,
    /// Several words joined, at least one of them a dictionary entry.
    Composed,
    /// The reading itself.
    KanaFallback,
    /// The reading in katakana.
    KatakanaFallback,
    /// Candidate derived from the session's active work context (emitted only
    /// when `SessionFeatures::WORK_CONTEXT` is enabled).
    EphemeralVocabulary,
    /// The reading, the typed keys or a number in another width or script.
    CharacterForm,
}

impl CandidateSource {
    /// True for the forms of the reading itself, which the default ranker
    /// puts after what the dictionary gave.
    pub fn is_script_form(self) -> bool {
        matches!(
            self,
            CandidateSource::KanaFallback
                | CandidateSource::KatakanaFallback
                | CandidateSource::CharacterForm
        )
    }
}

/// The five forms the "change the script" keys select (contract sections
/// 4.1 and 4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScriptForm {
    Hiragana,
    Katakana,
    HalfWidthKatakana,
    FullWidthAlphanumeric,
    HalfWidthAlphanumeric,
}

impl ScriptForm {
    /// In the order they are listed among the candidates.
    pub const ALL: [ScriptForm; 5] = [
        ScriptForm::Hiragana,
        ScriptForm::Katakana,
        ScriptForm::HalfWidthKatakana,
        ScriptForm::FullWidthAlphanumeric,
        ScriptForm::HalfWidthAlphanumeric,
    ];

    /// True for the forms that only exist for a reading with kana: hiragana,
    /// katakana and half-width katakana (contract section 4.2).
    pub fn requires_kana(self) -> bool {
        matches!(
            self,
            ScriptForm::Hiragana | ScriptForm::Katakana | ScriptForm::HalfWidthKatakana
        )
    }

    /// The text of this form for a segment, or `None` when the reading has
    /// no such form (contract section 4.2: a segment without kana has no
    /// hiragana, katakana or half-width katakana form).
    pub fn for_reading(self, reading: &str, spelling: &str) -> Option<String> {
        if self.requires_kana() && !has_kana(reading) {
            return None;
        }
        Some(self.apply(reading, spelling))
    }

    /// The text of this form for a segment. `spelling` is the alphanumeric
    /// spelling of the reading: the keys that were typed, or a romaji
    /// spelling when they are not known.
    pub fn apply(self, reading: &str, spelling: &str) -> String {
        match self {
            ScriptForm::Hiragana => reading.to_owned(),
            ScriptForm::Katakana => to_katakana(reading),
            ScriptForm::HalfWidthKatakana => to_half_width_katakana(reading),
            ScriptForm::FullWidthAlphanumeric => to_full_width(&to_half_width(spelling)),
            ScriptForm::HalfWidthAlphanumeric => to_half_width(spelling),
        }
    }

    pub fn source(self) -> CandidateSource {
        match self {
            ScriptForm::Hiragana => CandidateSource::KanaFallback,
            ScriptForm::Katakana => CandidateSource::KatakanaFallback,
            _ => CandidateSource::CharacterForm,
        }
    }
}

/// Cost of a candidate that did not come from a path through the lattice.
pub const UNRANKED_COST: i64 = i64::MAX;

/// One word of a path through the lattice, as a ranker sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    pub reading: String,
    pub surface: String,
    /// Context ids of the dictionary's data; their meaning is the data's.
    pub left: u16,
    pub right: u16,
    pub cost: i32,
    /// False for a word the core made up for text no entry covers.
    pub from_dictionary: bool,
}

/// One generated candidate for a segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// The text that would be committed for the segment.
    pub surface: String,
    pub source: CandidateSource,
    /// Context-free cost in the unit of the dictionary: word costs plus
    /// connection costs of the path that produced the surface. Lower is
    /// preferred. [`UNRANKED_COST`] when no path produced it.
    pub cost: i64,
    /// How many segment boundaries the dictionary's rules put inside the
    /// candidate. 0 for one word, for words that belong to one segment, and
    /// for forms of the reading.
    pub inner_boundaries: u32,
    /// The words of the path behind the surface. Filled only when the
    /// ranker asked for it ([`RankerNeeds::words`]) and the candidate came
    /// from a path.
    pub words: Vec<Word>,
}

impl Candidate {
    /// A candidate that is not made of words: a form of the reading.
    pub fn form(surface: String, source: CandidateSource) -> Candidate {
        Candidate {
            surface,
            source,
            cost: UNRANKED_COST,
            inner_boundaries: 0,
            words: Vec::new(),
        }
    }
}

/// One of the lowest-cost paths over a whole reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentencePath {
    pub cost: i64,
    pub words: Vec<Word>,
    /// The segments of the path, left to right, as ranges of `words`.
    pub segments: Vec<Range<usize>>,
}

impl SentencePath {
    /// The text of the path.
    pub fn surface(&self) -> String {
        self.words
            .iter()
            .map(|word| word.surface.as_str())
            .collect()
    }

    /// True when concatenating `self.words[..].surface` equals `target`,
    /// without allocating an intermediate `String`.
    pub fn surface_eq(&self, target: &str) -> bool {
        let total_len: usize = self.words.iter().map(|w| w.surface.len()).sum();
        if total_len != target.len() {
            return false;
        }
        let mut rest = target;
        for w in &self.words {
            let Some(tail) = rest.strip_prefix(w.surface.as_str()) else {
                return false;
            };
            rest = tail;
        }
        rest.is_empty()
    }
}

/// The whole-reading paths a ranker chooses among.
#[derive(Clone, Copy, Debug)]
pub struct SentenceRequest<'a> {
    pub reading: &'a str,
    /// Lowest cost first, each with a different text. Never empty.
    pub paths: &'a [SentencePath],
}

/// Where a segment sits in the conversion of a whole reading.
#[derive(Clone, Copy, Debug)]
pub struct SentenceContext<'a> {
    pub paths: &'a [SentencePath],
    /// The path the conversion shows: an index into `paths`.
    pub chosen: usize,
    /// The segment being ranked: an index into the segments of that path.
    pub segment: usize,
}

/// What a generator is asked to produce candidates for.
#[derive(Clone, Copy, Debug)]
pub struct SegmentRequest<'a> {
    /// The reading of the segment.
    pub reading: &'a str,
    /// The alphanumeric spelling of the reading (see [`ScriptForm::apply`]).
    pub spelling: &'a str,
    /// Right id of the word before the segment, when one is known.
    pub left_context: Option<u16>,
    /// Left id of the word after the segment, when one is known.
    pub right_context: Option<u16>,
    /// Fill in [`Candidate::words`].
    pub with_words: bool,
    /// The conversion the segment is part of. `None` unless the ranker asked
    /// for whole-reading paths, and for a segment whose extent the user
    /// fixed.
    pub sentence: Option<SentenceContext<'a>>,
}

impl<'a> SegmentRequest<'a> {
    /// A request for a segment on its own.
    pub fn new(reading: &'a str, spelling: &'a str) -> SegmentRequest<'a> {
        SegmentRequest {
            reading,
            spelling,
            left_context: None,
            right_context: None,
            with_words: false,
            sentence: None,
        }
    }
}

/// Produces candidates for a segment.
///
/// Implementations must be pure with respect to the call: no I/O, no waiting,
/// and the same request gives the same output for the life of the engine.
/// A later ephemeral-vocabulary generator is added as one more implementation
/// of this trait (see `Engine::with_parts`); M2 does not have one.
pub trait CandidateGenerator: Send + Sync {
    /// Appends candidates for `request` to `out`. May append nothing.
    fn generate(
        &self,
        dictionary: &Dictionary,
        request: &SegmentRequest<'_>,
        out: &mut Vec<Candidate>,
    );
}

/// What a ranker wants the engine to prepare. Everything is off by default,
/// so a ranker that does not look beyond one segment costs nothing extra.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankerNeeds {
    /// How many of the lowest-cost whole-reading paths to list for
    /// [`Ranker::choose_sentence`] and [`SegmentRequest::sentence`]. 0: none.
    pub sentence_paths: usize,
    /// Fill in [`Candidate::words`].
    pub words: bool,
}

/// Orders generated candidates.
pub trait Ranker: Send + Sync {
    /// What this ranker wants prepared for it.
    fn needs(&self) -> RankerNeeds {
        RankerNeeds::default()
    }

    /// Scores each whole-reading path with an effective cost (lower is
    /// preferred). Used when session work context or adaptation combines
    /// bounded bonuses with the ranker's own sentence scores.
    ///
    /// The default returns each path's lattice cost.
    fn sentence_costs(&self, sentence: &SentenceRequest<'_>) -> Vec<i64> {
        sentence.paths.iter().map(|path| path.cost).collect()
    }

    /// Chooses the whole-reading path the conversion shows: its segments
    /// become the segments, and its text becomes the first candidate of each
    /// of them. Returns an index into `sentence.paths`; the engine uses the
    /// lowest-cost path when the index is out of range. Only called when
    /// [`RankerNeeds::sentence_paths`] is not 0.
    fn choose_sentence(&self, _sentence: &SentenceRequest<'_>) -> usize {
        0
    }

    /// Returns the display order as indices into `candidates`, best first.
    /// The result must be a permutation of `0..candidates.len()`; the engine
    /// falls back to generation order when it is not.
    fn rank(&self, request: &SegmentRequest<'_>, candidates: &[Candidate]) -> Vec<usize>;

    /// Like [`Ranker::rank`], applying per-candidate bounded cost reductions
    /// (`bonuses`, positive values reduce effective cost) from active session
    /// context or adaptation before ordering.
    ///
    /// The default ignores `bonuses` and delegates to [`Ranker::rank`].
    fn rank_with_bonuses(
        &self,
        request: &SegmentRequest<'_>,
        candidates: &[Candidate],
        bonuses: &[i64],
    ) -> Vec<usize> {
        let _ = bonuses;
        self.rank(request, candidates)
    }
}

/// Scores a small shortlist of reading-constrained whole-sentence candidate
/// surfaces (M3-B, contract section 4.11).
///
/// Implementations must be immutable and thread-safe (`Send + Sync`), perform
/// no file or network I/O during scoring, never log or store text, and honor
/// `budget_ms` (returning `None` immediately on budget expiry or error so the
/// core falls back to the base lattice + ranking result).
pub trait SentenceReranker: Send + Sync {
    /// Returns one finite log-likelihood score per candidate surface (higher
    /// is more likely) within `budget_ms` milliseconds, or `None` to fall back
    /// immediately to the base ranking.
    ///
    /// Callers only inspect pairwise deltas `scores[i] - scores[j]`, so
    /// implementations may omit constant shared-prefix log-probabilities.
    fn score_candidates(&self, surfaces: &[&str], budget_ms: u32) -> Option<Vec<f32>>;

    /// Like [`SentenceReranker::score_candidates`], conditioning scores on
    /// immediate preceding-paragraph `left_context` from the active work
    /// context (B3-Ctx).
    ///
    /// Implementations should return conditional log-likelihoods whose pairwise
    /// deltas `scores[i] - scores[j]` match full
    /// `log P(left_context + surfaces[i]) - log P(left_context + surfaces[j])`.
    /// The default ignores `left_context` and delegates to
    /// [`SentenceReranker::score_candidates`].
    fn score_candidates_with_context(
        &self,
        _left_context: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        self.score_candidates(surfaces, budget_ms)
    }

    /// Like [`SentenceReranker::score_candidates_with_context`], additionally
    /// supplying the shared input `reading` when scoring reading-exact
    /// whole-sentence conversion shortlists (`Soh-LM v3`).
    ///
    /// Non-reading-conditioned models (`Soh-LM v1` / `v2`) ignore `reading` via
    /// the default delegation, while `stray` and `veto` probes (whose
    /// candidates do not share one reading) keep calling
    /// [`SentenceReranker::score_candidates`] /
    /// [`SentenceReranker::score_candidates_with_context`] directly.
    fn score_candidates_with_reading(
        &self,
        left_context: Option<&str>,
        reading: &str,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        let _ = reading;
        match left_context {
            Some(ctx) if !ctx.is_empty() => {
                self.score_candidates_with_context(ctx, surfaces, budget_ms)
            }
            _ => self.score_candidates(surfaces, budget_ms),
        }
    }

    /// Marks the beginning of a single discrete conversion call (`Engine::plan_with`).
    ///
    /// Stateful on-device accelerators (such as `SohLm`'s ephemeral intra-conversion
    /// prefix KV cache) may reuse shared prefix activations across Pass-1 shortlist
    /// scoring, Pass-2 beam refinement, and Stage-5/7 sanity vetoes while the scope
    /// is active, and MUST zeroize and drop all cached prefix state when the matching
    /// [`SentenceReranker::end_conversion_scope`] runs.
    fn begin_conversion_scope(&self) {}

    /// Marks the end of a single discrete conversion call (`Engine::plan_with`),
    /// paired via RAII `Drop` with [`SentenceReranker::begin_conversion_scope`].
    fn end_conversion_scope(&self) {}

    /// Optional override for the engine's outer conversion wall-clock deadline
    /// (in milliseconds), used by deterministic offline evaluation harnesses and
    /// parallel unit tests so OS thread contention cannot nondeterministically
    /// skip multi-pass refinement or Stage 5/7 sanity vetoes. Production
    /// rerankers return `None`.
    fn conversion_deadline_override_ms(&self) -> Option<u32> {
        None
    }

    /// When this reranker's subword tokenizer prepends a dummy sentence-initial
    /// whitespace prefix (`add_dummy_prefix`), returns the number of content
    /// characters absorbed after `"▁"` in the leading `BOS` token of `surface`:
    /// - `Some(0)` when `surface` splits off a bare standalone `"▁"` token
    ///   (e.g. `["▁", "退役"]`),
    /// - `Some(k)` (`k >= 1`) when `surface` starts with a fused `"▁{k chars}"`
    ///   token (e.g. `Some(1)` for `["▁体", "液"]`, `Some(2)` for `["▁起動", ...]`).
    ///
    /// Returns `None` for non-subword or non-dummy-prefix rerankers.
    fn bos_dummy_prefix_content_chars(&self, _surface: &str) -> Option<usize> {
        None
    }

    /// Short ASCII label identifying the model (safe to log; never user text).
    fn label(&self) -> &str;
}

/// Non-emoji `BaseVocabulary` candidates within this effective-cost margin of
/// the best non-emoji dictionary candidate stay ahead of exact-match symbols
/// and emoji. Provisional.
pub(crate) const BASE_BEFORE_EMOJI_MARGIN: i64 = 3_500;

/// Non-emoji `Composed` candidates within this effective-cost margin of the
/// best non-emoji dictionary candidate stay ahead of exact-match symbols and
/// emoji. Provisional.
pub(crate) const COMPOSED_BEFORE_EMOJI_MARGIN: i64 = 2_500;

/// Raw lattice cost floor identifying exact-reading `symbol.tsv` entries
/// (`SYMBOL_DICT_PRIMARY_COST = 30_600`, `SYMBOL_DICT_COST = 30_800`), strictly
/// above the maximum single-word cost (`18_271` + BOS/EOS `<= 23_500`) in the
/// lexical dictionary.
const SYMBOL_DICT_RAW_COST_FLOOR: i64 = 30_000;

fn is_exact_symbol_candidate(c: &Candidate) -> bool {
    c.source == CandidateSource::BaseVocabulary
        && c.cost >= SYMBOL_DICT_RAW_COST_FLOOR
        && c.cost < UNRANKED_COST
        && !is_emoji_surface(&c.surface)
}

/// Returns the index of the best (lowest effective cost, breaking ties by
/// generation order) non-emoji/non-symbol dictionary candidate with
/// `inner_boundaries <= usual_boundaries`, falling back to any non-emoji/non-symbol
/// dictionary candidate. Matches the anchor chosen by [`rank_candidates`].
pub(crate) fn best_non_emoji_dictionary(
    candidates: &[Candidate],
    eff_costs: &[i64],
) -> Option<usize> {
    let cost_of = |index: usize| eff_costs.get(index).copied().unwrap_or(UNRANKED_COST);
    let is_special = |index: usize| {
        candidates.get(index).is_some_and(|c| {
            (c.source == CandidateSource::BaseVocabulary && is_emoji_surface(&c.surface))
                || is_exact_symbol_candidate(c)
        })
    };
    let cheapest = (0..candidates.len())
        .filter(|&i| !candidates[i].source.is_script_form())
        .min_by_key(|&i| cost_of(i))?;
    let usual_boundaries = candidates[cheapest].inner_boundaries;
    (0..candidates.len())
        .filter(|&i| {
            !candidates[i].source.is_script_form()
                && !is_special(i)
                && candidates[i].inner_boundaries <= usual_boundaries
        })
        .min_by_key(|&i| cost_of(i))
        .or_else(|| {
            (0..candidates.len())
                .filter(|&i| !candidates[i].source.is_script_form() && !is_special(i))
                .min_by_key(|&i| cost_of(i))
        })
}

/// Shared segment-candidate ordering for [`DictionaryFirstRanker`] and
/// [`crate::ranking::PairRanker`].
///
/// Preserves every contract section 4.2 invariant:
/// - Returns a permutation of `0..candidates.len()`.
/// - Dictionary candidates precede script forms, except `KanaFallback` leads
///   when it is cheaper than the best dictionary candidate (or when no
///   dictionary candidate exists).
/// - When exact-match symbols (`symbol.tsv`) or emoji (`BaseVocabulary` +
///   [`is_emoji_surface`]) exist in the segment, they never take index 0 if any
///   normal dictionary candidate exists; exact-match symbols are placed right
///   after common dictionary candidates (`BaseVocabulary` within
///   [`BASE_BEFORE_EMOJI_MARGIN`] and `Composed` within
///   [`COMPOSED_BEFORE_EMOJI_MARGIN`] of the best normal candidate), followed by
///   exact-match emoji, and ahead of tail non-split paths and split paths. When
///   neither exists, non-split ordering is pure effective-cost order.
/// - Candidates marked in `demoted` (except the cheapest / anchor candidate)
///   are placed at the end of the dictionary bucket, after normal split paths
///   and before script forms.
pub(crate) fn rank_candidates(
    candidates: &[Candidate],
    eff_costs: &[i64],
    demoted: Option<&[bool]>,
) -> Vec<usize> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let cost_of = |index: usize| eff_costs.get(index).copied().unwrap_or(UNRANKED_COST);
    let boundaries_of = |index: usize| candidates.get(index).map_or(0, |c| c.inner_boundaries);
    let is_form = |index: &usize| {
        candidates
            .get(*index)
            .is_some_and(|c| c.source.is_script_form())
    };
    let is_exact_emoji = |index: usize| {
        candidates.get(index).is_some_and(|c| {
            c.source == CandidateSource::BaseVocabulary && is_emoji_surface(&c.surface)
        })
    };
    let is_exact_symbol =
        |index: usize| candidates.get(index).is_some_and(is_exact_symbol_candidate);
    let is_special = |index: usize| is_exact_emoji(index) || is_exact_symbol(index);
    let is_demoted = |index: usize| {
        demoted
            .and_then(|flags| flags.get(index).copied())
            .unwrap_or(false)
    };

    let (forms, mut dictionary): (Vec<usize>, Vec<usize>) =
        (0..candidates.len()).partition(is_form);
    // Stable sort by effective cost: ties stay in generation order.
    dictionary.sort_by_key(|&index| cost_of(index));

    let cheapest = dictionary.first().copied();
    let best_dictionary_cost = cheapest.map(cost_of);
    let usual_boundaries = cheapest.map_or(0, boundaries_of);

    let intrinsic_cost_of = |index: usize| {
        candidates
            .get(index)
            .map(|c| c.cost)
            .filter(|&c| c < UNRANKED_COST)
            .unwrap_or_else(|| cost_of(index))
    };
    let has_special = dictionary.iter().any(|&index| is_special(index));
    let best_non_special = dictionary
        .iter()
        .copied()
        .find(|&index| !is_special(index) && boundaries_of(index) <= usual_boundaries)
        .or_else(|| dictionary.iter().copied().find(|&index| !is_special(index)));
    // Keep the Tier-0 vs Tier-3 common-word cutoff anchored at least as high as
    // the segment's intrinsic static dictionary floor so context/learning bonuses
    // on `#1` never demote unboosted common homophones behind symbols/emoji.
    let is_ephemeral = |index: usize| {
        candidates
            .get(index)
            .is_some_and(|c| c.source == CandidateSource::EphemeralVocabulary)
    };
    let raw_best_non_special_cost = dictionary
        .iter()
        .copied()
        .filter(|&index| {
            !is_special(index) && !is_ephemeral(index) && boundaries_of(index) <= usual_boundaries
        })
        .map(intrinsic_cost_of)
        .min()
        .or_else(|| {
            dictionary
                .iter()
                .copied()
                .filter(|&index| !is_special(index) && boundaries_of(index) <= usual_boundaries)
                .map(intrinsic_cost_of)
                .min()
        })
        .or_else(|| {
            dictionary
                .iter()
                .copied()
                .filter(|&index| !is_special(index))
                .map(intrinsic_cost_of)
                .min()
        });
    let non_special_anchor = match (best_non_special.map(cost_of), raw_best_non_special_cost) {
        (Some(eff), Some(raw)) => Some(eff.max(raw)),
        (eff, raw) => eff.or(raw),
    };

    // Stable tier sort keeps ascending effective-cost order inside each tier:
    //   0: common non-split normal words (or all non-split when no symbols/emoji exist)
    //   1: exact-match `symbol.tsv` symbols (non-split, ahead of emoji)
    //   2: exact-match emoji (non-split)
    //   3: tail non-split normal words (only separated when symbols/emoji exist)
    //   4: split candidates (inner_boundaries > usual_boundaries)
    //   5: demoted unnatural kana-to-digit Composed candidates
    let tier_of = |index: usize| -> u8 {
        let protected = Some(index) == cheapest || Some(index) == best_non_special;
        if !protected && is_demoted(index) {
            return 5;
        }
        if Some(index) == best_non_special {
            return 0;
        }
        if boundaries_of(index) > usual_boundaries {
            return 4;
        }
        if !has_special {
            return 0;
        }
        if is_exact_symbol(index) {
            return 1;
        }
        if is_exact_emoji(index) {
            return 2;
        }
        let Some(anchor) = non_special_anchor else {
            return 0;
        };
        let margin = match candidates.get(index).map(|c| c.source) {
            Some(CandidateSource::BaseVocabulary) => BASE_BEFORE_EMOJI_MARGIN,
            _ => COMPOSED_BEFORE_EMOJI_MARGIN,
        };
        if cost_of(index) <= anchor.saturating_add(margin) {
            0
        } else {
            3
        }
    };
    dictionary.sort_by_key(|&index| tier_of(index));

    let lead = forms.iter().copied().find(|&index| {
        candidates
            .get(index)
            .is_some_and(|c| c.source == CandidateSource::KanaFallback)
            && best_dictionary_cost.is_none_or(|best| cost_of(index) < best)
    });
    let mut order = Vec::with_capacity(candidates.len());
    order.extend(lead);
    order.extend(dictionary);
    order.extend(forms.into_iter().filter(|&index| Some(index) != lead));
    order
}

/// The M2 reference ranker (contract section 4.2). It uses no context and
/// no history.
///
/// - What the dictionary gave comes first, lowest cost first. Candidates
///   that the dictionary's rules would split into more segments than the
///   cheapest one come after the others: a segment is offered whole words
///   and phrases before strings of unrelated words. Equal costs keep their
///   generation order.
/// - Exact-match emoji candidates appear after common non-emoji dictionary
///   candidates and before tail/split combinations, never taking index 0 when
///   a non-emoji dictionary candidate exists.
/// - The script forms of the reading follow, in generation order.
/// - Except that the reading itself leads when the path that leaves it
///   unconverted is cheaper than everything the dictionary gave, which
///   includes the case that the dictionary gave nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct DictionaryFirstRanker;

impl Ranker for DictionaryFirstRanker {
    fn rank(&self, request: &SegmentRequest<'_>, candidates: &[Candidate]) -> Vec<usize> {
        self.rank_with_bonuses(request, candidates, &[])
    }

    fn rank_with_bonuses(
        &self,
        _request: &SegmentRequest<'_>,
        candidates: &[Candidate],
        bonuses: &[i64],
    ) -> Vec<usize> {
        let costs: Vec<i64> = candidates
            .iter()
            .enumerate()
            .map(|(index, c)| {
                if c.cost == UNRANKED_COST {
                    UNRANKED_COST
                } else {
                    c.cost
                        .saturating_sub(bonuses.get(index).copied().unwrap_or(0))
                }
            })
            .collect();
        rank_candidates(candidates, &costs, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(surface: &str, source: CandidateSource, cost: i64) -> Candidate {
        Candidate {
            cost,
            ..Candidate::form(surface.to_owned(), source)
        }
    }

    fn request() -> SegmentRequest<'static> {
        SegmentRequest::new("よみ", "yomi")
    }

    #[test]
    fn dictionary_candidates_come_first_by_cost_then_the_forms_in_order() {
        use CandidateSource::*;
        let candidates = [
            candidate("b", BaseVocabulary, 10),
            candidate("よみ", KanaFallback, 30),
            candidate("a", Composed, 5),
            candidate("ヨミ", KatakanaFallback, UNRANKED_COST),
            candidate("c", BaseVocabulary, 10),
            candidate("yomi", CharacterForm, UNRANKED_COST),
            candidate("d", BaseVocabulary, 90),
        ];
        assert_eq!(
            DictionaryFirstRanker.rank(&request(), &candidates),
            vec![2, 0, 4, 6, 1, 3, 5]
        );
        assert!(DictionaryFirstRanker.rank(&request(), &[]).is_empty());
    }

    #[test]
    fn the_reading_leads_when_leaving_it_unconverted_is_cheapest() {
        use CandidateSource::*;
        // The dictionary gave nothing.
        let candidates = [
            candidate("よみ", KanaFallback, UNRANKED_COST),
            candidate("ヨミ", KatakanaFallback, UNRANKED_COST),
        ];
        assert_eq!(
            DictionaryFirstRanker.rank(&request(), &candidates),
            vec![0, 1]
        );
        // The dictionary gave something worse than the unconverted path.
        let candidates = [
            candidate("読み", BaseVocabulary, 50),
            candidate("ヨミ", KatakanaFallback, UNRANKED_COST),
            candidate("よみ", KanaFallback, 40),
        ];
        assert_eq!(
            DictionaryFirstRanker.rank(&request(), &candidates),
            vec![2, 0, 1]
        );
        // Katakana never leads, whatever its cost.
        let candidates = [
            candidate("読み", BaseVocabulary, 50),
            candidate("ヨミ", KatakanaFallback, 1),
        ];
        assert_eq!(
            DictionaryFirstRanker.rank(&request(), &candidates),
            vec![0, 1]
        );
    }

    #[test]
    fn candidates_split_into_more_segments_than_the_cheapest_come_after_the_whole_ones() {
        use CandidateSource::*;
        let split = |surface: &str, cost: i64, inner_boundaries: u32| Candidate {
            inner_boundaries,
            ..candidate(surface, Composed, cost)
        };
        // The cheapest candidate is whole: split ones go behind every whole
        // one, cheapest first, and stay ahead of the forms.
        let candidates = [
            split("whole-20", 20, 0),
            split("split-25", 25, 1),
            split("whole-10", 10, 0),
            candidate("よみ", KanaFallback, UNRANKED_COST),
            split("split-15", 15, 2),
            split("whole-90", 90, 0),
        ];
        assert_eq!(
            DictionaryFirstRanker.rank(&request(), &candidates),
            vec![2, 0, 5, 4, 1, 3]
        );
        // The cheapest candidate is itself split in two (a segment the user
        // stretched over two): candidates with one boundary are as good as
        // it, only those with more are put back.
        let candidates = [
            split("two-20", 20, 1),
            split("three-12", 12, 2),
            split("two-10", 10, 1),
            split("one-30", 30, 0),
        ];
        assert_eq!(
            DictionaryFirstRanker.rank(&request(), &candidates),
            vec![2, 0, 3, 1]
        );
    }

    #[test]
    fn the_five_script_forms() {
        let forms: Vec<String> = ScriptForm::ALL
            .iter()
            .map(|form| form.apply("かんじ", "kanji"))
            .collect();
        assert_eq!(forms, ["かんじ", "カンジ", "ｶﾝｼﾞ", "ｋａｎｊｉ", "kanji"]);
        let forms: Vec<String> = ScriptForm::ALL
            .iter()
            .map(|form| form.apply("3にん。", "3nin."))
            .collect();
        assert_eq!(forms, ["3にん。", "3ニン。", "3ﾆﾝ｡", "３ｎｉｎ．", "3nin."]);
        assert_eq!(ScriptForm::Hiragana.source(), CandidateSource::KanaFallback);
        assert_eq!(
            ScriptForm::Katakana.source(),
            CandidateSource::KatakanaFallback
        );
        assert_eq!(
            ScriptForm::HalfWidthKatakana.source(),
            CandidateSource::CharacterForm
        );
    }

    #[test]
    fn kana_forms_require_kana_in_the_reading() {
        let forms_of = |reading: &str, spelling: &str| -> Vec<Option<String>> {
            ScriptForm::ALL
                .iter()
                .map(|form| form.for_reading(reading, spelling))
                .collect()
        };
        // Readings with kana have all five forms.
        assert!(forms_of("かんじ", "kanji").iter().all(Option::is_some));
        assert!(forms_of("3にん。", "3nin.").iter().all(Option::is_some));
        assert!(forms_of("ぽすたー", "posuta-").iter().all(Option::is_some));
        assert!(forms_of("ア", "ア").iter().all(Option::is_some));
        // Readings without kana have only full-width and half-width alphanumerics.
        for (reading, spelling, full, half) in [
            ("123", "123", "１２３", "123"),
            ("Mac", "Mac", "Ｍａｃ", "Mac"),
            ("。", ".", "．", "."),
            ("ー", "-", "－", "-"),
            ("〜", "~", "\u{FF5E}", "~"),
        ] {
            assert_eq!(
                forms_of(reading, spelling),
                vec![
                    None,
                    None,
                    None,
                    Some(full.to_owned()),
                    Some(half.to_owned()),
                ],
                "{reading}"
            );
        }
    }

    #[test]
    fn sentence_path_surface_eq_matches_concatenated_words_without_allocation() {
        let mk_word = |s: &str| Word {
            reading: s.to_owned(),
            surface: s.to_owned(),
            left: 0,
            right: 0,
            cost: 0,
            from_dictionary: true,
        };
        let empty = SentencePath {
            cost: 0,
            words: Vec::new(),
            segments: Vec::new(),
        };
        assert!(empty.surface_eq(""));
        assert!(!empty.surface_eq("a"));

        let path = SentencePath {
            cost: 0,
            words: vec![mk_word("研究"), mk_word("論文"), mk_word("を書く。")],
            segments: vec![0..2, 2..3],
        };
        assert!(path.surface_eq(&path.surface()));
        assert!(path.surface_eq("研究論文を書く。"));
        assert!(!path.surface_eq("研究論分を書く。"));
        assert!(!path.surface_eq("研究論文を書く"));
        assert!(!path.surface_eq("研究論文を書く。。"));
    }

    #[test]
    fn the_default_ranker_asks_for_nothing_beyond_the_segment() {
        assert_eq!(DictionaryFirstRanker.needs(), RankerNeeds::default());
        assert_eq!(RankerNeeds::default().sentence_paths, 0);
        assert!(!RankerNeeds::default().words);
    }

    #[test]
    fn exact_match_emoji_appears_after_common_words_and_before_tail_composed_and_splits() {
        use CandidateSource::*;
        let split = |surface: &str, cost: i64, inner_boundaries: u32| Candidate {
            inner_boundaries,
            ..candidate(surface, Composed, cost)
        };
        let candidates = [
            candidate("寿司", BaseVocabulary, 6_000),
            candidate("鮨", BaseVocabulary, 7_000), // +1000 <= BASE_BEFORE_EMOJI_MARGIN
            candidate("酸し", BaseVocabulary, 10_200), // +4200 > BASE_BEFORE_EMOJI_MARGIN
            split("巣し", 10_600, 0),               // +4600 > COMPOSED_BEFORE_EMOJI_MARGIN
            split("す氏", 9_700, 1),                // split
            candidate("🍣", BaseVocabulary, 33_245),
            candidate("❤\u{FE0F}\u{200D}🔥", BaseVocabulary, 33_745),
            candidate("🔥", BaseVocabulary, 33_245),
            candidate("すし", KanaFallback, UNRANKED_COST),
            candidate("スシ", KatakanaFallback, UNRANKED_COST),
        ];
        let order = DictionaryFirstRanker.rank(&request(), &candidates);
        let surfaces: Vec<&str> = order
            .iter()
            .map(|&i| candidates[i].surface.as_str())
            .collect();
        assert_eq!(
            surfaces,
            [
                "寿司",
                "鮨",
                "🍣",
                "🔥",
                "❤\u{FE0F}\u{200D}🔥",
                "酸し",
                "巣し",
                "す氏",
                "すし",
                "スシ"
            ]
        );

        // Even if an emoji had a lower cost than a non-emoji word, it never takes index 0.
        let low_emoji = [
            candidate("🔥", BaseVocabulary, 100),
            candidate("炎", BaseVocabulary, 200),
        ];
        assert_eq!(
            DictionaryFirstRanker.rank(&request(), &low_emoji),
            vec![1, 0]
        );

        // Exact-match `symbol.tsv` symbols (`cost >= 30_000`, non-emoji) appear
        // right after common words and strictly ahead of emoji (`💶`) and tail paths.
        let euro_candidates = [
            candidate("ユーロ", BaseVocabulary, 5_600),
            candidate("遊路", Composed, 11_000),
            candidate("💶", BaseVocabulary, 33_645),
            candidate("€", BaseVocabulary, 33_245),
            candidate("ゆーろ", KanaFallback, UNRANKED_COST),
        ];
        let euro_order = DictionaryFirstRanker.rank(&request(), &euro_candidates);
        let euro_surfaces: Vec<&str> = euro_order
            .iter()
            .map(|&i| euro_candidates[i].surface.as_str())
            .collect();
        assert_eq!(euro_surfaces, ["ユーロ", "€", "💶", "遊路", "ゆーろ"]);

        // Large context or learning bonuses on `#1` must NOT pull the Tier-0
        // cutoff below the intrinsic static dictionary anchor and promote
        // symbols/emoji to `#2`/`#3` ahead of unboosted common homophones.
        let boosted_candidates = [
            candidate("返信", BaseVocabulary, 5_346),
            candidate("変身", BaseVocabulary, 5_807),
            candidate("へんしん", BaseVocabulary, 7_618),
            candidate("偏心", BaseVocabulary, 7_789),
            candidate("偏芯", BaseVocabulary, 8_600), // +3254 <= BASE_BEFORE_EMOJI_MARGIN (3500)
            candidate("変針", BaseVocabulary, 9_200), // +3854 > BASE_BEFORE_EMOJI_MARGIN (3500)
            candidate("✉️", BaseVocabulary, 33_245),
            candidate("へんしん", KanaFallback, UNRANKED_COST),
        ];
        let bonuses = [4_000, 0, 0, 0, 0, 0, 0, 0];
        let boosted_order =
            DictionaryFirstRanker.rank_with_bonuses(&request(), &boosted_candidates, &bonuses);
        let boosted_surfaces: Vec<&str> = boosted_order
            .iter()
            .map(|&i| boosted_candidates[i].surface.as_str())
            .collect();
        assert_eq!(
            boosted_surfaces,
            [
                "返信",
                "変身",
                "へんしん",
                "偏心",
                "偏芯",
                "✉️",
                "変針",
                "へんしん"
            ]
        );
    }
}
