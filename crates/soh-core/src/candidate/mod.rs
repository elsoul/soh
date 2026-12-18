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

mod rank_order;
mod ranker;
#[cfg(test)]
mod tests;

use std::ops::Range;

use crate::dict::Dictionary;
use crate::text::{has_kana, to_full_width, to_half_width, to_half_width_katakana, to_katakana};

pub use rank_order::DictionaryFirstRanker;
pub(crate) use rank_order::{best_non_emoji_dictionary, rank_candidates};
#[allow(unused_imports)]
pub(crate) use rank_order::{BASE_BEFORE_EMOJI_MARGIN, COMPOSED_BEFORE_EMOJI_MARGIN};
pub use ranker::{Ranker, RankerNeeds, SentenceReranker};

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
