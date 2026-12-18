//! Soh conversion core (`soh-core`, C ABI v6).
//!
//! OS-independent and free of `unsafe`. It implements the behaviour described
//! in `docs/architecture/core-boundary.md`; the C ABI over it is the
//! `soh-ffi` crate.
//!
//! - [`romaji`]: the romaji table and the spelling of kana back into romaji.
//! - [`composer`]: incremental romaji-to-kana with a caret, and the record
//!   of which keystrokes produced which part of the reading.
//! - [`session`]: the IDLE / COMPOSING / CONVERTING state machine. It owns
//!   the reading, the preedit, the segments with their frozen candidate
//!   lists and selections, and the input mode.
//! - [`dict`]: the dictionary as data (entries, connection costs, segment
//!   boundary rules), its file format, and the compiler from the neutral
//!   text form. The built-in synthetic dictionary is compiled in.
//! - `lattice`: the word lattice, the lowest-cost path and the next-best
//!   paths.
//! - [`candidate`]: the [`CandidateGenerator`] and [`Ranker`] interfaces,
//!   kept separate, and the reference ranker.
//! - [`ranking`]: static collocation and reading-preference `PairRanker`.
//! - [`generate`]: the lattice generator (including OOV loanword katakana nodes)
//!   and the script-form generator.
//! - [`engine`]: the immutable pipeline shared by sessions
//!   (`engine/{mod,plan_*,candidates,segments,scoring_ctx,priors,taper,shortlist,probes,splice,beam,lm_rerank,veto,stray}`):
//!   segmentation, candidate lists, LM reranking/veto, stray-consonant recovery,
//!   and readings of committed text.
//! - [`context`]: optional session work context, ephemeral vocabulary, and
//!   in-memory short-term explicit-selection adaptation (`context/{mod,oov_guard,work,bias}`;
//!   contract sections 4.9 and 4.10; disabled by default).
//! - [`learner`]: controllable on-device personal learning (`PersonalLearner`,
//!   pair-separated LRU + guarded OOV lattice injection + `.sohlearn` v1 binary
//!   serialization; contract section 4.12; disabled by default).
//! - [`text`]: UTF-16 lengths for the boundary, kana and width conversion.
//!
//! Rules that hold for the whole crate:
//! - Text stays in session memory. Nothing is logged, written or sent.
//! - No I/O, threads or global mutable state. A dictionary file is read into
//!   memory by the caller and handed over as bytes.
//! - Positions that leave the crate are UTF-16 code units, computed here.
//! - With default feature flags (`SessionFeatures::NONE`), conversion is
//!   stateless and deterministic: no context, adaptation, randomness or
//!   clock.
//! - The built-in dictionary is a few hundred synthetic entries. Passing its
//!   tests says nothing about conversion quality or speed.
#![forbid(unsafe_code)]

pub mod candidate;
pub mod composer;
pub mod context;
pub mod dict;
pub mod engine;
pub mod generate;
pub mod key;
mod lattice;
pub mod learner;
pub mod ranking;
pub mod romaji;
pub mod session;
pub mod text;

pub use candidate::{
    Candidate, CandidateGenerator, CandidateSource, DictionaryFirstRanker, Ranker, RankerNeeds,
    ScriptForm, SegmentRequest, SentenceContext, SentencePath, SentenceRequest, SentenceReranker,
    Word,
};
pub use composer::Reading;
pub use context::{ConversionBias, EphemeralEntry, SessionFeatures};
pub use dict::{Dictionary, DictionaryError, Image};
pub use engine::{ConversionPlan, ConvertedSegment, Engine, ListedCandidate, SegmentPlan};
pub use key::{Key, KeyEvent, Modifiers};
pub use learner::{
    LearnerError, LearnerSnapshot, LearnerStats, PairEntry, PersonalLearner, UnigramEntry,
};
pub use ranking::PairRanker;
pub use session::{
    CandidateView, InputMode, Response, SegmentView, Session, StaleSelection, State, Unsupported,
};

/// The limits of one conversion, gathered for documentation and tests.
pub mod limits {
    pub use crate::context::{
        ADAPTATION_BONUS, ADAPTATION_CROSS_BOUNDARY_BONUS, CONTEXT_EXACT_SEGMENT_BONUS,
        CONTEXT_PLAN_PATHS, CONTEXT_WORD_BONUS, EPHEMERAL_CANDIDATE_COST, MAX_ADAPTATION_ENTRIES,
        MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS, MAX_CONTEXT_TERMS, MAX_EPHEMERAL_ENTRIES,
        MAX_LM_LEFT_CONTEXT_CHARS,
    };
    pub use crate::engine::{LM_RERANK_ALPHA, LM_RERANK_BUDGET_MS, LM_RERANK_TOP_K};
    pub use crate::generate::{
        MAX_COMPOSED_PATH_CANDIDATES, MAX_COMPOSED_WITH_BASE_BEST, MAX_EXACT_ENTRY_CANDIDATES,
        MAX_PATH_CANDIDATES, MAX_READING_CHARS, MAX_SPLIT_COMPOSED_CANDIDATES,
        MAX_SPLIT_PATH_CANDIDATES,
    };
    pub use crate::lattice::{
        MAX_ENTRY_NODES_PER_POSITION, MAX_NEXT_BEST_QUEUED, MAX_NEXT_BEST_STEPS,
        MAX_UNKNOWN_KANA_CHARS,
    };
    pub use crate::learner::{
        MAX_LEARNER_COUNT, MAX_LEARNER_FILE_BYTES, MAX_LEARNER_HISTORY, MAX_LEARNER_PAIRS,
        MAX_LEARNER_TEXT_CHARS, MAX_LEARNER_UNIGRAMS, MAX_SEGMENT_BIAS, PERSONAL_DECAY_HALF_EVENTS,
        PERSONAL_PAIR_BONUS, PERSONAL_PAIR_CROSS_BOUNDARY_BONUS, PERSONAL_UNIGRAM_BASE_BONUS,
        PERSONAL_UNIGRAM_CROSS_BOUNDARY_BONUS, PERSONAL_UNIGRAM_MAX_BONUS,
        PERSONAL_UNIGRAM_MIN_BONUS,
    };
    pub use crate::ranking::{MAX_DECOMPOSE_CHARS, MAX_DECOMPOSE_STEPS, MAX_RERANK_N};
    pub use crate::session::MAX_RECONVERT_CHARS;
}
