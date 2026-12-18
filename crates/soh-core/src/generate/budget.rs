//! Candidate count ceilings, cost margins, and per-segment path budget rules
//! for [`super::LatticeGenerator`].

use crate::candidate::CandidateSource;
use crate::context::is_pure_katakana_loanword;

/// Limit 256 characters: a longer reading is not searched and gets the reading and its katakana only (contract section 4.5), which bounds the lattice of one conversion.
pub const MAX_READING_CHARS: usize = 256;

/// Limit 32: distinct surfaces taken from paths through the lattice for one segment, not counting the split paths below. Provisional, not measured.
pub const MAX_PATH_CANDIDATES: usize = 32;

/// Limit 24: non-split multi-word (`Composed`) paths kept when the best conversion is itself multi-word. Bounds tail combinations on multi-word segments while keeping genuine homophone+particle alternatives (e.g. `調の`, `プレスリリース調の`). Provisional, not measured.
pub const MAX_COMPOSED_PATH_CANDIDATES: usize = 24;

/// Limit 4: non-split multi-word (`Composed`) paths kept when a single-word `BaseVocabulary` entry is already the best conversion. Exact single-word entries are always listed separately up to [`MAX_EXACT_ENTRY_CANDIDATES`]. Provisional, not measured.
pub const MAX_COMPOSED_WITH_BASE_BEST: usize = 4;

/// Limit 8: hard cap on split paths (`inner_boundaries > usual`) kept for one segment (applied to 4+-character readings whose best conversion is a single-word entry). Provisional, not measured.
pub const MAX_SPLIT_PATH_CANDIDATES: usize = 8;

/// Limit 4: split paths kept when the best conversion is already multi-word (`Composed`) or a short (`<= 3`-character) single-word entry. Provisional, not measured.
pub const MAX_SPLIT_COMPOSED_CANDIDATES: usize = 4;

/// Limit 256: dictionary entries that match a segment's reading exactly and are listed whether or not a path reached them. Provisional, not measured.
pub const MAX_EXACT_ENTRY_CANDIDATES: usize = 256;

/// Cost margin (relative to the best path) for non-split multi-word `Composed`
/// paths when the best path is itself multi-word.
pub(super) const COMPOSED_PATH_COST_MARGIN: i64 = 4_500;

/// Cost margin for non-split multi-word `Composed` paths when the best path is
/// a single-word `BaseVocabulary` entry.
pub(super) const BASE_BEST_COMPOSED_MARGIN: i64 = 3_200;

/// Tighter cost margin for 3+-morpheme non-digit, non-hiragana non-split
/// `Composed` paths when the best path is already a single-word `BaseVocabulary`
/// entry on a digit-free reading.
pub(super) const BASE_BEST_MULTI3_COMPOSED_MARGIN: i64 = 800;

/// Cost margin for split paths when the best path is a short (`<= 3`-char)
/// single-word `BaseVocabulary` entry.
pub(super) const SHORT_BASE_SPLIT_MARGIN: i64 = 3_000;

/// Cost margin for split paths when the best path is a single-segment
/// (`usual_boundaries == 0`) multi-word `Composed` conversion.
pub(super) const COMPOSED_BEST_SPLIT_MARGIN: i64 = 3_800;

/// Cost margin for split paths when the best path already crosses at least one
/// segment boundary (`usual_boundaries >= 1`).
pub(super) const STRETCHED_SPLIT_MARGIN: i64 = 3_000;

pub(super) struct PathBudgets {
    pub best_cost: i64,
    pub usual_boundaries: u32,
    pub best_single_word: bool,
    pub best_pure_katakana: bool,
    pub composed_cap: usize,
    pub composed_margin: Option<i64>,
    pub split_cap: usize,
    pub split_margin: Option<i64>,
}

impl PathBudgets {
    pub fn from_first_path(
        cost: i64,
        boundaries: u32,
        source: CandidateSource,
        surface: &str,
        reading_chars: usize,
        margin: Option<i64>,
    ) -> Self {
        let best_single_word = source == CandidateSource::BaseVocabulary;
        let composed_cap = if best_single_word {
            MAX_COMPOSED_WITH_BASE_BEST
        } else {
            MAX_COMPOSED_PATH_CANDIDATES
        };
        let composed_margin = margin.map(|m| {
            let cap = if best_single_word {
                BASE_BEST_COMPOSED_MARGIN
            } else {
                COMPOSED_PATH_COST_MARGIN
            };
            m.min(cap)
        });
        let split_cap = if best_single_word && reading_chars >= 4 {
            MAX_SPLIT_PATH_CANDIDATES
        } else {
            MAX_SPLIT_COMPOSED_CANDIDATES
        };
        let split_margin = margin.map(|m| {
            let cap = if best_single_word {
                if reading_chars <= 3 {
                    SHORT_BASE_SPLIT_MARGIN
                } else {
                    m
                }
            } else if boundaries == 0 {
                COMPOSED_BEST_SPLIT_MARGIN
            } else {
                STRETCHED_SPLIT_MARGIN
            };
            m.min(cap)
        });
        Self {
            best_cost: cost,
            usual_boundaries: boundaries,
            best_single_word,
            best_pure_katakana: best_single_word && is_pure_katakana_loanword(surface),
            composed_cap,
            composed_margin,
            split_cap,
            split_margin,
        }
    }
}
