//! Frozen per-conversion personal-learning query snapshot ([`LearnerSnapshot`]).

use std::borrow::Cow;

use super::tail::{split_reading_grammatical_tails, strip_pair_grammatical_tail_in};
use super::{
    PairEntry, UnigramEntry, PERSONAL_DECAY_HALF_EVENTS, PERSONAL_PAIR_BONUS,
    PERSONAL_PAIR_CROSS_BOUNDARY_BONUS, PERSONAL_UNIGRAM_BASE_BONUS,
    PERSONAL_UNIGRAM_CROSS_BOUNDARY_BONUS, PERSONAL_UNIGRAM_MAX_BONUS, PERSONAL_UNIGRAM_MIN_BONUS,
};

/// Frozen, lightweight per-conversion snapshot captured from
/// [`super::PersonalLearner`] at conversion start so an open conversion never
/// mutates when learning state changes mid-conversion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LearnerSnapshot {
    pub(super) seq: u64,
    pub(super) unigrams: Vec<(String, UnigramEntry)>,
    pub(super) pairs: Vec<(String, String, PairEntry)>,
}

impl LearnerSnapshot {
    pub(crate) fn is_empty(&self) -> bool {
        self.unigrams.is_empty() && self.pairs.is_empty()
    }

    pub(crate) fn pair_entry(&self, prev_surface: &str, reading: &str) -> Option<&PairEntry> {
        self.pairs
            .iter()
            .find(|(p, r, _)| p == prev_surface && r == reading)
            .map(|(_, _, e)| e)
    }

    /// Resolves a context-conditioned `M4` pair `(prev_surface, seg_reading)`
    /// exactly first, or generalizes a learned `>= 2`-mora non-hiragana stem
    /// under the exact same `prev_surface` across attached grammatical case/topic
    /// particles and copula endings (`完全|解 -> 完全|解が`, `この|意図でした -> この|意図は`).
    #[cfg(test)]
    pub(crate) fn effective_pair_surface(
        &self,
        prev_surface: &str,
        seg_reading: &str,
    ) -> Option<Cow<'_, str>> {
        self.effective_pair_surface_in(None, prev_surface, seg_reading)
    }

    pub(crate) fn effective_pair_surface_in(
        &self,
        view: Option<crate::dict::View<'_>>,
        prev_surface: &str,
        seg_reading: &str,
    ) -> Option<Cow<'_, str>> {
        if let Some(exact) = self.pair_entry(prev_surface, seg_reading) {
            return Some(Cow::Borrowed(exact.surface.as_str()));
        }
        let q_splits = split_reading_grammatical_tails(seg_reading);
        let mut best: Option<(u64, String)> = None;
        for (p_prev, p_read, p_entry) in &self.pairs {
            if p_prev != prev_surface {
                continue;
            }
            let (p_stem_r, p_stem_s, p_tail) =
                strip_pair_grammatical_tail_in(view, p_read, &p_entry.surface);
            if p_stem_s == p_stem_r || p_stem_r.chars().count() < 2 {
                continue;
            }
            for &(q_stem_r, q_tail) in &q_splits {
                if (p_tail.is_empty() && q_tail.is_empty()) || p_stem_r != q_stem_r {
                    continue;
                }
                if best.as_ref().is_none_or(|(seq, _)| p_entry.last_seq > *seq) {
                    best = Some((p_entry.last_seq, format!("{p_stem_s}{q_tail}")));
                }
            }
        }
        best.map(|(_, s)| Cow::Owned(s))
    }

    pub(crate) fn unigram_entry(&self, reading: &str) -> Option<&UnigramEntry> {
        self.unigrams
            .iter()
            .find(|(r, _)| r == reading)
            .map(|(_, e)| e)
    }

    pub(crate) fn unigrams(&self) -> &[(String, UnigramEntry)] {
        &self.unigrams
    }

    pub(crate) fn pairs(&self) -> &[(String, String, PairEntry)] {
        &self.pairs
    }

    /// Computes the bounded single-segment unigram bonus with smooth
    /// event-age decay (`6_000 * 256 / (256 + age)` clamped to `1_800..=6_000`).
    pub(crate) fn unigram_bonus(&self, entry: &UnigramEntry, same_boundaries: bool) -> i64 {
        if !same_boundaries {
            return PERSONAL_UNIGRAM_CROSS_BOUNDARY_BONUS;
        }
        let age = self.seq.saturating_sub(entry.last_seq);
        let denom = PERSONAL_DECAY_HALF_EVENTS.saturating_add(age);
        let decayed =
            (PERSONAL_UNIGRAM_BASE_BONUS as u64).saturating_mul(PERSONAL_DECAY_HALF_EVENTS) / denom;
        (decayed as i64).clamp(PERSONAL_UNIGRAM_MIN_BONUS, PERSONAL_UNIGRAM_MAX_BONUS)
    }

    /// Returns the bounded personal-learning cost bonus for one segment.
    ///
    /// Left-context pair matches `(prev_surface, seg_reading) -> seg_surface`
    /// take priority (`PERSONAL_PAIR_BONUS = 6_000` on matching boundaries).
    /// When no pair matches and session-level adaptation did not fire on this
    /// reading, falls back to the smoothly decayed unigram bonus.
    #[cfg(test)]
    pub(crate) fn segment_bonus(
        &self,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        same_boundaries: bool,
        session_adaptation_active_for_reading: bool,
    ) -> i64 {
        self.segment_bonus_in(
            None,
            prev_surface,
            seg_reading,
            seg_surface,
            same_boundaries,
            session_adaptation_active_for_reading,
        )
    }

    pub(crate) fn segment_bonus_in(
        &self,
        view: Option<crate::dict::View<'_>>,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        same_boundaries: bool,
        session_adaptation_active_for_reading: bool,
    ) -> i64 {
        if let Some(prev) = prev_surface {
            if let Some(pair_surf) = self.effective_pair_surface_in(view, prev, seg_reading) {
                if pair_surf == seg_surface {
                    return if same_boundaries {
                        PERSONAL_PAIR_BONUS
                    } else {
                        PERSONAL_PAIR_CROSS_BOUNDARY_BONUS
                    };
                }
                // A different surface is learned for this exact left context:
                // do not boost a competing unigram surface here.
                return 0;
            }
        }
        if !session_adaptation_active_for_reading {
            if let Some(uni) = self.unigram_entry(seg_reading) {
                if uni.surface == seg_surface {
                    return self.unigram_bonus(uni, same_boundaries);
                }
            }
        }
        0
    }

    /// Returns the preferred learned `(surface, max_bonus)` for a segment when
    /// checking whether a rare learned candidate was pruned outside top-N paths.
    pub(crate) fn preferred_for_in(
        &self,
        view: Option<crate::dict::View<'_>>,
        prev_surface: Option<&str>,
        seg_reading: &str,
    ) -> Option<(Cow<'_, str>, i64)> {
        if let Some(prev) = prev_surface {
            if let Some(pair_surf) = self.effective_pair_surface_in(view, prev, seg_reading) {
                return Some((pair_surf, PERSONAL_PAIR_BONUS));
            }
        }
        self.unigram_entry(seg_reading).map(|u| {
            (
                Cow::Borrowed(u.surface.as_str()),
                self.unigram_bonus(u, true),
            )
        })
    }
}
