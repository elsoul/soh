//! Explicit user-choice signals (`UserBiasSignal`): in-session `M3` adaptation
//! and persistent `M4` learner OOV injection, overrides, and segment bonuses.

use std::borrow::Cow;

use crate::candidate::{Candidate, CandidateSource, SegmentRequest, SentencePath, Word};
use crate::dict::View;
use crate::lattice::{LatticeExtraWord, MAX_EXTRA_LATTICE_WORDS};
use crate::learner::{LearnerSnapshot, PERSONAL_PAIR_BONUS, PERSONAL_PAIR_CROSS_BOUNDARY_BONUS};

use super::super::oov_guard::{
    is_eligible_personal_oov_surface, is_shredded_katakana_chimera_surface,
    personal_oov_cost_for_reading, MAX_PERSONAL_OOV_READING_CHARS,
};
use super::super::{ADAPTATION_BONUS, ADAPTATION_CROSS_BOUNDARY_BONUS};
use super::lexicon::{
    breaks_single_base_word, has_base_entry, is_in_vocab_composed_for_base_reading,
    segment_spans_and_surfaces, splits_single_base_word, surface_reading_decompositions,
};
use super::ConversionBias;

/// Frozen explicit `M3` + `M4` user-learning snapshot isolated from passive `B2`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct UserBiasSignal {
    pub(super) adaptations: Vec<(String, String)>,
    pub(super) learner: Option<LearnerSnapshot>,
}

impl UserBiasSignal {
    pub(super) fn has_ranking_bias(&self) -> bool {
        !self.adaptations.is_empty() || self.learner.as_ref().is_some_and(|l| !l.is_empty())
    }
}

impl ConversionBias {
    pub(crate) fn personal_oov_words<'a>(
        &'a self,
        view: View<'_>,
        text: &str,
        exact_only: bool,
    ) -> Vec<LatticeExtraWord<'a>> {
        self.personal_oov_words_for(view, text, None, exact_only)
    }

    pub(crate) fn personal_oov_words_for<'a>(
        &'a self,
        view: View<'_>,
        text: &str,
        prev_surface: Option<&str>,
        exact_only: bool,
    ) -> Vec<LatticeExtraWord<'a>> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<LatticeExtraWord<'a>> = Vec::new();
        let mut push_if_oov = |reading: &'a str, surface: &'a str| {
            let r_chars = reading.chars().count();
            if out.len() >= MAX_EXTRA_LATTICE_WORDS
                || !(2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
                || !is_eligible_personal_oov_surface(surface)
                || (exact_only && reading != text)
                || (!exact_only && !text.contains(reading))
                || has_base_entry(view, reading, surface)
                || is_in_vocab_composed_for_base_reading(view, reading, surface)
                || out
                    .iter()
                    .any(|x| x.reading == reading && x.surface == surface)
            {
                return;
            }
            out.push(LatticeExtraWord {
                reading,
                surface,
                cost: personal_oov_cost_for_reading(reading),
            });
        };

        for (reading, surface) in self.user.adaptations.iter().rev() {
            push_if_oov(reading, surface);
        }
        if let Some(learner) = &self.user.learner {
            for (reading, entry) in learner.unigrams() {
                push_if_oov(reading, &entry.surface);
            }
            for (pair_prev, reading, entry) in learner.pairs() {
                if has_base_entry(view, reading, &entry.surface)
                    || crate::ranking::is_decomposable_in_dictionary(view, &entry.surface, reading)
                {
                    continue;
                }
                let eligible_for = |r_cand: &str| {
                    if exact_only {
                        prev_surface == Some(pair_prev.as_str())
                    } else {
                        text.len() > r_cand.len() && text.rfind(r_cand).is_some_and(|pos| pos > 0)
                    }
                };
                if eligible_for(reading) {
                    push_if_oov(reading, &entry.surface);
                }
                let (r_stem, s_stem, tail) = crate::learner::strip_pair_grammatical_tail_in(
                    Some(view),
                    reading,
                    &entry.surface,
                );
                if !tail.is_empty() && eligible_for(r_stem) {
                    push_if_oov(r_stem, s_stem);
                }
            }
        }
        out
    }

    pub(super) fn append_matching_learner_pair_terms(
        &self,
        view: View<'_>,
        reading_text: &str,
        push_unique: &mut dyn FnMut(String, Vec<(String, String)>),
    ) {
        let Some(learner) = &self.user.learner else {
            return;
        };
        for (pair_prev, pair_read, pair_entry) in learner.pairs() {
            let (r_stem, s_stem, _) = crate::learner::strip_pair_grammatical_tail_in(
                Some(view),
                pair_read,
                &pair_entry.surface,
            );
            if r_stem.chars().count() < 2 || !reading_text.contains(r_stem) {
                continue;
            }
            for mut p_subs in surface_reading_decompositions(view, pair_prev, true) {
                p_subs.push((r_stem.to_owned(), s_stem.to_owned()));
                let full_r: String = p_subs.iter().map(|(r, _)| r.as_str()).collect();
                push_unique(full_r, p_subs);
            }
        }
    }

    pub(crate) fn is_personal_oov_for(
        &self,
        view: View<'_>,
        prev_surface: Option<&str>,
        reading: &str,
        surface: &str,
    ) -> bool {
        let r_chars = reading.chars().count();
        if !(2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
            || !is_eligible_personal_oov_surface(surface)
            || has_base_entry(view, reading, surface)
            || is_in_vocab_composed_for_base_reading(view, reading, surface)
        {
            return false;
        }
        self.adapted_surface(reading) == Some(surface)
            || self.user.learner.as_ref().is_some_and(|l| {
                l.preferred_for_in(Some(view), prev_surface, reading)
                    .is_some_and(|(preferred, _)| preferred == surface)
            })
    }

    pub(crate) fn generate_personal_oov_candidates(
        &self,
        view: View<'_>,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        out: &mut Vec<Candidate>,
    ) {
        if request.reading.chars().count() < 2 {
            return;
        }
        let extras = self.personal_oov_words_for(view, request.reading, prev_surface, true);
        if extras.is_empty() {
            return;
        }
        let unknown = view.specials().unknown_kana;
        let lc = request
            .left_context
            .map_or(0, |l| i64::from(view.connection(l, unknown.left)));
        let rc = request
            .right_context
            .map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        for extra in extras {
            if extra.reading != request.reading
                || out.iter().any(|c| {
                    c.source == CandidateSource::BaseVocabulary && c.surface == extra.surface
                })
            {
                continue;
            }
            let words = request.with_words.then(|| {
                vec![Word {
                    reading: request.reading.to_owned(),
                    surface: extra.surface.to_owned(),
                    left: unknown.left,
                    right: unknown.right,
                    cost: extra.cost,
                    from_dictionary: false,
                }]
            });
            out.push(Candidate {
                surface: extra.surface.to_owned(),
                source: CandidateSource::Composed,
                cost: lc.saturating_add(i64::from(extra.cost)).saturating_add(rc),
                inner_boundaries: 0,
                words: words.unwrap_or_default(),
            });
        }
    }

    /// True when `cand_path` differs from `base_path` on a segment promoted by
    /// ephemeral/M3/M4 OOV or an explicit `M4` `(prev_surface, reading)` pair.
    pub(crate) fn path_has_contextualized_override(
        &self,
        view: View<'_>,
        reading: &str,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if self.ephemeral_entries().is_empty() && !self.user.has_ranking_bias() {
            return false;
        }
        let base_segs = segment_spans_and_surfaces(reading, base_path);
        let cand_segs = segment_spans_and_surfaces(reading, cand_path);
        let mut prev_surface = String::new();
        for (idx, ((s, e, surf), seg)) in cand_segs.into_iter().zip(&cand_path.segments).enumerate()
        {
            let seg_r = reading.get(s..e).unwrap_or("");
            if !base_segs
                .iter()
                .any(|(bs, be, bsurf)| *bs == s && *be == e && bsurf == &surf)
            {
                let prev = (idx > 0 && !prev_surface.is_empty()).then_some(prev_surface.as_str());
                if self.is_ephemeral(seg_r, &surf) {
                    return true;
                }
                let seg_breaks = breaks_single_base_word(reading, base_path, s, e);
                if !seg_breaks && self.is_personal_oov_for(view, prev, seg_r, &surf) {
                    return true;
                }
                if !seg_breaks
                    && cand_path
                        .words
                        .get(seg.clone())
                        .filter(|w| w.len() >= 2)
                        .is_some_and(|words| {
                            let head = &words[0];
                            let head_end = s.saturating_add(head.reading.len()).min(e);
                            self.is_personal_oov_for(view, prev, &head.reading, &head.surface)
                                && !splits_single_base_word(reading, base_path, s, head_end)
                        })
                {
                    return true;
                }
                if prev.is_some_and(|p| self.has_effective_pair_surface(view, p, seg_r, &surf)) {
                    return true;
                }
            }
            prev_surface = surf;
        }
        false
    }

    pub(crate) fn adapted_surface(&self, reading: &str) -> Option<&str> {
        self.user
            .adaptations
            .iter()
            .rev()
            .find(|(r, s)| r == reading && !is_shredded_katakana_chimera_surface(s))
            .map(|(_, s)| s.as_str())
    }

    pub(crate) fn personal_preferred(
        &self,
        view: View<'_>,
        prev_surface: Option<&str>,
        seg_reading: &str,
    ) -> Option<(Cow<'_, str>, i64, bool)> {
        let snap = self.user.learner.as_ref()?;
        let (surface, max_bonus) = snap.preferred_for_in(Some(view), prev_surface, seg_reading)?;
        if is_shredded_katakana_chimera_surface(&surface) {
            return None;
        }
        let is_pair = prev_surface
            .and_then(|prev| snap.effective_pair_surface_in(Some(view), prev, seg_reading))
            .is_some();
        Some((surface, max_bonus, is_pair))
    }

    pub(super) fn has_effective_pair_surface(
        &self,
        view: View<'_>,
        prev_surface: &str,
        seg_reading: &str,
        seg_surface: &str,
    ) -> bool {
        self.user
            .learner
            .as_ref()
            .and_then(|l| l.effective_pair_surface_in(Some(view), prev_surface, seg_reading))
            .is_some_and(|ps| ps == seg_surface && !is_shredded_katakana_chimera_surface(&ps))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn user_segment_bonus(
        &self,
        view: Option<View<'_>>,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        same_boundaries: bool,
        right_clash: bool,
        seg_breaks_base_word: bool,
    ) -> i64 {
        let mut bonus = 0i64;
        let adapted = self.adapted_surface(seg_reading);
        if !right_clash && !seg_breaks_base_word && adapted == Some(seg_surface) {
            bonus = bonus.saturating_add(if same_boundaries {
                ADAPTATION_BONUS
            } else {
                ADAPTATION_CROSS_BOUNDARY_BONUS
            });
        }
        if let Some(learner) = self.user.learner.as_ref().filter(|l| !l.is_empty()) {
            let pair_reward = if same_boundaries {
                PERSONAL_PAIR_BONUS
            } else {
                PERSONAL_PAIR_CROSS_BOUNDARY_BONUS
            };
            let personal_bonus = if right_clash || seg_breaks_base_word {
                prev_surface
                    .and_then(|prev| learner.effective_pair_surface_in(view, prev, seg_reading))
                    .filter(|pair_surf| pair_surf == seg_surface)
                    .map_or(0, |_| pair_reward)
            } else {
                learner.segment_bonus_in(
                    view,
                    prev_surface,
                    seg_reading,
                    seg_surface,
                    same_boundaries,
                    adapted.is_some(),
                )
            };
            bonus = bonus.saturating_add(personal_bonus);
        }
        bonus
    }
}
