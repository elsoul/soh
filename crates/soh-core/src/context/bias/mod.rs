//! Immutable per-conversion bias snapshot (`ConversionBias`) cleanly separating
//! passive surrounding-text work context (`B2`), preceding-paragraph LM left
//! context (`B3-Ctx`), and explicit user learning (`M3` adaptation & `M4` learner).

mod lexicon;
mod scoring;
mod user_signal;
mod work_signal;

pub(crate) use lexicon::{
    base_right_transitions, has_base_entry, has_lexical_base_entry_for_reading,
    is_in_vocab_composed_for_base_reading, segment_reading_spans, BaseRightTransition,
};
use user_signal::UserBiasSignal;
use work_signal::WorkBiasSignal;

use crate::learner::PersonalLearner;

use super::{extract_lm_left_context, AdaptationTable, SessionFeatures, WorkContext};

/// Immutable snapshot of active work-context, session-adaptation, and
/// personal-learning signals captured at conversion start. Stored in
/// [`crate::ConversionPlan`] so an open conversion stays frozen even if
/// session context, adaptation, personal learning, or feature flags change
/// while converting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversionBias {
    /// Passive `B2` work-context content terms, subterms, stems, and ephemeral OOVs.
    work: WorkBiasSignal,
    /// Immediate preceding-paragraph text conditioning local LM reranking (`B3-Ctx`).
    lm_left_context: String,
    /// Explicit user choices from in-session `M3` adaptation and persistent `M4` learning.
    user: UserBiasSignal,
}

impl ConversionBias {
    /// Captures the active session signals for a new conversion over
    /// `reading_text`. Returns `None` when all active bias sources have no
    /// applicable data, allowing the engine to run the exact stateless M2
    /// baseline path with zero overhead.
    ///
    /// When `WORK_CONTEXT` is enabled and the host supplied no surrounding
    /// text (`context.is_empty()`), `recent_committed` is used strictly as a
    /// fallback `lm_left_context` for left-context-conditioned LM reranking
    /// (B3-Ctx) and is never exposed to `B2` term/stem/ephemeral extraction.
    pub(crate) fn from_session(
        features: SessionFeatures,
        context: &WorkContext,
        recent_committed: &str,
        adaptation: &AdaptationTable,
        learner: Option<&PersonalLearner>,
        reading_text: &str,
    ) -> Option<ConversionBias> {
        let use_context = features.work_context() && !context.is_empty();
        let lm_left_context = if features.work_context() {
            if !context.is_empty() {
                context.lm_left_context().unwrap_or("").to_owned()
            } else {
                recent_committed.to_owned()
            }
        } else {
            String::new()
        };
        let use_adaptation = features.session_adaptation() && !adaptation.is_empty();
        let learner_snap = if features.personal_learning() {
            learner.and_then(|l| l.snapshot_for(reading_text))
        } else {
            None
        };
        if !use_context && lm_left_context.is_empty() && !use_adaptation && learner_snap.is_none() {
            return None;
        }
        Some(ConversionBias {
            work: if use_context {
                WorkBiasSignal::from_work_context(context)
            } else {
                WorkBiasSignal::default()
            },
            lm_left_context,
            user: UserBiasSignal {
                adaptations: if use_adaptation {
                    adaptation.entries.clone()
                } else {
                    Vec::new()
                },
                learner: learner_snap,
            },
        })
    }

    pub(crate) fn has_context(&self) -> bool {
        !self.work.is_empty()
    }

    /// True when this bias carries any lattice/candidate bonus or ephemeral
    /// vocabulary signal beyond passive `lm_left_context`.
    pub(crate) fn has_ranking_bias(&self) -> bool {
        self.has_context() || self.user.has_ranking_bias()
    }

    pub(crate) fn lm_left_context(&self) -> Option<&str> {
        (!self.lm_left_context.is_empty()).then_some(self.lm_left_context.as_str())
    }

    /// Returns a copy of this bias with `appended` glued onto the end of
    /// `lm_left_context` (bounded to [`super::MAX_LM_LEFT_CONTEXT_CHARS`]) when
    /// left-context LM conditioning is active.
    pub(crate) fn with_appended_lm_left_context(&self, appended: &str) -> ConversionBias {
        let mut cloned = self.clone();
        if !appended.is_empty() {
            cloned.lm_left_context.push_str(appended);
            cloned.lm_left_context = extract_lm_left_context(&cloned.lm_left_context);
        }
        cloned
    }

    /// Creates a passive bias carrying only an in-conversion LM left-context
    /// prefix (`has_ranking_bias() == false`).
    pub(crate) fn from_lm_left_context(prefix: &str) -> Option<ConversionBias> {
        let lm_left_context = extract_lm_left_context(prefix);
        (!lm_left_context.is_empty()).then_some(ConversionBias {
            work: WorkBiasSignal::default(),
            lm_left_context,
            user: UserBiasSignal::default(),
        })
    }
}
