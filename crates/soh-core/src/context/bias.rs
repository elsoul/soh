//! Immutable per-conversion bias snapshot (`ConversionBias`) combining work context (`B2`),
//! session adaptation (`M3`), and personal learning (`M4`) with boundary & clash guards.

use std::borrow::Cow;

use crate::candidate::{
    Candidate, CandidateSource, SegmentRequest, SentencePath, Word, UNRANKED_COST,
};
use crate::dict::{IndexKind, View};
use crate::lattice::{Lattice, LatticeExtraWord, NodeKind, MAX_EXTRA_LATTICE_WORDS};
use crate::learner::{
    LearnerSnapshot, PersonalLearner, MAX_SEGMENT_BIAS, PERSONAL_PAIR_BONUS,
    PERSONAL_PAIR_CROSS_BOUNDARY_BONUS,
};
use crate::text::is_emoji_surface;

use super::{
    extract_kanji_stem, extract_lm_left_context, is_cjk_ideograph,
    is_eligible_personal_oov_surface, is_shredded_katakana_chimera_surface,
    personal_oov_cost_for_reading, AdaptationTable, EphemeralEntry, SentenceBonusBreakdown,
    SessionFeatures, WorkContext, ADAPTATION_BONUS, ADAPTATION_CROSS_BOUNDARY_BONUS,
    CONTEXT_EXACT_SEGMENT_BONUS, CONTEXT_WORD_BONUS, EPHEMERAL_CANDIDATE_COST,
    MAX_PERSONAL_OOV_READING_CHARS, RIGHT_CONN_CLASH_THRESHOLD,
};

/// Immutable snapshot of active work-context, session-adaptation, and
/// personal-learning signals captured at conversion start. Stored in
/// [`crate::ConversionPlan`] so an open conversion stays frozen even if
/// session context, adaptation, personal learning, or feature flags change
/// while converting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversionBias {
    terms: Vec<String>,
    subterms: Vec<String>,
    stems: Vec<String>,
    ephemeral: Vec<EphemeralEntry>,
    derived_oov: Vec<EphemeralEntry>,
    lm_left_context: String,
    adaptations: Vec<(String, String)>,
    learner: Option<LearnerSnapshot>,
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
            terms: if use_context {
                context.terms.clone()
            } else {
                Vec::new()
            },
            subterms: if use_context {
                context.subterms.clone()
            } else {
                Vec::new()
            },
            stems: if use_context {
                context.stems.clone()
            } else {
                Vec::new()
            },
            ephemeral: if use_context {
                context.ephemeral.clone()
            } else {
                Vec::new()
            },
            derived_oov: if use_context {
                context.derived_oov.clone()
            } else {
                Vec::new()
            },
            lm_left_context,
            adaptations: if use_adaptation {
                adaptation.entries.clone()
            } else {
                Vec::new()
            },
            learner: learner_snap,
        })
    }

    pub(crate) fn has_context(&self) -> bool {
        !self.terms.is_empty()
            || !self.subterms.is_empty()
            || !self.stems.is_empty()
            || !self.ephemeral.is_empty()
            || !self.derived_oov.is_empty()
    }

    /// True when this bias carries any lattice/candidate bonus or ephemeral
    /// vocabulary signal beyond passive `lm_left_context`.
    pub(crate) fn has_ranking_bias(&self) -> bool {
        self.has_context()
            || !self.adaptations.is_empty()
            || self.learner.as_ref().is_some_and(|l| !l.is_empty())
    }

    pub(crate) fn lm_left_context(&self) -> Option<&str> {
        (!self.lm_left_context.is_empty()).then_some(self.lm_left_context.as_str())
    }

    /// Returns a copy of this bias with `appended` glued onto the end of
    /// `lm_left_context` (bounded to [`MAX_LM_LEFT_CONTEXT_CHARS`]) when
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
            terms: Vec::new(),
            subterms: Vec::new(),
            stems: Vec::new(),
            ephemeral: Vec::new(),
            derived_oov: Vec::new(),
            lm_left_context,
            adaptations: Vec::new(),
            learner: None,
        })
    }

    pub(crate) fn ephemeral_entries(&self) -> &[EphemeralEntry] {
        &self.ephemeral
    }

    pub(crate) fn ephemeral_for(&self, reading: &str) -> Option<&EphemeralEntry> {
        self.ephemeral.iter().find(|e| e.reading == reading)
    }

    pub(crate) fn is_ephemeral(&self, reading: &str, surface: &str) -> bool {
        self.ephemeral
            .iter()
            .any(|e| e.reading == reading && e.surface == surface)
    }

    /// Collects bounded, deduplicated out-of-base-dictionary `(reading, surface)`
    /// entries from active M3 session adaptation and M4 personal learning matching `text`.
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
            if out.len() >= MAX_EXTRA_LATTICE_WORDS {
                return;
            }
            let r_chars = reading.chars().count();
            if !(2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
                || !is_eligible_personal_oov_surface(surface)
                || (exact_only && reading != text)
                || (!exact_only && !text.contains(reading))
                || has_base_entry(view, reading, surface)
                || is_in_vocab_composed_for_base_reading(view, reading, surface)
            {
                return;
            }
            if out
                .iter()
                .any(|existing| existing.reading == reading && existing.surface == surface)
            {
                return;
            }
            out.push(LatticeExtraWord {
                reading,
                surface,
                cost: personal_oov_cost_for_reading(reading),
            });
        };

        for (reading, surface) in self.adaptations.iter().rev() {
            push_if_oov(reading, surface);
        }
        if let Some(learner) = &self.learner {
            for (reading, entry) in learner.unigrams() {
                push_if_oov(reading, &entry.surface);
            }
            for (pair_prev, reading, entry) in learner.pairs() {
                let eligible_for = |r_cand: &str| {
                    if exact_only {
                        prev_surface == Some(pair_prev.as_str())
                    } else {
                        // Context pairs only apply to 2nd+ segments, so require a
                        // non-empty prefix before `r_cand` in whole-sentence mode.
                        text.len() > r_cand.len() && text.rfind(r_cand).is_some_and(|pos| pos > 0)
                    }
                };
                if has_base_entry(view, reading, &entry.surface)
                    || crate::ranking::is_decomposable_in_dictionary(view, &entry.surface, reading)
                {
                    continue;
                }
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

    /// Like [`ConversionBias::personal_oov_words`], also appending matching
    /// out-of-base-dictionary `WorkContext` ephemeral entries when a local LM is
    /// active so OOV domain/proper nouns followed by particles (`〇〇は`, `〇〇の`)
    /// can be segmented and vetted in whole-sentence LM scoring.
    pub(crate) fn extra_lattice_words_for_lm<'a>(
        &'a self,
        view: View<'_>,
        text: &str,
    ) -> Vec<LatticeExtraWord<'a>> {
        let mut out = self.personal_oov_words(view, text, false);
        if text.is_empty() {
            return out;
        }
        for (entries, cost_fn_is_eph) in [(&self.ephemeral, true), (&self.derived_oov, false)] {
            for e in entries {
                if out.len() >= MAX_EXTRA_LATTICE_WORDS {
                    break;
                }
                let r_chars = e.reading.chars().count();
                if (2..=MAX_PERSONAL_OOV_READING_CHARS).contains(&r_chars)
                    && is_eligible_personal_oov_surface(&e.surface)
                    && text.contains(&e.reading)
                    && !has_base_entry(view, &e.reading, &e.surface)
                    && !out
                        .iter()
                        .any(|x| x.reading == e.reading && x.surface == e.surface)
                {
                    let cost = if cost_fn_is_eph {
                        EPHEMERAL_CANDIDATE_COST as i32
                    } else {
                        personal_oov_cost_for_reading(&e.reading)
                    };
                    out.push(LatticeExtraWord {
                        reading: &e.reading,
                        surface: &e.surface,
                        cost,
                    });
                }
            }
        }
        out
    }

    /// Collects `(full_reading, sub_words)` from active `WorkContext` terms
    /// (including multi-morpheme compounds decomposed via the surface lattice)
    /// and ephemeral entries whose `full_reading` (`>= 2` chars) occurs inside
    /// `reading_text`.
    pub(crate) fn matching_context_terms(
        &self,
        view: View<'_>,
        reading_text: &str,
    ) -> Vec<(String, Vec<(String, String)>)> {
        if reading_text.is_empty() {
            return Vec::new();
        }
        let specials = *view.specials();
        let mut out: Vec<(String, Vec<(String, String)>)> = Vec::new();
        let mut push_unique = |full_r: String, sub_words: Vec<(String, String)>| {
            if full_r.chars().count() >= 2
                && !sub_words.is_empty()
                && reading_text.contains(&full_r)
                && !out.iter().any(|(er, ew)| er == &full_r && ew == &sub_words)
            {
                out.push((full_r, sub_words));
            }
        };
        let mut emit_surface_term = |term_surf: &str, allow_multi_decomp: bool| {
            let mut found_single = false;
            if let Some(s_key) = view.find(IndexKind::Surface, term_surf) {
                view.for_each_entry(IndexKind::Surface, s_key, &mut |entry| {
                    found_single = true;
                    let r = view.entry_reading(entry);
                    push_unique(r.to_owned(), vec![(r.to_owned(), term_surf.to_owned())]);
                });
            }
            if !found_single && allow_multi_decomp && term_surf.chars().count() >= 2 {
                let surf_lat = Lattice::build(view, term_surf, IndexKind::Surface);
                let fwd = surf_lat.forward(Some(specials.bos_right));
                if let Some(best) = surf_lat.best_path(&fwd, Some(specials.eos_left)) {
                    if (2..=4).contains(&best.len()) {
                        let mut subs = Vec::with_capacity(best.len());
                        let mut all_dict = true;
                        for nid in best {
                            match surf_lat.node(nid).map(|n| n.kind) {
                                Some(NodeKind::Entry(eid)) => {
                                    subs.push((
                                        view.entry_reading(eid).to_owned(),
                                        view.entry_surface(eid).to_owned(),
                                    ));
                                }
                                _ => {
                                    all_dict = false;
                                    break;
                                }
                            }
                        }
                        if all_dict {
                            let full_r: String = subs.iter().map(|(r, _)| r.as_str()).collect();
                            push_unique(full_r, subs);
                        }
                    }
                }
            }
        };
        for term_surf in &self.terms {
            emit_surface_term(term_surf, true);
        }
        for sub_surf in &self.subterms {
            emit_surface_term(sub_surf, false);
        }
        for e in &self.ephemeral {
            push_unique(
                e.reading.clone(),
                vec![(e.reading.clone(), e.surface.clone())],
            );
        }
        for e in &self.derived_oov {
            push_unique(
                e.reading.clone(),
                vec![(e.reading.clone(), e.surface.clone())],
            );
        }
        if let Some(learner) = &self.learner {
            for (pair_prev, pair_read, pair_entry) in learner.pairs() {
                let (r_stem, s_stem, _) = crate::learner::strip_pair_grammatical_tail_in(
                    Some(view),
                    pair_read,
                    &pair_entry.surface,
                );
                if r_stem.chars().count() < 2 || !reading_text.contains(r_stem) {
                    continue;
                }
                let mut prev_subs_list: Vec<Vec<(String, String)>> = Vec::new();
                if let Some(s_key) = view.find(IndexKind::Surface, pair_prev) {
                    view.for_each_entry(IndexKind::Surface, s_key, &mut |entry| {
                        let pr = view.entry_reading(entry);
                        prev_subs_list.push(vec![(pr.to_owned(), pair_prev.clone())]);
                    });
                }
                if prev_subs_list.is_empty() && pair_prev.chars().count() >= 2 {
                    let surf_lat = Lattice::build(view, pair_prev, IndexKind::Surface);
                    let fwd = surf_lat.forward(Some(specials.bos_right));
                    if let Some(best) = surf_lat.best_path(&fwd, Some(specials.eos_left)) {
                        if (2..=4).contains(&best.len()) {
                            let mut subs = Vec::with_capacity(best.len());
                            let mut all_dict = true;
                            for nid in best {
                                match surf_lat.node(nid).map(|n| n.kind) {
                                    Some(NodeKind::Entry(eid)) => subs.push((
                                        view.entry_reading(eid).to_owned(),
                                        view.entry_surface(eid).to_owned(),
                                    )),
                                    _ => {
                                        all_dict = false;
                                        break;
                                    }
                                }
                            }
                            if all_dict {
                                prev_subs_list.push(subs);
                            }
                        }
                    }
                }
                for mut p_subs in prev_subs_list {
                    p_subs.push((r_stem.to_owned(), s_stem.to_owned()));
                    let full_r: String = p_subs.iter().map(|(r, _)| r.as_str()).collect();
                    push_unique(full_r, p_subs);
                }
            }
        }
        out
    }

    /// True when `cand_path` introduces at least one exact `WorkContext` term
    /// (single-word or contiguous multi-word compound) or ephemeral surface not
    /// already present in `base_path`.
    pub(crate) fn path_introduces_exact_context_term(
        &self,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if cand_path.words.iter().any(|cw| {
            let is_synth_derived =
                !cw.from_dictionary && self.is_derived_oov_only(&cw.reading, &cw.surface);
            !is_synth_derived
                && (self.has_exact_term(&cw.surface) || self.is_ephemeral(&cw.reading, &cw.surface))
                && !base_path.words.iter().any(|bw| bw.surface == cw.surface)
        }) {
            return true;
        }
        if cand_path.words.len() >= 2 && !self.terms.is_empty() {
            let base_full = base_path.surface();
            for a in 0..cand_path.words.len() {
                let mut acc = String::new();
                for (offset, w) in cand_path.words[a..cand_path.words.len().min(a + 4)]
                    .iter()
                    .enumerate()
                {
                    if !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface) {
                        break;
                    }
                    acc.push_str(&w.surface);
                    if offset > 0 && self.has_exact_term(&acc) && !base_full.contains(&acc) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// True when `cand_path` introduces a symmetric 2-kanji sub-compound anchor
    /// with `WorkContext` not already in `base_path` (Stage-4 shortlist only).
    pub(crate) fn path_introduces_context_subterm(
        &self,
        base_path: &SentencePath,
        cand_path: &SentencePath,
    ) -> bool {
        if self.terms.is_empty() && self.subterms.is_empty() && self.derived_oov.is_empty() {
            return false;
        }
        let base_full = base_path.surface();
        let matches_2kanji_anchor = |stem2: &str| -> bool {
            !base_full.contains(stem2)
                && (self.terms.iter().any(|t| t == stem2)
                    || self.subterms.iter().any(|st| st == stem2))
        };
        if cand_path.words.iter().any(|cw| {
            if base_full.contains(&cw.surface) {
                return false;
            }
            if self.subterms.iter().any(|st| st == &cw.surface)
                || self
                    .derived_oov
                    .iter()
                    .any(|e| e.reading == cw.reading && e.surface == cw.surface)
            {
                return true;
            }
            if cw.from_dictionary {
                let k_chars: Vec<(usize, char)> = cw.surface.char_indices().collect();
                if (3..=5).contains(&k_chars.len())
                    && k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch))
                {
                    let prefix2 = &cw.surface[..k_chars[2].0];
                    let suffix2 = &cw.surface[k_chars[k_chars.len() - 2].0..];
                    if matches_2kanji_anchor(prefix2)
                        || (suffix2 != prefix2 && matches_2kanji_anchor(suffix2))
                    {
                        return true;
                    }
                }
            }
            false
        }) {
            return true;
        }
        if cand_path.words.len() >= 2 && !self.subterms.is_empty() {
            for pair in cand_path.words.windows(2) {
                let acc = format!("{}{}", pair[0].surface, pair[1].surface);
                if self.subterms.iter().any(|st| st == &acc) && !base_full.contains(&acc) {
                    return true;
                }
            }
        }
        false
    }

    /// True when `(reading, surface)` is a learned out-of-base-dictionary content
    /// word preferred in `prev_surface` context by M3 session adaptation or M4
    /// personal learning.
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
        if self.adapted_surface(reading) == Some(surface) {
            return true;
        }
        self.learner.as_ref().is_some_and(|l| {
            l.preferred_for_in(Some(view), prev_surface, reading)
                .is_some_and(|(preferred, _)| preferred == surface)
        })
    }

    /// Appends learned out-of-base-dictionary candidates matching
    /// `request.reading` when not already listed as `BaseVocabulary`.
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
            if extra.reading != request.reading {
                continue;
            }
            let already_base = out
                .iter()
                .any(|c| c.source == CandidateSource::BaseVocabulary && c.surface == extra.surface);
            if already_base {
                continue;
            }
            let cost = lc.saturating_add(i64::from(extra.cost)).saturating_add(rc);
            let words = if request.with_words {
                vec![Word {
                    reading: request.reading.to_owned(),
                    surface: extra.surface.to_owned(),
                    left: unknown.left,
                    right: unknown.right,
                    cost: extra.cost,
                    from_dictionary: false,
                }]
            } else {
                Vec::new()
            };
            out.push(Candidate {
                surface: extra.surface.to_owned(),
                source: CandidateSource::Composed,
                cost,
                inner_boundaries: 0,
                words,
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
        if self.ephemeral.is_empty()
            && self.adaptations.is_empty()
            && self.learner.as_ref().is_none_or(|l| l.is_empty())
        {
            return false;
        }
        let mut base_segments: Vec<(usize, usize, String)> =
            Vec::with_capacity(base_path.segments.len());
        let mut byte_pos = 0usize;
        for seg in &base_path.segments {
            let start = byte_pos;
            let mut surf = String::new();
            if let Some(words) = base_path.words.get(seg.clone()) {
                for w in words {
                    byte_pos = byte_pos.saturating_add(w.reading.len());
                    surf.push_str(&w.surface);
                }
            }
            base_segments.push((start, byte_pos.min(reading.len()), surf));
        }

        let mut cand_pos = 0usize;
        let mut prev_surface = String::new();
        let mut surface = String::new();
        for (seg_idx, seg) in cand_path.segments.iter().enumerate() {
            let start = cand_pos;
            surface.clear();
            if let Some(words) = cand_path.words.get(seg.clone()) {
                for w in words {
                    cand_pos = cand_pos.saturating_add(w.reading.len());
                    surface.push_str(&w.surface);
                }
            }
            let end = cand_pos.min(reading.len());
            let seg_reading = reading.get(start..end).unwrap_or("");
            let matches_base = base_segments
                .iter()
                .any(|(bs, be, bsurf)| *bs == start && *be == end && bsurf == &surface);
            if !matches_base {
                let prev =
                    (seg_idx > 0 && !prev_surface.is_empty()).then_some(prev_surface.as_str());
                if self.is_ephemeral(seg_reading, &surface) {
                    return true;
                }
                let seg_breaks = breaks_single_base_word(reading, base_path, start, end);
                if !seg_breaks && self.is_personal_oov_for(view, prev, seg_reading, &surface) {
                    return true;
                }
                if let Some(words) = cand_path.words.get(seg.clone()) {
                    if !seg_breaks && words.len() >= 2 {
                        let head = &words[0];
                        let head_end = start.saturating_add(head.reading.len()).min(end);
                        if self.is_personal_oov_for(view, prev, &head.reading, &head.surface)
                            && !splits_single_base_word(reading, base_path, start, head_end)
                        {
                            return true;
                        }
                    }
                }
                if let Some(prev) = prev {
                    if let Some(learner) = &self.learner {
                        if learner
                            .effective_pair_surface_in(Some(view), prev, seg_reading)
                            .is_some_and(|pair_surf| {
                                pair_surf == surface
                                    && !is_shredded_katakana_chimera_surface(&pair_surf)
                            })
                        {
                            return true;
                        }
                    }
                }
            }
            prev_surface.clear();
            prev_surface.push_str(&surface);
        }
        false
    }

    pub(crate) fn adapted_surface(&self, reading: &str) -> Option<&str> {
        self.adaptations
            .iter()
            .rev()
            .find(|(r, s)| r == reading && !is_shredded_katakana_chimera_surface(s))
            .map(|(_, s)| s.as_str())
    }

    /// Returns `(surface, max_bonus, is_pair)` for personal learning, where
    /// `is_pair` is true when matched from an explicit `(prev_surface, reading)`
    /// pair rather than a standalone unigram.
    pub(crate) fn personal_preferred(
        &self,
        view: View<'_>,
        prev_surface: Option<&str>,
        seg_reading: &str,
    ) -> Option<(Cow<'_, str>, i64, bool)> {
        let snap = self.learner.as_ref()?;
        let (surface, max_bonus) = snap.preferred_for_in(Some(view), prev_surface, seg_reading)?;
        if is_shredded_katakana_chimera_surface(&surface) {
            return None;
        }
        let is_pair = prev_surface
            .and_then(|prev| snap.effective_pair_surface_in(Some(view), prev, seg_reading))
            .is_some();
        Some((surface, max_bonus, is_pair))
    }

    fn has_exact_term(&self, surface: &str) -> bool {
        self.terms.iter().any(|term| term == surface)
    }

    fn is_derived_oov_only(&self, reading: &str, surface: &str) -> bool {
        !self.is_ephemeral(reading, surface)
            && self
                .derived_oov
                .iter()
                .any(|e| e.reading == reading && e.surface == surface)
    }

    fn matches_stem(&self, surface: &str) -> bool {
        if self.stems.is_empty() {
            return false;
        }
        extract_kanji_stem(surface).is_some_and(|stem| self.stems.iter().any(|s| s == stem))
    }

    /// Bounded bonus for one segment (higher reduces effective cost), capped
    /// at [`MAX_SEGMENT_BIAS`].
    ///
    /// Both whole-reading sentence selection and single-segment candidate
    /// ranking use this exact formula so `plan` and `list` always agree.
    pub(crate) fn segment_bonus(
        &self,
        view: Option<View<'_>>,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        words: &[Word],
        same_boundaries: bool,
    ) -> i64 {
        self.segment_bonus_breakdown_with_guard(
            view,
            prev_surface,
            seg_reading,
            seg_surface,
            words,
            same_boundaries,
            false,
            false,
            &[],
        )
        .total
    }

    #[allow(clippy::too_many_arguments)]
    fn segment_bonus_breakdown_with_guard(
        &self,
        view: Option<View<'_>>,
        prev_surface: Option<&str>,
        seg_reading: &str,
        seg_surface: &str,
        words: &[Word],
        same_boundaries: bool,
        right_clash: bool,
        seg_breaks_base_word: bool,
        word_breaks_base: &[bool],
    ) -> SentenceBonusBreakdown {
        if is_emoji_surface(seg_surface) || is_shredded_katakana_chimera_surface(seg_surface) {
            return SentenceBonusBreakdown::default();
        }
        let mut b2_passive = 0i64;
        let mut explicit_or_ephemeral = 0i64;
        let seg_is_ephemeral = self
            .ephemeral
            .iter()
            .any(|e| e.reading == seg_reading && e.surface == seg_surface);
        let word_is_ephemeral = !words.is_empty()
            && words
                .iter()
                .any(|w| self.is_ephemeral(&w.reading, &w.surface));
        let is_ephemeral = seg_is_ephemeral || word_is_ephemeral;

        if self.has_context() && (!right_clash || is_ephemeral) {
            let seg_has_derived_oov_only = !is_ephemeral
                && (words.iter().any(|w| {
                    !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface)
                }) || (words.is_empty() && self.is_derived_oov_only(seg_reading, seg_surface)));
            let allow_exact = is_ephemeral || !seg_breaks_base_word;
            let seg_is_passive_aux_kanji = !is_ephemeral
                && (is_closed_class_aux_kanji_surface(seg_reading, seg_surface)
                    || (!words.is_empty()
                        && is_closed_class_aux_kanji_surface(
                            &words[0].reading,
                            &words[0].surface,
                        )
                        && words[1..].iter().all(|w| w.surface == w.reading)));
            let multi_word_exact = words.len() >= 2
                && (0..words.len()).any(|a| {
                    let mut acc = String::new();
                    for (offset, w) in words[a..words.len().min(a + 4)].iter().enumerate() {
                        let b = a + offset;
                        let breaks = seg_breaks_base_word
                            || word_breaks_base.get(b).copied().unwrap_or(false);
                        let is_synth_derived =
                            !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface);
                        if (!is_ephemeral && breaks) || is_synth_derived {
                            break;
                        }
                        acc.push_str(&w.surface);
                        if offset > 0 && self.has_exact_term(&acc) {
                            return true;
                        }
                    }
                    false
                });
            let ctx_bonus = if seg_has_derived_oov_only {
                0
            } else if allow_exact
                && same_boundaries
                && !seg_is_passive_aux_kanji
                && (seg_is_ephemeral || self.has_exact_term(seg_surface))
            {
                CONTEXT_EXACT_SEGMENT_BONUS
            } else if word_is_ephemeral
                || multi_word_exact
                || (!words.is_empty()
                    && words.iter().enumerate().any(|(idx, w)| {
                        let breaks = seg_breaks_base_word
                            || word_breaks_base.get(idx).copied().unwrap_or(false);
                        let word_is_passive_aux = !is_ephemeral
                            && is_closed_class_aux_kanji_surface(&w.reading, &w.surface);
                        let is_synth_derived =
                            !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface);
                        !is_synth_derived
                            && (is_ephemeral || (!breaks && !word_is_passive_aux))
                            && (self.has_exact_term(&w.surface) || self.matches_stem(&w.surface))
                    }))
                || (words.is_empty()
                    && allow_exact
                    && !seg_is_passive_aux_kanji
                    && (self.has_exact_term(seg_surface) || self.matches_stem(seg_surface)))
            {
                CONTEXT_WORD_BONUS
            } else {
                0
            };
            if is_ephemeral {
                explicit_or_ephemeral = explicit_or_ephemeral.saturating_add(ctx_bonus);
            } else {
                b2_passive = b2_passive.saturating_add(ctx_bonus);
            }
        }

        let adapted = self.adapted_surface(seg_reading);
        if !right_clash && !seg_breaks_base_word {
            if let Some(preferred) = adapted {
                if preferred == seg_surface {
                    let adapt_bonus = if same_boundaries {
                        ADAPTATION_BONUS
                    } else {
                        ADAPTATION_CROSS_BOUNDARY_BONUS
                    };
                    explicit_or_ephemeral = explicit_or_ephemeral.saturating_add(adapt_bonus);
                }
            }
        }

        if let Some(learner) = &self.learner {
            if !learner.is_empty() {
                let personal_bonus = if right_clash || seg_breaks_base_word {
                    prev_surface
                        .and_then(|prev| learner.effective_pair_surface_in(view, prev, seg_reading))
                        .filter(|pair_surf| pair_surf == seg_surface)
                        .map_or(0, |_| {
                            if same_boundaries {
                                PERSONAL_PAIR_BONUS
                            } else {
                                PERSONAL_PAIR_CROSS_BOUNDARY_BONUS
                            }
                        })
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
                explicit_or_ephemeral = explicit_or_ephemeral.saturating_add(personal_bonus);
            }
        }

        let total = b2_passive
            .saturating_add(explicit_or_ephemeral)
            .min(MAX_SEGMENT_BIAS);
        let clamped_explicit = explicit_or_ephemeral.min(MAX_SEGMENT_BIAS);
        let clamped_b2 = total.saturating_sub(clamped_explicit).max(0);
        SentenceBonusBreakdown {
            total,
            b2_passive: clamped_b2,
            explicit_or_ephemeral: clamped_explicit,
        }
    }

    /// Total bounded bonus across all segments of `path`, broken down into
    /// passive `B2` work context vs explicit (`M3`/`M4`)/ephemeral bonuses.
    pub(crate) fn sentence_bonus_breakdown(
        &self,
        view: View<'_>,
        reading: &str,
        base_path: &SentencePath,
        path: &SentencePath,
        base_spans: &[(usize, usize)],
        base_transitions: &[BaseRightTransition],
    ) -> SentenceBonusBreakdown {
        let mut total = 0i64;
        let mut total_b2 = 0i64;
        let mut total_explicit = 0i64;
        let mut byte_pos = 0usize;
        let mut prev_seg_start = 0usize;
        let mut prev_surface = String::new();
        let mut surface = String::new();
        let mut word_breaks: Vec<bool> = Vec::new();
        for (seg_idx, seg) in path.segments.iter().enumerate() {
            let seg_words = path.words.get(seg.clone()).unwrap_or(&[]);
            let start = byte_pos;
            surface.clear();
            word_breaks.clear();
            for word in seg_words {
                let w_start = byte_pos;
                byte_pos = byte_pos.saturating_add(word.reading.len());
                let w_end = byte_pos.min(reading.len());
                word_breaks.push(breaks_single_base_word(reading, base_path, w_start, w_end));
                surface.push_str(&word.surface);
            }
            let end = byte_pos.min(reading.len());
            let seg_reading = reading.get(start..end).unwrap_or("");
            let seg_breaks_base = breaks_single_base_word(reading, base_path, start, end);
            let prev = (seg_idx > 0 && !prev_surface.is_empty()).then_some(prev_surface.as_str());
            let pair_outer_aligned = seg_idx > 0
                && base_spans.iter().any(|&(bs, _)| bs == prev_seg_start)
                && base_spans.iter().any(|&(_, be)| be == end)
                && prev
                    .and_then(|p| {
                        self.learner
                            .as_ref()?
                            .effective_pair_surface_in(Some(view), p, seg_reading)
                    })
                    .is_some_and(|ps| ps == surface && !is_shredded_katakana_chimera_surface(&ps));
            let same_boundaries = base_spans.contains(&(start, end))
                || pair_outer_aligned
                || (!seg_breaks_base
                    && self.is_personal_oov_for(view, prev, seg_reading, &surface));
            let right_clash = if seg_idx + 1 < path.segments.len() {
                let cand_last = seg_words.last();
                let cand_next = path.words.get(path.segments[seg_idx + 1].start);
                let base_tx = base_transitions.iter().find(|t| t.end_byte == end);
                let particle_clash = is_single_char_particle(seg_reading)
                    && surface != seg_reading
                    && base_tx.is_some_and(|tx| tx.base_is_single_particle);
                let conn_clash = match (cand_last, cand_next, base_tx) {
                    (Some(last), Some(next), Some(tx)) => {
                        let to_base_next = i64::from(view.connection(last.right, tx.next_left));
                        let to_cand_next = i64::from(view.connection(last.right, next.left));
                        to_base_next.saturating_sub(tx.base_conn) > RIGHT_CONN_CLASH_THRESHOLD
                            || to_cand_next.saturating_sub(tx.base_conn)
                                > RIGHT_CONN_CLASH_THRESHOLD
                    }
                    _ => false,
                };
                particle_clash || conn_clash
            } else {
                false
            };
            let mut seg_bd = self.segment_bonus_breakdown_with_guard(
                Some(view),
                prev,
                seg_reading,
                &surface,
                seg_words,
                same_boundaries,
                right_clash,
                seg_breaks_base,
                &word_breaks,
            );
            // Reward a learned head OOV noun followed by attached particles/copulas
            // (`未達 + です`, `ELSOUL + です`) without slicing across a base word.
            if !seg_breaks_base && seg_words.len() >= 2 {
                let head = &seg_words[0];
                let head_end = start.saturating_add(head.reading.len()).min(end);
                if self.is_personal_oov_for(view, prev, &head.reading, &head.surface) {
                    let head_splits = splits_single_base_word(reading, base_path, start, head_end);
                    let head_same = base_spans.contains(&(start, head_end)) || !head_splits;
                    let head_bd = self.segment_bonus_breakdown_with_guard(
                        Some(view),
                        prev,
                        &head.reading,
                        &head.surface,
                        &seg_words[..1],
                        head_same,
                        right_clash,
                        head_splits,
                        &[head_splits],
                    );
                    if head_bd.total > seg_bd.total {
                        seg_bd = head_bd;
                    }
                }
            }
            total = total.saturating_add(seg_bd.total);
            total_b2 = total_b2.saturating_add(seg_bd.b2_passive);
            total_explicit = total_explicit.saturating_add(seg_bd.explicit_or_ephemeral);
            prev_seg_start = start;
            prev_surface.clear();
            prev_surface.push_str(&surface);
        }
        SentenceBonusBreakdown {
            total,
            b2_passive: total_b2,
            explicit_or_ephemeral: total_explicit,
        }
    }

    /// Per-candidate bounded bonuses for one segment's candidate list.
    /// Script-form candidates always receive `0`.
    pub(crate) fn candidate_bonuses(
        &self,
        view: View<'_>,
        request: &SegmentRequest<'_>,
        prev_surface: Option<&str>,
        candidates: &[Candidate],
    ) -> Vec<i64> {
        let min_boundaries = candidates
            .iter()
            .filter(|c| !c.source.is_script_form() && c.cost != UNRANKED_COST)
            .map(|c| c.inner_boundaries)
            .min()
            .unwrap_or(0);

        let eos_left = view.specials().eos_left;
        let base_right_guard = request
            .right_context
            .filter(|&right_id| right_id != eos_left)
            .and_then(|right_id| {
                let sentence = request.sentence?;
                let path = sentence.paths.get(sentence.chosen)?;
                let seg = path.segments.get(sentence.segment)?;
                let base_last = path.words.get(seg.end.checked_sub(1)?)?;
                let base_is_single_particle = is_single_char_particle(request.reading)
                    && seg.len() == 1
                    && base_last.reading == request.reading
                    && base_last.surface == request.reading;
                Some((
                    right_id,
                    i64::from(view.connection(base_last.right, right_id)),
                    base_is_single_particle,
                ))
            });

        candidates
            .iter()
            .map(|c| {
                if c.source.is_script_form() || c.cost == UNRANKED_COST {
                    0
                } else {
                    let same_boundaries = c.inner_boundaries <= min_boundaries;
                    let right_clash = base_right_guard.is_some_and(
                        |(right_id, base_rc, base_is_single_particle)| {
                            let particle_clash =
                                base_is_single_particle && c.surface != request.reading;
                            let conn_clash = c.words.last().is_some_and(|cand_last| {
                                let cand_rc = i64::from(view.connection(cand_last.right, right_id));
                                cand_rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD
                            });
                            particle_clash || conn_clash
                        },
                    );
                    let breaks_single = min_boundaries == 0 && c.inner_boundaries > 0;
                    self.segment_bonus_breakdown_with_guard(
                        Some(view),
                        prev_surface,
                        request.reading,
                        &c.surface,
                        &c.words,
                        same_boundaries,
                        right_clash,
                        breaks_single,
                        &[],
                    )
                    .total
                }
            })
            .collect()
    }
}

/// True when `(reading, surface)` inflates a closed-class hiragana auxiliary/formal
/// noun (`ある -> 有る`, `いる -> 居る`, `こと -> 事`, `もの -> 物`, `ため -> 為`).
fn is_closed_class_aux_kanji_surface(reading: &str, surface: &str) -> bool {
    matches!(
        (reading, surface),
        ("ある", "有る")
            | ("あった", "有った")
            | ("あって", "有って")
            | ("いる", "居る")
            | ("いた", "居た")
            | ("いて", "居て")
            | ("こと", "事")
            | ("もの", "物")
            | ("ため", "為")
            | ("できる", "出来る")
            | ("できた", "出来た")
            | ("ない", "無い")
            | ("もらう", "貰う")
            | ("もらって", "貰って")
    )
}

/// True when `reading` is a single-character Japanese case/binding particle
/// whose non-final hiragana occurrence should not be overridden by
/// uncontextualized `B2`, `M3`, or `M4`-unigram content-noun bonuses (e.g.
/// `と -> 都` turning `とおもってるの？` into `都思ってるの？`).
pub(crate) fn is_single_char_particle(reading: &str) -> bool {
    matches!(
        reading,
        "は" | "が" | "を" | "に" | "へ" | "で" | "と" | "も" | "の"
    )
}

/// Right-neighbor dictionary transition at a non-final word end on the
/// baseline path (`paths[base_chosen]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BaseRightTransition {
    end_byte: usize,
    next_left: u16,
    base_conn: i64,
    base_is_single_particle: bool,
}

/// Collects every inter-word right-neighbor transition along `base_path`
/// keyed by the reading byte offset at the end of the left word.
pub(crate) fn base_right_transitions(
    view: View<'_>,
    reading: &str,
    base_path: &SentencePath,
) -> Vec<BaseRightTransition> {
    let mut transitions = Vec::with_capacity(base_path.words.len().saturating_sub(1));
    let mut byte_pos = 0usize;
    for pair in base_path.words.windows(2) {
        let [before, after] = pair else {
            continue;
        };
        byte_pos = byte_pos
            .saturating_add(before.reading.len())
            .min(reading.len());
        transitions.push(BaseRightTransition {
            end_byte: byte_pos,
            next_left: after.left,
            base_conn: i64::from(view.connection(before.right, after.left)),
            base_is_single_particle: before.surface == before.reading
                && is_single_char_particle(&before.reading),
        });
    }
    transitions
}

/// Computes the byte-offset reading spans of every segment in `path`.
pub(crate) fn segment_reading_spans(reading: &str, path: &SentencePath) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(path.segments.len());
    let mut byte_pos = 0usize;
    for seg in &path.segments {
        let start = byte_pos;
        if let Some(words) = path.words.get(seg.clone()) {
            for word in words {
                byte_pos = byte_pos.saturating_add(word.reading.len());
            }
        }
        spans.push((start, byte_pos.min(reading.len())));
    }
    spans
}

/// True when byte span `start..end` cuts across the interior of any single
/// `from_dictionary` word on `base_path` (either `w_start < start < w_end` or
/// `w_start < end < w_end`), meaning this span breaks apart a contiguous base
/// dictionary word (for example splitting `非効率` [6..21] into `この日` [0..9]
/// + `効率` [9..21]).
fn breaks_single_base_word(
    reading: &str,
    base_path: &SentencePath,
    start: usize,
    end: usize,
) -> bool {
    let mut byte_pos = 0usize;
    for w in &base_path.words {
        let w_start = byte_pos;
        byte_pos = byte_pos.saturating_add(w.reading.len()).min(reading.len());
        let w_end = byte_pos;
        if w.from_dictionary
            && ((w_start < start && start < w_end) || (w_start < end && end < w_end))
        {
            return true;
        }
    }
    false
}

/// True when byte span `start..end` lies strictly inside one single
/// `from_dictionary` word of `base_path` (for example, `みたつ` inside
/// `みなみたつみ -> 南巽` or `もくひょうみたつ -> 目標未達`), so a learned OOV
/// entry must not receive a full same-boundary bonus to split a real longer
/// base dictionary word.
fn splits_single_base_word(
    reading: &str,
    base_path: &SentencePath,
    start: usize,
    end: usize,
) -> bool {
    let mut byte_pos = 0usize;
    for w in &base_path.words {
        let w_start = byte_pos;
        byte_pos = byte_pos.saturating_add(w.reading.len()).min(reading.len());
        let w_end = byte_pos;
        if w.from_dictionary && w_start <= start && end <= w_end && (w_start < start || end < w_end)
        {
            return true;
        }
    }
    false
}

pub(crate) fn has_base_entry(view: View<'_>, reading: &str, surface: &str) -> bool {
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return false;
    };
    let mut found = false;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if !found && view.entry_surface(entry) == surface {
            found = true;
        }
    });
    found
}

/// Raw dictionary word-cost ceiling separating normal lexical entries (`<= 23_500`)
/// from `symbol.tsv` / emoji entries (`>= 30_000`).
const LEXICAL_BASE_ENTRY_COST_CEILING: i32 = 30_000;

/// True when `reading` already has at least one lexical (non-emoji, non-symbol)
/// single-word `BaseVocabulary` entry in `view`.
pub(crate) fn has_lexical_base_entry_for_reading(view: View<'_>, reading: &str) -> bool {
    let Some(key) = view.find(IndexKind::Reading, reading) else {
        return false;
    };
    let mut found = false;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if found {
            return;
        }
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        if class.cost < LEXICAL_BASE_ENTRY_COST_CEILING
            && !is_emoji_surface(view.entry_surface(entry))
        {
            found = true;
        }
    });
    found
}

/// True when `(reading, surface)` is an in-vocabulary multi-morpheme `Composed`
/// segmentation of a reading that already has a lexical `BaseVocabulary` entry.
pub(crate) fn is_in_vocab_composed_for_base_reading(
    view: View<'_>,
    reading: &str,
    surface: &str,
) -> bool {
    has_lexical_base_entry_for_reading(view, reading)
        && crate::ranking::is_decomposable_in_dictionary(view, surface, reading)
}
