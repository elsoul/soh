//! Segment, whole-sentence, and candidate-list bonus scoring composing passive
//! `B2` (`work_signal`) and explicit `M3`/`M4` (`user_signal`) bonuses under
//! boundary and right-neighbor connection-clash guards.

use crate::candidate::{Candidate, SegmentRequest, SentencePath, Word, UNRANKED_COST};
use crate::dict::View;
use crate::learner::MAX_SEGMENT_BIAS;
use crate::text::is_emoji_surface;

use super::super::oov_guard::{
    is_closed_class_aux_kanji_surface, is_shredded_katakana_chimera_surface,
    is_single_char_particle,
};
use super::super::{
    SentenceBonusBreakdown, CONTEXT_EXACT_SEGMENT_BONUS, CONTEXT_WORD_BONUS,
    RIGHT_CONN_CLASH_THRESHOLD,
};
use super::lexicon::{breaks_single_base_word, splits_single_base_word, BaseRightTransition};
use super::ConversionBias;

impl ConversionBias {
    /// Bounded bonus for one segment (higher reduces effective cost), capped
    /// at [`MAX_SEGMENT_BIAS`].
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

    /// Computes `(b2_passive, ephemeral_bonus)` from `work_signal` queries alone.
    #[allow(clippy::too_many_arguments)]
    fn work_bonus_for_segment(
        &self,
        seg_reading: &str,
        seg_surface: &str,
        words: &[Word],
        same_boundaries: bool,
        right_clash: bool,
        seg_breaks_base_word: bool,
        word_breaks_base: &[bool],
    ) -> (i64, i64) {
        let seg_is_ephemeral = self.is_ephemeral(seg_reading, seg_surface);
        let word_is_ephemeral = words
            .iter()
            .any(|w| self.is_ephemeral(&w.reading, &w.surface));
        let is_ephemeral = seg_is_ephemeral || word_is_ephemeral;
        if !self.has_context() || (right_clash && !is_ephemeral) {
            return (0, 0);
        }
        let seg_has_derived_oov_only = !is_ephemeral
            && (words
                .iter()
                .any(|w| !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface))
                || (words.is_empty() && self.is_derived_oov_only(seg_reading, seg_surface)));
        let allow_exact = is_ephemeral || !seg_breaks_base_word;
        let seg_is_passive_aux_kanji = !is_ephemeral
            && (is_closed_class_aux_kanji_surface(seg_reading, seg_surface)
                || (!words.is_empty()
                    && is_closed_class_aux_kanji_surface(&words[0].reading, &words[0].surface)
                    && words[1..].iter().all(|w| w.surface == w.reading)));
        let multi_word_exact = words.len() >= 2
            && (0..words.len()).any(|a| {
                let mut acc = String::new();
                for (offset, w) in words[a..words.len().min(a + 4)].iter().enumerate() {
                    let breaks = seg_breaks_base_word
                        || word_breaks_base.get(a + offset).copied().unwrap_or(false);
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
            || words.iter().enumerate().any(|(idx, w)| {
                let breaks =
                    seg_breaks_base_word || word_breaks_base.get(idx).copied().unwrap_or(false);
                let word_is_passive_aux =
                    !is_ephemeral && is_closed_class_aux_kanji_surface(&w.reading, &w.surface);
                let is_synth_derived =
                    !w.from_dictionary && self.is_derived_oov_only(&w.reading, &w.surface);
                !is_synth_derived
                    && (is_ephemeral || (!breaks && !word_is_passive_aux))
                    && (self.has_exact_term(&w.surface) || self.matches_stem(&w.surface))
            })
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
            (0, ctx_bonus)
        } else {
            (ctx_bonus, 0)
        }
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
        let (b2_passive, ephemeral_bonus) = self.work_bonus_for_segment(
            seg_reading,
            seg_surface,
            words,
            same_boundaries,
            right_clash,
            seg_breaks_base_word,
            word_breaks_base,
        );
        let user_bonus = self.user_segment_bonus(
            view,
            prev_surface,
            seg_reading,
            seg_surface,
            same_boundaries,
            right_clash,
            seg_breaks_base_word,
        );
        let explicit_or_ephemeral = ephemeral_bonus.saturating_add(user_bonus);
        let total = b2_passive
            .saturating_add(explicit_or_ephemeral)
            .min(MAX_SEGMENT_BIAS);
        let clamped_explicit = explicit_or_ephemeral.min(MAX_SEGMENT_BIAS);
        SentenceBonusBreakdown {
            total,
            b2_passive: total.saturating_sub(clamped_explicit).max(0),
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
        let (mut total, mut total_b2, mut total_explicit) = (0i64, 0i64, 0i64);
        let (mut byte_pos, mut prev_seg_start) = (0usize, 0usize);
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
                && prev.is_some_and(|p| {
                    self.has_effective_pair_surface(view, p, seg_reading, &surface)
                });
            let same_boundaries = base_spans.contains(&(start, end))
                || pair_outer_aligned
                || (!seg_breaks_base
                    && self.is_personal_oov_for(view, prev, seg_reading, &surface));
            let right_clash = seg_idx + 1 < path.segments.len() && {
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
                    return 0;
                }
                let same_boundaries = c.inner_boundaries <= min_boundaries;
                let right_clash =
                    base_right_guard.is_some_and(|(right_id, base_rc, base_is_single_particle)| {
                        (base_is_single_particle && c.surface != request.reading)
                            || c.words.last().is_some_and(|cand_last| {
                                i64::from(view.connection(cand_last.right, right_id))
                                    .saturating_sub(base_rc)
                                    > RIGHT_CONN_CLASH_THRESHOLD
                            })
                    });
                self.segment_bonus_breakdown_with_guard(
                    Some(view),
                    prev_surface,
                    request.reading,
                    &c.surface,
                    &c.words,
                    same_boundaries,
                    right_clash,
                    min_boundaries == 0 && c.inner_boundaries > 0,
                    &[],
                )
                .total
            })
            .collect()
    }
}
