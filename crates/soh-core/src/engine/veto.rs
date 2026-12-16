//! Contextual plausibility gates, LM sanity vetoes for uncontextualized `B2` /
//! `M3` / `M4` overrides, clause-boundary isolation, and Stage 7 per-segment
//! bias promotion.

use std::collections::HashMap;
use std::time::Instant;

use crate::candidate::{SentencePath, SentenceReranker};
use crate::composer::Reading;
use crate::context::{
    base_right_transitions, is_single_char_particle, personal_oov_cost_for_reading,
    segment_reading_spans, ConversionBias, ADAPTATION_BONUS, EPHEMERAL_CANDIDATE_COST,
    RIGHT_CONN_CLASH_THRESHOLD,
};
use crate::dict::{IndexKind, View};
use crate::text::is_emoji_surface;

use super::lm_rerank::{
    heteronym_log_reading_prior, is_hiragana_char, is_sentence_closing_punct,
    surface_heteronym_log_reading_prior, LmRerankOutcome, LM_HETERONYM_PRIOR_GAMMA,
};
use super::scoring_ctx::ScoringContext;
use super::{SegmentPlan, LM_RERANK_BUDGET_MS};

/// Maximum LM log-likelihood drop tolerated when an uncontextualized `M3`
/// session-adaptation or `M4` personal-unigram override (`reading -> surface`,
/// not an explicit `(prev_surface, reading)` pair and not an OOV/ephemeral
/// entry) tries to override the LM-approved baseline in a multi-segment
/// sentence or after an unfinished left-context clause.
pub(super) const LM_UNIGRAM_OVERRIDE_VETO_NATS: f64 = 5.5;

/// Maximum standalone (1-segment, context-free) LM log-likelihood drop
/// tolerated when an uncontextualized `M3`/`M4` override fragments a 1-word
/// `BaseVocabulary` noun into a multi-word pure-kanji/katakana `Composed` chain
/// without digits or hiragana okurigana (e.g. accidental `#2` selection of
/// `研究論分` `-13.94` nats over `研究論文`, or `論分` `-7.13` nats / `ロン分`
/// `-15.58` nats over `論文`), while preserving 1-word homophones (`下記`, `退役`)
/// and digit/okurigana alternatives (`2本`, `見ず`).
pub(super) const LM_STANDALONE_PURE_COMPOSED_VETO_NATS: f64 = 6.5;

/// Standalone LM log-likelihood drop ceiling when an uncontextualized `M3`/`M4`
/// override fragments a 1-word `BaseVocabulary` entry into a multi-word
/// `Composed` chain containing digits or hiragana (`2本` `-7.24`, `見ず` `-8.51`).
pub(super) const LM_STANDALONE_MIXED_COMPOSED_VETO_NATS: f64 = 10.5;

/// Suspicious context-conditioned log-likelihood drop (`-4.0 nats`, ~55x less
/// probable even with left context) above which an uncontextualized override
/// is re-checked against the stripped clause/context-free baseline to defeat
/// induction-head repetition without adding a second LM pass on normal wins.
pub(super) const LM_CTX_VETO_SUSPECT_NATS: f64 = 4.0;

/// Tighter suspect threshold (`-2.0 nats`, ~7.4x less probable) used when
/// `left_context` contains a preceding completed sentence before an unfinished
/// current clause or repeats the overridden word across sentence boundaries,
/// because cross-sentence induction heads can compress an `-8.9 nat`
/// grammatical drop up to `-3.0 nats`.
pub(super) const LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS: f64 = 2.0;

/// Maximum number of out-of-top-K 2-candidate LM sanity checks run when
/// verifying uncontextualized bias overrides per conversion.
pub(super) const MAX_LM_BIAS_VETO_CHECKS: usize = 2;

/// Maximum LM-penalty cost points a purely passive `B2` work-context term
/// (not `ephemeral`, `M3`, or `M4`) may overcome on top of pre-LM Mozc
/// dictionary rarity compensation when `Soh-LM` scored both paths and the
/// overridden term appears inside the active unfinished left clause.
pub(super) const B2_LM_OVERRIDE_BUDGET: i64 = 2_200;

/// Tighter LM-penalty budget (`~3.1–4.5 nats`) for a purely passive `B2`
/// work-context term absent from the current unfinished clause (e.g. a stale
/// term from a completed prior sentence or prior paragraph).
pub(super) const B2_PRIOR_CLAUSE_LM_OVERRIDE_BUDGET: i64 = 1_250;

/// Maximum LM log-likelihood drop tolerated on clause-stripped evaluation for a
/// purely passive `B2` override whose term is absent from the current clause.
pub(super) const LM_B2_PRIOR_CLAUSE_VETO_NATS: f64 = 4.2;

/// Context-conditioned drop threshold above which a purely passive `B2`
/// override absent from the current clause is re-checked with prior sentences
/// stripped to defeat cross-sentence induction-head compression.
pub(super) const LM_B2_PRIOR_CLAUSE_SUSPECT_NATS: f64 = 0.5;

/// Maximum LM log-likelihood drop tolerated for a purely passive `B2`
/// work-context override that shifts segment POS IDs (e.g. `平気 1931 -> 兵器 1851`).
pub(super) const LM_B2_CROSS_POS_VETO_NATS: f64 = 7.2;

/// Maximum LM log-likelihood drop tolerated for a purely passive `B2`
/// work-context override that keeps the same segment POS IDs.
pub(super) const LM_B2_SAME_POS_VETO_NATS: f64 = 8.2;

/// Context-conditioned drop threshold above which a purely passive cross-POS
/// `B2` override is re-checked context-free to defeat induction-head masking.
pub(super) const LM_B2_CROSS_POS_CTX_SUSPECT_NATS: f64 = 2.5;

/// Context-conditioned drop threshold above which a purely passive same-POS
/// `B2` override is re-checked context-free (preserving `<= 3.0`-nat single-pass
/// fast path on legitimate intra-clause homophones).
pub(super) const LM_B2_SAME_POS_CTX_SUSPECT_NATS: f64 = 3.5;

/// Total wall-clock LM budget across all stages of a single conversion
/// (primary Stage 4 rerank plus any secondary veto or multi-slot stray-consonant
/// follow-up calls).
pub(super) const LM_CONVERSION_DEADLINE_MS: u32 = 200;

/// Minimum remaining milliseconds inside a conversion's
/// [`LM_CONVERSION_DEADLINE_MS`] deadline required to launch a secondary LM call.
pub(super) const MIN_SECONDARY_LM_BUDGET_MS: u32 = 10;

/// Maximum contextual dictionary cost gap above `best_non_emoji` allowed when
/// an uncontextualized single-character hiragana unigram (`M3`/`M4` non-pair)
/// tries to override a segment in a multi-segment sentence.
pub(super) const SINGLE_CHAR_UNIGRAM_MAX_COST_GAP: i64 = 2_200;

pub(super) enum LmVetoCheck {
    Allow,
    Veto,
    TimedOut,
}

pub(super) fn remaining_secondary_budget_ms(deadline: Instant) -> Option<u32> {
    let rem = deadline
        .saturating_duration_since(Instant::now())
        .as_millis()
        .min(u128::from(LM_RERANK_BUDGET_MS)) as u32;
    (rem >= MIN_SECONDARY_LM_BUDGET_MS).then_some(rem)
}

/// True when any differing segment between `base` and `cand` changes the
/// `(left, right)` POS pair of its words (e.g. `平気 1931 -> 兵器 1851`),
/// or when segment counts/boundaries differ.
pub(super) fn path_changes_segment_pos(base: &SentencePath, cand: &SentencePath) -> bool {
    if base.segments.len() != cand.segments.len() {
        return true;
    }
    for (b_range, c_range) in base.segments.iter().zip(cand.segments.iter()) {
        let (Some(b_words), Some(c_words)) = (
            base.words.get(b_range.clone()),
            cand.words.get(c_range.clone()),
        ) else {
            return true;
        };
        let b_read: String = b_words.iter().map(|w| w.reading.as_str()).collect();
        let c_read: String = c_words.iter().map(|w| w.reading.as_str()).collect();
        if b_read != c_read {
            return true;
        }
        let b_surf: String = b_words.iter().map(|w| w.surface.as_str()).collect();
        let c_surf: String = c_words.iter().map(|w| w.surface.as_str()).collect();
        if b_surf != c_surf {
            if b_words.len() != c_words.len() {
                return true;
            }
            for (bw, cw) in b_words.iter().zip(c_words.iter()) {
                if bw.surface != cw.surface && (bw.left != cw.left || bw.right != cw.right) {
                    return true;
                }
            }
        }
    }
    false
}

/// True when `clause` already contains the surface of any word that `cand`
/// introduces relative to `base` (indicating literal lexical repetition that
/// can trigger Transformer induction-head score compression).
pub(super) fn path_has_lexical_repetition_in_clause(
    base: &SentencePath,
    cand: &SentencePath,
    clause: &str,
) -> bool {
    if clause.is_empty() {
        return false;
    }
    let mut base_spans: Vec<(usize, usize, &str)> = Vec::with_capacity(base.words.len());
    let mut pos = 0usize;
    for bw in &base.words {
        let end = pos + bw.reading.len();
        base_spans.push((pos, end, bw.surface.as_str()));
        pos = end;
    }
    let mut c_pos = 0usize;
    for cw in &cand.words {
        let c_end = c_pos + cw.reading.len();
        let unchanged = base_spans
            .iter()
            .any(|&(bs, be, bsurf)| bs == c_pos && be == c_end && bsurf == cw.surface);
        if !unchanged && !cw.surface.is_empty() && clause.contains(&cw.surface) {
            return true;
        }
        c_pos = c_end;
    }
    false
}

fn is_closing_quote_or_bracket(c: char) -> bool {
    matches!(
        c,
        '」' | '』' | '）' | ')' | '】' | '》' | '”' | '"' | '’' | '\'' | ']'
    )
}

fn is_digit_ascii_or_fullwidth(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '０'..='９')
}

/// True when the ASCII `'.'` at `dot_pos` in `ctx` (with trailing horizontal
/// whitespace already trimmed) marks an English sentence boundary rather than a
/// version/decimal number (`v0.3.5`, `3.14`), filename (`Next.js`), initialism
/// (`e.g.`, `U.S.`), or common title/reference abbreviation (`Dr.`, `Prof.`, `Fig.`).
fn is_english_sentence_period(ctx: &str, dot_pos: usize) -> bool {
    let rest = &ctx[dot_pos + 1..];
    let rest_after_quotes = rest.trim_start_matches(is_closing_quote_or_bracket);
    if !rest_after_quotes.is_empty() && !rest_after_quotes.starts_with(char::is_whitespace) {
        return false;
    }
    let before = &ctx[..dot_pos];
    let word_start = before
        .rfind(|c: char| !c.is_ascii_alphabetic())
        .map_or(0, |idx| {
            idx + before[idx..].chars().next().map_or(1, char::len_utf8)
        });
    let word = &before[word_start..];
    if word.len() < 2 || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    !matches!(
        word.to_ascii_lowercase().as_str(),
        "mr" | "mrs"
            | "ms"
            | "dr"
            | "prof"
            | "sr"
            | "jr"
            | "vs"
            | "etc"
            | "fig"
            | "eq"
            | "sec"
            | "no"
            | "vol"
            | "pp"
            | "cf"
            | "al"
    )
}

/// Returns the trailing unfinished clause after the last sentence terminator
/// (`。`, `｡`, non-numeric `．`, `！`, `？`, `!`, `?`, English sentence `.`,
/// `\n`, `\r`, `\u{2028}`, `\u{2029}`), trimmed of surrounding whitespace
/// (including Unicode spaces such as `\u{3000}` and `\u{00A0}`) and any closing
/// quote/bracket immediately following a sentence terminator. Returns `None`
/// when `left_context` is absent, empty, or already ends with a sentence
/// terminator.
pub(super) fn current_clause_left_context(left_context: Option<&str>) -> Option<&str> {
    let ctx = left_context?.trim_end_matches(|c: char| {
        c.is_whitespace() && !matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
    });
    if ctx.is_empty() {
        return None;
    }
    let mut last_after: Option<usize> = None;
    for (pos, ch) in ctx.char_indices() {
        let is_term = match ch {
            '。' | '｡' | '！' | '？' | '!' | '?' | '\n' | '\r' | '\u{2028}' | '\u{2029}' => {
                true
            }
            '．' => {
                let prev_digit = ctx[..pos]
                    .chars()
                    .next_back()
                    .is_some_and(is_digit_ascii_or_fullwidth);
                let next_digit = ctx[pos + ch.len_utf8()..]
                    .chars()
                    .next()
                    .is_some_and(is_digit_ascii_or_fullwidth);
                !(prev_digit && next_digit)
            }
            '.' => is_english_sentence_period(ctx, pos),
            _ => false,
        };
        if is_term {
            last_after = Some(pos + ch.len_utf8());
        }
    }
    let trimmed = match last_after {
        Some(after) => ctx[after..]
            .trim_start_matches(|c: char| c.is_whitespace() || is_closing_quote_or_bracket(c)),
        None => ctx.trim_start(),
    };
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Chooses the left context used for a secondary induction-head / out-of-top-K
/// LM sanity re-check:
/// - Single-word continuations (`segments_len <= 1 && words_len <= 1`) require
///   `clause_left_ctx` because standalone 1-word nouns have no internal
///   syntactic conflict.
/// - Multi-word conversions (`segments_len >= 2 || words_len >= 2`) whose
///   introduced word surface already appears in `clause_left_ctx`
///   (`clause_repeats_override`, e.g. `"方針を確認した。沿う"` followed by
///   `"そう感じましたか？"`) re-check context-free (`None`), defeating
///   intra-clause induction-head repetition using the conversion's own
///   multi-word syntax.
/// - Multi-word conversions with a preceding completed sentence before an
///   unfinished non-repeating clause (`"進めて生きたいです。進めて"` ->
///   `Some("進めて")`) strip the preceding sentence while preserving syntactic
///   clause attachment for both `B2` and `M3`/`M4`.
#[cfg(test)]
pub(super) fn veto_recheck_left_context<'a>(
    segments_len: usize,
    left_context: Option<&'a str>,
    clause_left_ctx: Option<&'a str>,
    clause_repeats_override: bool,
) -> Option<&'a str> {
    veto_recheck_left_context_with_words(
        segments_len,
        segments_len,
        left_context,
        clause_left_ctx,
        clause_repeats_override,
    )
}

pub(super) fn veto_recheck_left_context_with_words<'a>(
    segments_len: usize,
    words_len: usize,
    left_context: Option<&'a str>,
    clause_left_ctx: Option<&'a str>,
    clause_repeats_override: bool,
) -> Option<&'a str> {
    if segments_len <= 1 && words_len <= 1 {
        return clause_left_ctx;
    }
    if clause_repeats_override {
        return None;
    }
    match (left_context.map(str::trim), clause_left_ctx) {
        (Some(full), Some(tail)) if full != tail => Some(tail),
        _ => None,
    }
}

/// Evaluates whether the local LM decisively vetoes replacing `base_surface`
/// with `cand_surface` (`adjusted_cand - adjusted_base < -veto_nats`).
#[allow(clippy::too_many_arguments)]
pub(super) fn lm_check_override_with_threshold(
    reranker: &dyn SentenceReranker,
    left_context: Option<&str>,
    base_surface: &str,
    cand_surface: &str,
    base_prior: f64,
    cand_prior: f64,
    veto_nats: f64,
    budget_ms: u32,
) -> LmVetoCheck {
    let candidates = [base_surface, cand_surface];
    let scoring_ctx = ScoringContext::for_surfaces(left_context, 2, &candidates, reranker);
    let scores = scoring_ctx.score_surface_batch(reranker, &candidates, budget_ms);
    let Some(scores) = scores else {
        return LmVetoCheck::TimedOut;
    };
    if scores.len() != 2 || !scores.iter().all(|s| s.is_finite()) {
        return LmVetoCheck::TimedOut;
    }
    let s_base = f64::from(scores[0]) + LM_HETERONYM_PRIOR_GAMMA * base_prior;
    let s_cand = f64::from(scores[1]) + LM_HETERONYM_PRIOR_GAMMA * cand_prior;
    if s_cand - s_base < -veto_nats {
        LmVetoCheck::Veto
    } else {
        LmVetoCheck::Allow
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn segment_override_vetoed_by_lm(
    veto_reranker: Option<&dyn SentenceReranker>,
    view: View<'_>,
    prev_surface: Option<&str>,
    left_context: Option<&str>,
    bias: &ConversionBias,
    segments: &[SegmentPlan],
    seg_idx: usize,
    seg_reading: &str,
    override_surface: &str,
    virtual_period: Option<u16>,
    lm_deadline: Instant,
    already_vetoed_surfaces: &[String],
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) -> bool {
    if bias.is_ephemeral(seg_reading, override_surface)
        || bias.is_personal_oov_for(view, prev_surface, seg_reading, override_surface)
    {
        return false;
    }
    let mut base_sentence = String::new();
    let mut cand_sentence = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        base_sentence.push_str(&seg.shown);
        if idx == seg_idx {
            cand_sentence.push_str(override_surface);
        } else {
            cand_sentence.push_str(&seg.shown);
        }
    }
    if already_vetoed_surfaces.iter().any(|s| s == &cand_sentence) {
        return true;
    }
    let Some(reranker) = veto_reranker else {
        return false;
    };
    if *lm_veto_timed_out {
        return false;
    }
    if *lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
        return true;
    }
    let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) else {
        *lm_veto_timed_out = true;
        return false;
    };
    *lm_veto_checks += 1;

    if virtual_period.is_some() {
        if !base_sentence
            .chars()
            .next_back()
            .is_some_and(is_sentence_closing_punct)
        {
            base_sentence.push('。');
        }
        if !cand_sentence
            .chars()
            .next_back()
            .is_some_and(is_sentence_closing_punct)
        {
            cand_sentence.push('。');
        }
    }

    let seg_left = segments[seg_idx].left_context;
    let seg_right = segments[seg_idx].right_context;
    let base_prior = surface_heteronym_log_reading_prior(
        view,
        seg_reading,
        &segments[seg_idx].shown,
        seg_left,
        seg_right,
    );
    let cand_prior = surface_heteronym_log_reading_prior(
        view,
        seg_reading,
        override_surface,
        seg_left,
        seg_right,
    );

    let clause_ctx = current_clause_left_context(left_context);
    let eval_ctx = if segments.len() >= 2
        && clause_ctx.is_some_and(|c| !override_surface.is_empty() && c.contains(override_surface))
    {
        None
    } else {
        clause_ctx
    };

    match lm_check_override_with_threshold(
        reranker,
        eval_ctx,
        &base_sentence,
        &cand_sentence,
        base_prior,
        cand_prior,
        LM_UNIGRAM_OVERRIDE_VETO_NATS,
        budget_ms,
    ) {
        LmVetoCheck::Veto => true,
        LmVetoCheck::Allow => false,
        LmVetoCheck::TimedOut => {
            *lm_veto_timed_out = true;
            false
        }
    }
}

/// Evaluates Stage 5 whole-sentence bias candidates (`B2`, `M3`, `M4`,
/// `ephemeral`) on top of Stage 4 `base_costs` and enforces the bounded `B2`
/// override budget and LM sanity vetoes.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_stage5_bias_winner(
    view: View<'_>,
    text: &str,
    paths: &[SentencePath],
    base_costs: &[i64],
    pre_lm_costs: &[i64],
    base_chosen: usize,
    natural_limit: usize,
    lm_vetted_priority: &[usize],
    active_bias: &ConversionBias,
    lm: Option<&dyn SentenceReranker>,
    lm_left_context: Option<&str>,
    lm_outcome: &LmRerankOutcome,
    lm_deadline: Instant,
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
    lm_vetoed_surfaces: &mut Vec<String>,
) -> (usize, i64) {
    let base_spans = segment_reading_spans(text, &paths[base_chosen]);
    let base_transitions = base_right_transitions(view, text, &paths[base_chosen]);
    let clause_left_ctx = current_clause_left_context(lm_left_context);
    let lm_scores_ref = match lm_outcome {
        LmRerankOutcome::Scored { scores, .. } => Some(scores.as_slice()),
        _ => None,
    };
    let mut scored: Vec<(i64, usize, bool)> = paths
        .iter()
        .enumerate()
        .filter(|&(index, path)| {
            index < natural_limit
                || index == base_chosen
                || (lm_vetted_priority.contains(&index)
                    && (active_bias.path_introduces_exact_context_term(&paths[base_chosen], path)
                        || active_bias.path_has_contextualized_override(
                            view,
                            text,
                            &paths[base_chosen],
                            path,
                        ))
                    && lm_scores_ref
                        .and_then(|sc| sc.get(index).copied().flatten())
                        .is_some())
        })
        .filter_map(|(index, path)| {
            let base = base_costs.get(index).copied().unwrap_or(path.cost);
            let breakdown = active_bias.sentence_bonus_breakdown(
                view,
                text,
                &paths[base_chosen],
                path,
                &base_spans,
                &base_transitions,
            );
            let is_passive_b2_only =
                breakdown.b2_passive > 0 && breakdown.explicit_or_ephemeral == 0;
            let both_lm_scored = lm_scores_ref.is_some_and(|scores| {
                scores.get(base_chosen).copied().flatten().is_some()
                    && scores.get(index).copied().flatten().is_some()
            });
            let extra = if index != base_chosen && is_passive_b2_only && both_lm_scored {
                let pre_lm_gap = pre_lm_costs
                    .get(index)
                    .copied()
                    .unwrap_or(path.cost)
                    .saturating_sub(
                        pre_lm_costs
                            .get(base_chosen)
                            .copied()
                            .unwrap_or(paths[base_chosen].cost),
                    )
                    .max(0);
                let in_active_clause = clause_left_ctx.is_some_and(|clause| {
                    path_has_lexical_repetition_in_clause(&paths[base_chosen], path, clause)
                });
                let budget = if in_active_clause {
                    B2_LM_OVERRIDE_BUDGET
                } else {
                    B2_PRIOR_CLAUSE_LM_OVERRIDE_BUDGET
                };
                breakdown.b2_passive.min(pre_lm_gap.saturating_add(budget))
            } else {
                breakdown.total
            };
            let eff = base.saturating_sub(extra);
            (index == base_chosen || extra > 0).then_some((eff, index, is_passive_b2_only))
        })
        .collect();
    scored.sort_by_key(|&(effective, index, _)| (effective, index));

    let mut best_index = base_chosen;
    let mut chosen_effective_cost = i64::MAX;

    if let (
        Some(reranker),
        LmRerankOutcome::Scored {
            scores,
            virtual_period,
            ..
        },
    ) = (lm, lm_outcome)
    {
        let base_words_len = paths[base_chosen].words.len();
        let has_passive_b2_contender = scored
            .iter()
            .any(|&(_, idx, is_b2)| idx != base_chosen && is_b2);
        let base_is_single_dict_word =
            base_words_len == 1 && paths[base_chosen].words[0].from_dictionary;
        let has_standalone_composed_contender = base_is_single_dict_word
            && scored.iter().any(|&(_, idx, is_b2)| {
                idx != base_chosen
                    && !is_b2
                    && paths[idx].words.len() >= 2
                    && paths[idx].words.iter().all(|w| w.from_dictionary)
            });
        if paths[base_chosen].segments.len() >= 2
            || clause_left_ctx.is_some()
            || base_words_len >= 2
            || has_passive_b2_contender
            || has_standalone_composed_contender
        {
            let mut base_surface_cache: Option<(String, f64)> = None;
            let segments_len = paths[base_chosen].segments.len();
            let full_trimmed = lm_left_context.map(str::trim);
            let left_ctx_active = full_trimmed.is_some_and(|c| !c.is_empty());

            for (effective, idx, is_passive_b2_only) in scored {
                if idx == base_chosen {
                    chosen_effective_cost = effective;
                    best_index = idx;
                    break;
                }
                let is_standalone_composed_fragmentation = segments_len < 2
                    && clause_left_ctx.is_none()
                    && !is_passive_b2_only
                    && base_is_single_dict_word
                    && paths[idx].words.len() >= 2
                    && paths[idx].words.iter().all(|w| w.from_dictionary);
                // Preserve exact legacy 1-segment behavior for explicit `M3`/`M4`
                // choices on 1-word homophones and genuine OOV entries when no
                // unfinished left clause is active; still veto catastrophic
                // multi-morpheme `Composed` chimeras (`研究論分`, `論分`, `ロン分`)
                // fragmenting a 1-word `BaseVocabulary` entry.
                if segments_len < 2
                    && clause_left_ctx.is_none()
                    && !is_passive_b2_only
                    && !is_standalone_composed_fragmentation
                {
                    chosen_effective_cost = effective;
                    best_index = idx;
                    break;
                }
                if active_bias.path_has_contextualized_override(
                    view,
                    text,
                    &paths[base_chosen],
                    &paths[idx],
                ) {
                    chosen_effective_cost = effective;
                    best_index = idx;
                    break;
                }

                let clause_repeats_override = clause_left_ctx.is_some_and(|clause| {
                    path_has_lexical_repetition_in_clause(&paths[base_chosen], &paths[idx], clause)
                });
                let ctx_repeats_override = full_trimmed.is_some_and(|full| {
                    path_has_lexical_repetition_in_clause(&paths[base_chosen], &paths[idx], full)
                });
                let recheck_ctx = veto_recheck_left_context_with_words(
                    segments_len,
                    base_words_len,
                    lm_left_context,
                    clause_left_ctx,
                    clause_repeats_override,
                );
                let cross_pos = is_passive_b2_only
                    && path_changes_segment_pos(&paths[base_chosen], &paths[idx]);
                let is_prior_clause_passive_b2 = is_passive_b2_only && !clause_repeats_override;
                let veto_nats = if is_standalone_composed_fragmentation {
                    let has_digit_or_hiragana = paths[idx]
                        .words
                        .iter()
                        .flat_map(|w| w.surface.chars())
                        .any(|c| c.is_ascii_digit() || is_hiragana_char(c));
                    if has_digit_or_hiragana {
                        LM_STANDALONE_MIXED_COMPOSED_VETO_NATS
                    } else {
                        LM_STANDALONE_PURE_COMPOSED_VETO_NATS
                    }
                } else if is_prior_clause_passive_b2 {
                    LM_B2_PRIOR_CLAUSE_VETO_NATS
                } else if is_passive_b2_only {
                    if cross_pos {
                        LM_B2_CROSS_POS_VETO_NATS
                    } else {
                        LM_B2_SAME_POS_VETO_NATS
                    }
                } else {
                    LM_UNIGRAM_OVERRIDE_VETO_NATS
                };
                let has_preceding_sentence = (clause_left_ctx.is_some()
                    && clause_left_ctx != full_trimmed)
                    || (left_ctx_active && clause_left_ctx.is_none() && ctx_repeats_override);
                let suspect_nats = if is_prior_clause_passive_b2 {
                    LM_B2_PRIOR_CLAUSE_SUSPECT_NATS
                } else if has_preceding_sentence {
                    LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS
                } else if is_passive_b2_only && cross_pos {
                    LM_B2_CROSS_POS_CTX_SUSPECT_NATS
                } else if is_passive_b2_only {
                    LM_B2_SAME_POS_CTX_SUSPECT_NATS
                } else {
                    LM_CTX_VETO_SUSPECT_NATS
                };
                let cached_delta = match (
                    scores.get(base_chosen).copied().flatten(),
                    scores.get(idx).copied().flatten(),
                ) {
                    (Some(s_base), Some(s_cand)) => Some(s_cand - s_base),
                    _ => None,
                };
                let vetoed = match cached_delta {
                    Some(delta) if delta < -veto_nats => true,
                    Some(delta)
                        if !left_ctx_active
                            || delta >= -suspect_nats
                            || recheck_ctx == full_trimmed =>
                    {
                        false
                    }
                    _ => {
                        if *lm_veto_timed_out {
                            false
                        } else if *lm_veto_checks >= MAX_LM_BIAS_VETO_CHECKS {
                            true
                        } else if let Some(budget_ms) = remaining_secondary_budget_ms(lm_deadline) {
                            *lm_veto_checks += 1;
                            let (base_surf, base_prior) =
                                base_surface_cache.get_or_insert_with(|| {
                                    let mut s = paths[base_chosen].surface();
                                    if virtual_period.is_some() {
                                        s.push('。');
                                    }
                                    (s, heteronym_log_reading_prior(view, &paths[base_chosen]))
                                });
                            let mut cand_surf = paths[idx].surface();
                            if virtual_period.is_some() {
                                cand_surf.push('。');
                            }
                            let cand_prior = heteronym_log_reading_prior(view, &paths[idx]);
                            let eval_ctx = if cached_delta.is_none() && !is_passive_b2_only {
                                if segments_len >= 2 && clause_repeats_override {
                                    None
                                } else {
                                    clause_left_ctx
                                }
                            } else {
                                recheck_ctx
                            };
                            match lm_check_override_with_threshold(
                                reranker,
                                eval_ctx,
                                base_surf,
                                &cand_surf,
                                *base_prior,
                                cand_prior,
                                veto_nats,
                                budget_ms,
                            ) {
                                LmVetoCheck::Veto => true,
                                LmVetoCheck::Allow => false,
                                LmVetoCheck::TimedOut => {
                                    *lm_veto_timed_out = true;
                                    false
                                }
                            }
                        } else {
                            *lm_veto_timed_out = true;
                            false
                        }
                    }
                };
                if !vetoed {
                    chosen_effective_cost = effective;
                    best_index = idx;
                    break;
                }
                lm_vetoed_surfaces.push(paths[idx].surface());
            }
        } else if let Some(&(effective, idx, _)) = scored.first() {
            chosen_effective_cost = effective;
            best_index = idx;
        }
    } else if let Some(&(effective, idx, _)) = scored.first() {
        chosen_effective_cost = effective;
        best_index = idx;
    }

    (best_index, chosen_effective_cost)
}

/// Applies Stage 7 per-segment exact-reading promotions (`M3` session
/// adaptation, `M4` personal learning, and `ephemeral` vocabulary) with full
/// right-neighbor POS clash checking, single-char unigram cost-gap bounding,
/// and 2-candidate LM sanity vetoing. Shared between [`super::Engine::plan_with`]
/// and post-recovery [`super::Engine::try_recover_stray_consonants`].
#[allow(clippy::too_many_arguments)]
pub(super) fn promote_segment_biases(
    view: View<'_>,
    reading: &Reading,
    active_bias: &ConversionBias,
    chosen_path: Option<&SentencePath>,
    segments: &mut [SegmentPlan],
    seg_lattice_costs: &[i64],
    seg_last_right_ids: &[u16],
    skip_stray_segments: bool,
    lm: Option<&dyn SentenceReranker>,
    lm_left_context: Option<&str>,
    virtual_period: Option<u16>,
    lm_deadline: Instant,
    lm_vetoed_surfaces: &[String],
    lm_veto_checks: &mut usize,
    lm_veto_timed_out: &mut bool,
) {
    let specials = *view.specials();
    let clause_left_ctx = current_clause_left_context(lm_left_context);
    let veto_reranker = lm.filter(|_| segments.len() >= 2 || clause_left_ctx.is_some());
    let is_multi_segment = segments.len() >= 2;
    let mut prev_shown: Option<String> = None;

    for seg_idx in 0..segments.len() {
        if skip_stray_segments && segments[seg_idx].clean_reading.is_some() {
            prev_shown = Some(segments[seg_idx].shown.clone());
            continue;
        }
        let seg_range = segments[seg_idx].range.clone();
        let seg_left_ctx = segments[seg_idx].left_context;
        let seg_right_ctx = segments[seg_idx].right_context;
        let seg_reading = reading.slice(seg_range);
        let prev = prev_shown.as_deref();
        let base_right_conn = seg_right_ctx
            .filter(|&right_id| right_id != specials.eos_left)
            .and_then(|right_id| {
                seg_last_right_ids
                    .get(seg_idx)
                    .map(|&last_right| i64::from(view.connection(last_right, right_id)))
            });
        let base_particle_guard = seg_right_ctx
            .is_some_and(|right_id| right_id != specials.eos_left)
            && segments[seg_idx].shown == seg_reading
            && is_single_char_particle(seg_reading);

        if let Some(adapted) = active_bias.adapted_surface(seg_reading) {
            if segments[seg_idx].shown != adapted
                && !base_particle_guard
                && is_plausible_override(
                    view,
                    active_bias,
                    prev,
                    seg_reading,
                    adapted,
                    ADAPTATION_BONUS,
                    seg_left_ctx,
                    seg_right_ctx,
                    base_right_conn,
                    true,
                    is_multi_segment,
                )
                && !segment_override_vetoed_by_lm(
                    veto_reranker,
                    view,
                    prev,
                    lm_left_context,
                    active_bias,
                    segments,
                    seg_idx,
                    seg_reading,
                    adapted,
                    virtual_period,
                    lm_deadline,
                    lm_vetoed_surfaces,
                    lm_veto_checks,
                    lm_veto_timed_out,
                )
            {
                segments[seg_idx].shown = adapted.to_owned();
                prev_shown = Some(segments[seg_idx].shown.clone());
                continue;
            }
        }
        if let Some((preferred, max_bonus, is_pair)) =
            active_bias.personal_preferred(view, prev, seg_reading)
        {
            let preferred_str = preferred.as_ref();
            if segments[seg_idx].shown != preferred_str
                && (is_pair || !base_particle_guard)
                && active_bias.adapted_surface(seg_reading)
                    != Some(segments[seg_idx].shown.as_str())
                && is_plausible_override(
                    view,
                    active_bias,
                    prev,
                    seg_reading,
                    preferred_str,
                    max_bonus,
                    seg_left_ctx,
                    seg_right_ctx,
                    base_right_conn,
                    !is_pair,
                    is_multi_segment,
                )
                && (is_pair
                    || !segment_override_vetoed_by_lm(
                        veto_reranker,
                        view,
                        prev,
                        lm_left_context,
                        active_bias,
                        segments,
                        seg_idx,
                        seg_reading,
                        preferred_str,
                        virtual_period,
                        lm_deadline,
                        lm_vetoed_surfaces,
                        lm_veto_checks,
                        lm_veto_timed_out,
                    ))
            {
                segments[seg_idx].shown = preferred.into_owned();
                prev_shown = Some(segments[seg_idx].shown.clone());
                continue;
            }
        }
        if let Some(ephemeral) = active_bias.ephemeral_for(seg_reading) {
            if segments[seg_idx].shown != ephemeral.surface
                && !base_particle_guard
                && active_bias.adapted_surface(seg_reading)
                    != Some(segments[seg_idx].shown.as_str())
            {
                let seg_words = chosen_path
                    .and_then(|p| p.segments.get(seg_idx).and_then(|r| p.words.get(r.clone())))
                    .unwrap_or(&[]);
                let seg_bonus = active_bias.segment_bonus(
                    Some(view),
                    prev,
                    seg_reading,
                    &segments[seg_idx].shown,
                    seg_words,
                    true,
                );
                let seg_base_cost = seg_lattice_costs.get(seg_idx).copied().unwrap_or(i64::MAX);
                let seg_effective_cost = seg_base_cost.saturating_sub(seg_bonus);
                let eph_bonus = active_bias.segment_bonus(
                    Some(view),
                    prev,
                    seg_reading,
                    &ephemeral.surface,
                    &[],
                    true,
                );
                let eph_cost = EPHEMERAL_CANDIDATE_COST.saturating_sub(eph_bonus);
                if eph_cost < seg_effective_cost {
                    segments[seg_idx].shown = ephemeral.surface.clone();
                }
            }
        }
        prev_shown = Some(segments[seg_idx].shown.clone());
    }
}

/// True when `preferred` is a plausible non-emoji exact-reading candidate for
/// `seg_reading` in its segment context `(left_context, right_context)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_plausible_override(
    view: View<'_>,
    bias: &ConversionBias,
    prev_surface: Option<&str>,
    seg_reading: &str,
    preferred: &str,
    max_bonus: i64,
    left_context: Option<u16>,
    right_context: Option<u16>,
    base_right_conn: Option<i64>,
    check_right_clash: bool,
    is_multi_segment: bool,
) -> bool {
    if bias
        .ephemeral_entries()
        .iter()
        .any(|e| e.reading == seg_reading && e.surface == preferred)
    {
        return true;
    }
    if is_emoji_surface(preferred) {
        return false;
    }
    let effective_max_bonus = if is_multi_segment
        && check_right_clash
        && seg_reading.chars().count() == 1
        && seg_reading.chars().all(is_hiragana_char)
    {
        max_bonus.min(SINGLE_CHAR_UNIGRAM_MAX_COST_GAP)
    } else {
        max_bonus
    };
    let eos_left = view.specials().eos_left;
    let has_internal_right = right_context.is_some_and(|r| r != eos_left);
    let is_personal_oov = bias.is_personal_oov_for(view, prev_surface, seg_reading, preferred);
    let mut best_non_emoji = i64::MAX;
    let mut preferred_cost = None;
    if let Some(key) = view.find(IndexKind::Reading, seg_reading) {
        view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
            let Some(class) = view.entry_class(entry) else {
                return;
            };
            let lc = left_context.map_or(0, |l| i64::from(view.connection(l, class.left)));
            let rc = right_context.map_or(0, |r| i64::from(view.connection(class.right, r)));
            let cost = lc.saturating_add(i64::from(class.cost)).saturating_add(rc);
            let surf = view.entry_surface(entry);
            if !is_emoji_surface(surf) && cost < best_non_emoji {
                best_non_emoji = cost;
            }
            if surf == preferred {
                let clashes_right = check_right_clash
                    && has_internal_right
                    && base_right_conn.is_some_and(|base_rc| {
                        rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD
                    });
                if !clashes_right {
                    preferred_cost = Some(preferred_cost.map_or(cost, |prev: i64| prev.min(cost)));
                }
            }
        });
    } else if is_personal_oov {
        let unknown = view.specials().unknown_kana;
        let rc = right_context.map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        let clashes_right = check_right_clash
            && has_internal_right
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD);
        return !clashes_right;
    }
    if preferred_cost.is_none() && is_personal_oov {
        let unknown = view.specials().unknown_kana;
        let lc = left_context.map_or(0, |l| i64::from(view.connection(l, unknown.left)));
        let rc = right_context.map_or(0, |r| i64::from(view.connection(unknown.right, r)));
        let clashes_right = check_right_clash
            && has_internal_right
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD);
        if !clashes_right {
            preferred_cost = Some(
                lc.saturating_add(i64::from(personal_oov_cost_for_reading(seg_reading)))
                    .saturating_add(rc),
            );
        }
    }
    if preferred_cost.is_none()
        && !is_personal_oov
        && !check_right_clash
        && seg_reading.chars().count() <= 16
        && crate::ranking::is_decomposable_in_dictionary(view, preferred, seg_reading)
    {
        let lat = crate::lattice::Lattice::build(view, seg_reading, IndexKind::Reading);
        let fwd = lat.forward(left_context);
        let mut vis_best = 0usize;
        let mut best_surf = String::new();
        lat.next_best(&fwd, right_context, None, &mut |cost, path| {
            vis_best += 1;
            let all_dict = path.iter().all(|&nid| {
                lat.node(nid)
                    .is_some_and(|n| matches!(n.kind, crate::lattice::NodeKind::Entry(_)))
            });
            if all_dict {
                best_surf.clear();
                for &nid in path {
                    if let Some(n) = lat.node(nid) {
                        lat.write_output(n, &mut best_surf);
                    }
                }
                if !is_emoji_surface(&best_surf) {
                    best_non_emoji = best_non_emoji.min(cost);
                    return false;
                }
            }
            vis_best < 16
        });
        preferred_cost = exact_multiword_entry_surface_cost(
            view,
            &lat,
            preferred,
            left_context,
            right_context,
            base_right_conn,
            check_right_clash && has_internal_right,
        );
    }
    match preferred_cost {
        Some(cost) if best_non_emoji < i64::MAX => {
            cost.saturating_sub(best_non_emoji) < effective_max_bonus
        }
        Some(_) => true,
        None => false,
    }
}

fn exact_multiword_entry_surface_cost(
    view: View<'_>,
    lat: &crate::lattice::Lattice<'_>,
    target_surface: &str,
    left_context: Option<u16>,
    right_context: Option<u16>,
    base_right_conn: Option<i64>,
    enforce_right_clash: bool,
) -> Option<i64> {
    let r_len = lat.len();
    let s_len = target_surface.len();
    if r_len < 2 || s_len == 0 {
        return None;
    }
    type SurfaceNodeStep<'a> = (usize, &'a str, u16, u16, i32);
    let mut states: Vec<HashMap<(usize, u16, bool), i64>> = vec![HashMap::new(); r_len + 1];
    let mut by_start: Vec<Vec<SurfaceNodeStep<'_>>> = vec![Vec::new(); r_len];
    let mut nid = 0u32;
    while let Some(n) = lat.node(nid) {
        nid += 1;
        if let crate::lattice::NodeKind::Entry(eid) = n.kind {
            let es = view.entry_surface(eid);
            if !es.is_empty() && es.len() <= s_len && target_surface.contains(es) && n.start < r_len
            {
                by_start[n.start].push((n.end, es, n.left, n.right, n.cost));
            }
        }
    }
    for &(end, es, l_id, r_id, w_cost) in &by_start[0] {
        if target_surface.starts_with(es) && !(end == r_len && es.len() == s_len) {
            let lc = left_context.map_or(0, |l| i64::from(view.connection(l, l_id)));
            let c = lc.saturating_add(i64::from(w_cost));
            let entry = states[end]
                .entry((es.len(), r_id, false))
                .or_insert(i64::MAX);
            *entry = (*entry).min(c);
        }
    }
    for pos in 1..r_len {
        if states[pos].is_empty() || by_start[pos].is_empty() {
            continue;
        }
        let prev_states: Vec<((usize, u16, bool), i64)> =
            states[pos].iter().map(|(&k, &v)| (k, v)).collect();
        for ((s_off, prev_r, _), prev_cost) in prev_states {
            let rem_surf = &target_surface[s_off..];
            for &(end, es, l_id, r_id, w_cost) in &by_start[pos] {
                if rem_surf.starts_with(es) {
                    let step = prev_cost
                        .saturating_add(i64::from(view.connection(prev_r, l_id)))
                        .saturating_add(i64::from(w_cost));
                    let entry = states[end]
                        .entry((s_off + es.len(), r_id, true))
                        .or_insert(i64::MAX);
                    *entry = (*entry).min(step);
                }
            }
        }
    }
    let mut best: Option<i64> = None;
    for (&(s_off, last_r, multi), cost) in &states[r_len] {
        if !multi || s_off != s_len {
            continue;
        }
        let rc = right_context.map_or(0, |r| i64::from(view.connection(last_r, r)));
        if enforce_right_clash
            && base_right_conn
                .is_some_and(|base_rc| rc.saturating_sub(base_rc) > RIGHT_CONN_CLASH_THRESHOLD)
        {
            continue;
        }
        let total = cost.saturating_add(rc);
        best = Some(best.map_or(total, |b| b.min(total)));
    }
    best
}
