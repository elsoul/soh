//! Clause-boundary isolation, LM sanity-veto thresholds, and Stage-5 / Stage-6
//! bias override arbitration (`veto/{mod,passive_b2,plausibility,stage5,segment_bias}`).

mod passive_b2;
mod plausibility;
mod segment_bias;
mod stage5;

pub(in crate::engine) use segment_bias::promote_segment_biases;
pub(in crate::engine) use stage5::select_stage5_bias_winner;

use std::time::Instant;

use crate::candidate::SentenceReranker;

use crate::engine::priors::LM_HETERONYM_PRIOR_GAMMA;
use crate::engine::scoring_ctx::ScoringContext;
use crate::engine::LM_RERANK_BUDGET_MS;

/// Maximum LM log-likelihood drop tolerated when an uncontextualized `M3`
/// session-adaptation or `M4` personal-unigram override (`reading -> surface`,
/// not an explicit `(prev_surface, reading)` pair and not an OOV/ephemeral
/// entry) tries to override the LM-approved baseline in a multi-segment
/// sentence or after an unfinished left-context clause.
pub(in crate::engine) const LM_UNIGRAM_OVERRIDE_VETO_NATS: f64 = 5.5;

/// Maximum standalone (1-segment, context-free) LM log-likelihood drop
/// tolerated when an uncontextualized `M3`/`M4` override fragments a 1-word
/// `BaseVocabulary` noun into a multi-word pure-kanji/katakana `Composed` chain
/// without digits or hiragana okurigana.
pub(in crate::engine) const LM_STANDALONE_PURE_COMPOSED_VETO_NATS: f64 = 6.5;

/// Standalone LM log-likelihood drop ceiling when an uncontextualized `M3`/`M4`
/// override fragments a 1-word `BaseVocabulary` entry into a multi-word
/// `Composed` chain containing digits or hiragana (`2本` `-7.24`, `見ず` `-8.51`).
pub(in crate::engine) const LM_STANDALONE_MIXED_COMPOSED_VETO_NATS: f64 = 10.5;

/// Suspicious context-conditioned log-likelihood drop (`-4.0 nats`) above which
/// an uncontextualized override is re-checked against the stripped
/// clause/context-free baseline to defeat induction-head repetition.
pub(in crate::engine) const LM_CTX_VETO_SUSPECT_NATS: f64 = 4.0;

/// Tighter suspect threshold (`-2.0 nats`) used when `left_context` contains a
/// preceding completed sentence before an unfinished current clause or repeats
/// the overridden word across sentence boundaries.
pub(in crate::engine) const LM_PRECEDING_SENTENCE_VETO_SUSPECT_NATS: f64 = 2.0;

/// Maximum number of out-of-top-K 2-candidate LM sanity checks run when
/// verifying uncontextualized bias overrides per conversion.
pub(in crate::engine) const MAX_LM_BIAS_VETO_CHECKS: usize = 2;

/// Maximum LM-penalty cost points a purely passive `B2` work-context term
/// (not `ephemeral`, `M3`, or `M4`) may overcome on top of pre-LM Mozc
/// dictionary rarity compensation when `Soh-LM` scored both paths and the
/// overridden term appears inside the active unfinished left clause.
pub(in crate::engine) const B2_LM_OVERRIDE_BUDGET: i64 = 2_200;

/// Tighter LM-penalty budget (`~3.1–4.5 nats`) for a purely passive `B2`
/// work-context term absent from the current unfinished clause.
pub(in crate::engine) const B2_PRIOR_CLAUSE_LM_OVERRIDE_BUDGET: i64 = 1_250;

/// Maximum LM log-likelihood drop tolerated on clause-stripped evaluation for a
/// purely passive `B2` override whose term is absent from the current clause.
pub(in crate::engine) const LM_B2_PRIOR_CLAUSE_VETO_NATS: f64 = 4.2;

/// Context-conditioned drop threshold above which a purely passive `B2`
/// override absent from the current clause is re-checked with prior sentences
/// stripped to defeat cross-sentence induction-head compression.
pub(in crate::engine) const LM_B2_PRIOR_CLAUSE_SUSPECT_NATS: f64 = 0.5;

/// Maximum LM log-likelihood drop tolerated for a purely passive `B2`
/// work-context override that shifts segment POS IDs (`平気 1931 -> 兵器 1851`).
pub(in crate::engine) const LM_B2_CROSS_POS_VETO_NATS: f64 = 7.2;

/// Maximum LM log-likelihood drop tolerated for a purely passive `B2`
/// work-context override that keeps the same segment POS IDs.
pub(in crate::engine) const LM_B2_SAME_POS_VETO_NATS: f64 = 8.2;

/// Context-conditioned drop threshold above which a purely passive cross-POS
/// `B2` override is re-checked context-free to defeat induction-head masking.
pub(in crate::engine) const LM_B2_CROSS_POS_CTX_SUSPECT_NATS: f64 = 2.5;

/// Context-conditioned drop threshold above which a purely passive same-POS
/// `B2` override is re-checked context-free.
pub(in crate::engine) const LM_B2_SAME_POS_CTX_SUSPECT_NATS: f64 = 3.5;

/// Total wall-clock LM budget across all stages of a single conversion.
pub(in crate::engine) const LM_CONVERSION_DEADLINE_MS: u32 = 200;

/// Minimum remaining milliseconds inside [`LM_CONVERSION_DEADLINE_MS`] required
/// to launch a secondary LM call.
pub(in crate::engine) const MIN_SECONDARY_LM_BUDGET_MS: u32 = 10;

/// Maximum contextual dictionary cost gap above `best_non_emoji` allowed when
/// an uncontextualized single-character hiragana unigram (`M3`/`M4` non-pair)
/// tries to override a segment in a multi-segment sentence.
pub(in crate::engine) const SINGLE_CHAR_UNIGRAM_MAX_COST_GAP: i64 = 2_200;

pub(in crate::engine) enum LmVetoCheck {
    Allow,
    Veto,
    TimedOut,
}

pub(in crate::engine) fn remaining_secondary_budget_ms(deadline: Instant) -> Option<u32> {
    let rem = deadline
        .saturating_duration_since(Instant::now())
        .as_millis()
        .min(u128::from(LM_RERANK_BUDGET_MS)) as u32;
    (rem >= MIN_SECONDARY_LM_BUDGET_MS).then_some(rem)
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

/// True when the ASCII `'.'` at `dot_pos` in `ctx` marks an English sentence
/// boundary rather than a version/decimal number (`v0.3.5`, `3.14`), filename
/// (`Next.js`), initialism (`e.g.`, `U.S.`), or common abbreviation (`Dr.`, `Fig.`).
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

/// Returns the trailing unfinished clause after the last sentence terminator,
/// trimmed of surrounding whitespace and any closing quote/bracket immediately
/// following a sentence terminator, or `None` when absent/empty/terminated.
pub(in crate::engine) fn current_clause_left_context(left_context: Option<&str>) -> Option<&str> {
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

#[cfg(test)]
pub(in crate::engine) fn veto_recheck_left_context<'a>(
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

pub(in crate::engine) fn veto_recheck_left_context_with_words<'a>(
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
pub(in crate::engine) fn lm_check_override_with_threshold(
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
