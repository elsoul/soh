//! Unified `ScoringContext` contract for all language-model scoring passes
//! across Stage-4 Pass 1 ([`super::lm_rerank`]), Pass 2/3 ([`super::beam`]),
//! Stage 5/7 sanity vetoes ([`super::veto`]), counterfactual typo recovery
//! ([`super::stray`]), and offline shortlist inspection.
//!
//! Centralizes:
//! 1. Left-context normalization and SentencePiece dummy-prefix (`"▁"`)
//!    subword-heteronym hijack neutralization across BOS and trailing whitespace
//!    (`"旧SWQoS "`, `"- "`, `"1. "`).
//! 2. Unpunctuated clause-final virtual-period (`"。"`) disambiguation (`しよう`
//!    vs. `使用`).
//! 3. Length- and filler-calibrated LM interpolation scale (`alpha`).
//!
//! Sharing a single [`ScoringContext`] guarantees `100%` `PrefixKvCache` prefix
//! token coherence and log-likelihood gauge consistency across every LM pass
//! within a conversion scope.

use crate::candidate::{SentencePath, SentenceReranker, Word};
use crate::dict::{IndexKind, View};

use super::{LM_CTX_RERANK_ALPHA, LM_RERANK_ALPHA};

/// Conservative LM interpolation weight (`alpha`) for single-segment (`1`-bunsetsu)
/// conversions whose entire `left_context` is an unanchored pure-hiragana discourse
/// filler/hedge (zero kanji/katakana/alphanumerics and no trailing case/adnominal
/// bridge particle, e.g. `"ちょ、なんか"`, `"なんか"`, `"あの、なんか"`).
pub(super) const LM_WEAK_FILLER_SINGLE_SEG_ALPHA: f64 = 200.0;

/// Minimum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// clause-final kanji noun (e.g. `使用` +1,791, `仕様` +1,393, `思想` +1,918,
/// `以降` +2,398) that strongly dislikes terminating a Japanese sentence before
/// `。` despite Mozc's query-biased cheap `EOS` transition (`300`).
pub(super) const UNPUNCTUATED_NOUN_PERIOD_GAP_MIN: i64 = 1_300;

/// Maximum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// finite hiragana predicate/auxiliary ending (`ます` -108, `です` +30, `た` +437,
/// `う` in `しよう`/`行こう` +589, `ない` +839, `そう` +907) that cleanly terminates
/// a Japanese clause while excluding incomplete particles (`に` +2,648, `は` +3,379).
pub(super) const UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX: i64 = 1_000;

pub(super) fn contains_kanji(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{3400}'..='\u{4DBF}'
                | '\u{4E00}'..='\u{9FFF}'
                | '\u{F900}'..='\u{FAFF}'
                | '\u{20000}'..='\u{2FA1F}'
                | '々'
        )
    })
}

pub(super) fn is_kanji_char(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

pub(super) fn is_hiragana_char(ch: char) -> bool {
    matches!(ch, '\u{3041}'..='\u{3096}' | 'ー')
}

pub(super) fn is_sentence_closing_punct(ch: char) -> bool {
    matches!(
        ch,
        '。' | '、'
            | '！'
            | '？'
            | '．'
            | '，'
            | '.'
            | ','
            | '!'
            | '?'
            | '…'
            | '」'
            | '』'
            | '）'
            | ')'
            | '】'
            | ']'
    )
}

/// True when `ctx` carries no lexical content-script anchor (zero kanji, zero
/// katakana, zero ASCII/fullwidth alphanumerics) and does not end with a
/// grammatical case or adnominal bridge particle (`の`, `を`, `に`, `へ`, `で`,
/// `と`, `が`, `から`, `まで`, `より`).
#[inline]
pub(super) fn is_weak_kana_filler_only_context(ctx: &str) -> bool {
    let trimmed = ctx.trim();
    if trimmed.is_empty() {
        return false;
    }
    if contains_kanji(trimmed)
        || trimmed.chars().any(|c| {
            crate::text::is_katakana(c)
                || matches!(c, '\u{FF66}'..='\u{FF9F}')
                || c.is_ascii_alphanumeric()
                || matches!(c, '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
        })
    {
        return false;
    }
    ![
        "から", "まで", "より", "の", "を", "に", "へ", "で", "と", "が",
    ]
    .iter()
    .any(|p| trimmed.ends_with(p))
}

/// Length- and context-calibrated LM interpolation weight (`alpha`).
#[inline]
pub(super) fn effective_lm_alpha(left_context: Option<&str>, base_segments: usize) -> f64 {
    let active_ctx = left_context.map(str::trim).filter(|c| !c.is_empty());
    let has_ctx = active_ctx.is_some();
    if base_segments >= 4 {
        if has_ctx {
            450.0
        } else {
            400.0
        }
    } else if base_segments == 3 {
        if has_ctx {
            400.0
        } else {
            340.0
        }
    } else if let Some(ctx) = active_ctx {
        if base_segments <= 1 && is_weak_kana_filler_only_context(ctx) {
            LM_WEAK_FILLER_SINGLE_SEG_ALPHA
        } else {
            LM_CTX_RERANK_ALPHA
        }
    } else {
        LM_RERANK_ALPHA
    }
}

/// True when `w0` is a `>= 2`-character kanji-initial word whose first kanji
/// `c1` has a primary standalone nominal reading in `view` at least `500` Mozc
/// cost units (`1.0` nat) cheaper than any standalone nominal reading of `c1`
/// matching the reading prefix of `w0` (e.g. `体` in `体液[たいえき]`, whose
/// primary standalone reading is `からだ`, unlike `気` in `気道[きどう]`).
pub(super) fn is_leading_kanji_heteronym_mismatch(view: View<'_>, w0: &Word) -> bool {
    let mut chars = w0.surface.chars();
    let Some(c1) = chars.next() else {
        return false;
    };
    let Some(c2) = chars.next() else {
        return false;
    };
    if !is_kanji_char(c1) || !is_kanji_char(c2) {
        return false;
    }
    let mut c1_buf = [0u8; 4];
    let c1_str = c1.encode_utf8(&mut c1_buf);
    let Some(surface_key) = view.find(IndexKind::Surface, c1_str) else {
        return false;
    };
    let Some(ranking) = view.ranking() else {
        return false;
    };
    let specials = view.specials();
    let bos_right = specials.bos_right;
    let eos_left = specials.eos_left;
    let mut best_energy: Option<i64> = None;
    let mut prefix_energy: Option<i64> = None;
    view.for_each_entry(IndexKind::Surface, surface_key, &mut |entry| {
        let Some(class) = view.entry_class(entry) else {
            return;
        };
        if ranking.pos_class(class.left) != crate::dict::ranking::POS_NOMINAL {
            return;
        }
        let energy = i64::from(view.connection(bos_right, class.left))
            .saturating_add(i64::from(class.cost))
            .saturating_add(i64::from(view.connection(class.right, eos_left)));
        best_energy = Some(best_energy.map_or(energy, |b| b.min(energy)));
        let r = view.entry_reading(entry);
        if !r.is_empty() && w0.reading.starts_with(r) {
            prefix_energy = Some(prefix_energy.map_or(energy, |p| p.min(energy)));
        }
    });
    let Some(best) = best_energy else {
        return false;
    };
    prefix_energy.is_none_or(|pe| pe.saturating_sub(best) >= 500)
}

/// Detects SentencePiece dummy-prefix (`"▁"`) subword-hijack asymmetry across a
/// candidate batch (`piece_chars == 0` bare `"▁"` vs `piece_chars == 1` inside
/// an eligible `>= 2`-kanji heteronym-mismatched compound).
pub(super) fn has_bos_subword_dummy_prefix_hijack<'a>(
    items: impl IntoIterator<Item = (&'a str, bool)>,
    reranker: &dyn SentenceReranker,
) -> bool {
    let mut saw_bare = false;
    let mut saw_subword_hijack = false;
    let mut checked: Vec<(&str, bool)> = Vec::with_capacity(12);
    for (s, eligible_hijack) in items {
        let head = match s.char_indices().nth(32) {
            Some((b, _)) => &s[..b],
            None => s,
        };
        if checked.contains(&(head, eligible_hijack)) {
            continue;
        }
        checked.push((head, eligible_hijack));
        let Some(piece_chars) = reranker.bos_dummy_prefix_content_chars(head) else {
            return false;
        };
        if piece_chars >= 2 && head.chars().take(2).all(is_kanji_char) {
            return false;
        }
        if piece_chars == 0 {
            saw_bare = true;
        } else if piece_chars == 1 && eligible_hijack {
            saw_subword_hijack = true;
        }
    }
    saw_bare && saw_subword_hijack
}

/// True when `left_context` places a SentencePiece dummy whitespace prefix
/// (`"▁"`) immediately before the first character of each candidate—either at
/// `BOS` (`None` / whitespace-only) or across trailing whitespace in a
/// non-empty left context (`"このスレッドの、旧SWQoS "`, `"- "`, `"1. "`).
#[inline]
pub(super) fn needs_dummy_prefix_hijack_check(left_context: Option<&str>) -> bool {
    match left_context {
        None => true,
        Some(c) => c.trim().is_empty() || c.ends_with(char::is_whitespace),
    }
}

/// Resolves the effective LM left context when dummy-prefix subword hijack is active.
#[inline]
pub(super) fn resolve_dummy_prefix_left_context(
    left_context: Option<&str>,
    hijack_active: bool,
) -> Option<&str> {
    if !hijack_active {
        return left_context;
    }
    match left_context {
        None => Some("。"),
        Some(c) => {
            let trimmed = c.trim_end();
            if trimmed.is_empty() {
                Some("。")
            } else {
                Some(trimmed)
            }
        }
    }
}

/// Surface-only effective scoring left context resolver.
pub(super) fn effective_scoring_left_context<'a>(
    left_context: Option<&'a str>,
    surfaces: &[&str],
    reranker: &dyn SentenceReranker,
) -> Option<&'a str> {
    if !needs_dummy_prefix_hijack_check(left_context) {
        return left_context;
    }
    let items = surfaces.iter().map(|&s| {
        let two_kanji = s.chars().take(2).filter(|&c| is_kanji_char(c)).count() == 2;
        (s, two_kanji)
    });
    let hijack = has_bos_subword_dummy_prefix_hijack(items, reranker);
    resolve_dummy_prefix_left_context(left_context, hijack)
}

/// Looks up the dictionary's lowest-cost left-context ID for `。`.
pub(super) fn lookup_period_left_id(view: View<'_>) -> Option<u16> {
    let key = view.find(IndexKind::Reading, "。")?;
    let mut best: Option<(i32, u16)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if view.entry_surface(entry) == "。" {
            if let Some(cls) = view.entry_class(entry) {
                if best.is_none_or(|(best_cost, _)| cls.cost < best_cost) {
                    best = Some((cls.cost, cls.left));
                }
            }
        }
    });
    best.map(|(_, left)| left)
}

pub(super) fn period_vs_eos_gap(view: View<'_>, right: u16, period_left: u16) -> i64 {
    let eos_left = view.specials().eos_left;
    i64::from(view.connection(right, period_left)) - i64::from(view.connection(right, eos_left))
}

/// Returns the dictionary's left-context ID for `。` when an unpunctuated
/// multi-word conversion pits a base-rank-1 non-final kanji noun (`gap >= 1_300`)
/// against a competing finite hiragana predicate/auxiliary (`gap <= 1_000`).
pub(super) fn unpunctuated_clause_final_period_id(
    view: View<'_>,
    paths: &[SentencePath],
    top_k: &[usize],
) -> Option<u16> {
    let base_path = &paths[top_k[0]];
    if base_path.words.len() < 2 {
        return None;
    }
    let base_last = base_path.words.last()?;
    if !base_last.from_dictionary {
        return None;
    }
    let base_last_char = base_last.surface.chars().next_back()?;
    if is_sentence_closing_punct(base_last_char) {
        return None;
    }
    if !base_last.surface.chars().any(is_kanji_char) {
        return None;
    }

    let period_left = lookup_period_left_id(view)?;
    if period_vs_eos_gap(view, base_last.right, period_left) < UNPUNCTUATED_NOUN_PERIOD_GAP_MIN {
        return None;
    }

    let ranking = view.ranking();
    let has_competing_predicate = top_k.iter().skip(1).any(|&idx| {
        let p = &paths[idx];
        if p.words.len() < 2 {
            return false;
        }
        let Some(last) = p.words.last() else {
            return false;
        };
        let is_particle = ranking.as_ref().is_some_and(|r| {
            matches!(
                r.pos_class(last.right),
                crate::dict::ranking::POS_PART_CONJ
                    | crate::dict::ranking::POS_PART_CASE_TOPIC
                    | crate::dict::ranking::POS_PART_FINAL
            )
        });
        !is_particle
            && last.from_dictionary
            && !last.surface.is_empty()
            && last.surface.chars().all(is_hiragana_char)
            && period_vs_eos_gap(view, last.right, period_left)
                <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
    });

    has_competing_predicate.then_some(period_left)
}

/// Conversion-wide LM scoring contract shared across Pass 1, Pass 2/3 beam
/// refinement, Stage 5/7 sanity vetoes, and counterfactual stray-typo recovery.
#[derive(Clone, Copy, Debug)]
pub(super) struct ScoringContext<'a> {
    raw_left_context: Option<&'a str>,
    scoring_left_context: Option<&'a str>,
    virtual_period: Option<u16>,
    dummy_prefix_neutralized: bool,
    alpha: f64,
}

impl<'a> ScoringContext<'a> {
    /// Builds the Stage-4 Pass-1 [`ScoringContext`] from the shortlisted lattice
    /// paths (`top_k[0]` is `P_0`), computing virtual-period disambiguation,
    /// dummy-prefix hijack neutralization, and calibrated `alpha` in one place.
    pub(super) fn for_shortlist(
        view: View<'_>,
        raw_left_context: Option<&'a str>,
        paths: &[SentencePath],
        top_k: &[usize],
        owned_surfaces: &[String],
        reranker: &dyn SentenceReranker,
    ) -> Self {
        let base_segments = paths.get(top_k[0]).map_or(1, |p| p.segments.len());
        let virtual_period = unpunctuated_clause_final_period_id(view, paths, top_k);
        let dummy_prefix_neutralized = if needs_dummy_prefix_hijack_check(raw_left_context) {
            let mut probe_items: Vec<(&str, bool)> = Vec::with_capacity(owned_surfaces.len());
            let mut w0_mismatch_cache: Vec<(&str, &str, bool)> = Vec::with_capacity(12);
            let mut check_path_w0 = |idx: usize| -> bool {
                let Some(w0) = paths[idx].words.first() else {
                    return false;
                };
                if let Some(&(_, _, res)) = w0_mismatch_cache
                    .iter()
                    .find(|&&(r, s, _)| r == w0.reading && s == w0.surface)
                {
                    return res;
                }
                let res = is_leading_kanji_heteronym_mismatch(view, w0);
                w0_mismatch_cache.push((w0.reading.as_str(), w0.surface.as_str(), res));
                res
            };
            for (s, &idx) in owned_surfaces.iter().zip(top_k.iter()) {
                probe_items.push((s.as_str(), check_path_w0(idx)));
            }
            has_bos_subword_dummy_prefix_hijack(probe_items, reranker)
        } else {
            false
        };
        let scoring_left_context =
            resolve_dummy_prefix_left_context(raw_left_context, dummy_prefix_neutralized);
        let alpha = effective_lm_alpha(raw_left_context, base_segments);
        Self {
            raw_left_context,
            scoring_left_context,
            virtual_period,
            dummy_prefix_neutralized,
            alpha,
        }
    }

    /// Reconstructs the exact Stage-4 [`ScoringContext`] for Pass-2 / Pass-3
    /// beam refinement (`beam.rs`) from Pass-1 outcome metadata.
    #[inline]
    pub(super) fn from_stage4(
        raw_left_context: Option<&'a str>,
        base_segments: usize,
        virtual_period: Option<u16>,
        dummy_prefix_neutralized: bool,
    ) -> Self {
        let scoring_left_context =
            resolve_dummy_prefix_left_context(raw_left_context, dummy_prefix_neutralized);
        let alpha = effective_lm_alpha(raw_left_context, base_segments);
        Self {
            raw_left_context,
            scoring_left_context,
            virtual_period,
            dummy_prefix_neutralized,
            alpha,
        }
    }

    /// Builds a surface-batch [`ScoringContext`] for 2-way Stage-5/7 sanity
    /// vetoes (`veto.rs`) and counterfactual stray-consonant batches (`stray.rs`).
    #[inline]
    pub(super) fn for_surfaces(
        raw_left_context: Option<&'a str>,
        base_segments: usize,
        surfaces: &[&str],
        reranker: &dyn SentenceReranker,
    ) -> Self {
        let scoring_left_context =
            effective_scoring_left_context(raw_left_context, surfaces, reranker);
        let dummy_prefix_neutralized = scoring_left_context != raw_left_context;
        let alpha = effective_lm_alpha(raw_left_context, base_segments);
        Self {
            raw_left_context,
            scoring_left_context,
            virtual_period: None,
            dummy_prefix_neutralized,
            alpha,
        }
    }

    #[inline]
    pub(super) fn raw_left_context(&self) -> Option<&'a str> {
        self.raw_left_context
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(super) fn scoring_left_context(&self) -> Option<&'a str> {
        self.scoring_left_context
    }

    #[inline]
    pub(super) fn virtual_period(&self) -> Option<u16> {
        self.virtual_period
    }

    #[inline]
    pub(super) fn dummy_prefix_neutralized(&self) -> bool {
        self.dummy_prefix_neutralized
    }

    #[inline]
    pub(super) fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Scores `owned_surfaces` conditioned on `reading_text` (automatically
    /// appending virtual `"。"` when active) under `self.scoring_left_context`.
    pub(super) fn score_reading_owned(
        &self,
        reranker: &dyn SentenceReranker,
        reading_text: &str,
        owned_surfaces: &[String],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        if self.virtual_period.is_some() {
            let scoring_reading = format!("{reading_text}。");
            let scoring_surfaces: Vec<String> =
                owned_surfaces.iter().map(|s| format!("{s}。")).collect();
            let refs: Vec<&str> = scoring_surfaces.iter().map(String::as_str).collect();
            reranker.score_candidates_with_reading(
                self.scoring_left_context,
                &scoring_reading,
                &refs,
                budget_ms,
            )
        } else {
            let refs: Vec<&str> = owned_surfaces.iter().map(String::as_str).collect();
            reranker.score_candidates_with_reading(
                self.scoring_left_context,
                reading_text,
                &refs,
                budget_ms,
            )
        }
    }

    /// Scores pre-built surface slices (`veto.rs`, `stray.rs`) via
    /// [`SentenceReranker::score_candidates_with_reading`] (`reading = ""`),
    /// preserving `PrefixKvCache` prefix coherence and shared-prefix `lm_head`
    /// skipping (`score_candidates_relative`) on context-free batches.
    #[inline]
    pub(super) fn score_surface_batch(
        &self,
        reranker: &dyn SentenceReranker,
        surfaces: &[&str],
        budget_ms: u32,
    ) -> Option<Vec<f32>> {
        reranker.score_candidates_with_reading(self.scoring_left_context, "", surfaces, budget_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDummyPrefixLm;

    impl SentenceReranker for MockDummyPrefixLm {
        fn score_candidates(&self, surfaces: &[&str], _budget_ms: u32) -> Option<Vec<f32>> {
            Some(vec![0.0; surfaces.len()])
        }

        fn label(&self) -> &str {
            "mock"
        }

        fn bos_dummy_prefix_content_chars(&self, surface: &str) -> Option<usize> {
            if surface.starts_with("体液") {
                Some(1)
            } else if surface.starts_with("退役") {
                Some(0)
            } else {
                Some(2)
            }
        }
    }

    #[test]
    fn scoring_context_unifies_dummy_prefix_neutralization_across_bos_and_trailing_ws() {
        let lm = MockDummyPrefixLm;
        let cands = ["体液だけ", "退役だけ"];

        let bos_ctx = ScoringContext::for_surfaces(None, 2, &cands, &lm);
        assert!(bos_ctx.dummy_prefix_neutralized());
        assert_eq!(bos_ctx.scoring_left_context(), Some("。"));
        assert_eq!(bos_ctx.alpha(), LM_RERANK_ALPHA);

        let ws_ctx = ScoringContext::for_surfaces(Some("このスレッドの、旧SWQoS "), 2, &cands, &lm);
        assert!(ws_ctx.dummy_prefix_neutralized());
        assert_eq!(
            ws_ctx.scoring_left_context(),
            Some("このスレッドの、旧SWQoS")
        );
        assert_eq!(ws_ctx.alpha(), LM_CTX_RERANK_ALPHA);

        let clean_ctx = ScoringContext::for_surfaces(Some("患者の"), 2, &cands, &lm);
        assert!(!clean_ctx.dummy_prefix_neutralized());
        assert_eq!(clean_ctx.scoring_left_context(), Some("患者の"));
    }
}
