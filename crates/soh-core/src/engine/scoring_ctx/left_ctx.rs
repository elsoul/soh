//! Left-context normalization, weak-filler `alpha` calibration, SentencePiece
//! dummy-prefix (`"▁"`) subword-hijack detection, and clause-final virtual-period
//! (`"。"`) / short-particle `<eos>` boundary helpers.

use crate::candidate::{SentencePath, SentenceReranker, Word};
use crate::dict::{IndexKind, View};
use crate::text::{has_cjk_ideograph, is_hiragana_or_prolonged, is_kanji, is_katakana};

use crate::engine::{LM_CTX_RERANK_ALPHA, LM_RERANK_ALPHA};

/// Conservative LM interpolation weight (`alpha`) for single-segment (`1`-bunsetsu)
/// conversions whose entire `left_context` is an unanchored pure-hiragana discourse
/// filler/hedge (zero kanji/katakana/alphanumerics and no trailing case/adnominal
/// bridge particle, e.g. `"ちょ、なんか"`, `"なんか"`, `"あの、なんか"`).
pub(in crate::engine) const LM_WEAK_FILLER_SINGLE_SEG_ALPHA: f64 = 200.0;

/// Minimum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// clause-final kanji noun (e.g. `使用` +1,791, `仕様` +1,393, `思想` +1,918,
/// `以降` +2,398) that strongly dislikes terminating a Japanese sentence before
/// `。` despite Mozc's query-biased cheap `EOS` transition (`300`).
pub(in crate::engine) const UNPUNCTUATED_NOUN_PERIOD_GAP_MIN: i64 = 1_300;

/// Maximum `conn(r, 。) - conn(r, EOS)` connection-cost gap identifying a
/// finite hiragana predicate/auxiliary ending (`ます` -108, `です` +30, `た` +437,
/// `う` in `しよう`/`行こう` +589, `ない` +839, `そう` +907) that cleanly terminates
/// a Japanese clause while excluding incomplete particles (`に` +2,648, `は` +3,379).
pub(in crate::engine) const UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX: i64 = 1_000;

pub(in crate::engine) fn is_sentence_closing_punct(ch: char) -> bool {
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
pub(in crate::engine) fn is_weak_kana_filler_only_context(ctx: &str) -> bool {
    let trimmed = ctx.trim();
    if trimmed.is_empty() || !trimmed.chars().any(is_hiragana_or_prolonged) {
        return false;
    }
    if has_cjk_ideograph(trimmed)
        || trimmed.chars().any(|c| {
            is_katakana(c)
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
pub(in crate::engine) fn effective_lm_alpha(
    left_context: Option<&str>,
    base_segments: usize,
) -> f64 {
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
pub(in crate::engine) fn is_leading_kanji_heteronym_mismatch(view: View<'_>, w0: &Word) -> bool {
    let mut chars = w0.surface.chars();
    let Some(c1) = chars.next() else {
        return false;
    };
    let Some(c2) = chars.next() else {
        return false;
    };
    if !is_kanji(c1) || !is_kanji(c2) {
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
pub(in crate::engine) fn has_bos_subword_dummy_prefix_hijack<'a>(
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
        if piece_chars >= 2 && head.chars().take(2).all(is_kanji) {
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
pub(in crate::engine) fn needs_dummy_prefix_hijack_check(left_context: Option<&str>) -> bool {
    match left_context {
        None => true,
        Some(c) => c.trim().is_empty() || c.ends_with(char::is_whitespace),
    }
}

/// Resolves the effective LM left context when dummy-prefix subword hijack is active.
#[inline]
pub(in crate::engine) fn resolve_dummy_prefix_left_context(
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
pub(in crate::engine) fn effective_scoring_left_context<'a>(
    left_context: Option<&'a str>,
    surfaces: &[&str],
    reranker: &dyn SentenceReranker,
) -> Option<&'a str> {
    if !needs_dummy_prefix_hijack_check(left_context) {
        return left_context;
    }
    let items = surfaces.iter().map(|&s| {
        let two_kanji = s.chars().take(2).filter(|&c| is_kanji(c)).count() == 2;
        (s, two_kanji)
    });
    let hijack = has_bos_subword_dummy_prefix_hijack(items, reranker);
    resolve_dummy_prefix_left_context(left_context, hijack)
}

/// Looks up the dictionary's lowest-cost left-context ID for `。`.
pub(in crate::engine) fn lookup_period_left_id(view: View<'_>) -> Option<u16> {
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

pub(in crate::engine) fn period_vs_eos_gap(view: View<'_>, right: u16, period_left: u16) -> i64 {
    let eos_left = view.specials().eos_left;
    i64::from(view.connection(right, period_left)) - i64::from(view.connection(right, eos_left))
}

/// Returns the dictionary's left-context ID for `。` when an unpunctuated
/// multi-word conversion pits a base-rank-1 non-final kanji noun (`gap >= 1_300`)
/// against a competing finite hiragana predicate/auxiliary (`gap <= 1_000`).
pub(in crate::engine) fn unpunctuated_clause_final_period_id(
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
    if !base_last.surface.chars().any(is_kanji) {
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
            && last.surface.chars().all(is_hiragana_or_prolonged)
            && period_vs_eos_gap(view, last.right, period_left)
                <= UNPUNCTUATED_PREDICATE_PERIOD_GAP_MAX
    });

    has_competing_predicate.then_some(period_left)
}

/// Returns `(period_left, base_gap)` when `base_path` (`P_0`) is a short
/// (`<= 3`-mora), 1-segment `[stem + case/topic/conjunctive particle]` bunsetsu
/// (`base_gap >= 2_000`) so candidates that absorb the trailing particle into a
/// bare noun (`けも`: `毛+も` vs `ケモ`) restore the continuous `<eos>` boundary
/// energy differential `base_gap - cand_gap`.
pub(in crate::engine) fn short_particle_bunsetsu_eos_gap(
    view: View<'_>,
    base_path: &SentencePath,
) -> Option<(u16, i64)> {
    if base_path.segments.len() != 1 || base_path.words.len() < 2 {
        return None;
    }
    let total_chars: usize = base_path
        .words
        .iter()
        .map(|w| w.reading.chars().count())
        .sum();
    if total_chars > 3 {
        return None;
    }
    let base_last = base_path.words.last()?;
    if !base_last.from_dictionary || base_last.surface != base_last.reading {
        return None;
    }
    let ranking = view.ranking()?;
    if !matches!(
        ranking.pos_class(base_last.right),
        crate::dict::ranking::POS_PART_CASE_TOPIC | crate::dict::ranking::POS_PART_CONJ
    ) {
        return None;
    }
    let period_left = lookup_period_left_id(view)?;
    let base_gap = period_vs_eos_gap(view, base_last.right, period_left);
    (base_gap >= 2_000).then_some((period_left, base_gap))
}
