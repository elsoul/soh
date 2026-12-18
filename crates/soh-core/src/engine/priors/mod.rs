//! Bayesian reading-conditioned heteronym priors, post-quantity approximator
//! licensing, subword-boundary log-odds calibration, and `TaperRefPath`.

mod cache;
mod counter;
mod heteronym;

#[allow(unused_imports)]
pub(in crate::engine) use super::taper::*;
pub(in crate::engine) use cache::*;
pub(in crate::engine) use counter::{follows_ordinal_dai, is_licensed_post_quantity_approximator};
pub(in crate::engine) use heteronym::word_heteronym_log_reading_prior;

use crate::candidate::{SentencePath, Word};
use crate::dict::ranking::{POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL};
use crate::dict::{IndexKind, View, WordClass};
use crate::text::has_cjk_ideograph;

use self::heteronym::word_heteronym_log_reading_prior_in_slot;
use crate::engine::taper::replaces_exact_base_word_span;

pub(in crate::engine) const MOZC_COST_SCALE: f64 = 500.0;
pub(in crate::engine) const LM_HETERONYM_PRIOR_GAMMA: f64 = 0.5;
pub(in crate::engine) type ReadingSpan = (usize, usize);

pub(in crate::engine) fn surface_heteronym_log_reading_prior(
    view: View<'_>,
    reading: &str,
    surface: &str,
    left_ctx: Option<u16>,
    right_ctx: Option<u16>,
) -> f64 {
    let Some(key) = (surface != reading && has_cjk_ideograph(surface))
        .then(|| view.find(IndexKind::Reading, reading))
        .flatten()
    else {
        return 0.0;
    };
    let mut best: Option<(i64, WordClass)> = None;
    view.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if let Some(c) = view
            .entry_class(entry)
            .filter(|_| view.entry_surface(entry) == surface)
        {
            let lc = left_ctx.map_or(0, |l| i64::from(view.connection(l, c.left)));
            let rc = right_ctx.map_or(0, |r| i64::from(view.connection(c.right, r)));
            let total = lc.saturating_add(i64::from(c.cost)).saturating_add(rc);
            if best.is_none_or(|(pt, _)| total < pt) {
                best = Some((total, c));
            }
        }
    });
    let Some((_, c)) = best else { return 0.0 };
    let (bos_r, slot_l) = (
        view.specials().bos_right,
        left_ctx.unwrap_or(view.specials().bos_right),
    );
    let w = Word {
        reading: reading.to_owned(),
        surface: surface.to_owned(),
        left: c.left,
        right: c.right,
        cost: c.cost,
        from_dictionary: true,
    };
    word_heteronym_log_reading_prior_in_slot(view, &w, slot_l, slot_l == bos_r, true, false)
}

pub(in crate::engine) fn is_auxiliary_kanji_inflation(
    base_reading_slice: &str,
    base_surf: &str,
    cand_surf: &str,
) -> bool {
    base_reading_slice == base_surf
        && matches!(
            (base_surf, cand_surf),
            ("ある", "有る")
                | ("あった", "有った")
                | ("あって", "有って")
                | ("いる", "居る")
                | ("いた", "居た")
                | ("いて", "居て")
                | ("こと", "事")
                | ("もの", "物")
                | ("ため", "為")
                | ("うち", "内")
                | ("もらう", "貰う")
                | ("もらって", "貰って")
                | ("できる", "出来る")
                | ("できた", "出来た")
                | ("ない", "無い")
                | ("などなど", "等など")
                | ("の", "之" | "ノ")
        )
}

pub(in crate::engine) fn is_interior_attached_grammatical_particle(
    view: View<'_>,
    words: &[Word],
    k: usize,
) -> bool {
    if k == 0 || k + 1 >= words.len() {
        return false;
    }
    let (w, prev) = (&words[k], &words[k - 1]);
    let is_p = (w.reading.chars().count() == 1 && "はがをにへでとものやか".contains(&w.reading))
        || matches!(w.reading.as_str(), "から" | "まで" | "より");
    w.from_dictionary
        && w.surface == w.reading
        && is_p
        && !matches!(
            prev.surface.as_str(),
            "の" | "な" | "この" | "その" | "あの" | "どの" | "わが" | "我が"
        )
        && view.ranking().is_some_and(|r| {
            matches!(
                r.pos_class(w.left),
                POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL
            )
        })
}

pub(in crate::engine) fn corrupts_interior_particle_to_content_word(
    view: View<'_>,
    base: &SentencePath,
    cand: &SentencePath,
) -> bool {
    base.words.len() >= 3
        && replaces_exact_base_word_span(base, cand, |k, bw, cw| {
            cw.surface != bw.surface
                && is_interior_attached_grammatical_particle(view, &base.words, k)
        })
}
