//! Surface-lattice dictionary word segmentation, OOV kanji compound reading
//! derivation, and Sino-Japanese (`音読み`) sibling compound reading synthesis.

use std::collections::HashSet;

use crate::dict::{IndexKind, View};
use crate::generate::MAX_READING_CHARS;
use crate::lattice::{Lattice, NodeKind};
use crate::text::{has_hiragana, is_cjk_ideograph, is_hiragana};

use super::super::{has_base_entry, EphemeralEntry, MAX_EPHEMERAL_ENTRIES};

/// Segments `chunk` into known dictionary surfaces using the surface lattice,
/// falling back to greedy longest-prefix surface matching if an OOV ideograph
/// breaks the full-clause Viterbi path.
pub(super) fn extract_known_words(view: View<'_>, chunk: &str, out: &mut Vec<String>) {
    let specials = *view.specials();
    let lattice = Lattice::build(view, chunk, IndexKind::Surface);
    let forward = lattice.forward(Some(specials.bos_right));
    if let Some(path) = lattice.best_path(&forward, Some(specials.eos_left)) {
        for &index in &path {
            if let Some(node) = lattice.node(index) {
                if matches!(node.kind, NodeKind::Entry(_)) {
                    let surf = lattice.covered(node);
                    if !surf.is_empty() {
                        out.push(surf.to_owned());
                    }
                }
            }
        }
        return;
    }

    let mut offset = 0usize;
    while offset < chunk.len() {
        let tail = &chunk[offset..];
        let mut best_bytes = 0usize;
        view.walk_prefixes(IndexKind::Surface, tail, &mut |_chars, key| {
            let key_len = view.key(IndexKind::Surface, key).len();
            if key_len > best_bytes {
                best_bytes = key_len;
            }
        });
        if best_bytes > 0 {
            if let Some(matched) = tail.get(..best_bytes) {
                out.push(matched.to_owned());
                offset += best_bytes;
                continue;
            }
        }
        offset += tail.chars().next().map_or(1, char::len_utf8);
    }
}

fn is_valid_oov_reading(view: View<'_>, reading: &str, surface: &str) -> bool {
    has_hiragana(reading)
        && reading.chars().count() <= MAX_READING_CHARS
        && !has_base_entry(view, reading, surface)
}

/// Derives `(primary_ephemeral_reading, secondary_derived_oov_readings)` for an
/// out-of-dictionary kanji run via surface-lattice `next_best`.
pub(super) fn derive_kanji_oov_readings(
    view: View<'_>,
    run: &str,
) -> Option<(String, Vec<String>)> {
    if view.find(IndexKind::Surface, run).is_some() {
        return None;
    }
    let mut readings = derive_top_readings(view, run, 3, 2_400).into_iter();
    let primary = readings.next()?;
    if !is_valid_oov_reading(view, &primary, run) {
        return None;
    }
    let alts = readings
        .filter(|alt| is_valid_oov_reading(view, alt, run))
        .collect();
    Some((primary, alts))
}

/// Populates `derived_oov` with Stage-4-only Sino-Japanese readings synthesized
/// from sibling 2-kanji compounds across `terms` and `subterms`.
pub(super) fn append_sibling_derived_oov(
    view: View<'_>,
    terms: &[String],
    subterms: &[String],
    derived_oov: &mut Vec<EphemeralEntry>,
    derived_oov_set: &mut HashSet<(String, String)>,
) {
    for term_w in terms.iter().chain(subterms.iter()) {
        if derived_oov.len() >= MAX_EPHEMERAL_ENTRIES {
            break;
        }
        for r in derive_sibling_compound_readings(view, term_w) {
            if derived_oov.len() >= MAX_EPHEMERAL_ENTRIES {
                break;
            }
            if !has_base_entry(view, &r, term_w)
                && derived_oov_set.insert((r.clone(), term_w.clone()))
            {
                derived_oov.push(EphemeralEntry {
                    reading: r,
                    surface: term_w.clone(),
                });
            }
        }
    }
}

pub(super) fn derive_top_readings(
    view: View<'_>,
    text: &str,
    max_k: usize,
    margin: i64,
) -> Vec<String> {
    let specials = *view.specials();
    let lattice = Lattice::build(view, text, IndexKind::Surface);
    let forward = lattice.forward(Some(specials.bos_right));
    let mut out: Vec<String> = Vec::new();
    let mut visited = 0usize;
    lattice.next_best(
        &forward,
        Some(specials.eos_left),
        Some(margin),
        &mut |_c, path| {
            visited += 1;
            let mut reading = String::new();
            for node in path.iter().filter_map(|&index| lattice.node(index)) {
                lattice.write_output(node, &mut reading);
            }
            if !reading.is_empty() && !out.iter().any(|r| r == &reading) {
                out.push(reading);
            }
            out.len() < max_k && visited < 16
        },
    );
    out
}

/// Derives Sino-Japanese readings for a 2-kanji compound `[c0, c1]` when `c0`
/// has an on-yomi attested only inside sibling 2-kanji dictionary compounds
/// `[c0, d]` (e.g. `"閏年"` -> `"じゅんねん"` from `"閏月[じゅんげつ]"` + `"年[ねん]"`).
pub(super) fn derive_sibling_compound_readings(view: View<'_>, word: &str) -> Vec<String> {
    let k_chars: Vec<(usize, char)> = word.char_indices().collect();
    if k_chars.len() != 2 || !k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch)) {
        return Vec::new();
    }
    let (c0_s, c1_s) = (&word[..k_chars[1].0], &word[k_chars[1].0..]);
    let (Some(k0), Some(k1)) = (
        view.find(IndexKind::Surface, c0_s),
        view.find(IndexKind::Surface, c1_s),
    ) else {
        return Vec::new();
    };
    let mut standalone_r0: Vec<String> = Vec::new();
    view.for_each_entry(IndexKind::Surface, k0, &mut |e0| {
        let r = view.entry_reading(e0);
        if !r.is_empty() && !standalone_r0.iter().any(|x| x == r) {
            standalone_r0.push(r.to_owned());
        }
    });
    let mut r1_scored: Vec<(i32, String)> = Vec::new();
    view.for_each_entry(IndexKind::Surface, k1, &mut |e1| {
        let r = view.entry_reading(e1);
        if (1..=3).contains(&r.chars().count()) && r.chars().all(is_hiragana) {
            let c = view.entry_class(e1).map_or(10_000, |cls| cls.cost);
            if let Some(existing) = r1_scored.iter_mut().find(|(_, er)| er == r) {
                existing.0 = existing.0.min(c);
            } else {
                r1_scored.push((c, r.to_owned()));
            }
        }
    });
    if r1_scored.is_empty() {
        return Vec::new();
    }
    r1_scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let min_r1_cost = r1_scored[0].0;
    let total_keys = view.key_count(IndexKind::Surface);
    let mut sibling_r0: Vec<String> = Vec::new();
    for k in k0.saturating_add(1)..k0.saturating_add(64).min(total_keys) {
        let sk = view.key(IndexKind::Surface, k);
        if !sk.starts_with(c0_s) {
            break;
        }
        let d_s = &sk[c0_s.len()..];
        if d_s.chars().count() != 1 || !d_s.chars().all(is_cjk_ideograph) {
            continue;
        }
        let Some(kd) = view.find(IndexKind::Surface, d_s) else {
            continue;
        };
        let mut rds: Vec<String> = Vec::new();
        view.for_each_entry(IndexKind::Surface, kd, &mut |ed| {
            let rd = view.entry_reading(ed);
            if (1..=3).contains(&rd.chars().count())
                && rd.chars().all(is_hiragana)
                && !rds.iter().any(|x| x == rd)
            {
                rds.push(rd.to_owned());
            }
        });
        if rds.is_empty() {
            continue;
        }
        view.for_each_entry(IndexKind::Surface, k, &mut |esk| {
            let r_sk = view.entry_reading(esk);
            for rd in &rds {
                if let Some(pref) = r_sk.strip_suffix(rd.as_str()) {
                    if (1..=3).contains(&pref.chars().count())
                        && pref.chars().all(is_hiragana)
                        && !standalone_r0.iter().any(|x| x == pref)
                        && !sibling_r0.iter().any(|x| x == pref)
                    {
                        sibling_r0.push(pref.to_owned());
                    }
                }
            }
        });
        if sibling_r0.len() >= 4 {
            break;
        }
    }
    let mut out = Vec::new();
    for r0 in &sibling_r0 {
        for &(r1_cost, ref r1) in &r1_scored {
            let full = format!("{r0}{r1}");
            let sino_suffix_ok =
                looks_like_sino_on_yomi(r1) && r1_cost <= min_r1_cost.saturating_add(1_200);
            if (2..=6).contains(&full.chars().count())
                && !out.iter().any(|x| x == &full)
                && (view.find(IndexKind::Reading, &full).is_some() || sino_suffix_ok)
            {
                out.push(full);
                if out.len() >= 12 {
                    return out;
                }
            }
        }
    }
    out
}

/// True when `r` has canonical 1–2 mora Sino-Japanese (`音読み`) phonological
/// shape, rejecting native `訓読み` stems such as `"とし"` and `"つき"`.
pub(in crate::context) fn looks_like_sino_on_yomi(r: &str) -> bool {
    if r.is_empty() || !r.chars().all(is_hiragana) {
        return false;
    }
    let moras = r
        .chars()
        .filter(|c| !matches!(c, 'ゃ' | 'ゅ' | 'ょ' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'))
        .count();
    match moras {
        1 => true,
        2 => match r.chars().last() {
            Some('ん' | 'う' | 'い' | 'つ' | 'ち' | 'く') => true,
            Some('き') => r.chars().next().is_some_and(|first| {
                "いきぎしじちぢにひびぴみりえけげせぜてでねへべぺめれ".contains(first)
            }),
            _ => false,
        },
        _ => false,
    }
}
