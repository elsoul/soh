//! Attached grammatical particle/copula tail stripping and nominal stem guards for `M4` pairs.

/// Grammatical case/topic/postpositional particles, compound particle chains,
/// and copula endings across which a learned `>= 2`-mora `M4` pair stem
/// generalizes under the identical `prev_surface`. Ordered longest-first so
/// `strip_pair_grammatical_tail` strips compound tails in one pass without
/// generating ungrammatical Cartesian 2-particle combinations (`*かを`, `*がを`, `*だに`).
const ATTACHED_GRAMMATICAL_TAILS: &[&str] = &[
    "でしたか",
    "だったか",
    "からは",
    "からも",
    "からの",
    "までは",
    "までも",
    "までの",
    "よりは",
    "よりも",
    "でした",
    "だった",
    "ですか",
    "です",
    "から",
    "まで",
    "より",
    "では",
    "でも",
    "での",
    "には",
    "にも",
    "へは",
    "へも",
    "への",
    "とは",
    "とも",
    "との",
    "だ",
    "が",
    "は",
    "を",
    "の",
    "に",
    "へ",
    "で",
    "と",
    "も",
    "や",
    "か",
];

pub(crate) fn strip_pair_grammatical_tail<'a>(
    reading: &'a str,
    surface: &'a str,
) -> (&'a str, &'a str, &'a str) {
    strip_pair_grammatical_tail_in(None, reading, surface)
}

fn has_nominal_base_entry(v: crate::dict::View<'_>, reading: &str, surface: &str) -> bool {
    let Some(r_key) = v.find(crate::dict::IndexKind::Reading, reading) else {
        return false;
    };
    let ranking = v.ranking();
    let mut found = false;
    v.for_each_entry(crate::dict::IndexKind::Reading, r_key, &mut |eid| {
        if !found
            && v.entry_surface(eid) == surface
            && v.entry_class(eid).is_some_and(|c| {
                ranking
                    .as_ref()
                    .is_none_or(|rk| rk.pos_class(c.left) == crate::dict::ranking::POS_NOMINAL)
            })
        {
            found = true;
        }
    });
    found
}

fn in_vocab(v: crate::dict::View<'_>, reading: &str, surface: &str) -> bool {
    crate::context::has_base_entry(v, reading, surface)
        || crate::ranking::is_decomposable_in_dictionary(v, surface, reading)
}

fn slices_trailing_base_entry(
    v: crate::dict::View<'_>,
    reading: &str,
    surface: &str,
    tail_bytes: usize,
) -> bool {
    for (ri, _) in reading.char_indices() {
        let r_word = &reading[ri..];
        if r_word.len() <= tail_bytes {
            break;
        }
        for (si, _) in surface.char_indices() {
            let s_word = &surface[si..];
            if s_word != r_word
                && crate::context::has_base_entry(v, r_word, s_word)
                && ((ri == 0 && si == 0)
                    || (ri > 0 && si > 0 && in_vocab(v, &reading[..ri], &surface[..si])))
            {
                return true;
            }
        }
    }
    false
}

fn ends_with_nominal_word(v: crate::dict::View<'_>, r_pre: &str, s_pre: &str) -> bool {
    for (ri, _) in r_pre.char_indices() {
        let r_word = &r_pre[ri..];
        if r_word.chars().count() < 2 {
            break;
        }
        for (si, _) in s_pre.char_indices() {
            let s_word = &s_pre[si..];
            if s_word.chars().count() >= 2
                && has_nominal_base_entry(v, r_word, s_word)
                && ((ri == 0 && si == 0)
                    || (ri > 0 && si > 0 && in_vocab(v, &r_pre[..ri], &s_pre[..si])))
            {
                return true;
            }
        }
    }
    false
}

pub(crate) fn strip_pair_grammatical_tail_in<'a>(
    view: Option<crate::dict::View<'_>>,
    reading: &'a str,
    surface: &'a str,
) -> (&'a str, &'a str, &'a str) {
    if let Some(v) = view {
        if crate::context::has_base_entry(v, reading, surface) {
            return (reading, surface, "");
        }
    }
    let full_in_dict =
        view.map(|v| crate::ranking::is_decomposable_in_dictionary(v, surface, reading));
    for &tail in ATTACHED_GRAMMATICAL_TAILS {
        if let (Some(r_pre), Some(s_pre)) = (reading.strip_suffix(tail), surface.strip_suffix(tail))
        {
            if r_pre.chars().count() < 2 || s_pre == r_pre {
                continue;
            }
            if let (Some(v), Some(in_dict)) = (view, full_in_dict) {
                let ends_hira = s_pre
                    .chars()
                    .next_back()
                    .is_some_and(crate::text::is_hiragana);
                let ok = if in_dict {
                    !slices_trailing_base_entry(v, reading, surface, tail.len())
                        && (has_nominal_base_entry(v, r_pre, s_pre)
                            || (!ends_hira
                                && s_pre.chars().count() >= 2
                                && crate::ranking::is_decomposable_in_dictionary(v, s_pre, r_pre))
                            || (ends_hira && ends_with_nominal_word(v, r_pre, s_pre)))
                } else {
                    !ends_hira && s_pre.chars().count() >= 2 && tail != "か"
                };
                if !ok {
                    continue;
                }
            }
            return (r_pre, s_pre, &reading[r_pre.len()..]);
        }
    }
    (reading, surface, "")
}

pub(super) fn split_reading_grammatical_tails(seg_reading: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::with_capacity(4);
    out.push((seg_reading, ""));
    for &tail in ATTACHED_GRAMMATICAL_TAILS {
        if let Some(r_pre) = seg_reading.strip_suffix(tail) {
            if r_pre.chars().count() >= 2 {
                out.push((r_pre, &seg_reading[r_pre.len()..]));
            }
        }
    }
    out
}
