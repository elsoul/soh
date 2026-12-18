use crate::dict::{IndexKind, View};
use crate::text::{classify_reading, classify_surface, to_katakana, CharClass, LONG_VOWEL_MARK};

use super::{
    Lattice, LatticeExtraWord, Node, NodeKind, MAX_ENTRY_NODES_PER_POSITION,
    MAX_EXTRA_LATTICE_WORDS, MAX_UNKNOWN_KANA_CHARS,
};

/// True when a kana slice begins with a moraic nasal, geminate, or small
/// palatal/vowel kana that cannot open an out-of-vocabulary foreign katakana word.
fn starts_with_non_initial_kana(text: &str) -> bool {
    text.chars().next().is_some_and(|c| {
        matches!(
            c,
            'ん' | 'っ' | 'ゃ' | 'ゅ' | 'ょ' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゎ'
        )
    })
}

/// True when a hiragana run looks like an out-of-vocabulary loanword or
/// foreign name (contains the long-vowel mark `ー` or a foreign-loanword small
/// kana combination such as `ふぁ`/`てぃ`/`でぃ`/`とぅ`/`うぃ`/`しぇ`/`ゔ`).
fn is_loanword_like_kana(text: &str) -> bool {
    let mut prev: Option<char> = None;
    for c in text.chars() {
        if c == LONG_VOWEL_MARK || c == 'ゔ' {
            return true;
        }
        if matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゅ') {
            if let Some(p) = prev {
                if matches!(
                    (p, c),
                    ('ふ', 'ぁ' | 'ぃ' | 'ぇ' | 'ぉ')
                        | ('う', 'ぃ' | 'ぇ' | 'ぉ')
                        | ('て' | 'で', 'ぃ' | 'ゅ')
                        | ('と' | 'ど', 'ぅ')
                        | ('し' | 'じ' | 'ち', 'ぇ')
                        | ('つ', 'ぁ' | 'ぃ' | 'ぇ' | 'ぉ')
                ) {
                    return true;
                }
            }
        }
        prev = Some(c);
    }
    false
}

fn has_exact_katakana_entry(dictionary: View<'_>, reading: &str) -> bool {
    let Some(key) = dictionary.find(IndexKind::Reading, reading) else {
        return false;
    };
    let kata = to_katakana(reading);
    let mut found = false;
    dictionary.for_each_entry(IndexKind::Reading, key, &mut |entry| {
        if !found && dictionary.entry_surface(entry) == kata {
            found = true;
        }
    });
    found
}

impl<'a> Lattice<'a> {
    pub(super) fn build_with_options(
        dictionary: View<'a>,
        text: &'a str,
        direction: IndexKind,
        extras: &[LatticeExtraWord<'_>],
        allow_lm_oov_katakana: bool,
    ) -> Lattice<'a> {
        let chars: Vec<char> = text.chars().collect();
        let count = chars.len();
        let mut offsets: Vec<usize> = text.char_indices().map(|(offset, _)| offset).collect();
        offsets.push(text.len());
        let classes = match direction {
            IndexKind::Reading => classify_reading(&chars),
            IndexKind::Surface => classify_surface(&chars),
        };
        // One past the end of the run of equal classes each position is in.
        let mut run_end = vec![count; count];
        for position in (0..count).rev() {
            let continues = classes.get(position + 1) == classes.get(position);
            let end = match (continues, run_end.get(position + 1)) {
                (true, Some(&end)) => end,
                _ => position + 1,
            };
            if let Some(slot) = run_end.get_mut(position) {
                *slot = end;
            }
        }

        let mut lattice = Lattice {
            dictionary,
            text,
            direction,
            offsets,
            extra_surfaces: Vec::new(),
            nodes: Vec::new(),
            starts: vec![Vec::new(); count + 1],
            ends: vec![Vec::new(); count + 1],
        };
        let specials = *dictionary.specials();
        let prepared_extras: Vec<(&str, usize, i32, u32)> =
            if direction == IndexKind::Reading && !extras.is_empty() {
                let mut list = Vec::new();
                for extra in extras.iter().take(MAX_EXTRA_LATTICE_WORDS) {
                    let r_chars = extra.reading.chars().count();
                    if r_chars == 0 || extra.surface.is_empty() {
                        continue;
                    }
                    let Ok(surface_idx) = u32::try_from(lattice.extra_surfaces.len()) else {
                        break;
                    };
                    lattice.extra_surfaces.push(extra.surface.to_owned());
                    list.push((extra.reading, r_chars, extra.cost, surface_idx));
                }
                list
            } else {
                Vec::new()
            };
        let unknown_kana_limit = match usize::try_from(specials.unknown_kana_max_chars) {
            Ok(0) | Err(_) => MAX_UNKNOWN_KANA_CHARS,
            Ok(limit) => limit.min(MAX_UNKNOWN_KANA_CHARS),
        };
        let mut matches: Vec<(usize, u32)> = Vec::new();
        for start in 0..count {
            let tail = lattice
                .offsets
                .get(start)
                .and_then(|&offset| text.get(offset..))
                .unwrap_or("");
            matches.clear();
            dictionary.walk_prefixes(direction, tail, &mut |len, key| matches.push((len, key)));
            let mut taken = 0usize;
            for &(len, key) in &matches {
                dictionary.for_each_entry(direction, key, &mut |entry| {
                    if taken >= MAX_ENTRY_NODES_PER_POSITION {
                        return;
                    }
                    if let Some(class) = dictionary.entry_class(entry) {
                        taken += 1;
                        lattice.push(Node {
                            start,
                            end: start + len,
                            left: class.left,
                            right: class.right,
                            cost: class.cost,
                            kind: NodeKind::Entry(entry),
                        });
                    }
                });
            }
            for &(reading, r_chars, cost, surface_idx) in &prepared_extras {
                if start + r_chars <= count && tail.starts_with(reading) {
                    lattice.push(Node {
                        start,
                        end: start + r_chars,
                        left: specials.unknown_kana.left,
                        right: specials.unknown_kana.right,
                        cost,
                        kind: NodeKind::Personal(surface_idx),
                    });
                }
            }

            let run = run_end.get(start).map_or(1, |&end| end - start);
            let made_up = |len: usize, class: crate::dict::WordClass, kind: NodeKind| Node {
                start,
                end: start + len,
                left: class.left,
                right: class.right,
                cost: class.cost,
                kind,
            };
            match classes.get(start) {
                Some(CharClass::Kana) => {
                    for len in 1..=run.min(unknown_kana_limit) {
                        let mut node = made_up(len, specials.unknown_kana, NodeKind::UnknownKana);
                        let per_char = specials
                            .unknown_kana_per_char
                            .saturating_mul(i32::try_from(len).unwrap_or(i32::MAX));
                        node.cost = node.cost.saturating_add(per_char);
                        lattice.push(node);

                        if direction == IndexKind::Reading && len >= 2 {
                            let slice = lattice
                                .offsets
                                .get(start)
                                .zip(lattice.offsets.get(start + len))
                                .and_then(|(&from, &to)| text.get(from..to))
                                .unwrap_or("");
                            if is_loanword_like_kana(slice) {
                                let mut kata =
                                    made_up(len, specials.unknown_kana, NodeKind::UnknownKatakana);
                                // Mild preference over raw hiragana for OOV loanwords
                                // (`はーぞぐ` -> `ハーゾグ`) while keeping hiragana
                                // immediately adjacent for LM disambiguation.
                                kata.cost = kata.cost.saturating_add(per_char).saturating_sub(100);
                                lattice.push(kata);
                            } else if allow_lm_oov_katakana
                                && (3..=10).contains(&len)
                                && !starts_with_non_initial_kana(slice)
                                && !has_exact_katakana_entry(dictionary, slice)
                            {
                                let mut kata =
                                    made_up(len, specials.unknown_kana, NodeKind::UnknownKatakana);
                                // Strictly costlier than `UnknownKana` (+700) so `B0+P`
                                // without an LM is 100% invariant, while letting Stage-4
                                // `Soh-LM` convert `ー`-less OOV foreign names
                                // (`とるぐねす` -> `トルグネス`) when strongly preferred.
                                kata.cost = kata.cost.saturating_add(per_char).saturating_add(700);
                                lattice.push(kata);
                            }
                        }
                    }
                    if direction == IndexKind::Reading && run > unknown_kana_limit {
                        for len in (unknown_kana_limit + 1)..=run.min(MAX_UNKNOWN_KANA_CHARS) {
                            let slice = lattice
                                .offsets
                                .get(start)
                                .zip(lattice.offsets.get(start + len))
                                .and_then(|(&from, &to)| text.get(from..to))
                                .unwrap_or("");
                            let per_char = specials
                                .unknown_kana_per_char
                                .saturating_mul(i32::try_from(len).unwrap_or(i32::MAX));
                            if is_loanword_like_kana(slice) {
                                let mut kata =
                                    made_up(len, specials.unknown_kana, NodeKind::UnknownKatakana);
                                kata.cost = kata.cost.saturating_add(per_char).saturating_sub(100);
                                lattice.push(kata);
                            } else if allow_lm_oov_katakana
                                && len <= 10
                                && !starts_with_non_initial_kana(slice)
                                && !has_exact_katakana_entry(dictionary, slice)
                            {
                                let mut kata =
                                    made_up(len, specials.unknown_kana, NodeKind::UnknownKatakana);
                                kata.cost = kata.cost.saturating_add(per_char).saturating_add(700);
                                lattice.push(kata);
                            }
                        }
                    }
                }
                Some(CharClass::Digit) => {
                    lattice.push(made_up(run, specials.number, NodeKind::Number));
                }
                Some(CharClass::Literal) => {
                    lattice.push(made_up(run, specials.literal, NodeKind::Literal));
                }
                Some(CharClass::Symbol) => {
                    lattice.push(made_up(1, specials.symbol, NodeKind::Symbol));
                }
                // Must be covered by a dictionary surface.
                Some(CharClass::Opaque) | None => {}
            }
        }
        lattice
    }
}
