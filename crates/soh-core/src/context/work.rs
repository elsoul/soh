//! Session work-context extraction, subterm/stem mining, and ephemeral OOV reading derivation.

use std::collections::HashSet;

use crate::dict::{IndexKind, View};
use crate::generate::MAX_READING_CHARS;
use crate::lattice::{Lattice, NodeKind};
use crate::text::{
    has_hiragana, is_hiragana, is_japanese_symbol, is_katakana, to_hiragana, LONG_VOWEL_MARK,
};

use super::{
    extract_kanji_stem, extract_lm_left_context, has_base_entry, is_cjk_ideograph, is_content_term,
    trailing_suffix, EphemeralEntry, MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS, MAX_CONTEXT_CHUNK_CHARS,
    MAX_CONTEXT_TERMS, MAX_EPHEMERAL_ENTRIES, MAX_KANJI_COMPOUND_CHARS, MAX_KATAKANA_RUN_CHARS,
    MIN_KANJI_COMPOUND_CHARS, MIN_KATAKANA_RUN_CHARS,
};

/// Extracted, deduplicated, bounded work context owned by one [`crate::Session`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkContext {
    pub(super) scope_id: Option<u64>,
    /// Distinct content words (closest to the caret first), capped at
    /// [`MAX_CONTEXT_TERMS`].
    pub(super) terms: Vec<String>,
    /// Distinct 2-kanji dictionary prefix/suffix sub-compounds extracted from
    /// 3–4-kanji pure-kanji `terms` (e.g. `"恒星"` from `"恒星時"`), used strictly
    /// for Stage-4 LM shortlist recall (`matching_context_terms`) without
    /// granting passive Stage-5/7 `B2` overrides.
    pub(super) subterms: Vec<String>,
    /// Distinct leading-kanji verb/adjective stems from `[kanji+][hiragana+]`
    /// content words (closest to the caret first), capped at
    /// [`MAX_CONTEXT_TERMS`].
    pub(super) stems: Vec<String>,
    /// Distinct out-of-base-dictionary terms with derivable readings (closest
    /// to the caret first), capped at [`MAX_EPHEMERAL_ENTRIES`].
    pub(super) ephemeral: Vec<EphemeralEntry>,
    /// Stage-4-only Sino-Japanese readings derived from sibling 2-kanji
    /// compounds for 2-kanji `terms` whose constituent kanji lacks a standalone
    /// on-yomi entry (e.g. `"閏年"` -> `"じゅんねん"` from `"閏月[じゅんげつ]"` + `"年[ねん]"`).
    pub(super) derived_oov: Vec<EphemeralEntry>,
    /// Immediate preceding-paragraph text right up to the cursor (bounded to
    /// [`MAX_LM_LEFT_CONTEXT_CHARS`], never crossing paragraph breaks) used to
    /// condition local LM reranking (B3-Ctx).
    pub(super) lm_left_context: String,
}

impl WorkContext {
    pub(crate) fn clear(&mut self) {
        self.scope_id = None;
        self.terms.clear();
        self.subterms.clear();
        self.stems.clear();
        self.ephemeral.clear();
        self.derived_oov.clear();
        self.lm_left_context.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.terms.is_empty()
            && self.subterms.is_empty()
            && self.stems.is_empty()
            && self.ephemeral.is_empty()
            && self.derived_oov.is_empty()
            && self.lm_left_context.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn lm_left_context(&self) -> Option<&str> {
        (!self.lm_left_context.is_empty()).then_some(self.lm_left_context.as_str())
    }

    #[cfg(test)]
    pub(crate) fn scope_id(&self) -> Option<u64> {
        self.scope_id
    }

    /// Extracts bounded content terms, verb/adjective stems, ephemeral
    /// vocabulary entries, and immediate preceding-paragraph LM left context
    /// from a UTF-8 work-context snapshot.
    ///
    /// Empty text yields an empty context. Overlong text is truncated to a
    /// bounded trailing suffix (closest to the caret) on UTF-8 scalar
    /// boundaries. Duplicate occurrences in the same snapshot count once.
    pub(crate) fn extract(view: View<'_>, scope_id: u64, text: &str) -> WorkContext {
        if text.is_empty() {
            return WorkContext::default();
        }
        let suffix = trailing_suffix(text, MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS);
        let lm_left_context = extract_lm_left_context(suffix);
        let chunks = split_chunks(suffix);
        if chunks.is_empty() && lm_left_context.is_empty() {
            return WorkContext::default();
        }

        let mut terms: Vec<String> = Vec::new();
        let mut term_set: HashSet<String> = HashSet::new();
        let mut subterms: Vec<String> = Vec::new();
        let mut subterm_set: HashSet<String> = HashSet::new();
        let mut stems: Vec<String> = Vec::new();
        let mut stem_set: HashSet<String> = HashSet::new();
        let mut ephemeral: Vec<EphemeralEntry> = Vec::new();
        let mut ephemeral_set: HashSet<(String, String)> = HashSet::new();
        let mut derived_oov: Vec<EphemeralEntry> = Vec::new();
        let mut derived_oov_set: HashSet<(String, String)> = HashSet::new();

        fn push_bounded(
            list: &mut Vec<String>,
            seen: &mut HashSet<String>,
            cap: usize,
            value: &str,
        ) {
            if list.len() < cap && !seen.contains(value) {
                let owned = value.to_owned();
                seen.insert(owned.clone());
                list.push(owned);
            }
        }

        // Process chunks from the end (closest to the caret) so any cap keeps
        // the most local context terms and ephemeral words.
        for chunk in chunks.into_iter().rev() {
            // Collect maximal katakana runs and short OOV kanji compounds first so
            // surface-lattice segmentation of unbroken OOV katakana compounds
            // (`"ニンジャエントランス"` -> `"ニンジャ" + "エントランス"`) never injects
            // internal katakana sub-fragments as standalone passive `B2` terms.
            let mut runs: Vec<(RunKind, &str)> = Vec::new();
            collect_ephemeral_runs(chunk, &mut runs);

            let mut extracted_words: Vec<String> = Vec::new();
            extract_known_words(view, chunk, &mut extracted_words);
            for word in extracted_words.into_iter().rev() {
                let is_shredded_katakana_subrun = word.chars().all(is_katakana_continuation)
                    && !runs
                        .iter()
                        .any(|&(k, r)| k == RunKind::Katakana && r == word);
                if is_content_term(&word) && !is_shredded_katakana_subrun {
                    push_bounded(&mut terms, &mut term_set, MAX_CONTEXT_TERMS, &word);
                    // Extract 2-kanji dictionary prefix/suffix sub-compounds from
                    // 3–6-kanji pure-kanji words (e.g. `"恒星時"` -> `"恒星"`,
                    // `"太陽系外惑星"` -> `"太陽"`, `"惑星"`) for symmetric Stage-4 LM
                    // shortlist anchoring (`"恒星日"`).
                    let k_chars: Vec<(usize, char)> = word.char_indices().collect();
                    if (3..=6).contains(&k_chars.len())
                        && k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch))
                    {
                        let p2_end = k_chars[2].0;
                        let prefix2 = &word[..p2_end];
                        if !term_set.contains(prefix2)
                            && view.find(IndexKind::Surface, prefix2).is_some()
                        {
                            push_bounded(
                                &mut subterms,
                                &mut subterm_set,
                                MAX_CONTEXT_TERMS,
                                prefix2,
                            );
                        }
                        let s2_start = k_chars[k_chars.len() - 2].0;
                        let suffix2 = &word[s2_start..];
                        if suffix2 != prefix2
                            && !term_set.contains(suffix2)
                            && view.find(IndexKind::Surface, suffix2).is_some()
                        {
                            push_bounded(
                                &mut subterms,
                                &mut subterm_set,
                                MAX_CONTEXT_TERMS,
                                suffix2,
                            );
                        }
                    }
                }
                if let Some(stem) = extract_kanji_stem(&word) {
                    push_bounded(&mut stems, &mut stem_set, MAX_CONTEXT_TERMS, stem);
                }
            }

            // Extract katakana runs and short OOV kanji compounds (right to left).
            for (kind, run) in runs.into_iter().rev() {
                match kind {
                    RunKind::Katakana => {
                        push_bounded(&mut terms, &mut term_set, MAX_CONTEXT_TERMS, run);
                        let reading = to_hiragana(run);
                        if has_hiragana(&reading)
                            && reading.chars().count() <= MAX_READING_CHARS
                            && !has_base_entry(view, &reading, run)
                            && ephemeral.len() < MAX_EPHEMERAL_ENTRIES
                            && ephemeral_set.insert((reading.clone(), run.to_owned()))
                        {
                            ephemeral.push(EphemeralEntry {
                                reading,
                                surface: run.to_owned(),
                            });
                        }
                    }
                    RunKind::Kanji => {
                        if view.find(IndexKind::Surface, run).is_some() {
                            continue;
                        }
                        let readings = derive_top_readings(view, run, 3, 2_400);
                        if let Some(reading) = readings.first().cloned() {
                            if has_hiragana(&reading)
                                && reading.chars().count() <= MAX_READING_CHARS
                                && !has_base_entry(view, &reading, run)
                            {
                                push_bounded(&mut terms, &mut term_set, MAX_CONTEXT_TERMS, run);
                                let k_chars: Vec<(usize, char)> = run.char_indices().collect();
                                if (3..=6).contains(&k_chars.len())
                                    && k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch))
                                {
                                    let prefix2 = &run[..k_chars[2].0];
                                    if !term_set.contains(prefix2)
                                        && view.find(IndexKind::Surface, prefix2).is_some()
                                    {
                                        push_bounded(
                                            &mut subterms,
                                            &mut subterm_set,
                                            MAX_CONTEXT_TERMS,
                                            prefix2,
                                        );
                                    }
                                    let suffix2 = &run[k_chars[k_chars.len() - 2].0..];
                                    if suffix2 != prefix2
                                        && !term_set.contains(suffix2)
                                        && view.find(IndexKind::Surface, suffix2).is_some()
                                    {
                                        push_bounded(
                                            &mut subterms,
                                            &mut subterm_set,
                                            MAX_CONTEXT_TERMS,
                                            suffix2,
                                        );
                                    }
                                }
                                if ephemeral.len() < MAX_EPHEMERAL_ENTRIES
                                    && ephemeral_set.insert((reading.clone(), run.to_owned()))
                                {
                                    ephemeral.push(EphemeralEntry {
                                        reading,
                                        surface: run.to_owned(),
                                    });
                                }
                                for alt_r in readings.into_iter().skip(1) {
                                    if derived_oov.len() < MAX_EPHEMERAL_ENTRIES
                                        && has_hiragana(&alt_r)
                                        && alt_r.chars().count() <= MAX_READING_CHARS
                                        && !has_base_entry(view, &alt_r, run)
                                        && derived_oov_set.insert((alt_r.clone(), run.to_owned()))
                                    {
                                        derived_oov.push(EphemeralEntry {
                                            reading: alt_r,
                                            surface: run.to_owned(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if terms.len() >= MAX_CONTEXT_TERMS
                && stems.len() >= MAX_CONTEXT_TERMS
                && ephemeral.len() >= MAX_EPHEMERAL_ENTRIES
            {
                break;
            }
        }

        subterms.retain(|s| !term_set.contains(s));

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

        WorkContext {
            scope_id: Some(scope_id),
            terms,
            subterms,
            stems,
            ephemeral,
            derived_oov,
            lm_left_context,
        }
    }
}

fn is_chunk_separator(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || matches!(
            c,
            '\u{2028}'
                | '\u{2029}'
                | '『'
                | '』'
                | '【'
                | '】'
                | '〔'
                | '〕'
                | '〈'
                | '〉'
                | '《'
                | '》'
                | '…'
                | '—'
                | '―'
                | '　'
        )
        || (c.is_ascii_punctuation())
        || (is_japanese_symbol(c) && c != LONG_VOWEL_MARK)
}

/// Splits `text` into bounded natural clauses of at most
/// [`MAX_CONTEXT_CHUNK_CHARS`] scalar values each.
fn split_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start: Option<usize> = None;
    let mut char_count = 0usize;

    for (offset, c) in text.char_indices() {
        if is_chunk_separator(c) {
            if let Some(s) = start.take() {
                if s < offset {
                    chunks.push(&text[s..offset]);
                }
            }
            char_count = 0;
            continue;
        }
        if start.is_none() {
            start = Some(offset);
            char_count = 1;
        } else if char_count >= MAX_CONTEXT_CHUNK_CHARS {
            if let Some(s) = start {
                chunks.push(&text[s..offset]);
            }
            start = Some(offset);
            char_count = 1;
        } else {
            char_count += 1;
        }
    }
    if let Some(s) = start {
        if s < text.len() {
            chunks.push(&text[s..]);
        }
    }
    chunks
}

/// Segments `chunk` into known dictionary surfaces using the surface lattice,
/// falling back to greedy longest-prefix surface matching if the chunk
/// contains an out-of-dictionary ideograph that prevents a full lattice path.
fn extract_known_words(view: View<'_>, chunk: &str, out: &mut Vec<String>) {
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

    // Fallback when an OOV kanji broke the full-clause Viterbi path: walk
    // greedily left-to-right taking the longest dictionary surface at each
    // position so all surrounding known words are still captured.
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
        let step = tail.chars().next().map_or(1, char::len_utf8);
        offset += step;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunKind {
    Katakana,
    Kanji,
}

fn is_katakana_continuation(c: char) -> bool {
    is_katakana(c) || c == LONG_VOWEL_MARK || matches!(c, '\u{30FD}' | '\u{30FE}')
}

/// Collects maximal katakana runs (`2..=16` chars starting with a katakana
/// letter) and short kanji runs (`2..=8` chars) in `chunk`.
fn collect_ephemeral_runs<'a>(chunk: &'a str, out: &mut Vec<(RunKind, &'a str)>) {
    let mut iter = chunk.char_indices().peekable();
    while let Some((start, c)) = iter.next() {
        if is_katakana(c) {
            let mut end = start + c.len_utf8();
            let mut len = 1usize;
            while let Some(&(next_off, next_c)) = iter.peek() {
                if is_katakana_continuation(next_c) {
                    end = next_off + next_c.len_utf8();
                    len += 1;
                    iter.next();
                } else {
                    break;
                }
            }
            if (MIN_KATAKANA_RUN_CHARS..=MAX_KATAKANA_RUN_CHARS).contains(&len) {
                out.push((RunKind::Katakana, &chunk[start..end]));
            }
        } else if is_cjk_ideograph(c) {
            let mut end = start + c.len_utf8();
            let mut len = 1usize;
            while let Some(&(next_off, next_c)) = iter.peek() {
                if is_cjk_ideograph(next_c) {
                    end = next_off + next_c.len_utf8();
                    len += 1;
                    iter.next();
                } else {
                    break;
                }
            }
            if (MIN_KANJI_COMPOUND_CHARS..=MAX_KANJI_COMPOUND_CHARS).contains(&len) {
                out.push((RunKind::Kanji, &chunk[start..end]));
            }
        }
    }
}

fn derive_top_readings(view: View<'_>, text: &str, max_k: usize, margin: i64) -> Vec<String> {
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
fn derive_sibling_compound_readings(view: View<'_>, word: &str) -> Vec<String> {
    let k_chars: Vec<(usize, char)> = word.char_indices().collect();
    if k_chars.len() != 2 || !k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch)) {
        return Vec::new();
    }
    let c0_s = &word[..k_chars[1].0];
    let c1_s = &word[k_chars[1].0..];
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
        let rc = r.chars().count();
        if (1..=3).contains(&rc) && r.chars().all(is_hiragana) {
            let c = view.entry_class(e1).map_or(10_000, |cls| cls.cost);
            if let Some(existing) = r1_scored.iter_mut().find(|(_, er)| er == r) {
                if c < existing.0 {
                    existing.0 = c;
                }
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
            let rdc = rd.chars().count();
            if (1..=3).contains(&rdc) && rd.chars().all(is_hiragana) && !rds.iter().any(|x| x == rd)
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
                    let pc = pref.chars().count();
                    if (1..=3).contains(&pc)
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
/// shape (1 mora, or 2 moras ending in `ん/う/い/つ/ち/く`, or `-き` after an
/// *i*-/*e*-row first mora such as `てき`/`しき`/`えき`), rejecting native
/// `訓読み` stems such as `"とし"` (`年`) and `"つき"` (`月`).
pub(super) fn looks_like_sino_on_yomi(r: &str) -> bool {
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
                matches!(
                    first,
                    'い' | 'き'
                        | 'ぎ'
                        | 'し'
                        | 'じ'
                        | 'ち'
                        | 'ぢ'
                        | 'に'
                        | 'ひ'
                        | 'び'
                        | 'ぴ'
                        | 'み'
                        | 'り'
                        | 'え'
                        | 'け'
                        | 'げ'
                        | 'せ'
                        | 'ぜ'
                        | 'て'
                        | 'で'
                        | 'ね'
                        | 'へ'
                        | 'べ'
                        | 'ぺ'
                        | 'め'
                        | 'れ'
                )
            }),
            _ => false,
        },
        _ => false,
    }
}
