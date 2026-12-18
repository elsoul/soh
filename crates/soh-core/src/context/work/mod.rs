//! Session work-context chunking, content-term/subterm/stem mining, and
//! ephemeral OOV run collection.

pub(in crate::context) mod readings;

use std::collections::HashSet;

use crate::dict::{IndexKind, View};
use crate::generate::MAX_READING_CHARS;
use crate::text::{
    has_hiragana, is_cjk_ideograph, is_japanese_symbol, is_katakana, to_hiragana, LONG_VOWEL_MARK,
};

use super::{
    extract_kanji_stem, extract_lm_left_context, has_base_entry, is_content_term, trailing_suffix,
    EphemeralEntry, MAX_CONTEXT_BYTES, MAX_CONTEXT_CHARS, MAX_CONTEXT_CHUNK_CHARS,
    MAX_CONTEXT_TERMS, MAX_EPHEMERAL_ENTRIES, MAX_KANJI_COMPOUND_CHARS, MAX_KATAKANA_RUN_CHARS,
    MIN_KANJI_COMPOUND_CHARS, MIN_KATAKANA_RUN_CHARS,
};
use readings::{append_sibling_derived_oov, derive_kanji_oov_readings, extract_known_words};

/// Extracted, deduplicated, bounded work context owned by one [`crate::Session`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkContext {
    pub(in crate::context) scope_id: Option<u64>,
    /// Distinct content words (closest to the caret first), capped at [`MAX_CONTEXT_TERMS`].
    pub(in crate::context) terms: Vec<String>,
    /// Distinct 2-kanji dictionary prefix/suffix sub-compounds extracted from
    /// 3–6-kanji pure-kanji `terms` for Stage-4 LM shortlist recall only.
    pub(in crate::context) subterms: Vec<String>,
    /// Distinct leading-kanji verb/adjective stems from `[kanji+][hiragana+]` words.
    pub(in crate::context) stems: Vec<String>,
    /// Distinct out-of-base-dictionary terms with derivable readings.
    pub(in crate::context) ephemeral: Vec<EphemeralEntry>,
    /// Stage-4-only Sino-Japanese readings derived from sibling 2-kanji compounds.
    pub(in crate::context) derived_oov: Vec<EphemeralEntry>,
    /// Immediate preceding-paragraph text right up to the cursor (`B3-Ctx`).
    pub(in crate::context) lm_left_context: String,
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

    pub(crate) fn lm_left_context(&self) -> Option<&str> {
        (!self.lm_left_context.is_empty()).then_some(self.lm_left_context.as_str())
    }

    /// Extracts bounded content terms, verb/adjective stems, ephemeral
    /// vocabulary entries, and immediate preceding-paragraph LM left context
    /// from a UTF-8 work-context snapshot.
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

        for chunk in chunks.into_iter().rev() {
            // Collect maximal katakana/kanji runs first so surface-lattice splits of
            // unbroken OOV katakana compounds never inject sub-fragments as standalone terms.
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
                    push_two_kanji_subterms(
                        view,
                        &word,
                        &term_set,
                        &mut subterms,
                        &mut subterm_set,
                    );
                }
                if let Some(stem) = extract_kanji_stem(&word) {
                    push_bounded(&mut stems, &mut stem_set, MAX_CONTEXT_TERMS, stem);
                }
            }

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
                        let Some((reading, alt_readings)) = derive_kanji_oov_readings(view, run)
                        else {
                            continue;
                        };
                        push_bounded(&mut terms, &mut term_set, MAX_CONTEXT_TERMS, run);
                        push_two_kanji_subterms(
                            view,
                            run,
                            &term_set,
                            &mut subterms,
                            &mut subterm_set,
                        );
                        if ephemeral.len() < MAX_EPHEMERAL_ENTRIES
                            && ephemeral_set.insert((reading.clone(), run.to_owned()))
                        {
                            ephemeral.push(EphemeralEntry {
                                reading,
                                surface: run.to_owned(),
                            });
                        }
                        for alt_r in alt_readings {
                            if derived_oov.len() < MAX_EPHEMERAL_ENTRIES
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

            if terms.len() >= MAX_CONTEXT_TERMS
                && stems.len() >= MAX_CONTEXT_TERMS
                && ephemeral.len() >= MAX_EPHEMERAL_ENTRIES
            {
                break;
            }
        }

        subterms.retain(|s| !term_set.contains(s));
        append_sibling_derived_oov(
            view,
            &terms,
            &subterms,
            &mut derived_oov,
            &mut derived_oov_set,
        );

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

fn push_bounded(list: &mut Vec<String>, seen: &mut HashSet<String>, cap: usize, value: &str) {
    if list.len() < cap && !seen.contains(value) {
        let owned = value.to_owned();
        seen.insert(owned.clone());
        list.push(owned);
    }
}

fn push_two_kanji_subterms(
    view: View<'_>,
    surface: &str,
    term_set: &HashSet<String>,
    subterms: &mut Vec<String>,
    subterm_set: &mut HashSet<String>,
) {
    let k_chars: Vec<(usize, char)> = surface.char_indices().collect();
    if !(3..=6).contains(&k_chars.len()) || !k_chars.iter().all(|&(_, ch)| is_cjk_ideograph(ch)) {
        return;
    }
    let prefix2 = &surface[..k_chars[2].0];
    if !term_set.contains(prefix2) && view.find(IndexKind::Surface, prefix2).is_some() {
        push_bounded(subterms, subterm_set, MAX_CONTEXT_TERMS, prefix2);
    }
    let suffix2 = &surface[k_chars[k_chars.len() - 2].0..];
    if suffix2 != prefix2
        && !term_set.contains(suffix2)
        && view.find(IndexKind::Surface, suffix2).is_some()
    {
        push_bounded(subterms, subterm_set, MAX_CONTEXT_TERMS, suffix2);
    }
}

fn is_chunk_separator(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || c.is_ascii_punctuation()
        || (is_japanese_symbol(c) && c != LONG_VOWEL_MARK)
        || "\u{2028}\u{2029}『』【】〔〕〈〉《》…—―　".contains(c)
}

fn split_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start: Option<usize> = None;
    let mut char_count = 0usize;

    for (offset, c) in text.char_indices() {
        if is_chunk_separator(c) {
            if let Some(s) = start.take().filter(|&s| s < offset) {
                chunks.push(&text[s..offset]);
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
    if let Some(s) = start.filter(|&s| s < text.len()) {
        chunks.push(&text[s..]);
    }
    chunks
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunKind {
    Katakana,
    Kanji,
}

fn is_katakana_continuation(c: char) -> bool {
    is_katakana(c) || c == LONG_VOWEL_MARK || matches!(c, '\u{30FD}' | '\u{30FE}')
}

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
