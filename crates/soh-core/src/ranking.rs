//! Context-aware word-pair and word-preference ranker ([`PairRanker`]).
//!
//! Reads the compact binary table stored in `section::RANKING` of a format
//! version 2 [`Dictionary`] with zero startup allocation, scores whole-reading
//! paths in [`Ranker::choose_sentence`], and ranks each segment's candidates
//! in [`Ranker::rank`] while preserving every [`DictionaryFirstRanker`]
//! invariant.

use std::collections::HashMap;
use std::ops::Range;

use crate::candidate::{
    best_non_emoji_dictionary, rank_candidates, Candidate, CandidateSource, DictionaryFirstRanker,
    Ranker, RankerNeeds, SegmentRequest, SentencePath, SentenceRequest, Word, UNRANKED_COST,
};
use crate::context::trailing_suffix;
use crate::dict::ranking::{
    is_kana, is_stem_kana, RankingView, POS_ADJ, POS_ADJ_GARU, POS_AUX, POS_NOMINAL, POS_OTHER,
    POS_PART_CASE_TOPIC, POS_PART_CONJ, POS_PART_FINAL, POS_PROPER_NOUN, POS_SYMBOL, POS_VERB,
    POS_VERB_HOJO, POS_VERB_HOJO_CONTRACTED, POS_VERB_HOJO_POLITE,
};
use crate::dict::{Dictionary, IndexKind, View, WordClass};
use crate::lattice::Lattice;

/// Hard cap on the number of whole-reading paths requested by [`PairRanker`].
pub const MAX_RERANK_N: usize = 64;

/// Longest compound surface (in Unicode scalar values) decomposed into
/// dictionary words when `FLAG_DECOMPOSE` is enabled.
pub const MAX_DECOMPOSE_CHARS: usize = 16;

/// Longest reading (in Unicode scalar values) considered during compound
/// decomposition; keeps the DFS visited table small and stack-allocated.
const MAX_DECOMPOSE_READING_CHARS: usize = 64;

/// Maximum dictionary entry inspections per compound-word decomposition DFS.
pub const MAX_DECOMPOSE_STEPS: usize = 512;

/// Number of `(r_idx, s_idx)` memoization slots: `(64 + 1) * (16 + 1) = 1105`.
const DECOMPOSE_MEMO_SLOTS: usize = (MAX_DECOMPOSE_READING_CHARS + 1) * (MAX_DECOMPOSE_CHARS + 1);
const MEMO_UNVISITED: u8 = 0;
const MEMO_UNREACHABLE: u8 = 1;
const MEMO_REACHABLE: u8 = 2;

/// Standard auxiliary verb stems (`surface_prefix`, `reading_prefixes`) that
/// follow the conjunctive particle `て`/`で`.
const TE_AUX_STEMS: &[(&str, &[&str])] = &[
    ("見", &["み"]),
    ("行", &["い"]),
    ("来", &["く", "き", "こ"]),
    ("置", &["お"]),
    ("仕舞", &["しま"]),
    ("上", &["あげ"]),
    ("貰", &["もら"]),
    ("呉", &["くれ"]),
    ("下", &["くだ"]),
    ("過", &["すぎ"]),
];

/// Ranks whole-reading paths and segment candidates using the word-pair and
/// word-preference table embedded in a format version 2 [`Dictionary`].
///
/// Cloning or creating `PairRanker` is O(1) (`Dictionary` is `Arc`-backed)
/// and performs no heap allocation or table construction.
#[derive(Clone)]
pub struct PairRanker {
    dictionary: Dictionary,
}

impl PairRanker {
    /// Creates a ranker backed by `dictionary`. When `dictionary` carries no
    /// ranking section, ranking falls back to [`DictionaryFirstRanker`].
    pub fn new(dictionary: Dictionary) -> PairRanker {
        PairRanker { dictionary }
    }
}

/// Maximum trailing scalar characters of the current unfinished sub-clause
/// tokenized for cross-boundary `PairRanker` cue forwarding.
const MAX_INTRA_CLAUSE_LEFT_CHARS: usize = 20;

/// Maximum UTF-8 byte length of a single inline ASCII/alphanumeric identifier
/// span (`SWQoS`, `API v2`, `TLS 1.3`) across which a bound Japanese prefix
/// (`接頭詞,名詞接続`, e.g. `旧`, `新`, `現`) may forward a `PairRanker` cue.
const MAX_INLINE_ASCII_ID_BYTES: usize = 24;

/// Maximum atomic surface tokens collapsed into one inline ASCII identifier span.
const MAX_INLINE_ASCII_ID_PIECES: u8 = 4;

/// One trailing token from the unfinished sub-clause before the cursor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IntraClauseLeftWord {
    pub surface: String,
    pub reading: String,
    pub right: u16,
    pub pos_cls: u8,
    pub is_bridge: bool,
    pub is_ascii_id: bool,
    pub is_ascii_barrier: bool,
    pub ascii_pieces: u8,
}

#[inline]
fn is_inline_ascii_id_piece(surface: &str) -> bool {
    !surface.is_empty()
        && surface
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

#[inline]
fn has_ascii_alphanumeric(surface: &str) -> bool {
    surface.bytes().any(|b| b.is_ascii_alphanumeric())
}

fn push_opaque_barrier(tokens: &mut Vec<IntraClauseLeftWord>, is_ascii_barrier: bool) {
    tokens.push(IntraClauseLeftWord {
        surface: String::new(),
        reading: String::new(),
        right: 0,
        pos_cls: POS_OTHER,
        is_bridge: false,
        is_ascii_id: false,
        is_ascii_barrier,
        ascii_pieces: 0,
    });
}

fn push_intra_clause_token(
    tokens: &mut Vec<IntraClauseLeftWord>,
    surf: &str,
    reading: String,
    right: u16,
    pos_cls: u8,
    is_bridge: bool,
) {
    if is_inline_ascii_id_piece(surf) {
        if !has_ascii_alphanumeric(surf) {
            push_opaque_barrier(tokens, false);
            return;
        }
        if let Some(prev) = tokens.last_mut() {
            if prev.is_ascii_barrier {
                return;
            }
            if prev.is_ascii_id {
                let new_len = prev.surface.len().saturating_add(surf.len());
                let new_pieces = prev.ascii_pieces.saturating_add(1);
                if new_len <= MAX_INLINE_ASCII_ID_BYTES && new_pieces <= MAX_INLINE_ASCII_ID_PIECES
                {
                    prev.surface.push_str(surf);
                    prev.reading.push_str(&reading);
                    prev.right = 0;
                    prev.pos_cls = POS_OTHER;
                    prev.is_bridge = false;
                    prev.ascii_pieces = new_pieces;
                } else {
                    // Overlong multi-word English span latches as an opaque barrier.
                    prev.surface.clear();
                    prev.reading.clear();
                    prev.right = 0;
                    prev.pos_cls = POS_OTHER;
                    prev.is_bridge = false;
                    prev.is_ascii_id = false;
                    prev.is_ascii_barrier = true;
                    prev.ascii_pieces = 0;
                }
                return;
            }
        }
        if surf.len() <= MAX_INLINE_ASCII_ID_BYTES {
            tokens.push(IntraClauseLeftWord {
                surface: surf.to_owned(),
                reading,
                right,
                pos_cls,
                is_bridge: false,
                is_ascii_id: true,
                is_ascii_barrier: false,
                ascii_pieces: 1,
            });
        } else {
            push_opaque_barrier(tokens, true);
        }
        return;
    }
    tokens.push(IntraClauseLeftWord {
        surface: surf.to_owned(),
        reading,
        right,
        pos_cls,
        is_bridge,
        is_ascii_id: false,
        is_ascii_barrier: false,
        ascii_pieces: 0,
    });
}

fn flush_pending_ascii_run(tokens: &mut Vec<IntraClauseLeftWord>, pending_ascii: &mut String) {
    if pending_ascii.is_empty() {
        return;
    }
    if has_ascii_alphanumeric(pending_ascii) {
        let reading = pending_ascii.clone();
        push_intra_clause_token(tokens, pending_ascii, reading, 0, POS_OTHER, false);
    } else {
        push_opaque_barrier(tokens, false);
    }
    pending_ascii.clear();
}

#[inline]
fn is_bridging_particle_surface(surface: &str, reading: &str, pos_cls: u8) -> bool {
    if surface != reading {
        return false;
    }
    // Copula te-form `で` (`助動詞`, e.g. `逆流性食道炎で`) coordinates clauses
    // rather than binding an argument to the next word.
    if surface == "で" && pos_cls == POS_AUX {
        return false;
    }
    matches!(
        surface,
        "を" | "が" | "に" | "へ" | "で" | "と" | "の" | "な" | "て" | "から" | "より" | "まで"
    )
}

#[inline]
fn is_closing_or_phrase_break_tail(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '、' | '，'
                | ','
                | '；'
                | ';'
                | '：'
                | ':'
                | '」'
                | '』'
                | '）'
                | ')'
                | '】'
                | ']'
                | '》'
                | '〉'
                | '〕'
                | '”'
                | '"'
                | '・'
                | '/'
                | '／'
                | '…'
                | '—'
                | '―'
        )
}

/// Extracts up to 3 trailing [`IntraClauseLeftWord`] tokens from the current
/// unfinished sub-clause immediately preceding the cursor (`raw_left_ctx`
/// checked before trimming trailing spaces, combined with `clause_left_ctx`
/// already stripped of any completed preceding sentence).
///
/// Returns an empty vector if `raw_left_ctx` ends with whitespace, a comma, or
/// a closing bracket/quote/delimiter so cues never jump across phrase breaks or
/// unpunctuated headings.
pub(crate) fn extract_intra_clause_left_words(
    dict_view: View<'_>,
    raw_left_ctx: Option<&str>,
    clause_left_ctx: Option<&str>,
) -> Vec<IntraClauseLeftWord> {
    let Some(ranking) = dict_view.ranking() else {
        return Vec::new();
    };
    let window = usize::from(ranking.window());
    if window == 0 || ranking.pair_bonus() == 0 || ranking.word_count() == 0 {
        return Vec::new();
    }
    let Some(raw) = raw_left_ctx else {
        return Vec::new();
    };
    if raw.is_empty() || raw.ends_with(['\r', '\n', '\u{2028}', '\u{2029}']) {
        return Vec::new();
    }
    if let Some(last_ch) = raw.chars().next_back() {
        if matches!(last_ch, ' ' | '\t') {
            // Trailing horizontal ASCII space after a Japanese word marks a
            // phrase/column break (`発表した | きしゃは`), whereas trailing
            // ASCII space immediately after an ASCII alphanumeric identifier
            // (`旧SWQoS `, `旧 API v2 `) is normal mixed-script token spacing.
            let before_space = raw.trim_end_matches([' ', '\t']);
            if !before_space
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric())
            {
                return Vec::new();
            }
        } else if is_closing_or_phrase_break_tail(last_ch) {
            return Vec::new();
        }
    }
    let Some(clause) = clause_left_ctx else {
        return Vec::new();
    };
    let sub_clause = match clause.rfind([
        '、', '，', ',', '；', ';', '：', ':', '「', '『', '（', '(', '【', '〔', '〈', '《', '」',
        '』', '）', ')', '】', ']', '・', '/', '／', '…', '—', '―',
    ]) {
        Some(pos) => {
            let sep_len = clause[pos..].chars().next().map_or(1, char::len_utf8);
            &clause[pos + sep_len..]
        }
        None => clause,
    }
    .trim();
    if sub_clause.is_empty() {
        return Vec::new();
    }
    let tail = trailing_suffix(sub_clause, usize::MAX, MAX_INTRA_CLAUSE_LEFT_CHARS);
    if tail.is_empty() {
        return Vec::new();
    }
    let keep = 3usize.min(window.saturating_add(1));
    let mut tokens: Vec<IntraClauseLeftWord> = Vec::new();
    let mut pending_ascii = String::new();
    for (chunk_idx, chunk) in tail.split_whitespace().enumerate() {
        if chunk.is_empty() {
            continue;
        }
        if is_inline_ascii_id_piece(chunk) {
            pending_ascii.push_str(chunk);
            flush_pending_ascii_run(&mut tokens, &mut pending_ascii);
            continue;
        }
        let lattice = Lattice::build(dict_view, chunk, IndexKind::Surface);
        let start_left = (chunk_idx == 0 && tail.len() == clause.len())
            .then_some(dict_view.specials().bos_right);
        let forward = lattice.forward(start_left);
        if let Some(node_ids) = lattice.best_path(&forward, None) {
            for node_id in node_ids {
                let Some(node) = lattice.node(node_id) else {
                    continue;
                };
                let surf = lattice.covered(node);
                if surf.is_empty() || surf.chars().all(char::is_whitespace) {
                    continue;
                }
                if is_inline_ascii_id_piece(surf) {
                    pending_ascii.push_str(surf);
                    continue;
                }
                flush_pending_ascii_run(&mut tokens, &mut pending_ascii);
                let mut reading = String::new();
                lattice.write_output(node, &mut reading);
                let cls = ranking.pos_class(node.left);
                let is_bridge =
                    cls == POS_PART_CONJ || is_bridging_particle_surface(surf, &reading, cls);
                push_intra_clause_token(&mut tokens, surf, reading, node.right, cls, is_bridge);
            }
            flush_pending_ascii_run(&mut tokens, &mut pending_ascii);
            continue;
        }

        let mut offset = 0usize;
        while offset < chunk.len() {
            let rest = &chunk[offset..];
            let Some(first_ch) = rest.chars().next() else {
                break;
            };
            let mut best: Option<(usize, u32)> = None;
            dict_view.walk_prefixes(IndexKind::Surface, rest, &mut |_chars, key| {
                let key_len = dict_view.key(IndexKind::Surface, key).len();
                if best.is_none_or(|(prev_len, _)| key_len > prev_len) {
                    best = Some((key_len, key));
                }
            });
            if let Some((best_bytes, key)) = best.filter(|&(b, _)| b > 0) {
                if let Some(matched) = rest.get(..best_bytes) {
                    if is_inline_ascii_id_piece(matched) {
                        pending_ascii.push_str(matched);
                        offset += best_bytes;
                        continue;
                    }
                    flush_pending_ascii_run(&mut tokens, &mut pending_ascii);
                    let mut best_entry: Option<(i32, u16, u16, &str)> = None;
                    dict_view.for_each_entry(IndexKind::Surface, key, &mut |entry| {
                        if let Some(cls) = dict_view.entry_class(entry) {
                            if best_entry.is_none_or(|(c, _, _, _)| cls.cost < c) {
                                best_entry = Some((
                                    cls.cost,
                                    cls.left,
                                    cls.right,
                                    dict_view.entry_reading(entry),
                                ));
                            }
                        }
                    });
                    let (lid, rid, reading) = best_entry
                        .map_or((0u16, 0u16, matched.to_owned()), |(_, l, r_id, r)| {
                            (l, r_id, r.to_owned())
                        });
                    let cls = ranking.pos_class(lid);
                    let is_bridge = cls == POS_PART_CONJ
                        || is_bridging_particle_surface(matched, &reading, cls);
                    push_intra_clause_token(&mut tokens, matched, reading, rid, cls, is_bridge);
                    offset += best_bytes;
                    continue;
                }
            }
            let ascii_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
                .count();
            if ascii_len > 0 {
                pending_ascii.push_str(&rest[..ascii_len]);
                offset += ascii_len;
                continue;
            }
            flush_pending_ascii_run(&mut tokens, &mut pending_ascii);
            push_opaque_barrier(&mut tokens, false);
            offset += first_ch.len_utf8();
        }
        flush_pending_ascii_run(&mut tokens, &mut pending_ascii);
    }
    if tokens.len() > keep {
        tokens.drain(0..tokens.len() - keep);
    }
    tokens
}

/// Computes exact grammatically-bridged cross-boundary `PairRanker` score deltas
/// (`contextual - isolated`) for whole-sentence `paths`:
/// - **Bridge 1 (`left_words.last().is_bridge`)**: `left` ends with a particle
///   or conjunctive `て`/`で` (`内視鏡所見を | かく`, `読んで | みる`), pairing
///   up to the last 2 left tokens (`[cue, particle]`) strictly against the head
///   word `path.words[0]`.
/// - **Bridge 2 (`!left_words.last().is_bridge` & `path.words[0]` is a bridging
///   particle)**: `left` ends with a content word and `path` begins with its
///   attached particle (`内視鏡所見 | をかく`), pairing strictly the final left
///   word against `path.words[0..2]`.
/// - Unbridged boundaries (`発表した | きしゃは`, `購入 | おすすめ`) receive `0`
///   delta so `PairRanker` never overrides `Soh-LM` across separate phrases.
pub(crate) fn intra_clause_sentence_pair_deltas(
    dictionary: &Dictionary,
    paths: &[SentencePath],
    left_words: &[IntraClauseLeftWord],
) -> Vec<i64> {
    if paths.is_empty() || left_words.is_empty() {
        return Vec::new();
    }
    let Some(ranking) = dictionary.ranking_view() else {
        return Vec::new();
    };
    let window = usize::from(ranking.window());
    if window == 0 || ranking.pair_bonus() == 0 || ranking.word_count() == 0 {
        return Vec::new();
    }
    let Some(last_left) = left_words.last() else {
        return Vec::new();
    };
    if last_left.surface.is_empty() {
        return Vec::new();
    }

    let dict_view = dictionary.view();
    let n_left = left_words.len();
    let left_ends_with_bridge = last_left.is_bridge;
    let is_bound_prefix_token = |tok: &IntraClauseLeftWord| -> bool {
        !tok.is_ascii_id
            && !tok.is_bridge
            && !tok.surface.is_empty()
            && tok.right != 0
            && tok.pos_cls == POS_OTHER
    };

    // Detect `[bound_prefix, inline_ascii_id, bridge_particle]` (e.g. `旧 API v2 の | 退役`)
    // and `[bound_prefix, inline_ascii_id]` (e.g. `旧SWQoS | 退役だけ`, `旧SWQoS | の退役`).
    let bridged_prefix_before_ascii_and_particle = left_ends_with_bridge
        && n_left >= 3
        && left_words[n_left - 2].is_ascii_id
        && is_bound_prefix_token(&left_words[n_left - 3])
        && !dict_view.is_boundary(
            left_words[n_left - 3].right,
            dict_view.specials().literal.left,
        );
    let prefix_before_trailing_ascii = !left_ends_with_bridge
        && last_left.is_ascii_id
        && n_left >= 2
        && is_bound_prefix_token(&left_words[n_left - 2]);

    let mut default_left_ctx: Vec<(&str, &str)> = Vec::with_capacity(3);
    let default_left_before: Option<(&str, &str)>;
    if bridged_prefix_before_ascii_and_particle {
        let pfx = &left_words[n_left - 3];
        default_left_ctx.push((pfx.surface.as_str(), pfx.reading.as_str()));
        default_left_ctx.push((last_left.surface.as_str(), last_left.reading.as_str()));
        default_left_before = (n_left > 3).then(|| {
            let prev = &left_words[n_left - 4];
            (prev.surface.as_str(), prev.reading.as_str())
        });
    } else {
        let left_take = if left_ends_with_bridge {
            2usize.min(window).min(n_left)
        } else {
            1usize
        };
        let left_start = n_left - left_take;
        default_left_before = (left_start > 0).then(|| {
            let prev = &left_words[left_start - 1];
            (prev.surface.as_str(), prev.reading.as_str())
        });
        for w in &left_words[left_start..] {
            default_left_ctx.push((w.surface.as_str(), w.reading.as_str()));
        }
    }

    let mut cache: MatchCache<'_> = HashMap::new();
    let mut head_words: Vec<(&str, &str)> = Vec::with_capacity(3);
    let mut local: Vec<(&str, &str)> = Vec::with_capacity(5);
    let mut out = Vec::with_capacity(paths.len());

    for path in paths {
        let Some(w0) = path.words.first() else {
            out.push(0);
            continue;
        };
        let mut active_prefix_override: Option<usize> = None;
        let head_len = if left_ends_with_bridge {
            // Include `window + 1` only if `TE_AUX` guard could affect `w0` pairs;
            // otherwise strictly govern `w0` (1 word).
            if is_te_particle(&last_left.surface, &last_left.reading)
                && is_te_aux_verb(&w0.surface, &w0.reading)
            {
                path.words.len().min(window.saturating_add(1))
            } else {
                1usize
            }
        } else {
            let cls0 = ranking.pos_class(w0.left);
            let right_starts_with_bridge = cls0 == POS_PART_CONJ
                || is_bridging_particle_surface(&w0.surface, &w0.reading, cls0);
            if right_starts_with_bridge && path.words.len() >= 2 {
                if prefix_before_trailing_ascii {
                    let w1 = &path.words[1];
                    let cls1 = ranking.pos_class(w1.left);
                    if w1.from_dictionary
                        && matches!(cls1, POS_NOMINAL | POS_PROPER_NOUN)
                        && !dict_view.is_boundary(left_words[n_left - 2].right, w1.left)
                    {
                        active_prefix_override = Some(n_left - 2);
                    }
                }
                2usize.min(window + 1)
            } else if matches!(last_left.pos_cls, POS_NOMINAL | POS_PROPER_NOUN)
                && last_left.right != 0
                && w0.from_dictionary
                && cls0 == POS_OTHER
                && !dict_view.is_boundary(last_left.right, w0.left)
            {
                // Bridge 3: intra-bunsetsu bound suffix split across a commit
                // boundary (`プレスリリース | 調の方を採用`).
                1usize
            } else if is_bound_prefix_token(last_left)
                && w0.from_dictionary
                && matches!(cls0, POS_NOMINAL | POS_PROPER_NOUN)
                && !dict_view.is_boundary(last_left.right, w0.left)
            {
                // Bridge 4a: bound Japanese noun-prefix split directly across a
                // commit boundary (`旧 | 退役だけ`).
                1usize
            } else if prefix_before_trailing_ascii
                && w0.from_dictionary
                && matches!(cls0, POS_NOMINAL | POS_PROPER_NOUN)
                && !dict_view.is_boundary(left_words[n_left - 2].right, w0.left)
            {
                // Bridge 4b: bound Japanese noun-prefix forwarding across a single
                // inline ASCII/alphanumeric identifier span (`旧SWQoS | 退役だけ`,
                // `旧 API v2 | 退役スケジュール`).
                active_prefix_override = Some(n_left - 2);
                1usize
            } else {
                out.push(0);
                continue;
            }
        };
        head_words.clear();
        head_words.extend(
            path.words
                .iter()
                .take(head_len)
                .map(|w| (w.surface.as_str(), w.reading.as_str())),
        );
        let isolated = score_span(
            dict_view,
            ranking,
            &head_words,
            0..head_words.len(),
            None,
            &mut cache,
        );
        local.clear();
        let eff_left_before = if let Some(pfx_idx) = active_prefix_override {
            let pfx = &left_words[pfx_idx];
            local.push((pfx.surface.as_str(), pfx.reading.as_str()));
            (pfx_idx > 0).then(|| {
                let prev = &left_words[pfx_idx - 1];
                (prev.surface.as_str(), prev.reading.as_str())
            })
        } else {
            local.extend_from_slice(&default_left_ctx);
            default_left_before
        };
        let cand_start = local.len();
        local.extend_from_slice(&head_words);
        let cand_end = local.len();
        let contextual = score_span(
            dict_view,
            ranking,
            &local,
            cand_start..cand_end,
            eff_left_before,
            &mut cache,
        );
        out.push(contextual - isolated);
    }
    out
}

/// Computes cross-segment `PairRanker` pair bonuses for a user-resized segment
/// (`SegmentRequest::sentence == None`) given surrounding `(surface, reading)`
/// neighbor segments from the active conversion. Returns `contextual - isolated`
/// per candidate so standalone preferences and intra-segment pairs are never
/// double-counted when combined with [`PairRanker::rank_with_bonuses`].
pub(crate) fn neighbor_pair_bonuses(
    dictionary: &Dictionary,
    candidates: &[Candidate],
    left_neighbors: &[(&str, &str)],
    right_neighbors: &[(&str, &str)],
) -> Vec<i64> {
    if candidates.is_empty() || (left_neighbors.is_empty() && right_neighbors.is_empty()) {
        return Vec::new();
    }
    let Some(ranking) = dictionary.ranking_view() else {
        return Vec::new();
    };
    let window = usize::from(ranking.window());
    if window == 0 || ranking.pair_bonus() == 0 || ranking.word_count() == 0 {
        return Vec::new();
    }
    let left_start = left_neighbors.len().saturating_sub(window);
    let left_before = (left_start > 0)
        .then(|| left_neighbors.get(left_start - 1))
        .flatten()
        .copied();
    let left_ctx = &left_neighbors[left_start..];
    let right_end = right_neighbors.len().min(window);
    let right_ctx = &right_neighbors[..right_end];

    let dict_view = dictionary.view();
    let mut cache: MatchCache<'_> = HashMap::new();
    let mut local: Vec<(&str, &str)> = Vec::new();
    let mut isolated_words: Vec<(&str, &str)> = Vec::new();
    let mut out = Vec::with_capacity(candidates.len());

    for cand in candidates {
        if cand.cost == UNRANKED_COST || cand.words.is_empty() {
            out.push(0);
            continue;
        }
        isolated_words.clear();
        isolated_words.extend(
            cand.words
                .iter()
                .map(|w| (w.surface.as_str(), w.reading.as_str())),
        );
        let isolated = score_span(
            dict_view,
            ranking,
            &isolated_words,
            0..isolated_words.len(),
            None,
            &mut cache,
        );

        local.clear();
        local.extend_from_slice(left_ctx);
        let cand_start = local.len();
        local.extend_from_slice(&isolated_words);
        let cand_end = local.len();
        local.extend_from_slice(right_ctx);
        let contextual = score_span(
            dict_view,
            ranking,
            &local,
            cand_start..cand_end,
            left_before,
            &mut cache,
        );
        out.push(contextual - isolated);
    }
    out
}

impl Ranker for PairRanker {
    fn needs(&self) -> RankerNeeds {
        let sentence_paths = self
            .dictionary
            .ranking_view()
            .map_or(0, |r| (r.rerank_n() as usize).min(MAX_RERANK_N));
        RankerNeeds {
            sentence_paths,
            words: true,
        }
    }

    fn sentence_costs(&self, sentence: &SentenceRequest<'_>) -> Vec<i64> {
        let Some(ranking) = self.dictionary.ranking_view() else {
            return sentence.paths.iter().map(|path| path.cost).collect();
        };
        if sentence.paths.is_empty() {
            return Vec::new();
        }
        let dict_view = self.dictionary.view();
        let mut cache: MatchCache<'_> = HashMap::new();
        let mut word_pairs: Vec<(&str, &str)> = Vec::new();
        let mut costs = Vec::with_capacity(sentence.paths.len());

        for path in sentence.paths {
            let bonus = if ranking.word_count() > 0 {
                word_pairs.clear();
                word_pairs.extend(
                    path.words
                        .iter()
                        .map(|w| (w.surface.as_str(), w.reading.as_str())),
                );
                score_span(
                    dict_view,
                    ranking,
                    &word_pairs,
                    0..word_pairs.len(),
                    None,
                    &mut cache,
                )
            } else {
                0
            };
            let penalty = morphosyntax_penalty(ranking, path)
                .saturating_add(detached_kana_digit_path_penalty(dict_view, ranking, path));
            costs.push(path.cost.saturating_sub(bonus).saturating_add(penalty));
        }
        costs
    }

    fn choose_sentence(&self, sentence: &SentenceRequest<'_>) -> usize {
        if self.dictionary.ranking_view().is_none() || sentence.paths.is_empty() {
            return 0;
        }
        let costs = self.sentence_costs(sentence);
        let mut best_index = 0usize;
        let mut best_effective = i64::MAX;
        for (index, effective) in costs.into_iter().enumerate() {
            if effective < best_effective {
                best_effective = effective;
                best_index = index;
            }
        }
        best_index
    }

    fn rank(&self, request: &SegmentRequest<'_>, candidates: &[Candidate]) -> Vec<usize> {
        self.rank_with_bonuses(request, candidates, &[])
    }

    fn rank_with_bonuses(
        &self,
        request: &SegmentRequest<'_>,
        candidates: &[Candidate],
        bonuses: &[i64],
    ) -> Vec<usize> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let Some(ranking) = self.dictionary.ranking_view() else {
            return DictionaryFirstRanker.rank_with_bonuses(request, candidates, bonuses);
        };
        let dict_view = self.dictionary.view();
        let window = usize::from(ranking.window());

        let (left_before, left_ctx, right_ctx): (Option<(&str, &str)>, &[Word], &[Word]) = request
            .sentence
            .and_then(|ctx| {
                let path = ctx.paths.get(ctx.chosen)?;
                let seg = path.segments.get(ctx.segment)?;
                let left_start = seg.start.saturating_sub(window);
                let right_end = seg.end.saturating_add(window).min(path.words.len());
                let before = (left_start > 0)
                    .then(|| path.words.get(left_start - 1))
                    .flatten()
                    .map(|w| (w.surface.as_str(), w.reading.as_str()));
                Some((
                    before,
                    path.words.get(left_start..seg.start)?,
                    path.words.get(seg.end..right_end)?,
                ))
            })
            .unwrap_or((None, &[], &[]));

        let mut cache: MatchCache<'_> = HashMap::new();
        let mut local: Vec<(&str, &str)> = Vec::new();
        let mut eff_costs: Vec<i64> = Vec::with_capacity(candidates.len());

        for (index, candidate) in candidates.iter().enumerate() {
            let extra = bonuses.get(index).copied().unwrap_or(0);
            if candidate.cost == UNRANKED_COST {
                eff_costs.push(UNRANKED_COST);
                continue;
            }
            if candidate.words.is_empty() {
                eff_costs.push(candidate.cost.saturating_sub(extra));
                continue;
            }
            local.clear();
            local.extend(
                left_ctx
                    .iter()
                    .map(|w| (w.surface.as_str(), w.reading.as_str())),
            );
            let cand_start = local.len();
            local.extend(
                candidate
                    .words
                    .iter()
                    .map(|w| (w.surface.as_str(), w.reading.as_str())),
            );
            let cand_end = local.len();
            local.extend(
                right_ctx
                    .iter()
                    .map(|w| (w.surface.as_str(), w.reading.as_str())),
            );

            let bonus = score_span(
                dict_view,
                ranking,
                &local,
                cand_start..cand_end,
                left_before,
                &mut cache,
            );
            eff_costs.push(candidate.cost.saturating_sub(bonus).saturating_sub(extra));
        }

        let demoted = (!request.reading.bytes().any(|b| b.is_ascii_digit())).then(|| {
            let non_digit_base_best = best_non_emoji_dictionary(candidates, &eff_costs)
                .filter(|&i| {
                    candidates[i].source == CandidateSource::BaseVocabulary
                        && !candidates[i].surface.bytes().any(|b| b.is_ascii_digit())
                })
                .map(|i| (i, eff_costs[i]));
            candidates
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if non_digit_base_best.is_some_and(|(best_i, _)| best_i == i) {
                        return false;
                    }
                    is_unnatural_digit_composed(dict_view, ranking, c)
                        || non_digit_base_best.is_some_and(|(_, best_cost)| {
                            is_high_cost_multi_word_digit_composed(
                                dict_view,
                                c,
                                eff_costs[i],
                                best_cost,
                            )
                        })
                })
                .collect::<Vec<bool>>()
        });
        rank_candidates(candidates, &eff_costs, demoted.as_deref())
    }
}

#[inline]
fn is_valid_hojo_host(cls: u8) -> bool {
    matches!(
        cls,
        POS_VERB
            | POS_VERB_HOJO
            | POS_VERB_HOJO_CONTRACTED
            | POS_VERB_HOJO_POLITE
            | POS_ADJ
            | POS_AUX
            | POS_PART_CONJ
    )
}

/// Morphosyntactic structural penalty (System A) for a whole-reading path.
///
/// Uses only the compact per-POS-id class table embedded in `section::RANKING`
/// (v2) and `path.segments` for segment boundaries. Never bans or removes any
/// candidate; returns `0` for v1 ranking sections or when morphosyntax is
/// disabled.
pub(crate) fn morphosyntax_penalty(ranking: RankingView<'_>, path: &SentencePath) -> i64 {
    if !ranking.morphosyntax() {
        return 0;
    }
    let words = &path.words;
    let n = words.len();
    if n == 0 {
        return 0;
    }
    let w_invalid_hojo = i64::from(ranking.w_invalid_hojo());
    let w_bos_func = i64::from(ranking.w_bos_func());
    let w_dangling_garu = i64::from(ranking.w_dangling_garu());
    let w_mid_shujoshi = i64::from(ranking.w_mid_shujoshi());

    let mut penalty = 0i64;
    let mut seg_cursor = 0usize;

    for (i, w) in words.iter().enumerate() {
        while seg_cursor < path.segments.len() && path.segments[seg_cursor].end <= i {
            seg_cursor += 1;
        }
        let is_seg_start = i == 0
            || path
                .segments
                .get(seg_cursor)
                .is_some_and(|seg| seg.start == i);

        let cl = ranking.pos_class(w.left);
        let prev_cr = if i == 0 {
            u8::MAX
        } else {
            ranking.pos_class(words[i - 1].right)
        };

        // 1. Invalid non-independent verb (`動詞,非自立`) placement.
        let invalid_hojo = match cl {
            POS_VERB_HOJO_CONTRACTED => i == 0 || is_seg_start || !is_valid_hojo_host(prev_cr),
            POS_VERB_HOJO => i == 0 || (is_seg_start && !is_valid_hojo_host(prev_cr)),
            POS_VERB_HOJO_POLITE => {
                i == 0
                    || (is_seg_start
                        && !is_valid_hojo_host(prev_cr)
                        && prev_cr != POS_PART_CASE_TOPIC)
            }
            _ => false,
        };
        if invalid_hojo {
            penalty = penalty.saturating_add(w_invalid_hojo);
        }

        // 2. Sentence starts with an auxiliary verb or non-initial particle.
        if i == 0 && matches!(cl, POS_AUX | POS_PART_CONJ | POS_PART_FINAL) {
            penalty = penalty.saturating_add(w_bos_func);
        }

        // 3. Dangling `ガル接続` adjective not followed by `が*`.
        if cl == POS_ADJ_GARU {
            let followed_by_ga = words
                .get(i + 1)
                .is_some_and(|next| next.reading.starts_with('が'));
            if !followed_by_ga {
                penalty = penalty.saturating_add(w_dangling_garu);
            }
        }

        // 4. Mid-sentence final particle (`終助詞`) before non-symbol / non-final / non-quotative.
        if cl == POS_PART_FINAL && i + 1 < n {
            let next = &words[i + 1];
            let next_cl = ranking.pos_class(next.left);
            if !matches!(next_cl, POS_SYMBOL | POS_PART_FINAL)
                && !matches!(next.reading.as_str(), "と" | "って" | "なんて")
            {
                penalty = penalty.saturating_add(w_mid_shujoshi);
            }
        }
    }

    penalty
}

/// Minimum effective-cost margin above a non-digit `BaseVocabulary` best
/// candidate before a 3+-word kana-to-ASCII-digit `Composed` candidate is
/// demoted. Keeps genuine close-cost numeral compounds (`2千年`, `1万円`,
/// `2本目`) intact while demoting unnatural 3-word parses (`2本語`, `2本後`,
/// `2本人`, `2戦年`) when an exact non-digit word is much cheaper. Provisional.
const HIGH_COST_DIGIT_COMPOSED_MARGIN: i64 = 3_000;

/// Penalizes whole-sentence paths where a digit-free kana reading (e.g. `に`,
/// `し`, `く`) is converted into a standalone ASCII digit (`2`, `4`, `9` with
/// `specials.number`) detached by segment boundaries on both sides — i.e., not
/// attached to any counter (`2人`, `3年`), numeral (`1万円`), or prefix (`第2`,
/// `向こう3年間`). Prevents mid-sentence tail re-planning on `Shift+←` (such as
/// shrinking `向こうに` to `向こう`, leaving `にお願い...`) from turning a
/// leading particle `に` into `2` (`2お願い...`), while never banning `"2"`
/// from the candidate list and leaving typed digits (`3nin`) and attached
/// numeral+counter expressions completely untouched.
/// True when `next` is a particle, auxiliary verb, or punctuation symbol that
/// attaches to a preceding noun without a bunsetsu boundary in `segmenter.def`
/// (`2は`, `2が`, `2の`, `2です`) yet is never a counter suffix or numeral.
#[inline]
fn is_function_or_symbol_right_neighbor(ranking: RankingView<'_>, next: &Word) -> bool {
    matches!(
        ranking.pos_class(next.left),
        POS_PART_CASE_TOPIC | POS_PART_CONJ | POS_PART_FINAL | POS_AUX | POS_SYMBOL
    ) || (next.surface == next.reading
        && matches!(
            next.surface.as_str(),
            "の" | "や" | "か" | "とか" | "たり" | "だり"
        ))
}

fn detached_kana_digit_path_penalty(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    path: &SentencePath,
) -> i64 {
    let words = &path.words;
    if words.len() < 2 {
        return 0;
    }
    let number = dict_view.specials().number;
    let mut penalty = 0i64;
    for (i, word) in words.iter().enumerate() {
        if !is_kana_to_number_word(word, number) {
            continue;
        }
        let detached_left = i == 0 || dict_view.is_boundary(words[i - 1].right, word.left);
        let detached_right = i + 1 == words.len()
            || dict_view.is_boundary(word.right, words[i + 1].left)
            || is_function_or_symbol_right_neighbor(ranking, &words[i + 1]);
        if detached_left && detached_right {
            penalty = penalty.saturating_add(HIGH_COST_DIGIT_COMPOSED_MARGIN);
        }
    }
    penalty
}

/// True when `word` converts a digit-free reading into pure ASCII digits with
/// the dictionary's number part-of-speech (`specials.number`).
fn is_kana_to_number_word(word: &Word, number: WordClass) -> bool {
    !word.reading.bytes().any(|b| b.is_ascii_digit())
        && !word.surface.is_empty()
        && word.surface.bytes().all(|b| b.is_ascii_digit())
        && (word.left == number.left || word.right == number.right)
}

/// True when a multi-word `Composed` candidate (for a reading containing no
/// ASCII digits) includes a kana-to-ASCII-digit number word (`specials.number`)
/// that has a segment boundary on both sides — i.e., is not attached to any
/// counter, prefix, or numeral without a boundary (e.g. `日本5`, `にほん5`,
/// `2本5`, `3忍`). Such candidates are demoted rather than removed.
fn is_unnatural_digit_composed(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    candidate: &Candidate,
) -> bool {
    if candidate.source != CandidateSource::Composed || candidate.words.len() < 2 {
        return false;
    }
    let number = dict_view.specials().number;
    let words = &candidate.words;
    for (i, word) in words.iter().enumerate() {
        if !is_kana_to_number_word(word, number) {
            continue;
        }
        let detached_left = i == 0 || dict_view.is_boundary(words[i - 1].right, word.left);
        let detached_right = i + 1 == words.len()
            || dict_view.is_boundary(word.right, words[i + 1].left)
            || is_function_or_symbol_right_neighbor(ranking, &words[i + 1]);
        if detached_left && detached_right {
            return true;
        }
    }
    false
}

/// True when a 3+-word `Composed` candidate (for a digit-free reading whose
/// best non-emoji dictionary candidate is a non-digit `BaseVocabulary` word)
/// contains a kana-to-ASCII-digit number word (`specials.number`) and costs
/// more than `best_cost + HIGH_COST_DIGIT_COMPOSED_MARGIN` (e.g. `2本語`,
/// `2本後` when `日本語` is the exact word). Demoted rather than removed.
fn is_high_cost_multi_word_digit_composed(
    dict_view: View<'_>,
    candidate: &Candidate,
    eff_cost: i64,
    best_cost: i64,
) -> bool {
    if candidate.source != CandidateSource::Composed
        || candidate.words.len() < 3
        || eff_cost <= best_cost.saturating_add(HIGH_COST_DIGIT_COMPOSED_MARGIN)
    {
        return false;
    }
    let number = dict_view.specials().number;
    candidate
        .words
        .iter()
        .any(|word| is_kana_to_number_word(word, number))
}

type MatchCache<'a> = HashMap<(&'a str, &'a str), Vec<u32>>;

fn is_te_particle(surface: &str, reading: &str) -> bool {
    (surface == "て" && reading == "て") || (surface == "で" && reading == "で")
}

fn is_te_aux_verb(surface: &str, reading: &str) -> bool {
    TE_AUX_STEMS.iter().any(|&(stem_surf, stem_reads)| {
        surface
            .strip_prefix(stem_surf)
            .is_some_and(|rest| rest.chars().all(is_stem_kana))
            && stem_reads.iter().any(|&prefix| reading.starts_with(prefix))
    })
}

/// Computes the ranking bonus attributable to positions in `focus` within
/// `words`. For a whole path, `focus = 0..words.len()`; for segment ranking,
/// `focus = cand_start..cand_end` inside `[left_ctx, cand_words, right_ctx]`.
fn score_span<'a>(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    words: &[(&'a str, &'a str)],
    focus: Range<usize>,
    before_first: Option<(&str, &str)>,
    cache: &mut MatchCache<'a>,
) -> i64 {
    if words.is_empty() || focus.is_empty() {
        return 0;
    }

    // Ensure every word in `words` is cached before borrowing slices.
    for &(surface, reading) in words {
        cache
            .entry((surface, reading))
            .or_insert_with(|| match_word(dict_view, ranking, surface, reading));
    }

    let guard_enabled = ranking.guard_te_aux();
    let mut guarded: Vec<bool> = Vec::with_capacity(words.len());
    for (i, &(surface, reading)) in words.iter().enumerate() {
        let prev = if i > 0 {
            words.get(i - 1).copied()
        } else {
            before_first
        };
        let is_guarded = guard_enabled
            && prev.is_some_and(|(ps, pr)| is_te_particle(ps, pr))
            && is_te_aux_verb(surface, reading);
        guarded.push(is_guarded);
    }

    let mut total: i64 = 0;

    // 1. Standalone preference bonuses for focused positions.
    let pref_bonus = i64::from(ranking.pref_bonus());
    if pref_bonus != 0 {
        for i in focus.clone() {
            if guarded.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(&key) = words.get(i) else {
                continue;
            };
            let ids = cache.get(&key).map_or(&[][..], Vec::as_slice);
            let max_weight = ids
                .iter()
                .map(|&id| ranking.word_pref_weight(id))
                .max()
                .unwrap_or(0);
            if max_weight > 0 {
                total = total.saturating_add(i64::from(max_weight).saturating_mul(pref_bonus));
            }
        }
    }

    // 2. Pair bonuses for (i, j) with 1 <= j - i <= window touching `focus`.
    let pair_bonus = i64::from(ranking.pair_bonus());
    let window = usize::from(ranking.window());
    if pair_bonus != 0 && window > 0 && words.len() >= 2 {
        for i in 0..words.len() - 1 {
            let Some(&key_i) = words.get(i) else {
                continue;
            };
            let ids_i = cache.get(&key_i).map_or(&[][..], Vec::as_slice);
            if ids_i.is_empty() {
                continue;
            }
            let i_in_focus = focus.contains(&i);
            let guard_i = guarded.get(i).copied().unwrap_or(false);
            let max_j = i.saturating_add(window).min(words.len() - 1);
            for j in (i + 1)..=max_j {
                if !i_in_focus && !focus.contains(&j) {
                    continue;
                }
                let Some(&key_j) = words.get(j) else {
                    continue;
                };
                let ids_j = cache.get(&key_j).map_or(&[][..], Vec::as_slice);
                if ids_j.is_empty() {
                    continue;
                }
                let guard_j = guarded.get(j).copied().unwrap_or(false);
                let mut best: u8 = 0;
                'pair: for &a in ids_i {
                    for &b in ids_j {
                        if !guard_i {
                            best = best.max(ranking.pair_weights(a, b).1);
                        }
                        if !guard_j {
                            best = best.max(ranking.pair_weights(b, a).0);
                        }
                        if best >= 3 {
                            break 'pair;
                        }
                    }
                }
                if best > 0 {
                    total = total.saturating_add(i64::from(best).saturating_mul(pair_bonus));
                }
            }
        }
    }

    total
}

/// Finds all ranking word ids matching `(surface, reading)`, including
/// decomposed component words when `FLAG_DECOMPOSE` is enabled.
fn match_word(
    dict_view: View<'_>,
    ranking: RankingView<'_>,
    surface: &str,
    reading: &str,
) -> Vec<u32> {
    let mut matched = Vec::new();
    match_single_word(ranking, surface, reading, &mut matched);

    if ranking.decompose() {
        let mut s_chars = 0usize;
        let mut has_non_kana = false;
        for c in surface.chars() {
            s_chars += 1;
            if !is_kana(c) {
                has_non_kana = true;
            }
            if s_chars > MAX_DECOMPOSE_CHARS {
                break;
            }
        }
        if (2..=MAX_DECOMPOSE_CHARS).contains(&s_chars) && has_non_kana {
            let mut parts: Vec<(&str, &str)> = Vec::new();
            if decompose_word(dict_view, surface, reading, &mut parts) {
                for (sub_surf, sub_read) in parts {
                    match_single_word(ranking, sub_surf, sub_read, &mut matched);
                }
            }
        }
    }

    matched.sort_unstable();
    matched.dedup();
    matched
}

/// Matches `(surface, reading)` against `stem_index` without decomposing.
fn match_single_word(ranking: RankingView<'_>, surface: &str, reading: &str, out: &mut Vec<u32>) {
    if surface.is_empty() || reading.is_empty() {
        return;
    }
    let max_chars = ranking.max_stem_chars();
    if max_chars == 0 {
        return;
    }
    // Any prefix ending before `last_non_kana_end` leaves a non-kana character
    // in the suffix, so neither exact nor stem matching can succeed there.
    let mut last_non_kana_end = 0usize;
    for (offset, c) in surface.char_indices() {
        if !is_stem_kana(c) {
            last_non_kana_end = offset + c.len_utf8();
        }
    }

    for (index, (offset, c)) in surface.char_indices().enumerate() {
        if index >= max_chars {
            break;
        }
        let end = offset + c.len_utf8();
        if end < last_non_kana_end {
            continue;
        }
        let Some(prefix) = surface.get(..end) else {
            break;
        };
        let is_full = end == surface.len();
        let Some(stem) = ranking.find_stem(prefix) else {
            continue;
        };
        ranking.for_each_stem_word(stem, &mut |word_id| {
            let Some(word) = ranking.word(word_id) else {
                return;
            };
            let ok = if word.exact {
                is_full && reading == word.stem_reading
            } else {
                reading.starts_with(word.stem_reading)
            };
            if ok {
                out.push(word_id);
            }
        });
    }
}

/// True when `(surface, reading)` decomposes cleanly into two or more existing
/// dictionary entries in `dict_view`. Bounded O(1)-memory memoized DFS with
/// zero I/O.
pub(crate) fn is_decomposable_in_dictionary(
    dict_view: View<'_>,
    surface: &str,
    reading: &str,
) -> bool {
    let mut parts = Vec::new();
    decompose_word(dict_view, surface, reading, &mut parts)
}

/// Bounded 3-state memoized DFS that collects every constituent word
/// `(sub_surf, sub_read)` appearing in any valid decomposition of
/// `(surface, reading)` into two or more dictionary entries, without
/// duplicates.
fn decompose_word<'a>(
    dict_view: View<'_>,
    surface: &'a str,
    reading: &'a str,
    out: &mut Vec<(&'a str, &'a str)>,
) -> bool {
    let mut s_offsets = [0usize; MAX_DECOMPOSE_CHARS + 1];
    let mut s_chars = 0usize;
    for (offset, _) in surface.char_indices() {
        if s_chars >= MAX_DECOMPOSE_CHARS {
            return false;
        }
        s_offsets[s_chars] = offset;
        s_chars += 1;
    }
    s_offsets[s_chars] = surface.len();
    if s_chars < 2 {
        return false;
    }

    let mut r_offsets = [0usize; MAX_DECOMPOSE_READING_CHARS + 1];
    let mut r_chars = 0usize;
    for (offset, _) in reading.char_indices() {
        if r_chars >= MAX_DECOMPOSE_READING_CHARS {
            return false;
        }
        r_offsets[r_chars] = offset;
        r_chars += 1;
    }
    r_offsets[r_chars] = reading.len();
    if r_chars < 2 {
        return false;
    }

    struct State<'a, 'b> {
        dict_view: View<'b>,
        surface: &'a str,
        reading: &'a str,
        s_offsets: &'b [usize; MAX_DECOMPOSE_CHARS + 1],
        r_offsets: &'b [usize; MAX_DECOMPOSE_READING_CHARS + 1],
        s_chars: usize,
        r_chars: usize,
        memo: [u8; DECOMPOSE_MEMO_SLOTS],
        steps: usize,
    }

    impl<'a, 'b> State<'a, 'b> {
        fn dfs(&mut self, r_idx: usize, s_idx: usize, out: &mut Vec<(&'a str, &'a str)>) -> bool {
            if r_idx == self.r_chars && s_idx == self.s_chars {
                return true;
            }
            let slot = r_idx * (self.s_chars + 1) + s_idx;
            match self.memo[slot] {
                MEMO_REACHABLE => return true,
                MEMO_UNREACHABLE => return false,
                _ => {}
            }
            if self.steps >= MAX_DECOMPOSE_STEPS {
                return false;
            }

            let s_byte = self.s_offsets[s_idx];
            let r_byte = self.r_offsets[r_idx];
            let (Some(s_tail), Some(r_tail)) =
                (self.surface.get(s_byte..), self.reading.get(r_byte..))
            else {
                return false;
            };

            let mut prefixes = [(0usize, 0u32); MAX_DECOMPOSE_CHARS];
            let mut prefix_count = 0usize;
            self.dict_view
                .walk_prefixes(IndexKind::Surface, s_tail, &mut |chars, key| {
                    if prefix_count < MAX_DECOMPOSE_CHARS {
                        prefixes[prefix_count] = (chars, key);
                        prefix_count += 1;
                    }
                });

            let mut reachable = false;
            for &(chars, key) in &prefixes[..prefix_count] {
                if self.steps >= MAX_DECOMPOSE_STEPS {
                    break;
                }
                let next_s_idx = s_idx + chars;
                if next_s_idx > self.s_chars {
                    continue;
                }
                // Require at least two constituent words.
                if s_idx == 0 && next_s_idx == self.s_chars {
                    continue;
                }
                let next_s_byte = self.s_offsets[next_s_idx];
                let Some(sub_surf) = self.surface.get(s_byte..next_s_byte) else {
                    continue;
                };

                // Collect distinct matching reading lengths for this surface key.
                let mut next_reads = [(0usize, 0usize); 16];
                let mut next_read_count = 0usize;
                self.dict_view
                    .for_each_entry(IndexKind::Surface, key, &mut |entry| {
                        if self.steps >= MAX_DECOMPOSE_STEPS {
                            return;
                        }
                        self.steps += 1;
                        let sub_read = self.dict_view.entry_reading(entry);
                        if sub_read.is_empty() || !r_tail.starts_with(sub_read) {
                            return;
                        }
                        let next_r_idx = r_idx + sub_read.chars().count();
                        let end_r_byte = r_byte + sub_read.len();
                        if next_r_idx > self.r_chars || self.r_offsets[next_r_idx] != end_r_byte {
                            return;
                        }
                        let ends_surface = next_s_idx == self.s_chars;
                        let ends_reading = next_r_idx == self.r_chars;
                        if ends_surface != ends_reading {
                            return;
                        }
                        let candidate = (next_r_idx, end_r_byte);
                        if next_read_count < next_reads.len()
                            && !next_reads[..next_read_count].contains(&candidate)
                        {
                            next_reads[next_read_count] = candidate;
                            next_read_count += 1;
                        }
                    });

                for &(next_r_idx, end_r_byte) in &next_reads[..next_read_count] {
                    if self.dfs(next_r_idx, next_s_idx, out) {
                        reachable = true;
                        if let Some(sub_read) = self.reading.get(r_byte..end_r_byte) {
                            let part = (sub_surf, sub_read);
                            if !out.contains(&part) {
                                out.push(part);
                            }
                        }
                    }
                }
            }

            if reachable {
                self.memo[slot] = MEMO_REACHABLE;
            } else if self.steps < MAX_DECOMPOSE_STEPS {
                self.memo[slot] = MEMO_UNREACHABLE;
            }
            reachable
        }
    }

    let mut state = State {
        dict_view,
        surface,
        reading,
        s_offsets: &s_offsets,
        r_offsets: &r_offsets,
        s_chars,
        r_chars,
        memo: [MEMO_UNVISITED; DECOMPOSE_MEMO_SLOTS],
        steps: 0,
    };
    state.dfs(0, 0, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composer::Reading;
    use crate::dict::compile::{build, PartEntry, Parts};
    use crate::dict::ranking::{
        PairPosition, RankingConfig, RankingPair, RankingParts, RankingPreference,
    };
    use crate::dict::{Image, Specials, WordClass};
    use crate::engine::Engine;

    // Synthetic miniature dictionary with POS ids:
    // 0: BOS/EOS, 1: noun, 2: particle, 3: verb, 4: unknown
    fn synthetic_dict(
        entries: &[(&str, &str, u16, i16)],
        ranking: Option<RankingParts>,
    ) -> Dictionary {
        let mut connection = vec![500i16; 25];
        for &(r, l, cost) in &[
            (0, 1, 100),
            (0, 3, 100),
            (1, 2, 0),
            (2, 1, 50),
            (2, 3, 50),
            (3, 2, 0),
            (3, 0, 100),
            (1, 0, 100),
            (2, 0, 100),
        ] {
            connection[r * 5 + l] = cost;
        }
        let mut boundary = vec![true; 25];
        // Particles join the word before them.
        for r in 1..5 {
            boundary[r * 5 + 2] = false;
        }
        let specials = Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 4,
                right: 4,
                cost: 4000,
            },
            unknown_kana_per_char: 2000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            literal: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            symbol: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            path_cost_margin: 7000,
        };
        let parts = Parts {
            label: "pair-ranker-test".to_owned(),
            specials,
            right_count: 5,
            left_count: 5,
            connection,
            boundary,
            entries: entries
                .iter()
                .map(|&(r, s, id, cost)| PartEntry {
                    reading: r.to_owned(),
                    surface: s.to_owned(),
                    left: id,
                    right: id,
                    cost,
                })
                .collect(),
            ranking,
        };
        let compiled = build(parts).unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        assert_eq!(dict.verify(), Ok(()));
        dict
    }

    fn shown(engine: &Engine, text: &str) -> String {
        let reading = Reading::untyped(text);
        engine
            .convert(&reading, 0..reading.len())
            .into_iter()
            .map(|seg| seg.candidates[0].surface.clone())
            .collect::<Vec<_>>()
            .join("｜")
    }

    fn pair(
        ts: &str,
        tr: &str,
        cs: &str,
        cr: &str,
        position: PairPosition,
        weight: u8,
    ) -> RankingPair {
        RankingPair {
            target_surface: ts.to_owned(),
            target_reading: tr.to_owned(),
            cue_surface: cs.to_owned(),
            cue_reading: cr.to_owned(),
            position,
            weight,
        }
    }

    fn pref(s: &str, r: &str, weight: u8) -> RankingPreference {
        RankingPreference {
            surface: s.to_owned(),
            reading: r.to_owned(),
            weight,
        }
    }

    #[test]
    fn stem_matching_directions_window_and_single_pair_cap() {
        let entries = [
            ("えいが", "映画", 1, 1000),
            ("を", "を", 2, 100),
            ("みる", "見る", 3, 1000),
            ("みる", "観る", 3, 1500),
            ("みた", "見た", 3, 1000),
            ("みた", "観た", 3, 1500),
            ("あめ", "飴", 1, 1000),
            ("あめ", "雨", 1, 1500),
            ("が", "が", 2, 100),
            ("ふる", "降る", 3, 1000),
            ("ふった", "降った", 3, 1000),
            ("きょう", "今日", 1, 1000),
            ("は", "は", 2, 100),
        ];

        // 1. Before: cue 映画 precedes target 観る (matches conjugated 観た via stem 観).
        // 2. After: cue 降る follows target 雨 (matches conjugated 降った via stem 降).
        let dict = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    window: 2,
                    ..RankingConfig::default()
                },
                pairs: vec![
                    pair("観る", "みる", "映画", "えいが", PairPosition::Before, 1),
                    pair("雨", "あめ", "降る", "ふる", PairPosition::After, 1),
                ],
                preferences: Vec::new(),
                ..RankingParts::default()
            }),
        );
        assert!(dict.has_ranking());
        let engine = Engine::with_dictionary(dict);
        // Distance 2 (映画 -> を -> 観た) is within window 2.
        assert_eq!(shown(&engine, "えいがをみた"), "映画を｜観た");
        // Distance 2 (雨 -> が -> 降った) is within window 2.
        assert_eq!(shown(&engine, "あめがふった"), "雨が｜降った");
        // Outside window 2: 映画(0) は(1) 今日(2) を(3) 見る(4) -> distance 4 > 2, so 見る stays #1.
        assert_eq!(
            shown(&engine, "えいがはきょうをみる"),
            "映画は｜今日を｜見る"
        );

        // Either direction works both ways.
        let dict_either = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig::default(),
                pairs: vec![pair("雨", "あめ", "降る", "ふる", PairPosition::Either, 1)],
                ..RankingParts::default()
            }),
        );
        let engine_either = Engine::with_dictionary(dict_either);
        assert_eq!(shown(&engine_either, "あめがふる"), "雨が｜降る");
        assert_eq!(shown(&engine_either, "ふるあめ"), "降る｜雨");

        // Same position pair (i, j) awards only max weight once even if two pairs match it.
        let dict_once = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    pair_bonus: 400,
                    ..RankingConfig::default()
                },
                pairs: vec![
                    // Both (target=観る, cue=映画, Before, w=1) and (target=映画, cue=観る, After, w=1)
                    // match (映画, 観る). Max weight is 1 -> bonus 400 (< 500 gap), so 見る stays #1.
                    pair("観る", "みる", "映画", "えいが", PairPosition::Before, 1),
                    pair("映画", "えいが", "観る", "みる", PairPosition::After, 1),
                ],
                ..RankingParts::default()
            }),
        );
        let engine_once = Engine::with_dictionary(dict_once);
        assert_eq!(shown(&engine_once, "えいがをみる"), "映画を｜見る");
    }

    #[test]
    fn empty_stem_matches_exact_only_and_preference_breaks_close_ties() {
        let entries = [
            ("みる", "見る", 3, 1000),
            ("みる", "みる", 3, 1080),
            ("みるく", "みるく", 1, 1080),
            ("みるく", "ミルク", 1, 1000),
        ];
        let dict = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    pref_bonus: 50,
                    ..RankingConfig::default()
                },
                preferences: vec![pref("みる", "みる", 2)], // +100 beats 80 gap
                ..RankingParts::default()
            }),
        );
        let engine = Engine::with_dictionary(dict);
        // Exact match on ("みる", "みる") gets +100 and beats 見る.
        assert_eq!(shown(&engine, "みる"), "みる");
        // ("みるく", "みるく") must NOT match exact ("みる", "みる"): ミルク stays #1.
        assert_eq!(shown(&engine, "みるく"), "ミルク");
    }

    #[test]
    fn compound_word_decomposition_picks_up_component_pairs() {
        // Compound word 朝から雨 (single dictionary entry) paired with 降る via component 雨.
        let entries = [
            ("あさ", "朝", 1, 1000),
            ("から", "から", 2, 100),
            ("あめ", "雨", 1, 1000),
            ("あさからあめ", "朝から飴", 1, 1000),
            ("あさからあめ", "朝から雨", 1, 1500),
            ("が", "が", 2, 100),
            ("ふる", "降る", 3, 1000),
        ];
        let dict_on = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    decompose: true,
                    ..RankingConfig::default()
                },
                pairs: vec![pair("雨", "あめ", "降る", "ふる", PairPosition::After, 1)],
                ..RankingParts::default()
            }),
        );
        let engine_on = Engine::with_dictionary(dict_on);
        assert_eq!(shown(&engine_on, "あさからあめがふる"), "朝から雨が｜降る");

        // With decompose disabled, 朝から雨 does not match 雨, so cheaper 朝から飴 stays #1.
        let dict_off = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    decompose: false,
                    ..RankingConfig::default()
                },
                pairs: vec![pair("雨", "あめ", "降る", "ふる", PairPosition::After, 1)],
                ..RankingParts::default()
            }),
        );
        let engine_off = Engine::with_dictionary(dict_off);
        assert_eq!(shown(&engine_off, "あさからあめがふる"), "朝から飴が｜降る");
    }

    #[test]
    fn compound_decomposition_collects_all_valid_splits_not_just_longest_prefix() {
        // Dictionary contains BOTH `朝早 + く` (longest stem + inflection) AND
        // `朝 + 早く` (semantic constituents) alongside the whole word `朝早く`.
        let entries = [
            ("あさはや", "朝早", 1, 1000),
            ("く", "く", 2, 100),
            ("あさ", "朝", 1, 1000),
            ("はやく", "早く", 1, 1000),
            // Lower cost so the lattice chooses the compound entry 朝早く as one word.
            ("あさはやく", "朝早く", 1, 500),
            ("おきる", "起きる", 3, 1500),
            ("おきる", "置切る", 3, 1000),
            ("いく", "行く", 3, 1500),
            ("いく", "逝く", 3, 1000),
        ];
        let dict = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    decompose: true,
                    ..RankingConfig::default()
                },
                pairs: vec![
                    // Triggered via component 朝/あさ of 朝早く.
                    pair("起きる", "おきる", "朝", "あさ", PairPosition::Before, 1),
                    // Triggered via component 早く/はやく of 朝早く.
                    pair("行く", "いく", "早く", "はやく", PairPosition::Before, 1),
                ],
                ..RankingParts::default()
            }),
        );

        // Direct constituent collection returns both splits without duplicates.
        let mut parts = Vec::new();
        assert!(decompose_word(
            dict.view(),
            "朝早く",
            "あさはやく",
            &mut parts
        ));
        assert!(parts.contains(&("朝", "あさ")), "{parts:?}");
        assert!(parts.contains(&("早く", "はやく")), "{parts:?}");
        assert!(parts.contains(&("朝早", "あさはや")), "{parts:?}");
        assert!(parts.contains(&("く", "く")), "{parts:?}");
        let unique_count = {
            let mut sorted = parts.clone();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.len()
        };
        assert_eq!(parts.len(), unique_count, "no duplicate parts: {parts:?}");

        // End-to-end: both 朝 and 早く match inside 朝早く despite 朝早 + く existing.
        let engine = Engine::with_dictionary(dict);
        assert_eq!(shown(&engine, "あさはやくおきる"), "朝早く｜起きる");
        assert_eq!(shown(&engine, "あさはやくいく"), "朝早く｜行く");
    }

    #[test]
    fn te_aux_guard_suppresses_auxiliary_verbs_after_te_de_without_blocking_main_verbs() {
        let entries = [
            ("ゆめ", "夢", 1, 1000),
            ("えいが", "映画", 1, 1000),
            ("を", "を", 2, 100),
            ("み", "見", 3, 1000),
            ("み", "観", 3, 1500),
            ("て", "て", 2, 100),
            ("で", "で", 2, 100),
            ("みる", "みる", 3, 1000),
            ("みる", "見る", 3, 1050),
            ("なく", "泣く", 3, 1500),
            ("なく", "鳴く", 3, 1000),
            ("よん", "読ん", 3, 1000),
            ("おく", "おく", 3, 1000),
            ("おく", "置く", 3, 1050),
        ];
        let dict = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    window: 4,
                    pair_bonus: 800,
                    pref_bonus: 100,
                    guard_te_aux: true,
                    ..RankingConfig::default()
                },
                pairs: vec![
                    pair("見る", "みる", "夢", "ゆめ", PairPosition::Before, 2),
                    pair("観る", "みる", "映画", "えいが", PairPosition::Before, 2),
                    pair("泣く", "なく", "映画", "えいが", PairPosition::Before, 2),
                    pair("置く", "おく", "読ん", "よん", PairPosition::Before, 2),
                ],
                preferences: vec![pref("見る", "みる", 2), pref("置く", "おく", 2)],
                ..RankingParts::default()
            }),
        );
        let engine = Engine::with_dictionary(dict);

        // 夢を見てみる: main verb 見 before て gets pair bonus; auxiliary 見る after て is guarded.
        assert_eq!(shown(&engine, "ゆめをみてみる"), "夢を｜見て｜みる");
        // 映画を観てみる: main verb 観 before て gets pair bonus; auxiliary 見る after て is guarded.
        assert_eq!(shown(&engine, "えいがをみてみる"), "映画を｜観て｜みる");
        // 映画を観て泣く: 泣く after て is NOT an auxiliary verb, so pair bonus still applies.
        assert_eq!(shown(&engine, "えいがをみてなく"), "映画を｜観て｜泣く");
        // 読んでおく: auxiliary 置く after で is also guarded.
        assert_eq!(shown(&engine, "よんでおく"), "読んで｜おく");
    }

    #[test]
    fn segment_ranking_orders_secondary_homophones_by_context_and_preserves_invariants() {
        // In 映画をみる: 観る wins #1, 視る (pair weight 1) beats 見 (weight 0) at #2
        // even though 見る had lower base cost than 視る.
        let entries = [
            ("えいが", "映画", 1, 1000),
            ("を", "を", 2, 100),
            ("みる", "見る", 3, 1000),
            ("みる", "視る", 3, 1400),
            ("みる", "観る", 3, 1500),
        ];
        let dict = synthetic_dict(
            &entries,
            Some(RankingParts {
                config: RankingConfig {
                    pair_bonus: 800,
                    ..RankingConfig::default()
                },
                pairs: vec![
                    pair("観る", "みる", "映画", "えいが", PairPosition::Before, 2),
                    pair("視る", "みる", "映画", "えいが", PairPosition::Before, 1),
                ],
                ..RankingParts::default()
            }),
        );
        let engine = Engine::with_dictionary(dict.clone());
        let reading = Reading::untyped("えいがをみる");
        let segments = engine.convert(&reading, 0..reading.len());
        assert_eq!(segments.len(), 2);
        let verb_cands: Vec<&str> = segments[1]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        assert_eq!(verb_cands[0], "観る");
        assert_eq!(verb_cands[1], "視る");
        assert_eq!(verb_cands[2], "見る");
        // Script forms remain after dictionary candidates.
        let kata_pos = verb_cands.iter().position(|&s| s == "ミル").unwrap();
        assert!(kata_pos > 2, "{verb_cands:?}");

        // Direct rank() invariants matching DictionaryFirstRanker:
        // 1. Permutation only (never adds/drops/rewrites).
        // 2. KanaFallback leads when cheaper than dictionary candidates.
        // 3. Split candidates (inner_boundaries > usual) follow whole ones.
        // 4. Script forms follow dictionary candidates.
        let ranker = PairRanker::new(dict);
        let req = SegmentRequest::new("よみ", "yomi");
        let candidates = vec![
            Candidate {
                surface: "よみ".to_owned(),
                source: CandidateSource::KanaFallback,
                cost: 40,
                inner_boundaries: 0,
                words: Vec::new(),
            },
            Candidate {
                surface: "読み".to_owned(),
                source: CandidateSource::BaseVocabulary,
                cost: 45,
                inner_boundaries: 0,
                words: Vec::new(),
            },
            Candidate {
                surface: "ヨミ".to_owned(),
                source: CandidateSource::KatakanaFallback,
                cost: UNRANKED_COST,
                inner_boundaries: 0,
                words: Vec::new(),
            },
            Candidate {
                surface: "よ見".to_owned(),
                source: CandidateSource::Composed,
                cost: 50,
                inner_boundaries: 1,
                words: Vec::new(),
            },
            Candidate {
                surface: "黄泉".to_owned(),
                source: CandidateSource::BaseVocabulary,
                cost: 60,
                inner_boundaries: 0,
                words: Vec::new(),
            },
        ];
        // KanaFallback (40) leads; whole dictionary candidates (読み 45, 黄泉 60)
        // precede split candidate (よ見 50, b=1); script form (ヨミ) comes last.
        assert_eq!(ranker.rank(&req, &candidates), vec![0, 1, 4, 3, 2]);
        assert_eq!(
            ranker.rank(&req, &candidates),
            DictionaryFirstRanker.rank(&req, &candidates)
        );
    }

    #[test]
    fn te_aux_verb_matcher_covers_all_standard_stems_and_skips_non_aux() {
        for (s, r) in [
            ("見る", "みる"),
            ("見た", "みた"),
            ("行く", "いく"),
            ("行った", "いった"),
            ("来る", "くる"),
            ("来た", "きた"),
            ("来ない", "こない"),
            ("置く", "おく"),
            ("仕舞う", "しまう"),
            ("上げる", "あげる"),
            ("貰う", "もらう"),
            ("呉れる", "くれる"),
            ("下さる", "くださる"),
            ("過ぎる", "すぎる"),
        ] {
            assert!(is_te_aux_verb(s, r), "{s}/{r} should be guarded");
        }
        for (s, r) in [
            ("みる", "みる"),
            ("行う", "おこなう"),
            ("来年", "らいねん"),
            ("上がる", "あがる"),
            ("過ごす", "すごす"),
            ("見送る", "みおくる"),
            ("泣く", "なく"),
        ] {
            assert!(!is_te_aux_verb(s, r), "{s}/{r} should not be guarded");
        }
    }

    #[test]
    fn pair_ranker_demotes_unattached_kana_digit_composed_while_keeping_counter_compounds() {
        // POS ids: 0 BOS/EOS, 1 noun, 2 counter (joins after number), 3 number, 4 unknown.
        let mut connection = vec![200i16; 25];
        connection[3 * 5 + 2] = 0; // number -> counter
        let mut boundary = vec![true; 25];
        boundary[3 * 5 + 2] = false; // number + counter has no boundary

        let specials = Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 4,
                right: 4,
                cost: 4000,
            },
            unknown_kana_per_char: 2000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 3,
                right: 3,
                cost: 1000,
            },
            literal: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            symbol: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            path_cost_margin: 7000,
        };
        let entries = [
            ("にほんご", "日本語", 1, 1000),
            ("にほん", "日本", 1, 1000),
            ("に", "2", 3, 1000),
            ("ほん", "本", 2, 1000),
            ("ご", "5", 3, 1000),
            ("ご", "後", 1, 1600),
            ("ご", "碁", 1, 1800),
            ("にん", "人", 2, 1000),
            ("にん", "忍", 1, 1200),
            ("さん", "3", 3, 1000),
            ("さんにん", "三人", 1, 2200),
        ];
        let parts = Parts {
            label: "digit-demote-test".to_owned(),
            specials,
            right_count: 5,
            left_count: 5,
            connection,
            boundary,
            entries: entries
                .iter()
                .map(|&(r, s, id, cost)| PartEntry {
                    reading: r.to_owned(),
                    surface: s.to_owned(),
                    left: id,
                    right: id,
                    cost,
                })
                .collect(),
            ranking: Some(RankingParts {
                config: RankingConfig::default(),
                preferences: vec![pref("日本語", "にほんご", 1)],
                ..RankingParts::default()
            }),
        };
        let compiled = build(parts).unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let engine = Engine::with_dictionary(dict);

        // In にほんご: 日本5 and 2本5 have unattached `5`, so they demote behind
        // normal split paths 日本後 and 日本碁, yet stay ahead of script forms.
        let reading = Reading::untyped("にほんご");
        let segs = engine.convert(&reading, 0..reading.len());
        let surfs: Vec<&str> = segs[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
        assert_eq!(surfs[0], "日本語");
        assert!(pos("日本後") < pos("日本5"), "{surfs:?}");
        assert!(pos("日本碁") < pos("日本5"), "{surfs:?}");
        assert!(pos("日本碁") < pos("2本5"), "{surfs:?}");
        assert!(pos("日本5") < pos("にほんご"), "{surfs:?}");
        assert!(pos("2本5") < pos("にほんご"), "{surfs:?}");

        // Legitimate counter compounds stay untouched: 2本 in にほん, 3人 in さんにん.
        let reading = Reading::untyped("にほん");
        let segs = engine.convert(&reading, 0..reading.len());
        let surfs: Vec<&str> = segs[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        assert_eq!(surfs[0], "日本");
        assert_eq!(surfs[1], "2本");

        let reading = Reading::untyped("さんにん");
        let segs = engine.convert(&reading, 0..reading.len());
        let surfs: Vec<&str> = segs[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        assert_eq!(surfs[0], "3人");
        assert_eq!(surfs[1], "三人");
        // 3忍 has unattached 3 (boundary before noun 忍) -> demoted ahead of script forms.
        assert!(surfs.contains(&"3忍"), "{surfs:?}");
        let shinobi = surfs.iter().position(|&x| x == "3忍").unwrap();
        let kana = surfs.iter().position(|&x| x == "さんにん").unwrap();
        assert!(shinobi < kana, "{surfs:?}");

        // Typed ASCII digits (`3にん`) are never affected by Fix 3.
        let reading = Reading::untyped("3にん");
        let segs = engine.convert(&reading, 0..reading.len());
        let surfs: Vec<&str> = segs[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        assert_eq!(surfs[0], "3人");
        assert!(surfs.contains(&"3忍"), "{surfs:?}");

        // Single-word kana->digit (`に` -> `2`) is BaseVocabulary and never demoted.
        assert_eq!(shown(&engine, "に"), "2");
    }

    #[test]
    fn pair_ranker_demotes_high_cost_three_word_digit_composed_while_keeping_close_numerals() {
        // POS ids:
        //   0 BOS/EOS
        //   1 noun
        //   2 counter (attaches after number without boundary)
        //   3 number
        //   4 suffix (attaches after counter without boundary)
        //   5 unknown
        let n = 6;
        let mut connection = vec![200i16; n * n];
        connection[3 * n + 2] = 0; // number -> counter
        connection[2 * n + 4] = 0; // counter -> suffix
        let mut boundary = vec![true; n * n];
        boundary[3 * n + 2] = false; // number + counter: no boundary
        boundary[2 * n + 4] = false; // counter + suffix: no boundary

        let specials = Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 5,
                right: 5,
                cost: 4000,
            },
            unknown_kana_per_char: 2000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 3,
                right: 3,
                cost: 1000,
            },
            literal: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            symbol: WordClass {
                left: 1,
                right: 1,
                cost: 1000,
            },
            // Leave path_cost_margin unset so LatticeGenerator hands high-cost
            // 3-word digit Composed paths to PairRanker for demotion testing.
            path_cost_margin: 0,
        };
        let entries = [
            // Case 1: にほんご (日本語 Base best -> 2本語 & 2本後 > +3000 demote)
            ("にほんご", "日本語", 1, 1000),
            ("にほん", "日本", 1, 1500),
            ("に", "2", 3, 1500),
            ("ほん", "本", 2, 1500),
            ("ご", "語", 4, 2200), // 2+本+語 = 1500+1500+2200+400 = 5600 (+4200 vs 日本語 1400)
            ("ご", "後", 1, 1800), // 2+本+後 = 1500+1500+1800+600 = 5400 (+4000); 日本+後 = 3900
            ("ご", "碁", 1, 2000), // 日本+碁 = 4100
            // Case 2: にせんねん (二千年 Base best -> 2千年 <= +3000 kept, 2戦年 > +3000 demoted)
            ("にせんねん", "二千年", 1, 3000), // total 3400
            ("せん", "千", 2, 1200),           // 2+千+年(4) = 4100 (+700, kept!)
            ("せん", "戦", 2, 4600),           // 2+戦+年(4) = 7500 (+4100, demoted!)
            ("ねん", "年", 4, 1000),
            ("せんねん", "専念", 1, 2500),
            ("に", "似", 1, 2500), // 似+専念 = 5600 (b=1 split)
            // Case 3: いちばんめ (1番目 digit Composed best -> 3-word digit Composed NOT demoted)
            ("いち", "1", 3, 800),
            ("ばんめ", "番目", 2, 800), // 1+番目 = 2000 (best, digit Composed)
            ("ばん", "番", 2, 1000),
            ("め", "芽", 4, 3800), // 1+番+芽 = 6000 (+4000, b=0) -> stays ahead of split!
            ("いちばん", "一番", 1, 2000),
            ("め", "眼", 1, 2000), // 一番+眼 = 4600 (b=1 split)
        ];
        let parts = Parts {
            label: "three-word-digit-demote-test".to_owned(),
            specials,
            right_count: n,
            left_count: n,
            connection,
            boundary,
            entries: entries
                .iter()
                .map(|&(r, s, id, cost)| PartEntry {
                    reading: r.to_owned(),
                    surface: s.to_owned(),
                    left: id,
                    right: id,
                    cost,
                })
                .collect(),
            ranking: Some(RankingParts {
                config: RankingConfig::default(),
                preferences: vec![pref("日本語", "にほんご", 1)],
                ..RankingParts::default()
            }),
        };
        let compiled = build(parts).unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let engine = Engine::with_dictionary(dict);

        // Case 1: にほんご — 2本語 (b=0, 3 words) and 2本後 (b=1, 3 words) both demote
        // behind normal splits 日本後 and 日本碁, while remaining selectable before script forms.
        let reading = Reading::untyped("にほんご");
        let segs = engine.convert(&reading, 0..reading.len());
        let surfs: Vec<&str> = segs[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
        assert_eq!(surfs[0], "日本語");
        assert!(pos("日本後") < pos("2本語"), "{surfs:?}");
        assert!(pos("日本碁") < pos("2本語"), "{surfs:?}");
        assert!(pos("日本碁") < pos("2本後"), "{surfs:?}");
        assert!(pos("2本語") < pos("にほんご"), "{surfs:?}");
        assert!(pos("2本後") < pos("にほんご"), "{surfs:?}");

        // Case 2: にせんねん — close-cost 2千年 stays ahead of split 似専念 and demoted 2戦年;
        // high-cost 2戦年 demotes behind split 似専念 and stays ahead of script forms.
        let reading = Reading::untyped("にせんねん");
        let segs = engine.convert(&reading, 0..reading.len());
        let surfs: Vec<&str> = segs[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
        assert_eq!(surfs[0], "二千年");
        assert_eq!(surfs[1], "2千年", "{surfs:?}");
        assert!(pos("似専念") < pos("2戦年"), "{surfs:?}");
        assert!(pos("2戦年") < pos("にせんねん"), "{surfs:?}");

        // Case 3: いちばんめ — best is digit Composed `1番目`, so high-cost 3-word `1番芽`
        // (b=0) is NOT demoted behind split `一番眼` (b=1).
        let reading = Reading::untyped("いちばんめ");
        let segs = engine.convert(&reading, 0..reading.len());
        let surfs: Vec<&str> = segs[0]
            .candidates
            .iter()
            .map(|c| c.surface.as_str())
            .collect();
        let pos = |s: &str| surfs.iter().position(|&x| x == s).unwrap();
        assert_eq!(surfs[0], "1番目");
        assert!(pos("1番芽") < pos("一番眼"), "{surfs:?}");
    }

    #[test]
    fn morphosyntax_penalties_enforce_all_four_rules_and_keep_valid_forms_intact() {
        use crate::dict::ranking::{
            DEFAULT_W_BOS_FUNC, DEFAULT_W_DANGLING_GARU, DEFAULT_W_INVALID_HOJO,
            DEFAULT_W_MID_SHUJOSHI, POS_OTHER,
        };

        // POS ids mirror the 12 classes directly (0=BOS/EOS/OTHER .. 11=SYMBOL).
        let n = 12usize;
        let pos_classes: Vec<u8> = (0..n as u8).collect();
        let mut connection = vec![200i16; n * n];
        // Make common grammatical transitions low-cost.
        for &(r, l) in &[
            (POS_VERB, POS_AUX),
            (POS_VERB, POS_VERB_HOJO_CONTRACTED),
            (POS_VERB, POS_PART_CONJ),
            (POS_VERB, POS_PART_CASE_TOPIC),
            (POS_PART_CONJ, POS_VERB_HOJO),
            (POS_PART_CONJ, POS_VERB_HOJO_CONTRACTED),
            (POS_PART_CASE_TOPIC, POS_VERB_HOJO_POLITE),
            (POS_AUX, POS_PART_CASE_TOPIC),
            (POS_ADJ_GARU, POS_PART_FINAL),
            (POS_PART_FINAL, POS_VERB_HOJO_CONTRACTED),
            (POS_VERB_HOJO_CONTRACTED, POS_SYMBOL),
            (POS_OTHER, POS_VERB),
            (POS_OTHER, POS_VERB_HOJO_CONTRACTED),
        ] {
            connection[usize::from(r) * n + usize::from(l)] = 0;
        }
        connection[usize::from(POS_AUX) * n + usize::from(POS_AUX)] = 1000;
        let mut boundary = vec![true; n * n];
        for &(r, l) in &[
            (POS_VERB, POS_AUX),
            (POS_VERB, POS_VERB_HOJO_CONTRACTED),
            (POS_VERB, POS_PART_CONJ),
            (POS_VERB, POS_PART_CASE_TOPIC),
            (POS_PART_CONJ, POS_VERB_HOJO),
            (POS_PART_CONJ, POS_VERB_HOJO_CONTRACTED),
            (POS_AUX, POS_PART_CASE_TOPIC),
            (POS_VERB_HOJO_CONTRACTED, POS_SYMBOL),
        ] {
            boundary[usize::from(r) * n + usize::from(l)] = false;
        }

        let specials = Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 0,
                right: 0,
                cost: 6000,
            },
            unknown_kana_per_char: 2000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 0,
                right: 0,
                cost: 1000,
            },
            literal: WordClass {
                left: 0,
                right: 0,
                cost: 1000,
            },
            symbol: WordClass {
                left: u16::from(POS_SYMBOL),
                right: u16::from(POS_SYMBOL),
                cost: 500,
            },
            path_cost_margin: 7000,
        };
        let entries = [
            // Case 1: こうかてた (効果 + てた [contracted hojo after noun] vs こう + 勝て + た)
            ("こうか", "効果", POS_OTHER, 1000),
            ("てた", "てた", POS_VERB_HOJO_CONTRACTED, 1000),
            ("こう", "こう", POS_OTHER, 1300),
            ("かて", "勝て", POS_VERB, 1000),
            ("た", "た", POS_AUX, 300),
            // Controls: こうかでた (効果 + 出た) & こうかあった (効果 + あった)
            ("で", "出", POS_VERB, 1000),
            ("あっ", "あっ", POS_VERB, 1000),
            // Case 2: でたのしってる？ (で[AUX BOS] + 楽し[ADJ_GARU] + っ[PART_FINAL] + てる[CONTRACTED] + ？
            //   vs 出[VERB] + た[AUX] + の[PART_CASE_TOPIC] + 知っ[VERB] + てる[CONTRACTED] + ？)
            ("で", "で", POS_AUX, 300),
            ("たのし", "楽し", POS_ADJ_GARU, 400),
            ("っ", "っ", POS_PART_FINAL, 400),
            ("てる", "てる", POS_VERB_HOJO_CONTRACTED, 400),
            ("？", "？", POS_SYMBOL, 200),
            ("の", "の", POS_PART_CASE_TOPIC, 400),
            ("しっ", "知っ", POS_VERB, 1200),
        ];
        let build_with = |with_morph: bool| {
            let parts = Parts {
                label: "morph-test".to_owned(),
                specials,
                right_count: n,
                left_count: n,
                connection: connection.clone(),
                boundary: boundary.clone(),
                entries: entries
                    .iter()
                    .map(|&(r, s, cls, cost)| PartEntry {
                        reading: r.to_owned(),
                        surface: s.to_owned(),
                        left: u16::from(cls),
                        right: u16::from(cls),
                        cost,
                    })
                    .collect(),
                ranking: Some(RankingParts {
                    config: RankingConfig {
                        morphosyntax: with_morph,
                        ..RankingConfig::default()
                    },
                    pos_classes: if with_morph {
                        pos_classes.clone()
                    } else {
                        Vec::new()
                    },
                    // Include one dummy pref so v1 (without morphosyntax) still has a ranking section.
                    preferences: vec![pref("効果", "こうか", 1)],
                    ..RankingParts::default()
                }),
            };
            let compiled = build(parts).unwrap();
            let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
            assert_eq!(dict.verify(), Ok(()));
            dict
        };

        // Without morphosyntax (v1 ranking): lower-cost ungrammatical parses win.
        let dict_v1 = build_with(false);
        assert_eq!(dict_v1.ranking_info().unwrap().version, 1);
        assert!(!dict_v1.ranking_view().unwrap().morphosyntax());
        let engine_v1 = Engine::with_dictionary(dict_v1);
        assert_eq!(shown(&engine_v1, "こうかてた"), "効果｜てた");
        assert_eq!(
            shown(&engine_v1, "でたのしってる？"),
            "で｜楽し｜っ｜てる？"
        );

        // With morphosyntax (v2 ranking): structural penalties fix both while
        // keeping controls untouched and never banning any candidate.
        let dict_v2 = build_with(true);
        assert_eq!(dict_v2.ranking_info().unwrap().version, 2);
        assert!(dict_v2.ranking_view().unwrap().morphosyntax());
        let engine_v2 = Engine::with_dictionary(dict_v2.clone());
        assert_eq!(shown(&engine_v2, "こうかてた"), "こう｜勝てた");
        assert_eq!(shown(&engine_v2, "でたのしってる？"), "出たの｜知ってる？");
        assert_eq!(shown(&engine_v2, "こうかでた"), "効果｜出た");
        assert_eq!(shown(&engine_v2, "こうかあった"), "効果｜あった");

        // Direct rule-by-rule verification of morphosyntax_penalty:
        let rv = dict_v2.ranking_view().unwrap();
        let word = |r: &str, s: &str, cls: u16| Word {
            reading: r.to_owned(),
            surface: s.to_owned(),
            left: cls,
            right: cls,
            cost: 0,
            from_dictionary: true,
        };
        let path_of = |words: Vec<Word>, segments: &[(usize, usize)]| SentencePath {
            cost: 0,
            words,
            segments: segments.iter().map(|&(a, b)| a..b).collect(),
        };

        // Rule 1a: polite hojo exempt after case/topic particle (を + ください), penalized after noun.
        let polite_ok = path_of(
            vec![
                word("を", "を", u16::from(POS_PART_CASE_TOPIC)),
                word("ください", "ください", u16::from(POS_VERB_HOJO_POLITE)),
            ],
            &[(0, 1), (1, 2)],
        );
        assert_eq!(morphosyntax_penalty(rv, &polite_ok), 0);
        let polite_bad = path_of(
            vec![
                word("ほん", "本", u16::from(POS_OTHER)),
                word("ください", "ください", u16::from(POS_VERB_HOJO_POLITE)),
            ],
            &[(0, 1), (1, 2)],
        );
        assert_eq!(
            morphosyntax_penalty(rv, &polite_bad),
            i64::from(DEFAULT_W_INVALID_HOJO)
        );

        // Rule 1b: contracted hojo after verb without boundary is valid (0), with boundary is penalized.
        let contr_ok = path_of(
            vec![
                word("しっ", "知っ", u16::from(POS_VERB)),
                word("てる", "てる", u16::from(POS_VERB_HOJO_CONTRACTED)),
            ],
            &[(0, 2)],
        );
        assert_eq!(morphosyntax_penalty(rv, &contr_ok), 0);
        let contr_bnd = path_of(
            vec![
                word("しっ", "知っ", u16::from(POS_VERB)),
                word("てる", "てる", u16::from(POS_VERB_HOJO_CONTRACTED)),
            ],
            &[(0, 1), (1, 2)],
        );
        assert_eq!(
            morphosyntax_penalty(rv, &contr_bnd),
            i64::from(DEFAULT_W_INVALID_HOJO)
        );

        // Rule 2: BOS aux / conj / final particle penalized; BOS verb/noun is 0.
        for cls in [POS_AUX, POS_PART_CONJ, POS_PART_FINAL] {
            let bos_bad = path_of(vec![word("で", "で", u16::from(cls))], &[(0, 1)]);
            assert_eq!(
                morphosyntax_penalty(rv, &bos_bad),
                i64::from(DEFAULT_W_BOS_FUNC)
            );
        }

        // Rule 3: ガル接続 followed by が* is valid (0); otherwise penalized.
        let garu_ok = path_of(
            vec![
                word("たのし", "楽し", u16::from(POS_ADJ_GARU)),
                word("がる", "がる", u16::from(POS_VERB)),
            ],
            &[(0, 2)],
        );
        assert_eq!(morphosyntax_penalty(rv, &garu_ok), 0);
        let garu_bad = path_of(
            vec![word("たのし", "楽し", u16::from(POS_ADJ_GARU))],
            &[(0, 1)],
        );
        assert_eq!(
            morphosyntax_penalty(rv, &garu_bad),
            i64::from(DEFAULT_W_DANGLING_GARU)
        );

        // Rule 4: 終助詞 before EOS / symbol / final / quotative (と/って/なんて) is 0; before noun is penalized.
        for (next_r, next_cls, expected) in [
            ("？", POS_SYMBOL, 0),
            ("ね", POS_PART_FINAL, 0),
            ("と", POS_PART_CASE_TOPIC, 0),
            ("って", POS_PART_CASE_TOPIC, 0),
            ("なんて", POS_PART_CASE_TOPIC, 0),
            ("ほん", POS_OTHER, i64::from(DEFAULT_W_MID_SHUJOSHI)),
        ] {
            let p = path_of(
                vec![
                    word("いく", "行く", u16::from(POS_VERB)),
                    word("よ", "よ", u16::from(POS_PART_FINAL)),
                    word(next_r, next_r, u16::from(next_cls)),
                ],
                &[(0, 2), (2, 3)],
            );
            assert_eq!(morphosyntax_penalty(rv, &p), expected, "next={next_r}");
        }

        // Out-of-range POS id safely maps to POS_OTHER without panicking.
        let oor = path_of(vec![word("あ", "あ", 9999)], &[(0, 1)]);
        assert_eq!(morphosyntax_penalty(rv, &oor), 0);
    }

    #[test]
    fn katakana_cue_does_not_prefix_match_longer_katakana_loanword() {
        let dict = synthetic_dict(
            &[
                ("びる", "ビル", 1, 1000),
                ("ど", "ド", 1, 1000),
                ("びるど", "ビルド", 1, 1000),
                ("まち", "街", 1, 1000),
                ("まち", "待ち", 1, 900),
            ],
            Some(RankingParts {
                config: RankingConfig::default(),
                pairs: vec![RankingPair {
                    target_surface: "街".to_owned(),
                    target_reading: "まち".to_owned(),
                    cue_surface: "ビル".to_owned(),
                    cue_reading: "びる".to_owned(),
                    position: PairPosition::Either,
                    weight: 3,
                }],
                preferences: Vec::new(),
                pos_classes: Vec::new(),
            }),
        );
        let dv = dict.view();
        let rv = dv.ranking().expect("ranking");

        let mut cache = HashMap::new();
        // Exact katakana cue ("ビル") fires pair bonus for "街".
        let biru_bonus = score_span(
            dv,
            rv,
            &[("ビル", "びる"), ("街", "まち")],
            0..2,
            None,
            &mut cache,
        );
        assert_eq!(
            biru_bonus,
            3 * i64::from(RankingConfig::default().pair_bonus)
        );

        // Longer katakana loanword ("ビルド") must NOT match "ビル" (neither via
        // katakana prefix matching nor via pure-katakana decomposition "ビル"+"ド").
        let build_bonus = score_span(
            dv,
            rv,
            &[("ビルド", "びるど"), ("街", "まち")],
            0..2,
            None,
            &mut cache,
        );
        assert_eq!(build_bonus, 0);
    }

    #[test]
    fn detached_kana_digit_guard_treats_trailing_particle_as_detached_not_counter() {
        use crate::dict::compile::{build, PartEntry, Parts};
        use crate::dict::ranking::POS_OTHER;
        use crate::dict::{Image, Specials, WordClass};

        // POS 0: BOS/EOS, POS 1: number (`2`), POS 2: particle (`は`),
        // POS 3: counter (`人`), POS 4: verb (`行く`), POS 5: particle (`に`).
        let n = 6usize;
        let connection = vec![100i16; n * n];
        let mut boundary = vec![true; n * n];
        // Particle `は` attaches without boundary to both `2` and `に` (Mozc `* ^助詞 false`).
        boundary[n + 2] = false;
        boundary[5 * n + 2] = false;
        // Counter `人` attaches without boundary to `2`.
        boundary[n + 3] = false;
        boundary[3 * n + 2] = false;

        let specials = Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 0,
                right: 0,
                cost: 6_000,
            },
            unknown_kana_per_char: 2_000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 1,
                right: 1,
                cost: 1_000,
            },
            literal: WordClass {
                left: 0,
                right: 0,
                cost: 1_000,
            },
            symbol: WordClass {
                left: 0,
                right: 0,
                cost: 1_000,
            },
            path_cost_margin: 7_000,
        };
        let entries = vec![
            PartEntry {
                reading: "に".into(),
                surface: "2".into(),
                left: 1,
                right: 1,
                cost: 900,
            },
            PartEntry {
                reading: "に".into(),
                surface: "に".into(),
                left: 5,
                right: 5,
                cost: 1_800,
            },
            PartEntry {
                reading: "は".into(),
                surface: "は".into(),
                left: 2,
                right: 2,
                cost: 500,
            },
            PartEntry {
                reading: "にん".into(),
                surface: "人".into(),
                left: 3,
                right: 3,
                cost: 800,
            },
            PartEntry {
                reading: "いく".into(),
                surface: "行く".into(),
                left: 4,
                right: 4,
                cost: 1_000,
            },
        ];
        let pos_classes = vec![
            POS_OTHER,
            POS_OTHER,
            POS_PART_CASE_TOPIC,
            POS_OTHER,
            POS_VERB,
            POS_PART_CASE_TOPIC,
        ];
        let compiled = build(Parts {
            label: "digit-part-guard".into(),
            specials,
            right_count: n,
            left_count: n,
            connection,
            boundary,
            entries,
            ranking: Some(RankingParts {
                config: RankingConfig::default(),
                pairs: Vec::new(),
                preferences: vec![pref("行く", "いく", 1)],
                pos_classes,
            }),
        })
        .unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let engine = Engine::with_dictionary(dict);

        // `にはいく` -> `には｜行く` (NOT `2は｜行く`), even though `2` is 900 cheaper than `に`.
        assert_eq!(shown(&engine, "にはいく"), "には｜行く");
        // Counter attachment `ににんはいく` -> `2人は｜行く` remains completely untouched.
        assert_eq!(shown(&engine, "ににんはいく"), "2人は｜行く");
    }

    #[test]
    fn bound_prefix_bridges_across_single_inline_ascii_identifier_without_adversarial_leakage() {
        use crate::composer::Reading;
        use crate::dict::compile::{build, PartEntry, Parts};
        use crate::dict::ranking::POS_OTHER;
        use crate::dict::{Image, Specials, WordClass};

        // POS 0: BOS/EOS/Literal, POS 1: bound noun-prefix (`接頭詞,名詞接続`, `旧`),
        // POS 2: common nominal (`退役`, `体液`, `血液`), POS 3: particle (`の`, `だけ`).
        let n = 4usize;
        let connection = vec![100i16; n * n];
        let mut boundary = vec![true; n * n];
        // Mozc `接頭詞,名詞接続 * false`: bound prefix attaches without bunsetsu boundary.
        for dst in 0..n {
            boundary[n + dst] = false;
        }
        // Particle attaches to preceding word without boundary.
        for src in 0..n {
            boundary[src * n + 3] = false;
        }

        let specials = Specials {
            bos_right: 0,
            eos_left: 0,
            unknown_kana: WordClass {
                left: 0,
                right: 0,
                cost: 8_000,
            },
            unknown_kana_per_char: 2_000,
            unknown_kana_max_chars: 6,
            number: WordClass {
                left: 0,
                right: 0,
                cost: 1_000,
            },
            literal: WordClass {
                left: 0,
                right: 0,
                cost: 1_000,
            },
            symbol: WordClass {
                left: 0,
                right: 0,
                cost: 1_000,
            },
            path_cost_margin: 8_000,
        };
        let entries = vec![
            PartEntry {
                reading: "きゅう".into(),
                surface: "旧".into(),
                left: 1,
                right: 1,
                cost: 1_400,
            },
            PartEntry {
                reading: "けつえき".into(),
                surface: "血液".into(),
                left: 2,
                right: 2,
                cost: 2_000,
            },
            // Make `体液` cheaper statically so `退役` only wins when `旧` pair bonus bridges.
            PartEntry {
                reading: "たいえき".into(),
                surface: "体液".into(),
                left: 2,
                right: 2,
                cost: 3_000,
            },
            PartEntry {
                reading: "たいえき".into(),
                surface: "退役".into(),
                left: 2,
                right: 2,
                cost: 4_200,
            },
            PartEntry {
                reading: "の".into(),
                surface: "の".into(),
                left: 3,
                right: 3,
                cost: 500,
            },
            PartEntry {
                reading: "だけ".into(),
                surface: "だけ".into(),
                left: 3,
                right: 3,
                cost: 600,
            },
        ];
        let pos_classes = vec![POS_OTHER, POS_OTHER, POS_NOMINAL, POS_PART_CASE_TOPIC];
        let compiled = build(Parts {
            label: "ascii-id-bridge".into(),
            specials,
            right_count: n,
            left_count: n,
            connection,
            boundary,
            entries,
            ranking: Some(RankingParts {
                config: RankingConfig::default(),
                pairs: vec![
                    RankingPair {
                        target_surface: "退役".into(),
                        target_reading: "たいえき".into(),
                        cue_surface: "旧".into(),
                        cue_reading: "きゅう".into(),
                        position: PairPosition::Before,
                        weight: 3,
                    },
                    RankingPair {
                        target_surface: "体液".into(),
                        target_reading: "たいえき".into(),
                        cue_surface: "血液".into(),
                        cue_reading: "けつえき".into(),
                        position: PairPosition::Either,
                        weight: 3,
                    },
                ],
                preferences: Vec::new(),
                pos_classes,
            }),
        })
        .unwrap();
        let dict = Dictionary::from_image(Image::new(compiled.image)).unwrap();
        let engine = Engine::with_dictionary(dict);

        let convert_ctx = |ctx: Option<&str>, r_str: &str| -> String {
            let r = Reading::untyped(r_str);
            let plan = engine.plan_with_context_and_lm(&r, 0..r.len(), ctx, None);
            plan.segments.iter().map(|s| s.shown.as_str()).collect()
        };

        // Baseline without context prefers cheaper `体液だけ`.
        assert_eq!(convert_ctx(None, "たいえきだけ"), "体液だけ");

        // Positive bridges: direct prefix + inline ASCII identifier spans (with or without space / particle).
        assert_eq!(convert_ctx(Some("旧"), "たいえきだけ"), "退役だけ");
        assert_eq!(convert_ctx(Some("旧SWQoS"), "たいえきだけ"), "退役だけ");
        assert_eq!(
            convert_ctx(Some("このスレッドの、旧SWQoS "), "たいえきだけ"),
            "退役だけ"
        );
        assert_eq!(convert_ctx(Some("旧 API v2 "), "たいえきだけ"), "退役だけ");
        assert_eq!(convert_ctx(Some("旧 API v2 の"), "たいえき"), "退役");
        assert_eq!(convert_ctx(Some("旧SWQoS"), "のたいえき"), "の退役");
        assert_eq!(convert_ctx(Some("旧 v0.7.2 "), "たいえきだけ"), "退役だけ");
        assert_eq!(convert_ctx(Some("旧v0.7.2の"), "たいえき"), "退役");
        assert_eq!(convert_ctx(Some("旧 .sohlm の"), "たいえき"), "退役");
        assert_eq!(
            convert_ctx(Some("旧 API-v2.1 "), "たいえきだけ"),
            "退役だけ"
        );
        assert_eq!(convert_ctx(Some("旧 TLS 1.3 の"), "たいえき"), "退役");

        // Adversarial / boundary isolation checks:
        // 1. Standalone noun (`血液`, `is_boundary == true`) before ASCII ID must NOT bridge,
        //    and comma/ellipsis break (`旧、SWQoS `, `旧...`) or trailing space after Japanese (`旧 `) must NOT bridge.
        assert_eq!(convert_ctx(Some("旧、SWQoS "), "たいえきだけ"), "体液だけ");
        assert_eq!(convert_ctx(Some("旧..."), "たいえきだけ"), "体液だけ");
        assert_eq!(convert_ctx(Some("旧 "), "たいえきだけ"), "体液だけ");
        assert_eq!(
            convert_ctx(Some("旧 one two three four five six "), "たいえきだけ"),
            "体液だけ"
        );
        assert_eq!(
            convert_ctx(
                Some("旧 This is an unrelated multi word English clause "),
                "たいえきだけ"
            ),
            "体液だけ"
        );
        // 2. Non-prefix noun `血液 CSV ` / `血液の CSV ` must NOT forward `血液` across `CSV`!
        let _ = Reading::untyped("たいえきだけ");
        let dv = engine.dictionary.view();
        let lw_adv1 = extract_intra_clause_left_words(dv, Some("血液 CSV "), Some("血液 CSV"));
        let lw_adv2 = extract_intra_clause_left_words(dv, Some("血液の CSV "), Some("血液の CSV"));
        let mk_word = |r: &str, s: &str, id: u16| Word {
            reading: r.to_owned(),
            surface: s.to_owned(),
            left: id,
            right: id,
            cost: 1_000,
            from_dictionary: true,
        };
        let paths = vec![
            SentencePath {
                words: vec![mk_word("たいえき", "体液", 2)],
                segments: std::iter::once(0..1).collect(),
                cost: 1_000,
            },
            SentencePath {
                words: vec![mk_word("たいえき", "退役", 2)],
                segments: std::iter::once(0..1).collect(),
                cost: 1_000,
            },
        ];
        assert_eq!(
            intra_clause_sentence_pair_deltas(&engine.dictionary, &paths, &lw_adv1),
            vec![0, 0]
        );
        assert_eq!(
            intra_clause_sentence_pair_deltas(&engine.dictionary, &paths, &lw_adv2),
            vec![0, 0]
        );
    }
}
