//! Left-context sub-clause tokenization and inline ASCII identifier coalescing for `PairRanker`.

use crate::context::trailing_suffix;
use crate::dict::ranking::{POS_AUX, POS_OTHER, POS_PART_CONJ};
use crate::dict::{IndexKind, View};
use crate::lattice::Lattice;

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
pub(super) fn is_bridging_particle_surface(surface: &str, reading: &str, pos_cls: u8) -> bool {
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
