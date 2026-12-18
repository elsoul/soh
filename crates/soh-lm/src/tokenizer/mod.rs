//! Pure-Rust SentencePiece Unigram Viterbi tokenizer with Darts
//! `precompiled_charsmap` (`nmt_nfkc`) normalization.
//!
//! Zero external dependencies; reproduces `sentencepiece` `EncodeAsIds`
//! bit-for-bit on Japanese, ASCII, fullwidth/halfwidth, punctuation,
//! whitespace, and unknown characters.

mod charsmap;
#[cfg(test)]
mod tests;

use crate::format::{
    Header, LmError, RawPiece, PIECE_TYPE_BYTE, PIECE_TYPE_NORMAL, PIECE_TYPE_USER_DEFINED,
};

use charsmap::{parse_byte_piece, CharsMap};

const UNK_PENALTY: f32 = 10.0;
const NO_PIECE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct TrieNode {
    edges_start: u32,
    edges_len: u32,
    piece_id: u32,
    score: f32,
}

/// Compact read-only prefix trie + normalizer for SentencePiece / Unigram.
#[derive(Clone, Debug)]
pub(crate) struct Tokenizer {
    nodes: Vec<TrieNode>,
    edges: Vec<(char, u32)>,
    charsmap: Option<CharsMap>,
    byte_tokens: Option<[u32; 256]>,
    dummy_prefix_content_chars: Vec<u16>,
    bos_id: u32,
    unk_id: u32,
    unk_score: f32,
    do_lower_case: bool,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

struct BuildNode {
    children: Vec<(char, usize)>,
    piece_id: u32,
    score: f32,
}

impl BuildNode {
    fn new() -> Self {
        Self {
            children: Vec::new(),
            piece_id: NO_PIECE,
            score: 0.0,
        }
    }
}

impl Tokenizer {
    pub(crate) fn build(
        header: &Header,
        pieces: &[RawPiece<'_>],
        charsmap_raw: &[u8],
    ) -> Result<Self, LmError> {
        let charsmap = CharsMap::parse(charsmap_raw)?;
        let byte_fallback = header.byte_fallback();
        let mut byte_table = [0u32; 256];
        let mut byte_seen = [false; 256];

        let mut build_nodes = vec![BuildNode::new()];
        let mut min_normal_score = 0.0f32;
        let mut saw_normal = false;
        let mut min_all_score = 0.0f32;
        let mut saw_any = false;
        let dummy_ch = if header.escape_whitespaces() {
            '\u{2581}'
        } else {
            ' '
        };
        let mut dummy_prefix_content_chars = vec![u16::MAX; header.vocab_size as usize];

        for p in pieces {
            if !saw_any || p.score < min_all_score {
                min_all_score = p.score;
                saw_any = true;
            }
            if byte_fallback && p.piece_type == PIECE_TYPE_BYTE {
                let b = parse_byte_piece(p.text).ok_or(LmError::BadTokenizer)?;
                if byte_seen[usize::from(b)] {
                    return Err(LmError::BadTokenizer);
                }
                byte_seen[usize::from(b)] = true;
                byte_table[usize::from(b)] = p.id;
                continue;
            }
            let is_normal = p.piece_type == PIECE_TYPE_NORMAL;
            let is_user = p.piece_type == PIECE_TYPE_USER_DEFINED;
            if (!is_normal && !is_user) || p.text.is_empty() {
                continue;
            }
            if header.add_dummy_prefix() && p.text.starts_with(dummy_ch) {
                if let Some(slot) = dummy_prefix_content_chars.get_mut(p.id as usize) {
                    let content_len = p.text.chars().count().saturating_sub(1);
                    *slot = u16::try_from(content_len).unwrap_or(u16::MAX - 1);
                }
            }
            let score = if is_user { 0.0 } else { p.score };
            if is_normal && (!saw_normal || score < min_normal_score) {
                min_normal_score = score;
                saw_normal = true;
            }
            let mut cur = 0usize;
            for ch in p.text.chars() {
                let next = match build_nodes[cur]
                    .children
                    .binary_search_by_key(&ch, |&(c, _)| c)
                {
                    Ok(pos) => build_nodes[cur].children[pos].1,
                    Err(pos) => {
                        let new_idx = build_nodes.len();
                        build_nodes.push(BuildNode::new());
                        build_nodes[cur].children.insert(pos, (ch, new_idx));
                        new_idx
                    }
                };
                cur = next;
            }
            if build_nodes[cur].piece_id == NO_PIECE {
                build_nodes[cur].piece_id = p.id;
                build_nodes[cur].score = score;
            }
        }

        let byte_tokens = if byte_fallback {
            if byte_seen.iter().any(|&seen| !seen) {
                return Err(LmError::BadTokenizer);
            }
            Some(byte_table)
        } else {
            None
        };

        let total_edges: usize = build_nodes.iter().map(|n| n.children.len()).sum();
        let mut nodes = Vec::with_capacity(build_nodes.len());
        let mut edges = Vec::with_capacity(total_edges);
        for bn in build_nodes {
            let edges_start = u32::try_from(edges.len()).map_err(|_| LmError::BadTokenizer)?;
            let edges_len = u32::try_from(bn.children.len()).map_err(|_| LmError::BadTokenizer)?;
            for (ch, target) in bn.children {
                let target_u32 = u32::try_from(target).map_err(|_| LmError::BadTokenizer)?;
                edges.push((ch, target_u32));
            }
            nodes.push(TrieNode {
                edges_start,
                edges_len,
                piece_id: bn.piece_id,
                score: bn.score,
            });
        }

        let min_score = if byte_fallback {
            min_all_score
        } else {
            min_normal_score
        };

        Ok(Tokenizer {
            nodes,
            edges,
            charsmap,
            byte_tokens,
            dummy_prefix_content_chars,
            bos_id: header.bos_id,
            unk_id: header.unk_id,
            unk_score: min_score - UNK_PENALTY,
            do_lower_case: header.do_lower_case(),
            add_dummy_prefix: header.add_dummy_prefix(),
            remove_extra_whitespaces: header.remove_extra_whitespaces(),
            escape_whitespaces: header.escape_whitespaces(),
        })
    }

    #[inline]
    fn step(&self, node_idx: usize, ch: char) -> Option<usize> {
        let node = self.nodes[node_idx];
        let start = node.edges_start as usize;
        let end = start + node.edges_len as usize;
        let slice = &self.edges[start..end];
        slice
            .binary_search_by_key(&ch, |&(c, _)| c)
            .ok()
            .map(|pos| slice[pos].1 as usize)
    }

    /// Returns the number of content characters absorbed after the dummy
    /// prefix (`'▁'` or `' '`) in the first post-`BOS` token of `text` (`0` for
    /// a bare standalone `"▁"` token, `k >= 1` for `"▁{k chars}"`), or `None`
    /// when `add_dummy_prefix` is disabled.
    pub(crate) fn bos_dummy_prefix_content_chars(&self, text: &str) -> Option<usize> {
        if !self.add_dummy_prefix {
            return None;
        }
        if text.is_empty() || text.chars().next().is_some_and(char::is_whitespace) {
            return Some(0);
        }
        let head = match text.char_indices().nth(32) {
            Some((b, _)) => &text[..b],
            None => text,
        };
        let ids = self.encode(head, true);
        let &first_id = ids.get(1)?;
        let &len = self.dummy_prefix_content_chars.get(first_id as usize)?;
        (len != u16::MAX).then_some(usize::from(len))
    }

    /// Encodes `text` into token IDs via exact SentencePiece / Unigram Viterbi
    /// decoding (with optional UTF-8 byte fallback for `.sohlm` v2). Prepends
    /// `bos_id` when `add_bos` is true.
    pub(crate) fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let norm = self.normalize(text);
        if norm.is_empty() {
            return if add_bos {
                vec![self.bos_id]
            } else {
                Vec::new()
            };
        }

        let chars: Vec<char> = norm.chars().collect();
        let n = chars.len();

        if let Some(ref byte_table) = self.byte_tokens {
            let unk_score = f64::from(self.unk_score);
            let mut best_score = vec![f64::NEG_INFINITY; n + 1];
            let mut best_prev = vec![0usize; n + 1];
            let mut best_id = vec![NO_PIECE; n + 1];
            best_score[0] = 0.0;

            for i in 0..n {
                let sc_i = best_score[i];
                if !sc_i.is_finite() {
                    continue;
                }
                let mut has_single = false;
                let mut cur = 0usize;
                for (offset, &ch) in chars[i..].iter().enumerate() {
                    let Some(next) = self.step(cur, ch) else {
                        break;
                    };
                    cur = next;
                    let node = self.nodes[cur];
                    if node.piece_id != NO_PIECE {
                        if offset == 0 {
                            has_single = true;
                        }
                        let end = i + offset + 1;
                        let cand = sc_i + f64::from(node.score);
                        if cand > best_score[end] {
                            best_score[end] = cand;
                            best_prev[end] = i;
                            best_id[end] = node.piece_id;
                        }
                    }
                }
                if !has_single {
                    let cand = sc_i + unk_score;
                    if cand > best_score[i + 1] {
                        best_score[i + 1] = cand;
                        best_prev[i + 1] = i;
                        best_id[i + 1] = NO_PIECE;
                    }
                }
            }

            let mut steps: Vec<(usize, u32)> = Vec::with_capacity(n);
            let mut cur = n;
            while cur > 0 {
                let prev = best_prev[cur];
                steps.push((prev, best_id[cur]));
                cur = prev;
            }
            steps.reverse();

            let mut out = Vec::with_capacity(steps.len() + usize::from(add_bos));
            if add_bos {
                out.push(self.bos_id);
            }
            let mut utf8_buf = [0u8; 4];
            for (prev, pid) in steps {
                if pid == NO_PIECE {
                    let encoded = chars[prev].encode_utf8(&mut utf8_buf);
                    for &b in encoded.as_bytes() {
                        out.push(byte_table[usize::from(b)]);
                    }
                } else {
                    out.push(pid);
                }
            }
            return out;
        }

        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut best_prev = vec![0usize; n + 1];
        let mut best_id = vec![self.unk_id; n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            let sc_i = best_score[i];
            if !sc_i.is_finite() {
                continue;
            }
            let mut has_single = false;
            let mut cur = 0usize;
            for (offset, &ch) in chars[i..].iter().enumerate() {
                let Some(next) = self.step(cur, ch) else {
                    break;
                };
                cur = next;
                let node = self.nodes[cur];
                if node.piece_id != NO_PIECE {
                    if offset == 0 {
                        has_single = true;
                    }
                    let end = i + offset + 1;
                    let cand = sc_i + node.score;
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        best_prev[end] = i;
                        best_id[end] = node.piece_id;
                    }
                }
            }
            if !has_single {
                let cand = sc_i + self.unk_score;
                if cand > best_score[i + 1] {
                    best_score[i + 1] = cand;
                    best_prev[i + 1] = i;
                    best_id[i + 1] = self.unk_id;
                }
            }
        }

        let mut rev = Vec::with_capacity(n + usize::from(add_bos));
        let mut cur = n;
        while cur > 0 {
            rev.push(best_id[cur]);
            cur = best_prev[cur];
        }
        rev.reverse();

        // Fuse consecutive unknown tokens (SentencePiece default `fuse_unk`).
        let mut out = Vec::with_capacity(rev.len() + usize::from(add_bos));
        if add_bos {
            out.push(self.bos_id);
        }
        for tid in rev {
            if tid == self.unk_id && out.last().copied() == Some(self.unk_id) {
                continue;
            }
            out.push(tid);
        }
        out
    }
}
