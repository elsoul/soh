//! Pure-Rust SentencePiece Unigram Viterbi tokenizer with Darts
//! `precompiled_charsmap` (`nmt_nfkc`) normalization.
//!
//! Zero external dependencies; reproduces `sentencepiece` `EncodeAsIds`
//! bit-for-bit on Japanese, ASCII, fullwidth/halfwidth, punctuation,
//! whitespace, and unknown characters.

use crate::format::{
    u32_at, Header, LmError, RawPiece, PIECE_TYPE_BYTE, PIECE_TYPE_NORMAL, PIECE_TYPE_USER_DEFINED,
};

const UNK_PENALTY: f32 = 10.0;
const NO_PIECE: u32 = u32::MAX;

/// Validated SentencePiece Darts double-array `precompiled_charsmap`.
#[derive(Clone, Debug)]
struct CharsMap {
    trie: Vec<u32>,
    pool: Vec<u8>,
}

impl CharsMap {
    fn parse(raw: &[u8]) -> Result<Option<Self>, LmError> {
        if raw.is_empty() {
            return Ok(None);
        }
        if raw.len() < 4 {
            return Err(LmError::BadTokenizer);
        }
        let trie_size = u32_at(raw, 0).ok_or(LmError::BadTokenizer)? as usize;
        if trie_size < 4 || !trie_size.is_multiple_of(4) {
            return Err(LmError::BadTokenizer);
        }
        let pool_start = 4usize.checked_add(trie_size).ok_or(LmError::BadTokenizer)?;
        if pool_start > raw.len() {
            return Err(LmError::BadTokenizer);
        }
        let mut trie = Vec::with_capacity(trie_size / 4);
        for &chunk in raw[4..pool_start].as_chunks::<4>().0 {
            trie.push(u32::from_le_bytes(chunk));
        }
        let pool = raw[pool_start..].to_vec();
        if !pool.is_empty() && pool.last() != Some(&0) {
            return Err(LmError::BadTokenizer);
        }
        Ok(Some(CharsMap { trie, pool }))
    }

    #[inline]
    fn has_leaf(unit: u32) -> bool {
        ((unit >> 8) & 1) != 0
    }

    #[inline]
    fn value(unit: u32) -> usize {
        (unit & ((1u32 << 31) - 1)) as usize
    }

    #[inline]
    fn label(unit: u32) -> u32 {
        unit & ((1u32 << 31) | 0xFF)
    }

    #[inline]
    fn offset(unit: u32) -> usize {
        ((unit >> 10) << ((unit & (1u32 << 9)) >> 6)) as usize
    }

    /// Longest prefix match in the Darts double-array trie. Returns
    /// `(consumed_bytes, replacement_str)`. Never panics even on malformed data.
    fn longest_prefix(&self, input: &[u8]) -> Option<(usize, &str)> {
        let mut node_pos = 0usize;
        let first_unit = *self.trie.first()?;
        node_pos ^= Self::offset(first_unit);
        let mut best: Option<(usize, &str)> = None;
        for (i, &byte) in input.iter().enumerate() {
            if byte == 0 {
                break;
            }
            node_pos ^= usize::from(byte);
            let Some(&unit) = self.trie.get(node_pos) else {
                break;
            };
            if Self::label(unit) != u32::from(byte) {
                break;
            }
            node_pos ^= Self::offset(unit);
            if Self::has_leaf(unit) {
                let Some(&leaf) = self.trie.get(node_pos) else {
                    break;
                };
                let val = Self::value(leaf);
                if let Some(tail) = self.pool.get(val..) {
                    if let Some(nul) = tail.iter().position(|&b| b == 0) {
                        if let Ok(s) = core::str::from_utf8(&tail[..nul]) {
                            best = Some((i + 1, s));
                        }
                    }
                }
            }
        }
        best
    }
}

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

    /// Normalizes `text` according to the model's `charsmap` and flags.
    pub(crate) fn normalize(&self, text: &str) -> String {
        let lowered_owned;
        let src = if self.do_lower_case {
            lowered_owned = text.to_lowercase();
            lowered_owned.as_str()
        } else {
            text
        };

        let mapped = if let Some(cm) = &self.charsmap {
            let raw = src.as_bytes();
            let mut out = String::with_capacity(src.len() + 4);
            let mut i = 0usize;
            while i < raw.len() {
                if let Some((consumed, repl)) = cm.longest_prefix(&raw[i..]) {
                    if consumed > 0 && src.is_char_boundary(i + consumed) {
                        out.push_str(repl);
                        i += consumed;
                        continue;
                    }
                }
                let ch = src[i..].chars().next().unwrap_or('\u{FFFD}');
                out.push(ch);
                i += ch.len_utf8();
            }
            out
        } else {
            src.to_owned()
        };

        let collapsed = if self.remove_extra_whitespaces {
            let mut out = String::with_capacity(mapped.len() + 4);
            let mut prev_space = true;
            for ch in mapped.chars() {
                let is_ws = if self.charsmap.is_some() {
                    ch == ' '
                } else {
                    ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\u{3000}'
                };
                if is_ws {
                    if !prev_space {
                        out.push(' ');
                        prev_space = true;
                    }
                } else {
                    out.push(ch);
                    prev_space = false;
                }
            }
            if out.ends_with(' ') {
                out.pop();
            }
            out
        } else {
            mapped
        };

        if collapsed.is_empty() {
            return collapsed;
        }

        let with_prefix = if self.add_dummy_prefix {
            let mut s = String::with_capacity(collapsed.len() + 4);
            s.push(' ');
            s.push_str(&collapsed);
            s
        } else {
            collapsed
        };

        if self.escape_whitespaces {
            with_prefix.replace(' ', "\u{2581}")
        } else {
            with_prefix
        }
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

/// Parses a `<0xHH>` byte-fallback piece name into its byte value `0x00..=0xFF`.
fn parse_byte_piece(text: &str) -> Option<u8> {
    let bytes = text.as_bytes();
    if bytes.len() != 6 || &bytes[0..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hex = core::str::from_utf8(&bytes[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        ARCH_GPT2, ARCH_LLAMA, FLAG_ADD_DUMMY_PREFIX, FLAG_BYTE_FALLBACK, FLAG_DO_LOWER_CASE,
        FLAG_ESCAPE_WHITESPACES, FLAG_REMOVE_EXTRA_WHITESPACES, FORMAT_VERSION_V2,
        PIECE_TYPE_CONTROL, PIECE_TYPE_UNKNOWN, QUANT_Q8_0,
    };

    fn test_header(flags: u16) -> Header {
        Header {
            version: 1,
            file_size: 128,
            checksum: 0,
            vocab_size: 8,
            n_positions: 16,
            n_embd: 8,
            n_layer: 1,
            n_head: 2,
            n_inner: 16,
            quant_kind: QUANT_Q8_0,
            flags,
            bos_id: 1,
            unk_id: 0,
            n_kv_head: 2,
            arch_kind: ARCH_GPT2,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            score_scale: 1.0,
        }
    }

    #[test]
    fn viterbi_prefers_higher_scoring_multi_char_piece_and_fuses_unks() {
        let header = test_header(
            FLAG_DO_LOWER_CASE
                | FLAG_ADD_DUMMY_PREFIX
                | FLAG_REMOVE_EXTRA_WHITESPACES
                | FLAG_ESCAPE_WHITESPACES,
        );
        let pieces = vec![
            RawPiece {
                id: 0,
                text: "<unk>",
                piece_type: PIECE_TYPE_UNKNOWN,
                score: 0.0,
            },
            RawPiece {
                id: 1,
                text: "<s>",
                piece_type: PIECE_TYPE_CONTROL,
                score: 0.0,
            },
            RawPiece {
                id: 2,
                text: "</s>",
                piece_type: PIECE_TYPE_CONTROL,
                score: 0.0,
            },
            RawPiece {
                id: 3,
                text: "▁",
                piece_type: PIECE_TYPE_NORMAL,
                score: -3.0,
            },
            RawPiece {
                id: 4,
                text: "漢",
                piece_type: PIECE_TYPE_NORMAL,
                score: -5.0,
            },
            RawPiece {
                id: 5,
                text: "字",
                piece_type: PIECE_TYPE_NORMAL,
                score: -5.0,
            },
            RawPiece {
                id: 6,
                text: "漢字",
                piece_type: PIECE_TYPE_NORMAL,
                score: -4.0,
            },
            RawPiece {
                id: 7,
                text: "▁abc",
                piece_type: PIECE_TYPE_NORMAL,
                score: -2.0,
            },
        ];
        let tok = Tokenizer::build(&header, &pieces, &[]).unwrap();

        // Multi-char 漢字 (-4.0) beats 漢 (-5.0) + 字 (-5.0) = -10.0.
        assert_eq!(tok.encode("漢字", false), vec![3, 6]);
        assert_eq!(tok.encode("漢字", true), vec![1, 3, 6]);

        // Lowercasing + whitespace collapsing + dummy prefix.
        assert_eq!(tok.encode("  ABC  ", false), vec![7]);
        assert_eq!(tok.encode("   ", false), Vec::<u32>::new());
        assert_eq!(tok.encode("   ", true), vec![1]);

        // Two consecutive unknown characters fuse into a single unk_id (0).
        assert_eq!(tok.encode("🍣🔥", false), vec![3, 0]);
        assert_eq!(tok.encode("🍣漢字🔥", false), vec![3, 0, 6, 0]);
    }

    #[test]
    fn crafted_charsmap_mid_utf8_match_does_not_panic() {
        // Build a minimal Darts trie matching the single leading byte 0xE6
        // (first byte of UTF-8 '漢' = [0xE6, 0xBC, 0xA2]) -> replacement "X".
        // Root at index 0 has offset 1 (1 << 10), so child for 0xE6 is at
        // index (1 ^ 0xE6) = 0xE7. That child has label 0xE6, has_leaf bit
        // (1 << 8), and offset 1 (1 << 10) -> leaf at index (0xE7 ^ 1) = 0xE6
        // with value 0 (offset 0 in norm_pool = "X\0").
        let mut trie = vec![0u32; 256];
        trie[0] = 1u32 << 10;
        trie[0xE7] = 0xE6u32 | (1u32 << 8) | (1u32 << 10);
        trie[0xE6] = 0u32; // leaf value = 0
        let pool = b"X\0";
        let trie_bytes = (trie.len() * 4) as u32;
        let mut raw = Vec::new();
        raw.extend_from_slice(&trie_bytes.to_le_bytes());
        for u in trie {
            raw.extend_from_slice(&u.to_le_bytes());
        }
        raw.extend_from_slice(pool);

        let header = test_header(FLAG_ADD_DUMMY_PREFIX | FLAG_ESCAPE_WHITESPACES);
        let pieces = vec![
            RawPiece {
                id: 0,
                text: "<unk>",
                piece_type: PIECE_TYPE_UNKNOWN,
                score: 0.0,
            },
            RawPiece {
                id: 1,
                text: "<s>",
                piece_type: PIECE_TYPE_CONTROL,
                score: 0.0,
            },
            RawPiece {
                id: 2,
                text: "</s>",
                piece_type: PIECE_TYPE_CONTROL,
                score: 0.0,
            },
            RawPiece {
                id: 3,
                text: "▁",
                piece_type: PIECE_TYPE_NORMAL,
                score: -3.0,
            },
            RawPiece {
                id: 4,
                text: "漢",
                piece_type: PIECE_TYPE_NORMAL,
                score: -4.0,
            },
            RawPiece {
                id: 5,
                text: "字",
                piece_type: PIECE_TYPE_NORMAL,
                score: -4.0,
            },
            RawPiece {
                id: 6,
                text: "漢字",
                piece_type: PIECE_TYPE_NORMAL,
                score: -3.5,
            },
            RawPiece {
                id: 7,
                text: "X",
                piece_type: PIECE_TYPE_NORMAL,
                score: -3.5,
            },
        ];
        let tok = Tokenizer::build(&header, &pieces, &raw).unwrap();
        // Mid-UTF-8 prefix match must be ignored safely without panicking.
        assert_eq!(tok.normalize("漢字"), "▁漢字");
        assert_eq!(tok.encode("漢字", false), vec![3, 6]);
    }

    #[test]
    fn byte_fallback_expands_unknown_utf8_and_rejects_missing_byte_piece() {
        let mut owned_names: Vec<String> = Vec::with_capacity(265);
        owned_names.push("<unk>".to_owned());
        owned_names.push("<s>".to_owned());
        owned_names.push("</s>".to_owned());
        for b in 0u16..256 {
            owned_names.push(format!("<0x{b:02X}>"));
        }
        owned_names.push("▁".to_owned()); // 259
        owned_names.push("a".to_owned()); // 260
        owned_names.push("A".to_owned()); // 261
        owned_names.push("傲慢".to_owned()); // 262 (multi-char whose 1st char has no single piece)
        owned_names.push("慢".to_owned()); // 263

        let mut pieces: Vec<RawPiece<'_>> = Vec::with_capacity(owned_names.len());
        pieces.push(RawPiece {
            id: 0,
            text: &owned_names[0],
            piece_type: PIECE_TYPE_UNKNOWN,
            score: -127.5,
        });
        pieces.push(RawPiece {
            id: 1,
            text: &owned_names[1],
            piece_type: PIECE_TYPE_CONTROL,
            score: -127.5,
        });
        pieces.push(RawPiece {
            id: 2,
            text: &owned_names[2],
            piece_type: PIECE_TYPE_CONTROL,
            score: -127.5,
        });
        for b in 0usize..256 {
            pieces.push(RawPiece {
                id: (3 + b) as u32,
                text: &owned_names[3 + b],
                piece_type: PIECE_TYPE_BYTE,
                score: -127.5,
            });
        }
        for (idx, sc) in [
            (259usize, -15.0f32),
            (260, -12.0),
            (261, -11.5),
            (262, -20.0),
            (263, -16.0),
        ] {
            pieces.push(RawPiece {
                id: idx as u32,
                text: &owned_names[idx],
                piece_type: PIECE_TYPE_NORMAL,
                score: sc,
            });
        }

        let mut header =
            test_header(FLAG_ADD_DUMMY_PREFIX | FLAG_ESCAPE_WHITESPACES | FLAG_BYTE_FALLBACK);
        header.version = FORMAT_VERSION_V2;
        header.arch_kind = ARCH_LLAMA;
        header.vocab_size = pieces.len() as u32;

        let tok = Tokenizer::build(&header, &pieces, &[]).expect("valid byte-fallback tokenizer");

        // Empty string -> [] (or [bos_id] with add_bos)
        assert_eq!(tok.encode("", false), Vec::<u32>::new());
        assert_eq!(tok.encode("", true), vec![1]);

        // Preserves case and spaces without collapsing
        assert_eq!(tok.normalize("A  a"), "▁A▁▁a");
        assert_eq!(tok.encode("A  a", false), vec![259, 261, 259, 259, 260]);

        // Leading newline still gets ▁ prefix (matching HF `(?<!\n)^`) and byte-falls-back 0x0A
        assert_eq!(tok.normalize("\na"), "▁\na");
        assert_eq!(tok.encode("\na", false), vec![259, 3 + 0x0A, 260]);

        // Emoji expands to all 4 UTF-8 bytes without fusing consecutive unknowns
        // '🍣' = [0xF0, 0x9F, 0x8D, 0xA3]
        assert_eq!(
            tok.encode("🍣", false),
            vec![259, 3 + 0xF0, 3 + 0x9F, 3 + 0x8D, 3 + 0xA3]
        );

        // Multi-char piece '傲慢' wins over byte-fallback, while lone '傲' expands to UTF-8 bytes
        assert_eq!(tok.encode("傲慢", false), vec![259, 262]);
        let mut expected_ao = vec![259u32];
        for &b in "傲".as_bytes() {
            expected_ao.push(3 + u32::from(b));
        }
        assert_eq!(tok.encode("傲", false), expected_ao);

        // Missing any one of the 256 byte tokens must fail with BadTokenizer
        let missing = [&pieces[..3], &pieces[4..]].concat();
        assert_eq!(
            Tokenizer::build(&header, &missing, &[]).err(),
            Some(LmError::BadTokenizer)
        );
    }
}
