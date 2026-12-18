//! Darts double-array `precompiled_charsmap` (`nmt_nfkc`), SentencePiece text
//! normalization, and `<0xHH>` byte-piece parsing.

use crate::format::{u32_at, LmError};

use super::Tokenizer;

/// Validated SentencePiece Darts double-array `precompiled_charsmap`.
#[derive(Clone, Debug)]
pub(super) struct CharsMap {
    trie: Vec<u32>,
    pool: Vec<u8>,
}

impl CharsMap {
    pub(super) fn parse(raw: &[u8]) -> Result<Option<Self>, LmError> {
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
    pub(super) fn longest_prefix(&self, input: &[u8]) -> Option<(usize, &str)> {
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

impl Tokenizer {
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
}

/// Parses a `<0xHH>` byte-fallback piece name into its byte value `0x00..=0xFF`.
pub(super) fn parse_byte_piece(text: &str) -> Option<u8> {
    let bytes = text.as_bytes();
    if bytes.len() != 6 || &bytes[0..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hex = core::str::from_utf8(&bytes[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}
