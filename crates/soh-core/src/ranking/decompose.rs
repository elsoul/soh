//! Bounded memoized compound-word DFS decomposition against dictionary entries.

use crate::dict::{IndexKind, View};

use super::{MAX_DECOMPOSE_CHARS, MAX_DECOMPOSE_STEPS};

/// Longest reading (in Unicode scalar values) considered during compound
/// decomposition; keeps the DFS visited table small and stack-allocated.
const MAX_DECOMPOSE_READING_CHARS: usize = 64;

/// Number of `(r_idx, s_idx)` memoization slots: `(64 + 1) * (16 + 1) = 1105`.
const DECOMPOSE_MEMO_SLOTS: usize = (MAX_DECOMPOSE_READING_CHARS + 1) * (MAX_DECOMPOSE_CHARS + 1);
const MEMO_UNVISITED: u8 = 0;
const MEMO_UNREACHABLE: u8 = 1;
const MEMO_REACHABLE: u8 = 2;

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
pub(super) fn decompose_word<'a>(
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
