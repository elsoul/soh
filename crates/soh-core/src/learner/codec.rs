//! Pure in-memory `.sohlearn` v1 binary encoder, decoder, and header validator.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use crate::dict::format::{checksum, u16_at, u32_at, u64_at};

use super::record::is_valid_text;
use super::{
    at, LearnerError, LearnerState, LearningEvent, PairEntry, PersonalLearner, UnigramEntry,
    FORMAT_VERSION, HEADER_BYTES, HISTORY_FLAG_PREV_PAIR, HISTORY_FLAG_PREV_SURFACE,
    HISTORY_FLAG_PREV_UNIGRAM, HISTORY_FLAG_WROTE_UNIGRAM, MAGIC, MAX_LEARNER_COUNT,
    MAX_LEARNER_FILE_BYTES, MAX_LEARNER_HISTORY, MAX_LEARNER_PAIRS, MAX_LEARNER_UNIGRAMS,
};

impl PersonalLearner {
    /// Validates the 48-byte `.sohlearn` header and returns the expected file
    /// size before the caller allocates a buffer for the entire file.
    pub fn check_header(bytes: &[u8]) -> Result<u64, LearnerError> {
        let header = parse_header(bytes)?;
        Ok(header.file_size)
    }

    /// Serializes the store deterministically into `.sohlearn` v1 bytes.
    /// Performs no file I/O.
    pub fn to_bytes(&self) -> Result<Vec<u8>, LearnerError> {
        let state = self.lock()?;
        let unigram_count =
            u16::try_from(state.unigrams.len()).map_err(|_| LearnerError::BadPayload)?;
        let pair_count = u16::try_from(state.pairs.len()).map_err(|_| LearnerError::BadPayload)?;
        let history_count =
            u16::try_from(state.history.len()).map_err(|_| LearnerError::BadPayload)?;

        let mut out = vec![0u8; HEADER_BYTES];

        // Deterministic sorted order for unigrams.
        let mut unigrams: Vec<(&String, &UnigramEntry)> = state.unigrams.iter().collect();
        unigrams.sort_by_key(|(a, _)| *a);
        for (reading, entry) in unigrams {
            write_str(&mut out, reading)?;
            write_str(&mut out, &entry.surface)?;
            out.extend_from_slice(&entry.count.to_le_bytes());
            out.extend_from_slice(&entry.last_seq.to_le_bytes());
        }

        // Deterministic sorted order for pairs.
        let mut pairs: Vec<(&(String, String), &PairEntry)> = state.pairs.iter().collect();
        pairs.sort_by_key(|(a, _)| *a);
        for ((prev_surface, reading), entry) in pairs {
            write_str(&mut out, prev_surface)?;
            write_str(&mut out, reading)?;
            write_str(&mut out, &entry.surface)?;
            out.extend_from_slice(&entry.count.to_le_bytes());
            out.extend_from_slice(&entry.last_seq.to_le_bytes());
        }

        // Oldest-to-newest undo history.
        for ev in &state.history {
            write_str(&mut out, &ev.reading)?;
            let mut flags = 0u8;
            if ev.wrote_unigram {
                flags |= HISTORY_FLAG_WROTE_UNIGRAM;
            }
            if ev.prev_unigram.is_some() {
                flags |= HISTORY_FLAG_PREV_UNIGRAM;
            }
            if ev.prev_surface.is_some() {
                flags |= HISTORY_FLAG_PREV_SURFACE;
            }
            if ev.prev_pair.is_some() {
                flags |= HISTORY_FLAG_PREV_PAIR;
            }
            out.push(flags);
            if let Some(u) = &ev.prev_unigram {
                write_str(&mut out, &u.surface)?;
                out.extend_from_slice(&u.count.to_le_bytes());
                out.extend_from_slice(&u.last_seq.to_le_bytes());
            }
            if let Some(prev) = &ev.prev_surface {
                write_str(&mut out, prev)?;
            }
            if let Some(p) = &ev.prev_pair {
                write_str(&mut out, &p.surface)?;
                out.extend_from_slice(&p.count.to_le_bytes());
                out.extend_from_slice(&p.last_seq.to_le_bytes());
            }
        }

        if out.len() > MAX_LEARNER_FILE_BYTES {
            return Err(LearnerError::TooLarge);
        }
        let file_size = out.len() as u64;

        out[at::MAGIC..at::MAGIC + 8].copy_from_slice(&MAGIC);
        out[at::VERSION..at::VERSION + 4].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        out[at::HEADER_SIZE..at::HEADER_SIZE + 4]
            .copy_from_slice(&(HEADER_BYTES as u32).to_le_bytes());
        out[at::FILE_SIZE..at::FILE_SIZE + 8].copy_from_slice(&file_size.to_le_bytes());
        out[at::SEQ..at::SEQ + 8].copy_from_slice(&state.seq.to_le_bytes());
        out[at::UNIGRAM_COUNT..at::UNIGRAM_COUNT + 2].copy_from_slice(&unigram_count.to_le_bytes());
        out[at::PAIR_COUNT..at::PAIR_COUNT + 2].copy_from_slice(&pair_count.to_le_bytes());
        out[at::HISTORY_COUNT..at::HISTORY_COUNT + 2].copy_from_slice(&history_count.to_le_bytes());
        out[at::RESERVED..at::RESERVED + 2].copy_from_slice(&0u16.to_le_bytes());

        let sum = checksum(&out[at::CHECKSUM_START..]);
        out[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        Ok(out)
    }

    /// Parses and strictly validates `.sohlearn` v1 bytes. Never panics.
    pub fn from_bytes(bytes: &[u8]) -> Result<PersonalLearner, LearnerError> {
        let header = parse_header(bytes)?;
        if bytes.len() as u64 != header.file_size {
            return Err(LearnerError::SizeMismatch);
        }
        let computed = checksum(&bytes[at::CHECKSUM_START..]);
        if computed != header.checksum {
            return Err(LearnerError::BadChecksum);
        }

        let mut cur = Reader::new(bytes, HEADER_BYTES);
        let mut unigrams = HashMap::with_capacity(header.unigram_count as usize);
        for _ in 0..header.unigram_count {
            let reading = cur.read_valid_str()?;
            let surface = cur.read_valid_str()?;
            let count = cur.read_u32()?;
            let last_seq = cur.read_u64()?;
            if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                return Err(LearnerError::BadPayload);
            }
            if unigrams
                .insert(
                    reading,
                    UnigramEntry {
                        surface,
                        count,
                        last_seq,
                    },
                )
                .is_some()
            {
                return Err(LearnerError::BadPayload);
            }
        }

        let mut pairs = HashMap::with_capacity(header.pair_count as usize);
        for _ in 0..header.pair_count {
            let prev_surface = cur.read_valid_str()?;
            let reading = cur.read_valid_str()?;
            let surface = cur.read_valid_str()?;
            let count = cur.read_u32()?;
            let last_seq = cur.read_u64()?;
            if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                return Err(LearnerError::BadPayload);
            }
            if pairs
                .insert(
                    (prev_surface, reading),
                    PairEntry {
                        surface,
                        count,
                        last_seq,
                    },
                )
                .is_some()
            {
                return Err(LearnerError::BadPayload);
            }
        }

        let mut history = VecDeque::with_capacity(header.history_count as usize);
        for _ in 0..header.history_count {
            let reading = cur.read_valid_str()?;
            let flags = cur.read_u8()?;
            let allowed = HISTORY_FLAG_PREV_UNIGRAM
                | HISTORY_FLAG_PREV_SURFACE
                | HISTORY_FLAG_PREV_PAIR
                | HISTORY_FLAG_WROTE_UNIGRAM;
            if flags & !allowed != 0 {
                return Err(LearnerError::BadPayload);
            }
            let wrote_unigram = flags & HISTORY_FLAG_WROTE_UNIGRAM != 0;
            if (flags & HISTORY_FLAG_PREV_UNIGRAM != 0) && !wrote_unigram {
                return Err(LearnerError::BadPayload);
            }
            if (flags & HISTORY_FLAG_PREV_PAIR != 0) && (flags & HISTORY_FLAG_PREV_SURFACE == 0) {
                return Err(LearnerError::BadPayload);
            }
            if !wrote_unigram && (flags & HISTORY_FLAG_PREV_SURFACE == 0) {
                return Err(LearnerError::BadPayload);
            }
            let prev_unigram = if flags & HISTORY_FLAG_PREV_UNIGRAM != 0 {
                let surface = cur.read_valid_str()?;
                let count = cur.read_u32()?;
                let last_seq = cur.read_u64()?;
                if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                    return Err(LearnerError::BadPayload);
                }
                Some(UnigramEntry {
                    surface,
                    count,
                    last_seq,
                })
            } else {
                None
            };
            let prev_surface = if flags & HISTORY_FLAG_PREV_SURFACE != 0 {
                Some(cur.read_valid_str()?)
            } else {
                None
            };
            let prev_pair = if flags & HISTORY_FLAG_PREV_PAIR != 0 {
                let surface = cur.read_valid_str()?;
                let count = cur.read_u32()?;
                let last_seq = cur.read_u64()?;
                if count == 0 || count > MAX_LEARNER_COUNT || last_seq > header.seq {
                    return Err(LearnerError::BadPayload);
                }
                Some(PairEntry {
                    surface,
                    count,
                    last_seq,
                })
            } else {
                None
            };
            history.push_back(LearningEvent {
                reading,
                wrote_unigram,
                prev_unigram,
                prev_surface,
                prev_pair,
            });
        }

        if cur.pos != bytes.len() {
            return Err(LearnerError::BadPayload);
        }

        Ok(PersonalLearner {
            state: Mutex::new(LearnerState {
                seq: header.seq,
                revision: 0,
                unigrams,
                pairs,
                history,
            }),
        })
    }
}

struct ParsedHeader {
    file_size: u64,
    checksum: u64,
    seq: u64,
    unigram_count: u16,
    pair_count: u16,
    history_count: u16,
}

fn parse_header(bytes: &[u8]) -> Result<ParsedHeader, LearnerError> {
    if bytes.len() < HEADER_BYTES {
        return Err(LearnerError::TooSmall);
    }
    if bytes[at::MAGIC..at::MAGIC + 8] != MAGIC {
        return Err(LearnerError::BadMagic);
    }
    let version = u32_at(bytes, at::VERSION).ok_or(LearnerError::BadHeader)?;
    if version != FORMAT_VERSION {
        return Err(LearnerError::UnsupportedVersion(version));
    }
    let header_size = u32_at(bytes, at::HEADER_SIZE).ok_or(LearnerError::BadHeader)?;
    if header_size as usize != HEADER_BYTES {
        return Err(LearnerError::BadHeader);
    }
    let file_size = u64_at(bytes, at::FILE_SIZE).ok_or(LearnerError::BadHeader)?;
    if file_size < HEADER_BYTES as u64 {
        return Err(LearnerError::BadHeader);
    }
    if file_size > MAX_LEARNER_FILE_BYTES as u64 {
        return Err(LearnerError::TooLarge);
    }
    let saved_checksum = u64_at(bytes, at::CHECKSUM).ok_or(LearnerError::BadHeader)?;
    let seq = u64_at(bytes, at::SEQ).ok_or(LearnerError::BadHeader)?;
    let unigram_count = u16_at(bytes, at::UNIGRAM_COUNT).ok_or(LearnerError::BadHeader)?;
    let pair_count = u16_at(bytes, at::PAIR_COUNT).ok_or(LearnerError::BadHeader)?;
    let history_count = u16_at(bytes, at::HISTORY_COUNT).ok_or(LearnerError::BadHeader)?;
    let reserved = u16_at(bytes, at::RESERVED).ok_or(LearnerError::BadHeader)?;
    if reserved != 0
        || (unigram_count as usize) > MAX_LEARNER_UNIGRAMS
        || (pair_count as usize) > MAX_LEARNER_PAIRS
        || (history_count as usize) > MAX_LEARNER_HISTORY
    {
        return Err(LearnerError::BadHeader);
    }
    Ok(ParsedHeader {
        file_size,
        checksum: saved_checksum,
        seq,
        unigram_count,
        pair_count,
        history_count,
    })
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), LearnerError> {
    let len = u16::try_from(s.len()).map_err(|_| LearnerError::BadPayload)?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn read_u8(&mut self) -> Result<u8, LearnerError> {
        let b = *self.bytes.get(self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, LearnerError> {
        let val = u16_at(self.bytes, self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 2;
        Ok(val)
    }

    fn read_u32(&mut self) -> Result<u32, LearnerError> {
        let val = u32_at(self.bytes, self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 4;
        Ok(val)
    }

    fn read_u64(&mut self) -> Result<u64, LearnerError> {
        let val = u64_at(self.bytes, self.pos).ok_or(LearnerError::BadPayload)?;
        self.pos += 8;
        Ok(val)
    }

    fn read_valid_str(&mut self) -> Result<String, LearnerError> {
        let len = self.read_u16()? as usize;
        let end = self.pos.checked_add(len).ok_or(LearnerError::BadPayload)?;
        let raw = self
            .bytes
            .get(self.pos..end)
            .ok_or(LearnerError::BadPayload)?;
        let s = core::str::from_utf8(raw).map_err(|_| LearnerError::BadPayload)?;
        if !is_valid_text(s) {
            return Err(LearnerError::BadPayload);
        }
        self.pos = end;
        Ok(s.to_owned())
    }
}
