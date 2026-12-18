#![cfg(test)]

use super::*;
use crate::format::{
    ARCH_GPT2, ARCH_LLAMA, FLAG_ADD_DUMMY_PREFIX, FLAG_BYTE_FALLBACK, FLAG_DO_LOWER_CASE,
    FLAG_ESCAPE_WHITESPACES, FLAG_REMOVE_EXTRA_WHITESPACES, FORMAT_VERSION_V2, PIECE_TYPE_CONTROL,
    PIECE_TYPE_UNKNOWN, QUANT_Q8_0,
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
