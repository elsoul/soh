#![cfg(test)]

use super::*;

#[test]
fn f16_roundtrips_normal_zero_and_subnormal_values() {
    for v in [
        0.0f32, -0.0, 1.0, -1.0, 0.5, -0.25, 0.125, 42.0, -100.5, 65504.0,
    ] {
        let h = f32_to_f16(v);
        let back = f16_to_f32(h);
        assert!((back - v).abs() <= 1e-2, "v={v} h={h:#06x} back={back}");
    }
    // Small subnormal (2^-24)
    let tiny = f16_to_f32(0x0001);
    assert!((tiny - 5.960_464_5e-8).abs() < 1e-12);
    assert_eq!(f32_to_f16(tiny), 0x0001);
    // Inf and NaN
    assert!(f16_to_f32(0x7C00).is_infinite());
    assert!(f16_to_f32(0x7E00).is_nan());
}

#[test]
fn synthetic_sohlm_roundtrips_and_rejects_corruption() {
    let bytes = tiny_synthetic_sohlm("synthetic-lm+000000000001");
    let parsed = parse_file(&bytes).expect("valid synthetic image");
    assert_eq!(parsed.label, "synthetic-lm+000000000001");
    assert_eq!(parsed.header.vocab_size, 8);
    assert_eq!(parsed.header.n_layer, 1);

    // Truncated
    assert_eq!(parse_file(&bytes[..32]).err(), Some(LmError::TooSmall));
    assert_eq!(
        parse_file(&bytes[..bytes.len() - 1]).err(),
        Some(LmError::SizeMismatch)
    );

    // Bad magic
    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert_eq!(parse_file(&bad).err(), Some(LmError::BadMagic));

    // Unsupported version
    let mut bad = bytes.clone();
    bad[at::VERSION..at::VERSION + 4].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(parse_file(&bad).err(), Some(LmError::UnsupportedVersion(4)));

    // Version 2 or 3 with v1 header_size (64) rejected as BadHeader
    let mut bad = bytes.clone();
    bad[at::VERSION..at::VERSION + 4].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(parse_file(&bad).err(), Some(LmError::BadHeader));
    let mut bad3 = bytes.clone();
    bad3[at::VERSION..at::VERSION + 4].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(parse_file(&bad3).err(), Some(LmError::BadHeader));

    // Bad checksum (flip a byte in weights)
    let mut bad = bytes.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xFF;
    assert_eq!(parse_file(&bad).err(), Some(LmError::BadChecksum));

    // Corrupt checksum updated, but non-ASCII label rejected
    let mut bad = bytes.clone();
    let lbl_off = u64_at(&bad, SECTION_TABLE_OFFSET).unwrap() as usize;
    bad[lbl_off] = 0x80;
    let sum = checksum(&bad[at::CHECKSUM_START..]);
    bad[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
    assert_eq!(parse_file(&bad).err(), Some(LmError::BadLabel));
}

#[test]
fn v2_llama_header_and_weights_roundtrip_and_reject_invalid_fields() {
    for &(qk, n_kv, untied, scale) in &[
        (QUANT_Q8_0, 4u16, true, 1.19f32),
        (QUANT_Q6_0, 4u16, true, 1.19f32),
        (QUANT_Q6_0, 2u16, false, 1.0f32),
    ] {
        let bytes =
            tiny_synthetic_llama_sohlm("synthetic-llama+000000000001", qk, n_kv, untied, scale);
        let parsed = parse_file(&bytes).expect("valid v2 llama image");
        assert_eq!(parsed.header.version, FORMAT_VERSION_V2);
        assert_eq!(parsed.header.quant_kind, qk);
        assert_eq!(parsed.header.n_kv_head, n_kv);
        assert_eq!(parsed.header.arch_kind, ARCH_LLAMA);
        assert_eq!(parsed.header.untied_lm_head(), untied);
        assert!(parsed.header.byte_fallback());
        assert!((parsed.header.score_scale - scale).abs() < 1e-6);
        assert!((parsed.header.rope_theta - 10_000.0).abs() < 1e-6);
        assert!((parsed.header.rms_norm_eps - 1e-5).abs() < 1e-9);
        match &parsed.weights {
            ModelWeights::Llama(w) => {
                assert_eq!(w.lm_head.is_some(), untied);
                assert_eq!(w.layers.len(), 2);
            }
            ModelWeights::Gpt2(_) => panic!("expected llama weights"),
        }
    }

    let bytes = tiny_synthetic_llama_sohlm("v2-reject+0001", QUANT_Q6_0, 4, true, 1.19);
    // Truncated inside v2 header tail (bytes 64..80) -> TooSmall
    assert_eq!(parse_header(&bytes[..70]).err(), Some(LmError::TooSmall));

    // Invalid n_kv_head (0 or non-divisor 3 of n_head=4)
    for bad_kv in [0u16, 3u16, 8u16] {
        let mut bad = bytes.clone();
        bad[at::N_KV_HEAD..at::N_KV_HEAD + 2].copy_from_slice(&bad_kv.to_le_bytes());
        assert_eq!(parse_header(&bad).err(), Some(LmError::BadHeader));
    }
    // Invalid arch_kind
    let mut bad = bytes.clone();
    bad[at::ARCH_KIND..at::ARCH_KIND + 2].copy_from_slice(&9u16.to_le_bytes());
    assert_eq!(parse_header(&bad).err(), Some(LmError::BadHeader));

    // Invalid rope_theta / rms_norm_eps / score_scale (0, negative, NaN, Inf)
    for offset in [at::ROPE_THETA, at::RMS_NORM_EPS, at::SCORE_SCALE] {
        for bad_val in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut bad = bytes.clone();
            bad[offset..offset + 4].copy_from_slice(&bad_val.to_le_bytes());
            assert_eq!(parse_header(&bad).err(), Some(LmError::BadHeader));
        }
    }

    // Invalid Q6_0 block f16 scale (NaN / +Inf / -0.0 / negative) rejected as BadWeights
    for bad_f16 in [0xBC00u16, 0x8000u16, 0x7C00u16, 0x7E00u16] {
        let mut bad = bytes.clone();
        let w_off = u64_at(&bad, SECTION_TABLE_OFFSET_V2 + 32).unwrap() as usize;
        bad[w_off..w_off + 2].copy_from_slice(&bad_f16.to_le_bytes());
        let sum = checksum(&bad[at::CHECKSUM_START..]);
        bad[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(parse_file(&bad).err(), Some(LmError::BadWeights));
    }

    // v3 Q4_0, Q5_0, and mixed Q4_Q5_HEAD roundtrip and reject v2 header version + -0.0 f16 scale
    for &(qk, n_kv, untied) in &[
        (QUANT_Q4_0, 4u16, true),
        (QUANT_Q5_0, 4u16, true),
        (QUANT_Q4_Q5_HEAD, 4u16, true),
        (QUANT_Q4_0, 4u16, false),
    ] {
        let v3_bytes =
            tiny_synthetic_llama_sohlm("synthetic-v3+000000000001", qk, n_kv, untied, 1.23);
        let parsed = parse_file(&v3_bytes).expect("valid v3 llama image");
        assert_eq!(parsed.header.version, FORMAT_VERSION_V3);
        assert_eq!(parsed.header.quant_kind, qk);
        assert_eq!(parsed.header.untied_lm_head(), untied);

        // Reject `-0.0` (`0x8000`) f16 scale in v3 Q4_0 / Q5_0 weights
        let mut neg_zero = v3_bytes.clone();
        let w_off = u64_at(&neg_zero, SECTION_TABLE_OFFSET_V2 + 32).unwrap() as usize;
        neg_zero[w_off..w_off + 2].copy_from_slice(&0x8000u16.to_le_bytes());
        let sum = checksum(&neg_zero[at::CHECKSUM_START..]);
        neg_zero[at::CHECKSUM..at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(parse_file(&neg_zero).err(), Some(LmError::BadWeights));

        // Downgrading version field to v2 with v3 quant_kind must reject as BadHeader
        let mut v2_downgraded = v3_bytes.clone();
        v2_downgraded[at::VERSION..at::VERSION + 4]
            .copy_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
        assert_eq!(parse_header(&v2_downgraded).err(), Some(LmError::BadHeader));
    }
}
