#!/usr/bin/env python3
"""Deterministic compiler from HuggingFace GPT-2 (`.sohlm` v1) or Llama
(`.sohlm` v2) checkpoints into Soh's binary `.sohlm` format.

Supports:
- `--arch gpt2` (default, `.sohlm` v1): row-wise Q8_0 + F16 wpe + SentencePiece
  Unigram + Darts `precompiled_charsmap` (100% backward-compatible CLI).
- `--arch llama` (`.sohlm` v2): Llama (RMSNorm, split-half RoPE, GQA, SwiGLU,
  tied/untied `lm_head`) with `--quant {q8_0,q6_0}`, `--score-scale`, and
  byte-fallback Unigram tokenizer from `tokenizer.json`.

Optionally verifies 100% tokenization parity and Q8_0 vs PyTorch FP32 log-likelihood
accuracy against the compiled Rust `soh-lm` binary (`--verify-with`).
"""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MAGIC = b"SOHLM\x00\x00\x00"
FORMAT_VERSION_V1 = 1
FORMAT_VERSION_V2 = 2
FORMAT_VERSION_V3 = 3
HEADER_SIZE_V1 = 64
HEADER_SIZE_V2 = 80
SECTION_TABLE_OFFSET_V1 = 64
SECTION_TABLE_OFFSET_V2 = 80
SECTION_TABLE_BYTES = 48
FIRST_SECTION_MIN_OFFSET_V1 = HEADER_SIZE_V1 + SECTION_TABLE_BYTES
FIRST_SECTION_MIN_OFFSET_V2 = HEADER_SIZE_V2 + SECTION_TABLE_BYTES
SECTION_ALIGNMENT = 8

QUANT_Q8_0 = 1
QUANT_Q6_0 = 2
QUANT_Q4_0 = 3
QUANT_Q5_0 = 4
QUANT_Q4_Q5_HEAD = 5

ARCH_GPT2 = 0
ARCH_LLAMA = 1

FLAG_DO_LOWER_CASE = 1 << 0
FLAG_ADD_DUMMY_PREFIX = 1 << 1
FLAG_REMOVE_EXTRA_WHITESPACES = 1 << 2
FLAG_ESCAPE_WHITESPACES = 1 << 3
FLAG_WPE_F16 = 1 << 4
FLAG_BYTE_FALLBACK = 1 << 5
FLAG_UNTIED_LM_HEAD = 1 << 6
FLAG_READING_CONDITIONED = 1 << 7
READING_PREFIX_START_ID = 5
READING_PREFIX_END_ID = 6

PIECE_TYPE_NORMAL = 1
PIECE_TYPE_UNKNOWN = 2
PIECE_TYPE_CONTROL = 3
PIECE_TYPE_BYTE = 6

COMPILER_RULES_V1 = (
    "sohlm v1 rules 1: gpt2 Q8_0 row-wise symmetric [-127,127], "
    "wpe f16, ln/bias f32, spiece unigram + precompiled_charsmap"
)
COMPILER_RULES_V2 = (
    "sohlm v2 rules 1: llama rmsnorm+rope+gqa+swiglu, "
    "q8_0/q6_0 8-byte aligned, unigram byte_fallback, score_scale"
)
COMPILER_RULES_V3 = (
    "sohlm v3 rules 1: llama rmsnorm+rope+gqa+swiglu, "
    "q4_0/q5_0/q4_q5_head block-32 mse-scale 8-byte aligned, unigram byte_fallback, score_scale"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checksum64(data: bytes) -> int:
    """Exact mirror of `crates/soh-lm/src/format/primitives.rs::checksum`."""
    mult = 0x9E3779B97F4A7C15
    mask = 0xFFFFFFFFFFFFFFFF
    state = (len(data) ^ mult) & mask
    full = (len(data) // 8) * 8
    for (word,) in struct.iter_unpack("<Q", memoryview(data)[:full]):
        state = ((state ^ word) * mult) & mask
        state ^= state >> 29
    rem = data[full:]
    if rem:
        padded = rem + b"\x00" * (8 - len(rem))
        (word,) = struct.unpack("<Q", padded)
        state = ((state ^ word) * mult) & mask
        state ^= state >> 29
    return state


def load_safetensors_numpy(path: Path) -> Dict[str, np.ndarray]:
    raw = path.read_bytes()
    (hdr_len,) = struct.unpack_from("<Q", raw, 0)
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    data_start = 8 + hdr_len
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "U8": np.uint8,
        "I64": np.int64,
        "I32": np.int32,
    }
    out: Dict[str, np.ndarray] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        dt_name = meta["dtype"]
        a, b = meta["data_offsets"]
        if dt_name == "BF16":
            raw_u16 = np.frombuffer(raw, dtype="<u2", count=(b - a) // 2, offset=data_start + a)
            arr = (raw_u16.astype(np.uint32) << 16).view(np.float32)
            out[k] = arr.reshape(meta["shape"])
            continue
        dt = dtype_map.get(dt_name)
        if dt is None:
            continue
        arr = np.frombuffer(raw, dtype=dt, count=(b - a) // np.dtype(dt).itemsize, offset=data_start + a)
        out[k] = arr.reshape(meta["shape"])
    return out


def pad_to(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem != 0:
        buf.extend(b"\x00" * (align - rem))


def append_f32(buf: bytearray, arr: np.ndarray, pad_align: int = 1) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite f32 weight encountered")
    buf.extend(a.tobytes())
    if pad_align > 1:
        pad_to(buf, pad_align)


def append_q8_matrix(buf: bytearray, mat: np.ndarray, pad_align: int = 4) -> None:
    if mat.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {mat.shape}")
    a = np.ascontiguousarray(mat, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite weight in Q8_0 matrix")
    max_abs = np.max(np.abs(a), axis=1)
    scales = (max_abs / 127.0).astype("<f4")
    safe_scales = np.where(scales == 0.0, 1.0, scales).astype(np.float32)
    q = np.rint(a / safe_scales[:, None])
    q = np.clip(q, -127.0, 127.0).astype(np.int8)
    q = np.where(scales[:, None] == 0.0, np.int8(0), q)
    buf.extend(scales.tobytes())
    buf.extend(np.ascontiguousarray(q).tobytes())
    pad_to(buf, pad_align)


def append_q6_matrix(buf: bytearray, mat: np.ndarray, pad_align: int = 8) -> None:
    """Vectorized block-32 symmetric Q6_0 ([-31, 31], f16 scale, 26 B/block) encoder."""
    if mat.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {mat.shape}")
    rows, cols = mat.shape
    if cols == 0 or cols % 32 != 0:
        raise ValueError(f"Q6_0 requires cols > 0 and cols % 32 == 0, got {cols}")
    a = np.ascontiguousarray(mat, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite weight in Q6_0 matrix")
    n_blocks = cols // 32
    wb = a.reshape(rows, n_blocks, 32)
    max_abs = np.max(np.abs(wb), axis=2)
    scales_f16 = (max_abs / 31.0).astype("<f2")
    scales_f32 = scales_f16.astype(np.float32)
    if not np.all(np.isfinite(scales_f32)) or np.any(scales_f32 < 0.0):
        raise ValueError("invalid f16 scale in Q6_0 matrix")
    safe_scales = np.where(scales_f32 == 0.0, 1.0, scales_f32)
    q = np.rint(wb / safe_scales[:, :, None])
    q = np.clip(q, -31.0, 31.0).astype(np.int16)
    q = np.where(scales_f32[:, :, None] == 0.0, np.int16(0), q)
    u = (q + 32).astype(np.uint8).reshape(rows, n_blocks, 8, 4)
    u0 = u[:, :, :, 0]
    u1 = u[:, :, :, 1]
    u2 = u[:, :, :, 2]
    u3 = u[:, :, :, 3]
    b0 = (u0 & 0x3F) | ((u1 & 0x03) << 6)
    b1 = ((u1 >> 2) & 0x0F) | ((u2 & 0x0F) << 4)
    b2 = ((u2 >> 4) & 0x03) | ((u3 & 0x3F) << 2)
    packed = np.stack((b0, b1, b2), axis=-1).reshape(rows, n_blocks, 24)
    out_blocks = np.empty((rows, n_blocks, 26), dtype=np.uint8)
    out_blocks[:, :, 0:2] = scales_f16.view(np.uint8).reshape(rows, n_blocks, 2)
    out_blocks[:, :, 2:26] = packed
    buf.extend(out_blocks.tobytes())
    pad_to(buf, pad_align)


def _optimal_block32_scales_f16(wb: np.ndarray, qmin: int, qmax: int) -> np.ndarray:
    """Finds MSE-minimizing f16 block-32 scales over shrinkage multipliers and exact integer peaks
    (guaranteeing zero-loss round-trip of GPTQ-compensated safetensors weights)."""
    pos_max = np.maximum(np.max(wb, axis=2), 0.0).astype(np.float32)
    neg_max = np.maximum(np.max(-wb, axis=2), 0.0).astype(np.float32)
    base = np.maximum(pos_max / float(qmax), neg_max / float(-qmin)).astype(np.float32)
    best_s16 = base.astype("<f2")
    best_err = np.full(base.shape, np.inf, dtype=np.float32)

    candidates = [base * np.float32(mult) for mult in (0.82, 0.86, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06)]
    for m in range(1, qmax + 1):
        candidates.append(pos_max / np.float32(m))
    for m in range(1, (-qmin) + 1):
        candidates.append(neg_max / np.float32(m))

    for cand_raw in candidates:
        cand_s16 = cand_raw.astype("<f2")
        cand_s32 = cand_s16.astype(np.float32)
        valid = np.isfinite(cand_s32) & (cand_s32 >= 0.0)
        safe = np.where(cand_s32 > 0.0, cand_s32, np.float32(1.0))
        q = np.clip(np.rint(wb / safe[:, :, None]), float(qmin), float(qmax))
        q = np.where(cand_s32[:, :, None] > 0.0, q, np.float32(0.0))
        recon = q * cand_s32[:, :, None]
        err = np.sum((wb - recon) ** 2, axis=2)
        improve = valid & (err < best_err)
        best_err = np.where(improve, err, best_err)
        best_s16 = np.where(improve, cand_s16, best_s16)
    return best_s16


def append_q4_matrix(buf: bytearray, mat: np.ndarray, pad_align: int = 8) -> None:
    """Vectorized block-32 symmetric Q4_0 ([-8, 7], f16 scale, 18 B/block) encoder."""
    if mat.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {mat.shape}")
    rows, cols = mat.shape
    if cols == 0 or cols % 32 != 0:
        raise ValueError(f"Q4_0 requires cols > 0 and cols % 32 == 0, got {cols}")
    a = np.ascontiguousarray(mat, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite weight in Q4_0 matrix")
    n_blocks = cols // 32
    wb = a.reshape(rows, n_blocks, 32)
    scales_f16 = _optimal_block32_scales_f16(wb, -8, 7)
    scales_f32 = scales_f16.astype(np.float32)
    if not np.all(np.isfinite(scales_f32)) or np.any(scales_f32 < 0.0):
        raise ValueError("invalid f16 scale in Q4_0 matrix")
    safe_scales = np.where(scales_f32 == 0.0, 1.0, scales_f32)
    q = np.clip(np.rint(wb / safe_scales[:, :, None]), -8.0, 7.0).astype(np.int16)
    q = np.where(scales_f32[:, :, None] == 0.0, np.int16(0), q)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, :, :16] & 0x0F) | ((u[:, :, 16:] & 0x0F) << 4)
    out_blocks = np.empty((rows, n_blocks, 18), dtype=np.uint8)
    out_blocks[:, :, 0:2] = scales_f16.view(np.uint8).reshape(rows, n_blocks, 2)
    out_blocks[:, :, 2:18] = packed
    buf.extend(out_blocks.tobytes())
    pad_to(buf, pad_align)


def append_q5_matrix(buf: bytearray, mat: np.ndarray, pad_align: int = 8) -> None:
    """Vectorized block-32 symmetric Q5_0 ([-16, 15], f16 scale + u32 qh, 22 B/block) encoder."""
    if mat.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {mat.shape}")
    rows, cols = mat.shape
    if cols == 0 or cols % 32 != 0:
        raise ValueError(f"Q5_0 requires cols > 0 and cols % 32 == 0, got {cols}")
    a = np.ascontiguousarray(mat, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite weight in Q5_0 matrix")
    n_blocks = cols // 32
    wb = a.reshape(rows, n_blocks, 32)
    scales_f16 = _optimal_block32_scales_f16(wb, -16, 15)
    scales_f32 = scales_f16.astype(np.float32)
    if not np.all(np.isfinite(scales_f32)) or np.any(scales_f32 < 0.0):
        raise ValueError("invalid f16 scale in Q5_0 matrix")
    safe_scales = np.where(scales_f32 == 0.0, 1.0, scales_f32)
    q = np.clip(np.rint(wb / safe_scales[:, :, None]), -16.0, 15.0).astype(np.int16)
    q = np.where(scales_f32[:, :, None] == 0.0, np.int16(0), q)
    u = (q + 16).astype(np.uint8)
    packed = (u[:, :, :16] & 0x0F) | ((u[:, :, 16:] & 0x0F) << 4)
    bit_weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, None, :]
    hi_bits = ((u >> 4) & 0x01).astype(np.uint32)
    qh = np.sum(hi_bits * bit_weights, axis=2, dtype=np.uint32).astype("<u4")
    out_blocks = np.empty((rows, n_blocks, 22), dtype=np.uint8)
    out_blocks[:, :, 0:2] = scales_f16.view(np.uint8).reshape(rows, n_blocks, 2)
    out_blocks[:, :, 2:6] = qh.view(np.uint8).reshape(rows, n_blocks, 4)
    out_blocks[:, :, 6:22] = packed
    buf.extend(out_blocks.tobytes())
    pad_to(buf, pad_align)


def append_quant_matrix(
    buf: bytearray, mat: np.ndarray, quant_kind: int, expected_shape: Tuple[int, int], pad_align: int
) -> None:
    if tuple(mat.shape) != expected_shape:
        raise ValueError(f"weight shape {tuple(mat.shape)} != expected {expected_shape}")
    if quant_kind == QUANT_Q8_0:
        append_q8_matrix(buf, mat, pad_align=pad_align)
    elif quant_kind == QUANT_Q6_0:
        append_q6_matrix(buf, mat, pad_align=pad_align)
    elif quant_kind == QUANT_Q4_0:
        append_q4_matrix(buf, mat, pad_align=pad_align)
    elif quant_kind == QUANT_Q5_0:
        append_q5_matrix(buf, mat, pad_align=pad_align)
    else:
        raise ValueError(f"unsupported quant_kind: {quant_kind}")


def build_tokenizer_section(sp_model_path: Path, vocab_size: int) -> Tuple[bytes, int, int, int]:
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2

    mp = sp_pb2.ModelProto()
    mp.ParseFromString(sp_model_path.read_bytes())
    if len(mp.pieces) != vocab_size:
        raise ValueError(f"spiece vocab {len(mp.pieces)} != config vocab_size {vocab_size}")

    pool = bytearray()
    records = bytearray()
    for p in mp.pieces:
        raw_piece = p.piece.encode("utf-8")
        if len(raw_piece) > 0xFFFF:
            raise ValueError(f"piece too long: {len(raw_piece)}")
        off = len(pool)
        pool.extend(raw_piece)
        records.extend(struct.pack("<IHBBf", off, len(raw_piece), int(p.type), 0, float(p.score)))

    charsmap = bytes(mp.normalizer_spec.precompiled_charsmap)
    sec = bytearray()
    sec.extend(struct.pack("<IIII", vocab_size, len(charsmap), len(pool), 0))
    sec.extend(records)
    sec.extend(pool)
    pad_to(sec, 4)
    sec.extend(charsmap)

    flags = 0
    if mp.normalizer_spec.add_dummy_prefix:
        flags |= FLAG_ADD_DUMMY_PREFIX
    if mp.normalizer_spec.remove_extra_whitespaces:
        flags |= FLAG_REMOVE_EXTRA_WHITESPACES
    if mp.normalizer_spec.escape_whitespaces:
        flags |= FLAG_ESCAPE_WHITESPACES

    unk_id = int(mp.trainer_spec.unk_id)
    bos_id = int(mp.trainer_spec.bos_id)
    return bytes(sec), flags, bos_id, unk_id


def compile_sohlm(source_dir: Path, output_path: Path, label_prefix: str) -> str:
    cfg_path = source_dir / "config.json"
    tok_cfg_path = source_dir / "tokenizer_config.json"
    sp_path = source_dir / "spiece.model"
    st_path = source_dir / "model.safetensors"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))

    if cfg.get("model_type") != "gpt2":
        raise ValueError(f"unsupported model_type: {cfg.get('model_type')}")
    if cfg.get("activation_function") != "gelu_new":
        raise ValueError(f"unsupported activation_function: {cfg.get('activation_function')}")

    vocab_size = int(cfg["vocab_size"])
    n_positions = int(cfg["n_positions"])
    n_embd = int(cfg["n_embd"])
    n_layer = int(cfg["n_layer"])
    n_head = int(cfg["n_head"])
    n_inner = int(cfg.get("n_inner") or (4 * n_embd))
    bos_id_cfg = int(cfg.get("bos_token_id", 1))

    # Deterministic content-addressed label suffix.
    label_hasher = hashlib.sha256()
    for fname, fpath in [
        ("config.json", cfg_path),
        ("tokenizer_config.json", tok_cfg_path),
        ("spiece.model", sp_path),
        ("model.safetensors", st_path),
    ]:
        h = sha256_file(fpath)
        label_hasher.update(f"{h}  {fname}\n".encode("utf-8"))
    label_hasher.update(COMPILER_RULES_V1.encode("utf-8"))
    label = f"{label_prefix}+{label_hasher.hexdigest()[:12]}"
    label_bytes = label.encode("ascii")
    if not (1 <= len(label_bytes) <= 128):
        raise ValueError(f"invalid label length: {len(label_bytes)}")

    tok_sec, sp_flags, sp_bos_id, unk_id = build_tokenizer_section(sp_path, vocab_size)
    if bos_id_cfg != sp_bos_id:
        raise ValueError(f"bos_id mismatch: config={bos_id_cfg} spiece={sp_bos_id}")
    flags = sp_flags | FLAG_WPE_F16
    if tok_cfg.get("do_lower_case", False):
        flags |= FLAG_DO_LOWER_CASE

    sd = load_safetensors_numpy(st_path)
    w_sec = bytearray()

    # wte [vocab_size, n_embd] Q8_0
    append_q8_matrix(w_sec, sd["transformer.wte.weight"])

    # wpe [n_positions, n_embd] F16
    wpe = np.ascontiguousarray(sd["transformer.wpe.weight"], dtype="<f2")
    if wpe.shape != (n_positions, n_embd) or not np.all(np.isfinite(wpe)):
        raise ValueError(f"invalid wpe shape or values: {wpe.shape}")
    w_sec.extend(wpe.tobytes())
    pad_to(w_sec, 4)

    # Layers: GPT-2 Conv1D stores [in, out], transpose to [out, in].
    for i in range(n_layer):
        p = f"transformer.h.{i}."
        append_f32(w_sec, sd[p + "ln_1.weight"])
        append_f32(w_sec, sd[p + "ln_1.bias"])
        append_q8_matrix(w_sec, sd[p + "attn.c_attn.weight"].T)
        append_f32(w_sec, sd[p + "attn.c_attn.bias"])
        append_q8_matrix(w_sec, sd[p + "attn.c_proj.weight"].T)
        append_f32(w_sec, sd[p + "attn.c_proj.bias"])
        append_f32(w_sec, sd[p + "ln_2.weight"])
        append_f32(w_sec, sd[p + "ln_2.bias"])
        append_q8_matrix(w_sec, sd[p + "mlp.c_fc.weight"].T)
        append_f32(w_sec, sd[p + "mlp.c_fc.bias"])
        append_q8_matrix(w_sec, sd[p + "mlp.c_proj.weight"].T)
        append_f32(w_sec, sd[p + "mlp.c_proj.bias"])

    append_f32(w_sec, sd["transformer.ln_f.weight"])
    append_f32(w_sec, sd["transformer.ln_f.bias"])

    out = bytearray(FIRST_SECTION_MIN_OFFSET_V1)

    pad_to(out, SECTION_ALIGNMENT)
    lbl_off = len(out)
    out.extend(label_bytes)

    pad_to(out, SECTION_ALIGNMENT)
    tok_off = len(out)
    out.extend(tok_sec)

    pad_to(out, SECTION_ALIGNMENT)
    w_off = len(out)
    out.extend(w_sec)

    file_size = len(out)

    # Fill 64-byte header (bytes 24..32 checksum filled below).
    struct.pack_into(
        "<8sIIQQIIIHHIHHII",
        out,
        0,
        MAGIC,
        FORMAT_VERSION_V1,
        HEADER_SIZE_V1,
        file_size,
        0,
        vocab_size,
        n_positions,
        n_embd,
        n_layer,
        n_head,
        n_inner,
        QUANT_Q8_0,
        flags,
        bos_id_cfg,
        unk_id,
    )

    # Section table at 64..112
    struct.pack_into(
        "<QQQQQQ",
        out,
        SECTION_TABLE_OFFSET_V1,
        lbl_off,
        len(label_bytes),
        tok_off,
        len(tok_sec),
        w_off,
        len(w_sec),
    )

    csum = checksum64(bytes(out[32:]))
    struct.pack_into("<Q", out, 24, csum)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(out)
    return label


def _parse_hex_byte_piece(piece: str) -> int | None:
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        try:
            return int(piece[3:5], 16)
        except ValueError:
            return None
    return None


def build_hf_unigram_tokenizer_section(
    tok_json_path: Path, vocab_size: int
) -> Tuple[bytes, int, int]:
    """Builds a `.sohlm` v2 tokenizer section from a HuggingFace `tokenizer.json`
    (Unigram with optional `byte_fallback`). Returns `(section_bytes, flags, unk_id)`."""
    tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
    model = tj.get("model") or {}
    if model.get("type") != "Unigram":
        raise ValueError(f"expected Unigram tokenizer.json, got {model.get('type')!r}")
    vocab = model["vocab"]
    if len(vocab) != vocab_size:
        raise ValueError(f"tokenizer.json vocab {len(vocab)} != config vocab_size {vocab_size}")
    unk_id = int(model["unk_id"])
    byte_fallback = bool(model.get("byte_fallback", False))

    added_by_id = {int(a["id"]): a for a in tj.get("added_tokens", [])}

    # Validate normalizer and map to `.sohlm` flags.
    flags = 0
    if byte_fallback:
        flags |= FLAG_BYTE_FALLBACK
    norm = tj.get("normalizer")
    if norm is not None:
        if norm.get("type") == "Sequence":
            norms = norm.get("normalizers", [])
            for step in norms:
                if step.get("type") != "Replace":
                    raise ValueError(f"unsupported normalizer step in tokenizer.json: {step!r}")
                pat = step.get("pattern") or {}
                regex = pat.get("Regex")
                content = step.get("content")
                if regex in ("(?<!\\n)^", "^") and content == "▁":
                    flags |= FLAG_ADD_DUMMY_PREFIX
                elif regex == " " and content == "▁":
                    flags |= FLAG_ESCAPE_WHITESPACES
                else:
                    raise ValueError(f"unsupported Replace normalizer step: {step!r}")
        else:
            raise ValueError(f"unsupported normalizer in tokenizer.json: {norm!r}")

    if tj.get("pre_tokenizer") is not None:
        raise ValueError(f"unsupported pre_tokenizer in tokenizer.json: {tj.get('pre_tokenizer')!r}")

    pool = bytearray()
    records = bytearray()
    seen_bytes = set()
    for idx, (piece, score) in enumerate(vocab):
        raw_piece = piece.encode("utf-8")
        if len(raw_piece) > 0xFFFF:
            raise ValueError(f"piece too long: {len(raw_piece)}")
        if idx == unk_id:
            ptype = PIECE_TYPE_UNKNOWN
        elif idx in added_by_id:
            ptype = PIECE_TYPE_CONTROL
        elif byte_fallback and (bval := _parse_hex_byte_piece(piece)) is not None:
            ptype = PIECE_TYPE_BYTE
            seen_bytes.add(bval)
        else:
            ptype = PIECE_TYPE_NORMAL
        off = len(pool)
        pool.extend(raw_piece)
        records.extend(struct.pack("<IHBBf", off, len(raw_piece), ptype, 0, float(score)))

    if byte_fallback and len(seen_bytes) != 256:
        raise ValueError(f"byte_fallback requires 256 byte tokens, found {len(seen_bytes)}")

    sec = bytearray()
    sec.extend(struct.pack("<IIII", vocab_size, 0, len(pool), 0))
    sec.extend(records)
    sec.extend(pool)
    pad_to(sec, 4)
    return bytes(sec), flags, unk_id


def compile_sohlm_llama(
    source_dir: Path,
    output_path: Path,
    label_prefix: str,
    quant: str,
    score_scale: float,
    reading_conditioned: bool = False,
) -> str:
    cfg_path = source_dir / "config.json"
    tok_path = source_dir / "tokenizer.json"
    st_path = source_dir / "model.safetensors"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("model_type") != "llama":
        raise ValueError(f"unsupported model_type for --arch llama: {cfg.get('model_type')!r}")
    if cfg.get("hidden_act", "silu") != "silu":
        raise ValueError(f"unsupported hidden_act: {cfg.get('hidden_act')!r}")
    if cfg.get("attention_bias", False) or cfg.get("mlp_bias", False):
        raise ValueError("Llama models with attention_bias or mlp_bias are not supported")
    if not (math.isfinite(score_scale) and score_scale > 0.0):
        raise ValueError(f"score_scale must be finite and > 0, got {score_scale}")

    quant_kind = {
        "q8_0": QUANT_Q8_0,
        "q6_0": QUANT_Q6_0,
        "q4_0": QUANT_Q4_0,
        "q5_0": QUANT_Q5_0,
        "q4_q5_head": QUANT_Q4_Q5_HEAD,
    }[quant]
    is_v3 = quant_kind in (QUANT_Q4_0, QUANT_Q5_0, QUANT_Q4_Q5_HEAD)
    format_version = FORMAT_VERSION_V3 if is_v3 else FORMAT_VERSION_V2
    compiler_rules = COMPILER_RULES_V3 if is_v3 else COMPILER_RULES_V2
    head_qk, layer_qk = (
        (QUANT_Q5_0, QUANT_Q4_0) if quant_kind == QUANT_Q4_Q5_HEAD else (quant_kind, quant_kind)
    )

    vocab_size = int(cfg["vocab_size"])
    n_positions = int(cfg["max_position_embeddings"])
    n_embd = int(cfg["hidden_size"])
    n_layer = int(cfg["num_hidden_layers"])
    n_head = int(cfg["num_attention_heads"])
    n_kv_head = int(cfg.get("num_key_value_heads") or n_head)
    n_inner = int(cfg["intermediate_size"])
    head_dim = int(cfg.get("head_dim") or (n_embd // n_head))
    if head_dim * n_head != n_embd:
        raise ValueError(f"head_dim ({head_dim}) * n_head ({n_head}) != n_embd ({n_embd})")
    kv_dim = n_kv_head * head_dim

    rope_theta = float(
        cfg.get("rope_theta")
        or (cfg.get("rope_parameters") or {}).get("rope_theta")
        or 10000.0
    )
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))
    bos_id = int(cfg.get("bos_token_id", 1))
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

    # Deterministic content-addressed label suffix.
    label_hasher = hashlib.sha256()
    for fname, fpath in [
        ("config.json", cfg_path),
        ("tokenizer.json", tok_path),
        ("model.safetensors", st_path),
    ]:
        h = sha256_file(fpath)
        label_hasher.update(f"{h}  {fname}\n".encode("utf-8"))
    label_hasher.update(f"quant={quant} score_scale={score_scale:.8g}\n".encode("utf-8"))
    if reading_conditioned:
        label_hasher.update(b"reading_conditioned=1\n")
    label_hasher.update(compiler_rules.encode("utf-8"))
    label = f"{label_prefix}+{label_hasher.hexdigest()[:12]}"
    label_bytes = label.encode("ascii")
    if not (1 <= len(label_bytes) <= 128) or any(not (0x20 <= b <= 0x7E) for b in label_bytes):
        raise ValueError(f"invalid ASCII label: {label!r}")

    tok_sec, flags, unk_id = build_hf_unigram_tokenizer_section(tok_path, vocab_size)
    if reading_conditioned:
        tj_chk = json.loads(tok_path.read_text(encoding="utf-8"))
        added_ids = {int(a["id"]) for a in tj_chk.get("added_tokens", [])}
        if READING_PREFIX_START_ID not in added_ids or READING_PREFIX_END_ID not in added_ids:
            raise ValueError(
                f"--reading-conditioned requires control tokens {READING_PREFIX_START_ID} and {READING_PREFIX_END_ID} in added_tokens"
            )
        flags |= FLAG_READING_CONDITIONED

    sd = load_safetensors_numpy(st_path)
    untied = not tie_word_embeddings
    if untied:
        if "lm_head.weight" not in sd:
            raise ValueError("tie_word_embeddings=False but lm_head.weight missing from safetensors")
        flags |= FLAG_UNTIED_LM_HEAD

    def append_norm(name: str) -> None:
        t = sd[name]
        if tuple(t.shape) != (n_embd,):
            raise ValueError(f"{name}: expected shape {(n_embd,)}, got {tuple(t.shape)}")
        append_f32(w_sec, t, pad_align=8)

    w_sec = bytearray()
    append_quant_matrix(w_sec, sd["model.embed_tokens.weight"], head_qk, (vocab_size, n_embd), 8)
    for i in range(n_layer):
        p = f"model.layers.{i}."
        append_norm(p + "input_layernorm.weight")
        append_quant_matrix(w_sec, sd[p + "self_attn.q_proj.weight"], layer_qk, (n_embd, n_embd), 8)
        append_quant_matrix(w_sec, sd[p + "self_attn.k_proj.weight"], layer_qk, (kv_dim, n_embd), 8)
        append_quant_matrix(w_sec, sd[p + "self_attn.v_proj.weight"], layer_qk, (kv_dim, n_embd), 8)
        append_quant_matrix(w_sec, sd[p + "self_attn.o_proj.weight"], layer_qk, (n_embd, n_embd), 8)
        append_norm(p + "post_attention_layernorm.weight")
        append_quant_matrix(w_sec, sd[p + "mlp.gate_proj.weight"], layer_qk, (n_inner, n_embd), 8)
        append_quant_matrix(w_sec, sd[p + "mlp.up_proj.weight"], layer_qk, (n_inner, n_embd), 8)
        append_quant_matrix(w_sec, sd[p + "mlp.down_proj.weight"], layer_qk, (n_embd, n_inner), 8)
    append_norm("model.norm.weight")
    if untied:
        append_quant_matrix(w_sec, sd["lm_head.weight"], head_qk, (vocab_size, n_embd), 8)

    out = bytearray(FIRST_SECTION_MIN_OFFSET_V2)

    pad_to(out, SECTION_ALIGNMENT)
    lbl_off = len(out)
    out.extend(label_bytes)

    pad_to(out, SECTION_ALIGNMENT)
    tok_off = len(out)
    out.extend(tok_sec)

    pad_to(out, SECTION_ALIGNMENT)
    w_off = len(out)
    out.extend(w_sec)

    file_size = len(out)

    # Fill 80-byte v2/v3 header (bytes 24..32 checksum filled below).
    struct.pack_into(
        "<8sIIQQIIIHHIHHIIHHfff",
        out,
        0,
        MAGIC,
        format_version,
        HEADER_SIZE_V2,
        file_size,
        0,
        vocab_size,
        n_positions,
        n_embd,
        n_layer,
        n_head,
        n_inner,
        quant_kind,
        flags,
        bos_id,
        unk_id,
        n_kv_head,
        ARCH_LLAMA,
        rope_theta,
        rms_norm_eps,
        float(score_scale),
    )

    # Section table at 80..128
    struct.pack_into(
        "<QQQQQQ",
        out,
        SECTION_TABLE_OFFSET_V2,
        lbl_off,
        len(label_bytes),
        tok_off,
        len(tok_sec),
        w_off,
        len(w_sec),
    )

    csum = checksum64(bytes(out[32:]))
    struct.pack_into("<Q", out, 24, csum)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(out)
    return label


def verify_against_pytorch(source_dir: Path, sohlm_path: Path, bench_bin: Path) -> None:
    """Verify 100% tokenization parity and Q8_0 vs PyTorch FP32 log-likelihood error."""
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "tools/convlab/b3-reranker"))
    from system_b import GPT2LM, SpTokenizer, score_candidates_torch

    tok = SpTokenizer(source_dir / "spiece.model", bos_id=1, eos_id=2, do_lower_case=True)
    model = GPT2LM.from_dir(source_dir).to(device="cpu")
    model.eval()

    probes: List[str] = [
        "こう勝てた",
        "効果てた",
        "出たの知ってる？",
        "で楽しってる？",
        "効果出た",
        "効果で他",
        "効果あった",
        "早く行かなきゃ",
        "ポスターを刷る",
        "ポスターをする",
        "𠮷野家",
        "🍣🔥テスト",
        "  Hello,  WORLD!! １２３ｶﾝｼﾞ〜  ",
        "Mac OS X 10.15",
        "『日本語』「テスト」（括弧）",
        "ー",
    ]
    dev_path = repo_root / "tools/convlab/b3-reranker/dev-cases.json"
    if dev_path.is_file():
        dev_doc = json.loads(dev_path.read_text(encoding="utf-8"))
        for c in dev_doc.get("cases", []):
            for s in c.get("accept", []):
                if s not in probes:
                    probes.append(s)

    ref_ids = [tok.encode(s, add_bos=False, add_eos=False) for s in probes]
    ref_scores = score_candidates_torch(model, tok, probes, device="cpu", add_eos=False, batched=True)

    proc = subprocess.run(
        [str(bench_bin), "--model", str(sohlm_path), "--verify-stdin"],
        input="\n".join(probes) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    lines = proc.stdout.splitlines()
    if len(lines) != len(probes):
        raise RuntimeError(f"bench_lm returned {len(lines)} lines, expected {len(probes)}")

    tok_matches = 0
    abs_errs: List[float] = []
    rust_scores: Dict[str, float] = {}
    fp32_scores: Dict[str, float] = {}

    for text, exp_ids, exp_sc, line in zip(probes, ref_ids, ref_scores, lines):
        ids_csv, sc_s = line.split("\t")
        got_ids = [int(x) for x in ids_csv.split(",") if x]
        got_sc = float(sc_s)
        if got_ids == exp_ids:
            tok_matches += 1
        else:
            raise RuntimeError(f"tokenizer mismatch on {text!r}: rust={got_ids} sp={exp_ids}")
        err = abs(got_sc - exp_sc)
        abs_errs.append(err)
        rust_scores[text] = got_sc
        fp32_scores[text] = exp_sc

    max_err = max(abs_errs)
    mean_err = sum(abs_errs) / len(abs_errs)
    print(
        f"verify tokenizer: {tok_matches}/{len(probes)} exact matches (100.0%)"
    )
    print(
        f"verify Q8_0 vs FP32 logp: n={len(probes)}, mean_abs_err={mean_err:.4f}, max_abs_err={max_err:.4f}"
    )

    # Check key preference pairs and pairwise delta error.
    key_pairs = [
        ("こう勝てた", "効果てた"),
        ("出たの知ってる？", "で楽しってる？"),
        ("効果出た", "効果で他"),
        ("ポスターを刷る", "ポスターをする"),
    ]
    for good, bad in key_pairs:
        d_fp32 = fp32_scores[good] - fp32_scores[bad]
        d_q8 = rust_scores[good] - rust_scores[bad]
        print(
            f"  pair {good} vs {bad}: fp32_delta={d_fp32:+.3f}, q8_delta={d_q8:+.3f}, diff={abs(d_q8 - d_fp32):.4f}"
        )
        if (d_fp32 > 0) != (d_q8 > 0):
            raise RuntimeError(f"sign flip on pair {good} vs {bad}")

    if max_err > 1.5:
        raise RuntimeError(f"Q8_0 vs FP32 max_abs_err too large: {max_err:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compile GPT-2 (.sohlm v1) or Llama (.sohlm v2 / v3)"
    )
    ap.add_argument("--arch", choices=("gpt2", "llama"), default="gpt2")
    ap.add_argument(
        "--quant",
        choices=("q8_0", "q6_0", "q4_0", "q5_0", "q4_q5_head"),
        default="q8_0",
    )
    ap.add_argument("--score-scale", type=float, default=1.0)
    ap.add_argument(
        "--reading-conditioned",
        action="store_true",
        help="Set FLAG_READING_CONDITIONED (bit 7) for Soh-LM v3 dual-mode reading-prefix models",
    )
    ap.add_argument("--source", "--model-dir", dest="source", type=Path, required=True)
    ap.add_argument("--output", "--out", dest="output", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--verify-with", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.arch == "gpt2":
        if args.quant != "q8_0":
            raise SystemExit("--arch gpt2 (.sohlm v1) only supports --quant q8_0")
        if args.score_scale != 1.0:
            raise SystemExit("--arch gpt2 (.sohlm v1) requires --score-scale 1.0")
        if args.reading_conditioned:
            raise SystemExit("--arch gpt2 (.sohlm v1) does not support --reading-conditioned")
        label = compile_sohlm(args.source, args.output, args.label)
    else:
        label = compile_sohlm_llama(
            args.source,
            args.output,
            args.label,
            args.quant,
            args.score_scale,
            reading_conditioned=args.reading_conditioned,
        )
    elapsed = time.perf_counter() - t0
    size = args.output.stat().st_size
    sha = sha256_file(args.output)
    print(f"compiled: {args.output}")
    print(
        f"arch: {args.arch}, quant: {args.quant}, score_scale: {args.score_scale}, "
        f"reading_conditioned: {args.reading_conditioned}"
    )
    print(f"label: {label}")
    print(f"bytes: {size}")
    print(f"sha256: {sha}")
    print(f"compile_s: {elapsed:.2f}")

    if args.verify_with is not None:
        if args.arch == "gpt2":
            verify_against_pytorch(args.source, args.output, args.verify_with)
        else:
            raise SystemExit("--verify-with is only implemented for --arch gpt2")


if __name__ == "__main__":
    main()
