#!/usr/bin/env python3
"""Deterministic compiler from rinna/japanese-gpt2-xsmall safetensors + spiece.model
into Soh's `.sohlm` v1 binary format (row-wise Q8_0 weights + F16 wpe + embedded
SentencePiece Unigram tokenizer & Darts precompiled_charsmap).

Optionally verifies 100% tokenization parity and Q8_0 vs PyTorch FP32 log-likelihood
accuracy against the compiled Rust `soh-lm` binary (`--verify-with`).
"""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sentencepiece import sentencepiece_model_pb2 as sp_pb2

MAGIC = b"SOHLM\x00\x00\x00"
FORMAT_VERSION = 1
HEADER_SIZE = 64
SECTION_TABLE_OFFSET = 64
SECTION_TABLE_BYTES = 48
FIRST_SECTION_MIN_OFFSET = HEADER_SIZE + SECTION_TABLE_BYTES
SECTION_ALIGNMENT = 8
QUANT_Q8_0 = 1

FLAG_DO_LOWER_CASE = 1 << 0
FLAG_ADD_DUMMY_PREFIX = 1 << 1
FLAG_REMOVE_EXTRA_WHITESPACES = 1 << 2
FLAG_ESCAPE_WHITESPACES = 1 << 3
FLAG_WPE_F16 = 1 << 4

COMPILER_RULES = (
    "sohlm v1 rules 1: gpt2 Q8_0 row-wise symmetric [-127,127], "
    "wpe f16, ln/bias f32, spiece unigram + precompiled_charsmap"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checksum64(data: bytes) -> int:
    """Exact mirror of `crates/soh-lm/src/format.rs::checksum`."""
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
        dt = dtype_map.get(meta["dtype"])
        if dt is None:
            continue
        a, b = meta["data_offsets"]
        arr = np.frombuffer(raw, dtype=dt, count=(b - a) // np.dtype(dt).itemsize, offset=data_start + a)
        out[k] = arr.reshape(meta["shape"])
    return out


def pad_to(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem != 0:
        buf.extend(b"\x00" * (align - rem))


def append_f32(buf: bytearray, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite f32 weight encountered")
    buf.extend(a.tobytes())


def append_q8_matrix(buf: bytearray, mat: np.ndarray) -> None:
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
    pad_to(buf, 4)


def build_tokenizer_section(sp_model_path: Path, vocab_size: int) -> Tuple[bytes, int, int, int]:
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
    label_hasher.update(COMPILER_RULES.encode("utf-8"))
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

    out = bytearray(FIRST_SECTION_MIN_OFFSET)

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
        FORMAT_VERSION,
        HEADER_SIZE,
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
        SECTION_TABLE_OFFSET,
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
    ap = argparse.ArgumentParser(description="Compile rinna GPT-2 into .sohlm v1")
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--verify-with", type=Path, default=None)
    args = ap.parse_args()

    label = compile_sohlm(args.source, args.output, args.label)
    size = args.output.stat().st_size
    sha = sha256_file(args.output)
    print(f"compiled: {args.output}")
    print(f"label: {label}")
    print(f"bytes: {size}")
    print(f"sha256: {sha}")

    if args.verify_with is not None:
        verify_against_pytorch(args.source, args.output, args.verify_with)


if __name__ == "__main__":
    main()
