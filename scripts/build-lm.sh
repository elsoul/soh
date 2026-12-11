#!/usr/bin/env bash
# Builds or stages the local small Japanese LM used by Soh's contextual reranker:
#   target/lm/system.sohlm                           verified Q8_0 model (102.4 MB, .sohlm v2)
#   target/lm/notices/llm-jp-3-Apache-2.0-LICENSE    upstream Apache-2.0 base license notice
#   target/lm/notices/soh-lm-v{2,4,5}-NOTICE.txt     Soh-LM Apache-2.0 provenance notice
#   target/lm/info.txt                               verified model metadata from bench_lm
#
# By default, installs `Soh-LM v5` (102.4 MB Q8_0, 100% Apache-2.0, pinned in
# `scripts/lm/manifest-soh-lm-v5.tsv`) whenever staged locally or published on
# GitHub Releases, falling back cleanly to `Soh-LM v4` / `Soh-LM v2`
# (`scripts/lm/manifest-soh-lm-v4.tsv` / `scripts/lm/manifest.tsv`) when `--fetch`
# runs prior to `soh-lm-v5` release tag publication.
#
# Pass `--from-fp32` to download/use the full FP32 safetensors checkpoint (~384 MB
# for v2/v4/v5 / ~150 MB for v1), compile `system.sohlm` locally via
# `scripts/lm/compile_sohlm.py`, and verify exact bit-for-bit SHA-256 parity
# against the pinned `.sohlm` image.
#
# Pass `--v5`, `--v4`, or `--v2` to select the 102.4 MB Llama tier explicitly, `--v1` to
# install the compact 39.2 MB `Soh-LM v1` model (`scripts/lm/manifest-soh-lm-v1.tsv`),
# or `--baseline-rinna` to build the original `v0.1.0-rinna` baseline.
#
# Usage:
#   scripts/build-lm.sh [--fetch] [--prebuilt | --from-fp32]
#                       [--v5 | --v4 | --v2 | --v1 | --baseline-rinna]
#                       [--verify-pytorch | --skip-pytorch-verify]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$SOH_ROOT"

OUT="$SOH_ROOT/target/lm"
fetch=0
mode="prebuilt"
model_variant="auto"
verify_pytorch=auto

for arg in "$@"; do
  case "$arg" in
    --fetch) fetch=1 ;;
    --prebuilt) mode="prebuilt" ;;
    --from-fp32) mode="from-fp32" ;;
    --v5) model_variant="v5" ;;
    --v4) model_variant="v4" ;;
    --v2) model_variant="v2" ;;
    --v1) model_variant="v1" ;;
    --baseline-rinna) model_variant="rinna"; mode="from-fp32" ;;
    --verify-pytorch) verify_pytorch=1 ;;
    --skip-pytorch-verify) verify_pytorch=0 ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ "$model_variant" = "auto" ]; then
  v5_src="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/soh-lm-v5}"
  v5_manifest="$SOH_ROOT/scripts/lm/manifest-soh-lm-v5.tsv"
  v4_src="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/soh-lm-v4}"
  v4_manifest="$SOH_ROOT/scripts/lm/manifest-soh-lm-v4.tsv"
  if [ -f "$v5_manifest" ] && [ "$mode" = "prebuilt" ] && [ -f "$v5_src/soh-lm-v5.sohlm" ]; then
    model_variant="v5"
  elif [ -f "$v5_manifest" ] && [ "$mode" = "from-fp32" ] && [ -f "$v5_src/model.safetensors" ]; then
    model_variant="v5"
  elif [ "$fetch" = 1 ] && [ -f "$v5_manifest" ]; then
    v5_base="$(awk -F'\t' '$1=="@source" {print $2}' "$v5_manifest")"
    v5_rev="$(awk -F'\t' '$1=="@source" {print $3}' "$v5_manifest")"
    v5_asset="$(awk -F'\t' '$1=="@prebuilt" {print $2}' "$v5_manifest")"
    if curl -fsSLI --retry 1 "$v5_base/$v5_rev/$v5_asset" >/dev/null 2>&1; then
      model_variant="v5"
    fi
  fi
fi

if [ "$model_variant" = "auto" ]; then
  v4_src="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/soh-lm-v4}"
  v4_manifest="$SOH_ROOT/scripts/lm/manifest-soh-lm-v4.tsv"
  if [ "$mode" = "prebuilt" ] && [ -f "$v4_src/soh-lm-v4.sohlm" ]; then
    model_variant="v4"
  elif [ "$mode" = "from-fp32" ] && [ -f "$v4_src/model.safetensors" ]; then
    model_variant="v4"
  elif [ "$fetch" = 1 ] && [ -f "$v4_manifest" ]; then
    v4_base="$(awk -F'\t' '$1=="@source" {print $2}' "$v4_manifest")"
    v4_rev="$(awk -F'\t' '$1=="@source" {print $3}' "$v4_manifest")"
    v4_asset="$(awk -F'\t' '$1=="@prebuilt" {print $2}' "$v4_manifest")"
    if curl -fsSLI --retry 1 "$v4_base/$v4_rev/$v4_asset" >/dev/null 2>&1; then
      model_variant="v4"
    else
      echo "note: $v4_rev release asset not yet published at $v4_base/$v4_rev; falling back to verified Soh-LM v2"
      model_variant="v2"
    fi
  else
    model_variant="v2"
  fi
fi

case "$model_variant" in
  rinna)
    MANIFEST="$SOH_ROOT/scripts/lm/manifest-rinna-v0.1.0.tsv"
    SOURCE="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/rinna-japanese-gpt2-xsmall}"
    ;;
  v1)
    MANIFEST="$SOH_ROOT/scripts/lm/manifest-soh-lm-v1.tsv"
    SOURCE="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/soh-lm-v1}"
    ;;
  v2)
    MANIFEST="$SOH_ROOT/scripts/lm/manifest.tsv"
    SOURCE="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/soh-lm-v2}"
    ;;
  v4)
    MANIFEST="$SOH_ROOT/scripts/lm/manifest-soh-lm-v4.tsv"
    SOURCE="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/soh-lm-v4}"
    ;;
  v5)
    MANIFEST="$SOH_ROOT/scripts/lm/manifest-soh-lm-v5.tsv"
    SOURCE="${SOH_LM_SOURCE_DIR:-$SOH_ROOT/downloads/models/soh-lm-v5}"
    ;;
esac

base="$(awk -F'\t' '$1=="@source" {print $2}' "$MANIFEST")"
rev="$(awk -F'\t' '$1=="@source" {print $3}' "$MANIFEST")"
manifest_arch="$(awk -F'\t' '$1=="@arch" {print $2}' "$MANIFEST")"
manifest_quant="$(awk -F'\t' '$1=="@quant" {print $2}' "$MANIFEST")"
manifest_score_scale="$(awk -F'\t' '$1=="@score_scale" {print $2}' "$MANIFEST")"
manifest_label="$(awk -F'\t' '$1=="@label" {print $2}' "$MANIFEST")"
prebuilt_path="$(awk -F'\t' '$1=="@prebuilt" {print $2}' "$MANIFEST")"
prebuilt_bytes="$(awk -F'\t' '$1=="@prebuilt" {print $3}' "$MANIFEST")"
prebuilt_sha="$(awk -F'\t' '$1=="@prebuilt" {print $4}' "$MANIFEST")"
manifest_arch="${manifest_arch:-gpt2}"
manifest_quant="${manifest_quant:-q8_0}"
manifest_score_scale="${manifest_score_scale:-1.0}"

if [ -z "$base" ] || [ -z "$rev" ]; then
  echo "error: no @source line in $MANIFEST" >&2
  exit 2
fi

if [ "$mode" = "prebuilt" ] && [ -z "$prebuilt_path" ]; then
  mode="from-fp32"
fi

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

fetch_and_verify() {
  local rel="$1" bytes="$2" sha="$3"
  local dst="$SOURCE/$rel"
  if [ "$fetch" = 1 ] && { [ ! -f "$dst" ] || [ "$(sha256_of "$dst")" != "$sha" ]; }; then
    mkdir -p "$(dirname "$dst")"
    local tmp="$dst.part"
    if ! curl -fsSL --retry 3 -o "$tmp" "$base/$rev/$rel"; then
      echo "fetch failed: $rel ($base/$rev/$rel)" >&2
      rm -f "$tmp"
      return 1
    fi
    mv "$tmp" "$dst"
  fi
  if [ ! -f "$dst" ]; then
    echo "missing: $dst (run scripts/build-lm.sh --fetch)" >&2
    return 1
  fi
  local actual size
  actual="$(sha256_of "$dst")"
  size="$(wc -c < "$dst" | tr -d ' ')"
  if [ "$actual" != "$sha" ] || [ "$size" != "$bytes" ]; then
    echo "mismatch: $rel (expected $bytes bytes $sha, got $size bytes $actual)" >&2
    return 1
  fi
  return 0
}

fail=0
count=0

if [ "$mode" = "prebuilt" ]; then
  count=$((count + 1))
  fetch_and_verify "$prebuilt_path" "$prebuilt_bytes" "$prebuilt_sha" || fail=1
  while IFS=$'\t' read -r path bytes sha use; do
    case "$path" in ''|\#*|@*) continue ;; esac
    [ "$use" = "notice" ] || continue
    count=$((count + 1))
    fetch_and_verify "$path" "$bytes" "$sha" || fail=1
  done < "$MANIFEST"
else
  while IFS=$'\t' read -r path bytes sha use; do
    case "$path" in ''|\#*|@*) continue ;; esac
    count=$((count + 1))
    fetch_and_verify "$path" "$bytes" "$sha" || fail=1
  done < "$MANIFEST"
fi

if [ "$fail" != 0 ]; then
  echo "lm source: NOT verified ($SOURCE)" >&2
  exit 1
fi
echo "lm source: $count files verified at $rev ($SOURCE, mode=$mode)"

cargo build --release -q -p soh-lm --example bench_lm
BENCH_BIN="$SOH_ROOT/target/release/examples/bench_lm"

rm -rf "$OUT/notices"
mkdir -p "$OUT/notices"

if [ "$mode" = "prebuilt" ]; then
  cp "$SOURCE/$prebuilt_path" "$OUT/system.sohlm.part"
  "$BENCH_BIN" --model "$OUT/system.sohlm.part" --info | tee "$OUT/info.txt"
  mv "$OUT/system.sohlm.part" "$OUT/system.sohlm"
else
  if [ -n "$manifest_label" ]; then
    label="$manifest_label"
  else
    label="rinna-gpt2-xsmall@${rev:0:8}"
  fi

  verify_args=()
  if [ "$manifest_arch" != "gpt2" ]; then
    verify_pytorch=0
  elif [ "$verify_pytorch" = auto ]; then
    if [ -d "$SOH_ROOT/tools/convlab/b3-reranker" ] && python3 -c "import torch" >/dev/null 2>&1; then
      verify_pytorch=1
    else
      echo "note: skipping optional PyTorch parity check (tools/convlab/b3-reranker or torch unavailable)"
      verify_pytorch=0
    fi
  fi
  if [ "$verify_pytorch" = 1 ]; then
    verify_args+=(--verify-with "$BENCH_BIN")
  fi

  python3 "$SOH_ROOT/scripts/lm/compile_sohlm.py" \
    --arch "$manifest_arch" \
    --quant "$manifest_quant" \
    --score-scale "$manifest_score_scale" \
    --source "$SOURCE" \
    --output "$OUT/system.sohlm.part" \
    --label "$label" \
    ${verify_args[@]+"${verify_args[@]}"}

  if [ -n "$prebuilt_sha" ]; then
    rebuilt_sha="$(sha256_of "$OUT/system.sohlm.part")"
    rebuilt_bytes="$(wc -c < "$OUT/system.sohlm.part" | tr -d ' ')"
    if [ "$rebuilt_sha" != "$prebuilt_sha" ] || [ "$rebuilt_bytes" != "$prebuilt_bytes" ]; then
      echo "error: compiled .sohlm digest mismatch (expected $prebuilt_bytes bytes $prebuilt_sha, got $rebuilt_bytes bytes $rebuilt_sha)" >&2
      rm -f "$OUT/system.sohlm.part"
      exit 1
    fi
    echo "fp32->sohlm bit-for-bit parity: OK ($rebuilt_sha)"
  fi

  "$BENCH_BIN" --model "$OUT/system.sohlm.part" --info | tee "$OUT/info.txt"
  mv "$OUT/system.sohlm.part" "$OUT/system.sohlm"
fi

# Stage verbatim model notices traveling with the compiled weights.
if [ "$model_variant" = "rinna" ]; then
  {
    echo "rinna/japanese-gpt2-xsmall (revision $rev)"
    echo "Source: https://huggingface.co/rinna/japanese-gpt2-xsmall"
    echo "License: MIT License"
    echo ""
    echo "MIT License"
    echo ""
    echo "Copyright (c) 2021 rinna Co., Ltd."
    echo ""
    echo "Permission is hereby granted, free of charge, to any person obtaining a copy"
    echo "of this software and associated documentation files (the \"Software\"), to deal"
    echo "in the Software without restriction, including without limitation the rights"
    echo "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell"
    echo "copies of the Software, and to permit persons to whom the Software is"
    echo "furnished to do so, subject to the following conditions:"
    echo ""
    echo "The above copyright notice and this permission notice shall be included in all"
    echo "copies or substantial portions of the Software."
    echo ""
    echo "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR"
    echo "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,"
    echo "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE"
    echo "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER"
    echo "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,"
    echo "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE"
    echo "SOFTWARE."
    echo ""
    echo "---- Upstream README.md ----"
    cat "$SOURCE/README.md"
  } > "$OUT/notices/rinna-LICENSE"
else
  while IFS=$'\t' read -r path bytes sha use; do
    case "$path" in ''|\#*|@*) continue ;; esac
    [ "$use" = "notice" ] || continue
    cp "$SOURCE/$path" "$OUT/notices/$(basename "$path")"
  done < "$MANIFEST"
fi

echo "built: $OUT/system.sohlm"
