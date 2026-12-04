#!/usr/bin/env bash
# Reproducible ablation benchmark for Soh (docs/evaluation/benchmark-plan.md).
#
# Compares:
#   B0   : Rust lattice + Mozc OSS dictionary data (DictionaryFirstRanker only,
#          no ranking table)
#   B0+P : Same core + same dictionary data + PairRanker (section::RANKING)
#
# Outputs aggregate conversion metrics (via tests/conversion/run.sh, never
# printing individual `measured` cases) and reference core timing/RSS (via
# soh-ffi's `measure` example) to artifacts/benchmark/.
#
# Usage: scripts/benchmark-ablation.sh [--rounds N]
set -euo pipefail

ROUNDS=5
while [ $# -gt 0 ]; do
  case "$1" in
    --rounds)
      ROUNDS="$2"
      shift 2
      ;;
    *)
      echo "usage: scripts/benchmark-ablation.sh [--rounds N]" >&2
      exit 2
      ;;
  esac
done

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$SOH_ROOT"

SOURCE="${SOH_DICT_SOURCE_DIR:-$SOH_ROOT/downloads/dict/mozc}"
MANIFEST="$SOH_ROOT/scripts/dictionary/manifest.tsv"
BENCH_DIR="$SOH_ROOT/target/benchmark"
OUT_DIR="$SOH_ROOT/artifacts/benchmark"
mkdir -p "$BENCH_DIR" "$OUT_DIR/b0" "$OUT_DIR/b0p"

scripts/fetch-dictionary.sh --verify >/dev/null
rev="$(awk -F'\t' '$1=="@source" {print $3}' "$MANIFEST")"
label="mozc-oss@${rev:0:8}"

echo "== Ensure release core & B0+P system dictionary"
scripts/build-core.sh >/dev/null
if [ ! -f "$SOH_ROOT/target/dict/system.sohdict" ]; then
  scripts/build-dictionary.sh >/dev/null
fi

B0_DICT="$BENCH_DIR/b0-no-ranking.sohdict"
B0P_DICT="$SOH_ROOT/target/dict/system.sohdict"

echo "== Build B0 dictionary (without ranking section)"
cargo run --release -q -p soh-dict -- from-mozc \
  --source "$SOURCE" --output "$B0_DICT.part" --label "$label" --no-morphosyntax
cargo run --release -q -p soh-dict -- verify "$B0_DICT.part" >/dev/null
mv "$B0_DICT.part" "$B0_DICT"

echo "== Run conversion suite: B0 (expected non-zero exit when required < 98)"
set +e
tests/conversion/run.sh --dictionary "$B0_DICT" --out "$OUT_DIR/b0" --name soh-b0 \
  >"$OUT_DIR/b0/run.log" 2>&1
b0_rc=$?
set -e
echo "  B0 conversion exit=$b0_rc (see $OUT_DIR/b0/run.log)"

echo "== Run conversion suite: B0+P"
tests/conversion/run.sh --dictionary "$B0P_DICT" --out "$OUT_DIR/b0p" --name soh-b0p \
  >"$OUT_DIR/b0p/run.log" 2>&1

echo "== Run reference core timing (measure --rounds $ROUNDS): B0"
cargo run --release -q -p soh-ffi --example measure -- \
  --dictionary "$B0_DICT" --rounds "$ROUNDS" >"$OUT_DIR/b0/measure.txt"

echo "== Run reference core timing (measure --rounds $ROUNDS): B0+P"
cargo run --release -q -p soh-ffi --example measure -- \
  --dictionary "$B0P_DICT" --rounds "$ROUNDS" >"$OUT_DIR/b0p/measure.txt"

echo ""
echo "================ ABLATION SUMMARY ================"
echo "Date: $(date '+%Y-%m-%d %H:%M:%S %z')"
echo "Commit: $(git rev-parse --short HEAD) (dirty=$(git status --porcelain | wc -l | tr -d ' '))"
echo "Machine: $(sysctl -n hw.model 2>/dev/null) / $(uname -m)"
echo "OS: $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
echo "Rust: $(rustc --version)"
echo "Core lib sha256: $(shasum -a 256 target/release/libsoh_ffi.a | awk '{print $1}')"
echo "B0   dict: $(stat -f '%z' "$B0_DICT") bytes, sha256 $(shasum -a 256 "$B0_DICT" | cut -c1-16)..."
echo "B0+P dict: $(stat -f '%z' "$B0P_DICT") bytes, sha256 $(shasum -a 256 "$B0P_DICT" | cut -c1-16)..."
echo ""
echo "--- B0 (lattice + DictionaryFirstRanker) ---"
grep -E "^(required|measured|区切り):" "$OUT_DIR/b0/run.log" || grep -E "^(required|measured|区切り)" "$OUT_DIR/b0/run.log"
grep -E "^(engine creation|resident memory|  Space \(convert\)|  one typed key)" "$OUT_DIR/b0/measure.txt"
echo ""
echo "--- B0+P (lattice + PairRanker) ---"
grep -E "^(required|measured|区切り)" "$OUT_DIR/b0p/run.log"
grep -E "^(engine creation|resident memory|  Space \(convert\)|  one typed key)" "$OUT_DIR/b0p/measure.txt"
echo "=================================================="
