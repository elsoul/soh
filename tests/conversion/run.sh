#!/usr/bin/env bash
# Runs the basic-sentence cases (tests/conversion/cases) through the product.
#
# The runner links only target/release/libsoh_ffi.a and sees the core only
# through include/soh_core.h. It types each case's `keys` one key at a time,
# presses Space, reads the segments, aligns them with the case by Shift+← and
# Shift+→, reads the candidates, and classifies the result by
# tests/conversion/FORMAT.md section 3.
#
# Usage: tests/conversion/run.sh [options]
#   --dictionary PATH   compiled system dictionary (soh_engine_new_with_dictionary).
#                       Without it the built-in synthetic dictionary is used
#                       (soh_engine_new), which is not meant to pass these cases.
#   --name NAME         prefix of the output files (default: soh, or soh-builtin
#                       without a dictionary)
#   --out DIR           output directory (default: artifacts/conversion; not in Git)
#   --cases DIR         case directory (default: tests/conversion/cases)
#   --filter TEXT       only cases whose id, file name or a tag contains TEXT
# Environment:
#   SOH_CONVERSION_SKIP_CORE_BUILD=1   use the existing libsoh_ffi.a as is
#
# Exit status: 0 when every `required` case passes; 1 when one does not;
# 2 for a build, usage, case-file or dictionary error.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="$ROOT/target/conversion"
LIB="$ROOT/target/release/libsoh_ffi.a"
HEADER="$ROOT/include/soh_core.h"
RUNNER="$BUILD/soh-conversion"

cd "$ROOT" || exit 2

OUT="$ROOT/artifacts/conversion"
CASES="$ROOT/tests/conversion/cases"
NAME=""
DICTIONARY=""
PASS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dictionary) [ "$#" -ge 2 ] || { echo "error: --dictionary needs a path" >&2; exit 2; }; DICTIONARY="$2"; shift 2 ;;
    --name) [ "$#" -ge 2 ] || { echo "error: --name needs a value" >&2; exit 2; }; NAME="$2"; shift 2 ;;
    --out) [ "$#" -ge 2 ] || { echo "error: --out needs a directory" >&2; exit 2; }; OUT="$2"; shift 2 ;;
    --cases) [ "$#" -ge 2 ] || { echo "error: --cases needs a directory" >&2; exit 2; }; CASES="$2"; shift 2 ;;
    --filter) [ "$#" -ge 2 ] || { echo "error: --filter needs a value" >&2; exit 2; }; PASS+=(--filter "$2"); shift 2 ;;
    *) echo "error: unknown option $1" >&2; exit 2 ;;
  esac
done
if [ -n "$DICTIONARY" ]; then
  if [ ! -f "$DICTIONARY" ]; then
    echo "error: dictionary file not found: $DICTIONARY" >&2
    exit 2
  fi
  PASS+=(--dictionary "$DICTIONARY")
  [ -n "$NAME" ] || NAME="soh"
else
  [ -n "$NAME" ] || NAME="soh-builtin"
fi

if [ "${SOH_CONVERSION_SKIP_CORE_BUILD:-0}" != "1" ]; then
  if ! "$ROOT/scripts/build-core.sh"; then
    echo "error: scripts/build-core.sh failed; the cases were not run." >&2
    exit 2
  fi
fi
if [ ! -f "$LIB" ]; then
  echo "error: $LIB not found; the cases were not run." >&2
  exit 2
fi

mkdir -p "$BUILD" || exit 2
if ! xcrun swiftc -swift-version 5 -O \
    -import-objc-header "$HEADER" \
    "$ROOT"/tests/conversion/runner/*.swift \
    "$LIB" -Xlinker -liconv -Xlinker -framework -Xlinker Accelerate \
    -module-name SohConversion \
    -o "$RUNNER"; then
  echo "error: building the conversion runner failed; the cases were not run." >&2
  exit 2
fi

REVISION="取得できない"
if rev="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"; then
  dirty="$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
  if [ "$dirty" = "0" ]; then
    REVISION="$rev"
  else
    REVISION="$rev + 未コミットの変更 ${dirty} 件（この revision そのものに対する実行ではない）"
  fi
fi
MACHINE="$(sysctl -n hw.model 2>/dev/null) / $(sw_vers -productName 2>/dev/null) $(sw_vers -productVersion 2>/dev/null) ($(sw_vers -buildVersion 2>/dev/null))"

echo "==== 実行条件 ===="
echo "日時: $(date '+%Y-%m-%d %H:%M:%S %z')"
echo "revision: $REVISION"
echo "機種: $MACHINE"
echo "コア: ${LIB} (sha256 $(shasum -a 256 "$LIB" | cut -c1-16)...)"
if [ -n "$DICTIONARY" ]; then
  echo "辞書ファイル: ${DICTIONARY} (sha256 $(shasum -a 256 "$DICTIONARY" | cut -c1-16)...)"
else
  echo "辞書ファイル: なし（組み込みの人工辞書。基本文章ケースの合否には使えない）"
fi
echo "ケース: ${CASES} (sha256 $(cat "$CASES"/*.json | shasum -a 256 | cut -c1-16)...)"
echo ""

"$RUNNER" --cases "$CASES" --out "$OUT" --name "$NAME" --engine-revision "$REVISION" --machine "$MACHINE" ${PASS[@]+"${PASS[@]}"}
exit $?
