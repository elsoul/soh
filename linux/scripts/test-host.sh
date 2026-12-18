#!/usr/bin/env bash
# Compiles and runs the headless Linux IBus host C test harness against
# target/release/libsoh_ffi.a. Works on both Linux and macOS (no X11/Wayland/IBus
# daemon required).
#
# Usage: linux/scripts/test-host.sh [--skip-core] [--builtin-only]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LIB="$ROOT/target/release/libsoh_ffi.a"
OUT="$ROOT/target/linux-test"
HARNESS="$OUT/soh-linux-host-harness"

skip_core=0
builtin_only=0
for arg in "$@"; do
  case "$arg" in
    --skip-core) skip_core=1 ;;
    --builtin-only) builtin_only=1 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ "$skip_core" = 0 ]; then
  "$ROOT/scripts/build-core.sh"
fi

if [ ! -f "$LIB" ]; then
  echo "error: $LIB not found; run scripts/build-core.sh first." >&2
  exit 2
fi

mkdir -p "$OUT"
CC="${CC:-cc}"
LINK_FLAGS=(-lpthread -lm)
if [ "$(uname -s)" = "Darwin" ]; then
  LINK_FLAGS+=(-liconv -framework Accelerate)
else
  LINK_FLAGS+=(-ldl)
  # Avoid SIGPIPE under pipefail when scanning static archives with nm.
  if [ "$(nm -u "$LIB" 2>/dev/null | grep -c 'cblas_sgemm' || true)" -gt 0 ]; then
    LINK_FLAGS+=(-lopenblas)
  fi
fi

"$CC" -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic \
  -ffunction-sections -fdata-sections $([ "$(uname -s)" = "Linux" ] && echo "-Wl,--gc-sections") \
  -I"$ROOT/include" -I"$ROOT/linux/ibus" \
  "$ROOT/linux/ibus/soh_ibus_logic.c" \
  "$ROOT/linux/ibus/soh_ibus_context.c" \
  "$ROOT/linux/ibus/soh_ibus_learner.c" \
  "$ROOT/linux/ibus/tests/host_harness.c" \
  "$LIB" \
  "${LINK_FLAGS[@]}" \
  -o "$HARNESS"

DICT_SRC="${SOH_DICT_SOURCE:-$ROOT/target/dict/system.sohdict}"
LM_SRC="${SOH_LM_SOURCE:-$ROOT/target/lm/system.sohlm}"
DICT_ARG=""
LM_ARG=""
if [ "$builtin_only" = 0 ] && [ -f "$DICT_SRC" ] && [ -f "$LM_SRC" ]; then
  DICT_ARG="$DICT_SRC"
  LM_ARG="$LM_SRC"
fi

"$HARNESS" "$DICT_ARG" "$LM_ARG"
