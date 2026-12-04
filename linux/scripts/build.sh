#!/usr/bin/env bash
# Builds the Linux IBus input method (`ibus-engine-soh`) and stages runtime
# resources (`system.sohdict`, `system.sohlm`, notices) under target/linux/.
#
# Usage: linux/scripts/build.sh [--skip-core] [--cblas | --no-cblas]
#
# Prerequisites on Ubuntu 26.04:
#   sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev libopenblas-dev
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/target/linux"
BIN_DIR="$OUT/libexec"
DATA_DIR="$OUT/share/soh"
COMP_DIR="$OUT/share/ibus/component"
LIB="$ROOT/target/release/libsoh_ffi.a"
HEADER_DIR="$ROOT/include"
VERSION="0.1.0"
ICON_SVG="$ROOT/assets/brand/logos/soh-symbol-ruby.svg"

skip_core=0
cblas_mode="auto"
for arg in "$@"; do
  case "$arg" in
    --skip-core) skip_core=1 ;;
    --cblas) cblas_mode="on" ;;
    --no-cblas) cblas_mode="off" ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ "$(uname -s)" != "Linux" ]; then
  echo "error: linux/scripts/build.sh builds the native Linux IBus binary and must run on Linux." >&2
  echo "       For headless C logic tests on macOS, run linux/scripts/test-host.sh." >&2
  exit 2
fi

if ! command -v pkg-config >/dev/null 2>&1; then
  echo "error: pkg-config not found (sudo apt install pkg-config libibus-1.0-dev libglib2.0-dev)." >&2
  exit 2
fi
if ! pkg-config --exists ibus-1.0 glib-2.0; then
  echo "error: ibus-1.0 / glib-2.0 development headers not found." >&2
  echo "       Run: sudo apt install build-essential pkg-config libibus-1.0-dev libglib2.0-dev" >&2
  exit 2
fi

use_cblas=0
case "$cblas_mode" in
  on)
    use_cblas=1
    ;;
  off)
    use_cblas=0
    ;;
  auto)
    if pkg-config --exists openblas 2>/dev/null || ldconfig -p 2>/dev/null | grep -q 'libopenblas\.so'; then
      use_cblas=1
    fi
    ;;
esac

if [ "$skip_core" = 0 ]; then
  echo "== core (release, Linux, cblas=$use_cblas)"
  if [ "$use_cblas" = 1 ]; then
    "$ROOT/scripts/build-core.sh" --features cblas
  else
    "$ROOT/scripts/build-core.sh"
  fi
fi

if [ ! -f "$LIB" ]; then
  echo "error: $LIB not found; run without --skip-core first." >&2
  exit 2
fi

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

echo "core library sha256: $(sha256_of "$LIB")"

mkdir -p "$BIN_DIR" "$DATA_DIR" "$COMP_DIR"

echo "== ibus-engine-soh (C11)"
IBUS_CFLAGS="$(pkg-config --cflags ibus-1.0 glib-2.0)"
IBUS_LIBS="$(pkg-config --libs ibus-1.0 glib-2.0)"
EXTRA_CFLAGS=()
EXTRA_LIBS=(-lpthread -ldl -lm)
if [ "$use_cblas" = 1 ]; then
  EXTRA_CFLAGS+=(-DSOH_USE_CBLAS=1)
  EXTRA_LIBS+=(-lopenblas)
fi

CC="${CC:-cc}"
# Note: libibus-1.0's public ibusdebug.h uses GNU named variadic macros, so we
# compile with strict -Wall -Wextra -Werror (without -Wpedantic on IBus headers).
# shellcheck disable=SC2086
"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
  -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -DSOH_VERSION_STR="\"$VERSION\"" \
  "${EXTRA_CFLAGS[@]}" \
  -I"$HEADER_DIR" -I"$ROOT/linux/ibus" \
  $IBUS_CFLAGS \
  "$ROOT/linux/ibus/soh_ibus_logic.c" \
  "$ROOT/linux/ibus/soh_ibus_learner.c" \
  "$ROOT/linux/ibus/soh_ibus_engine.c" \
  "$ROOT/linux/ibus/main.c" \
  "$LIB" \
  $IBUS_LIBS \
  "${EXTRA_LIBS[@]}" \
  -o "$BIN_DIR/ibus-engine-soh"

ICON_STAGE="$OUT/share/icons/hicolor/scalable/apps"
mkdir -p "$ICON_STAGE"
if [ -f "$ICON_SVG" ]; then
  cp "$ICON_SVG" "$ICON_STAGE/soh.svg"
fi

sed -e "s|@EXEC_PATH@|/usr/local/libexec/ibus-engine-soh|g" \
    -e "s|@VERSION@|$VERSION|g" \
    -e "s|@ICON_PATH@|/usr/local/share/icons/hicolor/scalable/apps/soh.svg|g" \
    "$ROOT/linux/ibus/soh.xml.in" > "$COMP_DIR/soh.xml"

echo "== resources"
if [ -f "$ROOT/target/dict/system.sohdict" ]; then
  cp "$ROOT/target/dict/system.sohdict" "$DATA_DIR/system.sohdict"
  echo "staged: $DATA_DIR/system.sohdict ($(wc -c < "$DATA_DIR/system.sohdict" | tr -d ' ') bytes)"
  if [ -d "$ROOT/target/dict/notices" ]; then
    mkdir -p "$DATA_DIR/notices"
    cp "$ROOT/target/dict/notices/"* "$DATA_DIR/notices/"
  fi
else
  echo "note: target/dict/system.sohdict absent (run scripts/build-dictionary.sh --fetch to bundle full dictionary)"
fi

if [ -f "$ROOT/target/lm/system.sohlm" ]; then
  cp "$ROOT/target/lm/system.sohlm" "$DATA_DIR/system.sohlm"
  echo "staged: $DATA_DIR/system.sohlm ($(wc -c < "$DATA_DIR/system.sohlm" | tr -d ' ') bytes)"
  if [ -d "$ROOT/target/lm/notices" ]; then
    mkdir -p "$DATA_DIR/notices"
    cp "$ROOT/target/lm/notices/"* "$DATA_DIR/notices/"
  fi
else
  echo "note: target/lm/system.sohlm absent (run scripts/build-lm.sh --fetch to bundle local LM)"
fi

echo "built: $BIN_DIR/ibus-engine-soh"
echo "next: linux/scripts/check.sh && linux/scripts/test-host.sh"
