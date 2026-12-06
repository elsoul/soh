#!/usr/bin/env bash
# Builds the core through scripts/build-core.sh, builds the acceptance runner
# with swiftc, and runs every case in tests/acceptance/cases.
#
# The runner links only target/release/libsoh_ffi.a and sees the core only
# through include/soh_core.h, the same boundary the macOS host uses.
#
# Usage: tests/acceptance/run.sh [runner options]
#   --filter TEXT    run only cases whose id or suite contains TEXT
#   --list           list cases without running them
#   --in-process     run all cases in one process (for a debugger)
# Environment:
#   SOH_ACCEPTANCE_SKIP_CORE_BUILD=1   use the existing libsoh_ffi.a as is
#   SOH_ACCEPTANCE_SANITIZE=address    build the runner with AddressSanitizer.
#       Only the runner's Swift code is instrumented, but the allocator is
#       replaced for the whole process, so a read through a borrowed pointer
#       into memory the core has already freed is reported. The core itself
#       is not instrumented. The output binary is soh-acceptance-asan.
#
# Exit status: 0 when every case passes; 1 when a case fails, crashes or
# times out; 2 for a build, usage or case-file error.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/target/acceptance"
LIB="$ROOT/target/release/libsoh_ffi.a"
HEADER="$ROOT/include/soh_core.h"
RUNNER="$OUT/soh-acceptance"
REPORT="$OUT/report.txt"

cd "$ROOT" || exit 2

if [ "${SOH_ACCEPTANCE_SKIP_CORE_BUILD:-0}" != "1" ]; then
  if ! "$ROOT/scripts/build-core.sh"; then
    echo "error: scripts/build-core.sh failed; the acceptance cases were not run." >&2
    exit 2
  fi
fi
if [ ! -f "$LIB" ]; then
  echo "error: $LIB not found; the acceptance cases were not run." >&2
  exit 2
fi

mkdir -p "$OUT" || exit 2
SANITIZE_ARGS=()
SANITIZE_NOTE="なし"
if [ -n "${SOH_ACCEPTANCE_SANITIZE:-}" ]; then
  SANITIZE_ARGS=("-sanitize=${SOH_ACCEPTANCE_SANITIZE}")
  SANITIZE_NOTE="${SOH_ACCEPTANCE_SANITIZE} (runner only)"
  RUNNER="$OUT/soh-acceptance-asan"
  REPORT="$OUT/report-sanitize.txt"
fi
# -liconv is what a Rust static library built on std needs on macOS beyond
# libSystem. No core-internal symbol is referenced by the runner.
if ! xcrun swiftc -swift-version 5 -Onone -g ${SANITIZE_ARGS[@]+"${SANITIZE_ARGS[@]}"} \
    -import-objc-header "$HEADER" \
    "$ROOT"/tests/acceptance/runner/*.swift \
    "$LIB" -Xlinker -liconv -Xlinker -framework -Xlinker Accelerate \
    -module-name SohAcceptance \
    -o "$RUNNER"; then
  echo "error: building the acceptance runner failed; the acceptance cases were not run." >&2
  exit 2
fi

{
  echo "==== 実行条件 ===="
  echo "日時: $(date '+%Y-%m-%d %H:%M:%S %z')"
  if rev="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"; then
    branch="$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)"
    echo "revision: ${rev} (branch ${branch})"
    dirty="$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    if [ "${dirty}" = "0" ]; then
      echo "作業ツリー: 変更なし。この revision に対する実行"
    else
      echo "作業ツリー: 未コミットの変更が ${dirty} 件ある。この revision そのものに対する実行ではない"
    fi
  else
    echo "revision: 取得できない"
  fi
  model="$(sysctl -n hw.model 2>/dev/null)"
  cpu="$(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
  echo "機種: ${model} / ${cpu} / $(uname -m)"
  echo "OS: $(sw_vers -productName 2>/dev/null) $(sw_vers -productVersion 2>/dev/null) ($(sw_vers -buildVersion 2>/dev/null))"
  echo "Xcode: $(xcodebuild -version 2>/dev/null | tr '\n' ' ')"
  echo "Swift: $(xcrun swiftc --version 2>/dev/null | head -n 1)"
  # shellcheck disable=SC1091
  echo "Rust: $( (source "$ROOT/scripts/env.sh" >/dev/null 2>&1 && rustc --version) 2>/dev/null || echo '取得できない')"
  lib_hash="$(shasum -a 256 "$LIB" | cut -c1-16)"
  lib_time="$(stat -f '%Sm' -t '%Y-%m-%d %H:%M:%S' "$LIB")"
  echo "コア: ${LIB} (sha256 ${lib_hash}..., ${lib_time})"
  echo "実行器の sanitizer: ${SANITIZE_NOTE}"
  if [ -f "$ROOT/docs/architecture/core-boundary.md" ]; then
    boundary_hash="$(shasum -a 256 "$ROOT/docs/architecture/core-boundary.md" | cut -c1-16)..."
  else
    boundary_hash="n/a"
  fi
  echo "契約: core-boundary.md sha256 ${boundary_hash}, soh_core.h sha256 $(shasum -a 256 "$HEADER" | cut -c1-16)..."
  echo ""
} | tee "$REPORT"

"$RUNNER" --cases "$ROOT/tests/acceptance/cases" "$@" | tee -a "$REPORT"
status=${PIPESTATUS[0]}
echo ""
echo "記録: $REPORT"
exit "$status"
