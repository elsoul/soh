#!/usr/bin/env bash
# Checks the acceptance runner itself. It does not judge the product.
#
#  1. wrong-expectations.json: every case states a deliberately wrong
#     expectation, so every case must be reported as FAIL.
#  2. fault-shim.c: the real core is wrapped by a shim that injects one
#     contract violation at a time (SOH_FAULT=n). With any fault active, the
#     normal case set must report failures. This part needs llvm-objcopy
#     (for example from Homebrew's llvm) to rename the core's symbols in a
#     private copy of the library; it is skipped when the tool is missing.
#
# Run tests/acceptance/run.sh first: this script uses the runner and the core
# library it built.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="$ROOT/target/acceptance"
RUNNER="$OUT/soh-acceptance"
LIB="$ROOT/target/release/libsoh_ffi.a"
HERE="$ROOT/tests/acceptance/selfcheck"
WORK="$OUT/selfcheck"
status=0

if [ ! -x "$RUNNER" ] || [ ! -f "$LIB" ]; then
  echo "error: run tests/acceptance/run.sh first (runner or core library not found)." >&2
  exit 2
fi
mkdir -p "$WORK" || exit 2

echo "== 1. わざと誤った期待値（すべて FAIL になること） =="
out="$("$RUNNER" --cases "$HERE/wrong-expectations.json" 2>&1)"
total="$(printf '%s\n' "$out" | grep -c -E '^(PASS|FAIL|CRASH|TIMEOUT|ERROR) ')"
failed="$(printf '%s\n' "$out" | grep -c -E '^FAIL ')"
echo "FAIL と報告されたケース: ${failed} / ${total}"
if [ "$total" = "0" ] || [ "$failed" != "$total" ]; then
  printf '%s\n' "$out" | grep -E '^(PASS|CRASH|TIMEOUT|ERROR) '
  echo "NG: 誤った期待値を見逃したケースがある"
  status=1
fi

echo ""
echo "== 2. 欠陥を注入したコア（どの欠陥でも失敗が報告されること） =="
OBJCOPY="${LLVM_OBJCOPY:-}"
if [ -z "$OBJCOPY" ]; then
  for c in llvm-objcopy /opt/homebrew/opt/llvm/bin/llvm-objcopy /usr/local/opt/llvm/bin/llvm-objcopy; do
    if command -v "$c" >/dev/null 2>&1; then OBJCOPY="$c"; break; fi
  done
fi
if [ -z "$OBJCOPY" ]; then
  echo "未実行: llvm-objcopy が見つからない（LLVM_OBJCOPY で場所を指定できる）"
  exit "$status"
fi

cp "$LIB" "$WORK/libreal.a" || exit 2
args=()
for f in abi_version engine_new engine_new_with_dictionary engine_dictionary_label engine_free \
         session_new session_free session_handle_key session_commit session_cancel session_snapshot \
         session_set_input_mode session_select_candidate session_choose_candidate session_candidate \
         session_segment session_reconvert \
         session_set_features session_set_context session_clear_context session_clear_adaptation \
         lm_open lm_label lm_free session_set_lm \
         learner_new learner_open_file learner_save_file learner_delete_file learner_free \
         session_set_learner learner_forget_last learner_forget_reading learner_clear learner_stats; do
  args+=(--redefine-sym "_soh_${f}=_real_soh_${f}")
done
"$OBJCOPY" "${args[@]}" "$WORK/libreal.a" || exit 2
xcrun clang -c -O1 -I "$ROOT/include" "$HERE/fault-shim.c" -o "$WORK/fault-shim.o" || exit 2
xcrun swiftc -swift-version 5 -Onone -import-objc-header "$ROOT/include/soh_core.h" \
  "$ROOT"/tests/acceptance/runner/*.swift "$WORK/fault-shim.o" "$WORK/libreal.a" \
  -Xlinker -liconv -Xlinker -framework -Xlinker Accelerate \
  -module-name SohAcceptance -o "$WORK/soh-acceptance-faulty" || exit 2

passed_count() {
  printf '%s\n' "$1" | grep '^合計' | sed -E 's/.*合格 ([0-9]+).*/\1/'
}

# Baseline: the shim with no fault must behave like the real core. A fault
# counts as detected only when fewer cases pass than in this baseline, so
# failures the product already has are not mistaken for detection.
out="$(SOH_FAULT=0 "$WORK/soh-acceptance-faulty" --cases "$ROOT/tests/acceptance/cases" 2>&1)"
baseline="$(passed_count "$out")"
if [ -z "$baseline" ]; then
  echo "error: baseline run did not finish." >&2
  exit 2
fi
echo "欠陥なし（基準）: $(printf '%s\n' "$out" | grep '^合計')"

# Fault numbers defined in fault-shim.c.
FAULTS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 20 21 22 23 24 25 26 27 28 29 30 31 32 33"
FAULTS="$FAULTS 40 41 42 43 44 45 46 47 48 49 50 51 53 54 55 56 57 59 60 61 62 63 66 67 68 69 70 71 72 73 74 75 76 77"
detected=0
total_faults=0
# The runs are independent, so several run at once. Each writes to its own file.
JOBS="${SOH_SELFCHECK_JOBS:-6}"
running=0
for fault in $FAULTS; do
  SOH_FAULT=$fault "$WORK/soh-acceptance-faulty" --cases "$ROOT/tests/acceptance/cases" > "$WORK/fault-$fault.txt" 2>&1 &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then
    wait
    running=0
  fi
done
wait
for fault in $FAULTS; do
  total_faults=$((total_faults + 1))
  out="$(cat "$WORK/fault-$fault.txt")"
  passed="$(passed_count "$out")"
  ids="$(printf '%s\n' "$out" | grep '^破られた検査 ID' | sed 's/^[^:]*: //')"
  if [ -n "$passed" ] && [ "$passed" -lt "$baseline" ]; then
    detected=$((detected + 1))
    echo "欠陥 ${fault}: 検出。合格 ${passed} 件（基準 ${baseline} 件）。検査 ID: ${ids}"
  else
    echo "欠陥 ${fault}: NG 検出されなかった。合格 ${passed:-不明} 件（基準 ${baseline} 件）"
    status=1
  fi
done
echo "検出した欠陥: ${detected} / ${total_faults} 種"
exit "$status"
