#!/usr/bin/env bash
# Enforces strict <= 400-line production module ceilings across 100% of all four
# Rust workspace crates and all three native OS host implementations:
#   - crates/{soh-core,soh-dict,soh-lm,soh-ffi}/src/**/*.rs
#   - macos/**/*.swift
#   - linux/**/*.{c,h}
#   - windows/**/*.{cpp,c,h}
#
# Prevents additive boolean-clamp bloat from landing silently. Compatible with
# Bash 3.2+ across macOS, Linux, and Windows Git Bash.
#
# Usage:
#   scripts/check-module-budgets.sh [--root <dir>] [--quiet | --verbose]
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="summary"

usage() {
  cat <<'EOF'
Usage: scripts/check-module-budgets.sh [--root <dir>] [--quiet | --verbose]

Checks per-module (<= 400 lines) and aggregate production line-count ceilings for:
  crates/{soh-core,soh-dict,soh-lm,soh-ffi}/src/**/*.rs
  macos/**/*.swift, linux/**/*.{c,h}, windows/**/*.{cpp,c,h}
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --root)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "check-module-budgets: error: --root requires a directory path" >&2
        exit 2
      fi
      if [ ! -d "$2" ]; then
        echo "check-module-budgets: FAIL: root directory does not exist: $2" >&2
        exit 1
      fi
      ROOT="$(cd "$2" && pwd)"
      shift 2
      ;;
    --quiet)   MODE="quiet"; shift ;;
    --verbose) MODE="verbose"; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "check-module-budgets: error: unknown option: $1" >&2
      exit 2
      ;;
  esac
done

STRICT_PROD_MAX=400
MAX_ENGINE_CTX_RANK_PROD_TOTAL=15600
MAX_SOH_CORE_PROD_TOTAL=27200
MAX_SOH_DICT_PROD_TOTAL=5200
MAX_SOH_LM_PROD_TOTAL=15600
MAX_SOH_FFI_PROD_TOTAL=2600
MAX_MACOS_PROD_TOTAL=5600
MAX_LINUX_PROD_TOTAL=3600
MAX_WINDOWS_PROD_TOTAL=6800

# Prints "<ceiling> <kind>" ("prod", "test", or "host_test") for a repo-relative path.
# Only explicitly allowlisted test modules / host harnesses receive a test budget;
# every other source file is strictly capped at 400 lines.
module_budget_spec() {
  case "$1" in
    crates/soh-core/src/candidate/tests.rs)    echo "600 test" ;;
    crates/soh-core/src/composer/tests.rs)     echo "600 test" ;;
    crates/soh-core/src/context/tests.rs)      echo "1200 test" ;;
    crates/soh-core/src/dict/tests.rs)         echo "800 test" ;;
    crates/soh-core/src/dict/compile/tests.rs) echo "600 test" ;;
    crates/soh-core/src/dict/ranking/tests.rs) echo "600 test" ;;
    crates/soh-core/src/engine/tests.rs)       echo "6000 test" ;;
    crates/soh-core/src/generate/tests.rs)     echo "1000 test" ;;
    crates/soh-core/src/lattice/tests.rs)      echo "700 test" ;;
    crates/soh-core/src/learner/tests.rs)      echo "800 test" ;;
    crates/soh-core/src/ranking/tests.rs)      echo "1600 test" ;;
    crates/soh-core/src/romaji/tests.rs)       echo "400 test" ;;
    crates/soh-core/src/session/tests.rs)      echo "400 test" ;;
    crates/soh-core/src/text/tests.rs)         echo "600 test" ;;
    crates/soh-dict/src/mozc/tests.rs)         echo "1800 test" ;;
    crates/soh-dict/src/sudachi/tests.rs)      echo "800 test" ;;
    crates/soh-ffi/src/tests.rs)               echo "4000 test" ;;
    crates/soh-lm/src/format/tests.rs)         echo "400 test" ;;
    crates/soh-lm/src/gemm/tests.rs)           echo "1200 test" ;;
    crates/soh-lm/src/mmap/tests.rs)           echo "400 test" ;;
    crates/soh-lm/src/model/tests.rs)          echo "600 test" ;;
    crates/soh-lm/src/pool/tests.rs)           echo "400 test" ;;
    crates/soh-lm/src/tests.rs)                echo "4000 test" ;;
    crates/soh-lm/src/tokenizer/tests.rs)      echo "600 test" ;;
    macos/tests/HostHarness/main.swift)        echo "4000 host_test" ;;
    linux/ibus/tests/host_harness.c)           echo "1200 host_test" ;;
    windows/tests/host_harness.cpp)            echo "1400 host_test" ;;
    *)                                         echo "$STRICT_PROD_MAX prod" ;;
  esac
}

failures=0
fail_msg() {
  echo "check-module-budgets: FAIL: $*" >&2
  failures=$((failures + 1))
}

verify_test_module_gated() {
  local rel_path="$1" abs_path="$2" parent_path="" base_dir="" inner_gated parent_gated found_parents=0
  inner_gated="$(awk '
    {
      line = $0; sub(/\r$/, "", line)
      if (line ~ /^[ \t]*#![ \t]*\[[ \t]*cfg[ \t]*\([ \t]*test[ \t]*\)[ \t]*\]/) { found = 1; exit }
      if (line ~ /^[ \t]*$/ || line ~ /^[ \t]*\/\// || line ~ /^[ \t]*#!\[/) next
      exit
    }
    END { print found + 0 }
  ' "$abs_path")"
  [ "$inner_gated" = "1" ] && return 0

  base_dir="${abs_path%/tests.rs}"
  case "$base_dir" in
    */src)
      for cand in "$base_dir/lib.rs" "$base_dir/main.rs"; do
        [ -f "$cand" ] || [ -L "$cand" ] || continue
        found_parents=$((found_parents + 1)); parent_path="$cand"
      done ;;
    *)
      for cand in "$base_dir/mod.rs" "$base_dir.rs"; do
        [ -f "$cand" ] || [ -L "$cand" ] || continue
        found_parents=$((found_parents + 1)); parent_path="$cand"
      done ;;
  esac
  if [ "$found_parents" -gt 1 ]; then
    fail_msg "$rel_path has ambiguous parent modules under ${rel_path%/tests.rs}"; return 0
  fi
  if [ -z "$parent_path" ] || [ ! -f "$parent_path" ] || [ ! -r "$parent_path" ]; then
    fail_msg "$rel_path is not gated by #![cfg(test)] and parent module is missing"; return 0
  fi

  parent_gated="$(awk '
    BEGIN { cfg_test = 0; gated = 0; ungated = 0 }
    {
      line = $0; sub(/\r$/, "", line)
      if (line ~ /^[ \t]*$/ || line ~ /^[ \t]*\/\//) next
      if (line ~ /^[ \t]*#\[[ \t]*cfg[ \t]*\([ \t]*test[ \t]*\)[ \t]*\][ \t]*(pub(\([^)]*\))?[ \t]+)?mod[ \t]+tests[ \t]*(;|\{)/) {
        gated++; cfg_test = 0; next
      }
      if (line ~ /^[ \t]*#\[[ \t]*cfg[ \t]*\([ \t]*test[ \t]*\)[ \t]*\][ \t]*$/) { cfg_test = 1; next }
      if (line ~ /^[ \t]*#\[/) next
      if (line ~ /^[ \t]*(pub(\([^)]*\))?[ \t]+)?mod[ \t]+tests[ \t]*(;|\{)/) {
        if (cfg_test == 1) gated++; else ungated++
      }
      cfg_test = 0
    }
    END { print (gated >= 1 && ungated == 0) ? 1 : 0 }
  ' "$parent_path")"
  [ "$parent_gated" = "1" ] || fail_msg "$rel_path is classified as a test budget, so it must carry #![cfg(test)] or be declared solely under #[cfg(test)] mod tests; in its parent module"
}

verify_host_test_isolated() {
  case "$1" in
    macos/tests/HostHarness/main.swift)
      [ ! -f "$ROOT/macos/scripts/build.sh" ] || ! grep -q 'HostHarness' "$ROOT/macos/scripts/build.sh" \
        || fail_msg "$1 must not be compiled by macos/scripts/build.sh" ;;
    linux/ibus/tests/host_harness.c)
      [ ! -f "$ROOT/linux/scripts/build.sh" ] || ! grep -q 'host_harness\.c' "$ROOT/linux/scripts/build.sh" \
        || fail_msg "$1 must not be compiled by linux/scripts/build.sh" ;;
    windows/tests/host_harness.cpp)
      if [ -f "$ROOT/windows/scripts/build.ps1" ]; then
        awk '/\$HarnessSrc[ \t]*=/ { exit } /host_harness\.cpp/ { bad = 1 } END { exit bad + 0 }' "$ROOT/windows/scripts/build.ps1" \
          || fail_msg "$1 must not be compiled into production targets in windows/scripts/build.ps1"
      fi ;;
  esac
}

CORE_SRC_DIR="$ROOT/crates/soh-core/src"
DICT_SRC_DIR="$ROOT/crates/soh-dict/src"
LM_SRC_DIR="$ROOT/crates/soh-lm/src"
FFI_SRC_DIR="$ROOT/crates/soh-ffi/src"
MACOS_DIR="$ROOT/macos"
LINUX_DIR="$ROOT/linux"
WINDOWS_DIR="$ROOT/windows"

[ -d "$CORE_SRC_DIR/engine" ]  || fail_msg "missing directory crates/soh-core/src/engine under $ROOT"
[ -d "$CORE_SRC_DIR/context" ] || fail_msg "missing directory crates/soh-core/src/context under $ROOT"
if [ ! -f "$CORE_SRC_DIR/ranking.rs" ] && [ ! -L "$CORE_SRC_DIR/ranking.rs" ] && [ ! -d "$CORE_SRC_DIR/ranking" ]; then
  fail_msg "missing crates/soh-core/src/ranking (or ranking.rs) under $ROOT"
fi

if [ -f "$ROOT/crates/soh-core/Cargo.toml" ]; then
  [ -f "$CORE_SRC_DIR/lib.rs" ] || fail_msg "missing crates/soh-core/src/lib.rs under $ROOT"
  [ -d "$CORE_SRC_DIR/text" ] || [ -f "$CORE_SRC_DIR/text.rs" ] || fail_msg "missing crates/soh-core/src/text under $ROOT"
  [ -d "$CORE_SRC_DIR/generate" ] || [ -f "$CORE_SRC_DIR/generate.rs" ] || fail_msg "missing crates/soh-core/src/generate under $ROOT"
  [ -d "$DICT_SRC_DIR" ] || fail_msg "missing directory crates/soh-dict/src under $ROOT"
  [ -d "$LM_SRC_DIR" ]   || fail_msg "missing directory crates/soh-lm/src under $ROOT"
  [ -d "$FFI_SRC_DIR" ]  || fail_msg "missing directory crates/soh-ffi/src under $ROOT"
  [ -d "$MACOS_DIR" ]    || fail_msg "missing directory macos under $ROOT"
  [ -d "$LINUX_DIR" ]    || fail_msg "missing directory linux under $ROOT"
  [ -d "$WINDOWS_DIR" ]  || fail_msg "missing directory windows under $ROOT"
fi
[ "$failures" -eq 0 ] || exit 1

guarded_dirs="$(
  cd "$ROOT"
  for c_src in crates/soh-core/src crates/soh-dict/src crates/soh-lm/src crates/soh-ffi/src; do
    if [ -d "$c_src" ]; then find "$c_src/" -mindepth 1 -type d | sed 's#//*#/#g; s#/$##'; fi
  done | sort -u
)"

dir_name_regex="avx2|beam|bias|candidate|compile|composer|context|dict|engine|format|gemm|generate|lattice|learner|lm_rerank|mmap|model|mozc|neon|pool|priors|probes|ranking|romaji|scoring_ctx|session|shortlist|stray|sudachi|taper|text|tokenizer|veto|work"
while IFS= read -r rel_dir; do
  [ -n "$rel_dir" ] || continue
  if [ -f "$ROOT/$rel_dir.rs" ] || [ -L "$ROOT/$rel_dir.rs" ]; then
    fail_msg "ambiguous module ${rel_dir##*/}: both $rel_dir.rs and directory $rel_dir/ exist"
  fi
  d_base="${rel_dir##*/}"
  case "|$dir_name_regex|" in *"|$d_base|"*) ;; *) dir_name_regex="$dir_name_regex|$d_base" ;; esac
done <<EOF
$guarded_dirs
EOF

discovered_rel_paths="$(
  cd "$ROOT"
  for c_src in crates/soh-core/src crates/soh-dict/src crates/soh-lm/src crates/soh-ffi/src; do
    if [ -d "$c_src" ]; then find -H "$c_src" -name '*.rs' \( -type f -o -type l \); fi
  done
  if [ -d macos ]; then find -H macos -name '*.swift' \( -type f -o -type l \); fi
  if [ -d linux ]; then
    for l_sub in linux/*; do
      if [ -d "$l_sub" ]; then find -H "$l_sub" \( -name '*.c' -o -name '*.h' \) \( -type f -o -type l \); fi
    done
  fi
  if [ -d windows ]; then find -H windows \( -name '*.cpp' -o -name '*.c' -o -name '*.h' \) \( -type f -o -type l \); fi
)"
discovered_rel_paths="$(printf '%s\n' "$discovered_rel_paths" | sed '/^$/d; s#//*#/#g' | sort -u)"

prod_count=0; test_count=0
core_prod_count=0; core_prod_total=0; ecr_prod_total=0
dict_prod_count=0; dict_prod_total=0
lm_prod_count=0;   lm_prod_total=0
ffi_prod_count=0;  ffi_prod_total=0
mac_prod_count=0;  mac_prod_total=0
lin_prod_count=0;  lin_prod_total=0
win_prod_count=0;  win_prod_total=0
engine_prod_count=0; context_prod_count=0; ranking_prod_count=0
text_prod_count=0; generate_prod_count=0

while IFS= read -r rel_path; do
  [ -n "$rel_path" ] || continue
  abs_path="$ROOT/$rel_path"
  if [ ! -f "$abs_path" ] || [ ! -r "$abs_path" ]; then
    fail_msg "$rel_path is not a readable regular file"
    continue
  fi
  is_rust=0; is_c_family=0; allow_builtin_inc=0
  case "$rel_path" in
    *.rs) is_rust=1 ;;
    *.c|*.cpp|*.h) is_c_family=1 ;;
  esac
  [ "$rel_path" = "crates/soh-core/src/dict/builtin.rs" ] && allow_builtin_inc=1
  scan_out="$(awk -v is_rs="$is_rust" -v is_cf="$is_c_family" -v allow_builtin="$allow_builtin_inc" \
    -v mod_re="(^|[^A-Za-z0-9_])mod[ \\t]+($dir_name_regex)[ \\t]*\\{" '
    BEGIN { attr_depth = 0 }
    {
      line = $0; sub(/\r$/, "", line)
      if (is_rs == 1 && line !~ /^[ \t]*\/\//) {
        inc_line = line
        if (allow_builtin == 1) gsub(/include_str![ \t]*\("\.\.\/\.\.\/data\/builtin\/[a-z_]+\.tsv"\)/, "", inc_line)
        if (bad_inc == 0 && inc_line ~ /(^|[^A-Za-z0-9_])include(_str|_bytes)?[ \t]*!([ \t]*[\(\[\{]|$)/) bad_inc = NR
        if (attr_depth > 0 || line ~ /#!?[ \t]*\[/) {
          if (bad_path == 0 && line ~ /(^|[^A-Za-z0-9_])path[ \t]*=/) bad_path = NR
          n = length(line)
          for (i = 1; i <= n; i++) {
            c = substr(line, i, 1)
            if (attr_depth == 0) {
              if (c == "#" && substr(line, i, n - i + 1) ~ /^#!?[ \t]*\[/) {
                while (i <= n && substr(line, i, 1) != "[") i++
                if (i <= n) attr_depth = 1
              }
            } else if (c == "[") attr_depth++
            else if (c == "]") attr_depth--
          }
        }
        if (bad_inline_mod == 0 && line ~ mod_re) bad_inline_mod = NR
      } else if (is_cf == 1 && line !~ /^[ \t]*\/\//) {
        if (bad_c_inc == 0 && line ~ /^[ \t]*#[ \t]*include[ \t]*["<][^">]+\.(c|cc|cpp|cxx|inc|ipp)[">]/) bad_c_inc = NR
      }
    }
    END { printf "%d %d %d %d %d\n", NR + 0, bad_inc + 0, bad_path + 0, bad_inline_mod + 0, bad_c_inc + 0 }
  ' "$abs_path")"
  read -r lines bad_inc bad_path bad_inline_mod bad_c_inc <<EOF
$scan_out
EOF
  [ "$bad_inc" -eq 0 ]        || fail_msg "$rel_path:$bad_inc uses forbidden include*!() macro inside budget-guarded module"
  [ "$bad_path" -eq 0 ]       || fail_msg "$rel_path:$bad_path uses forbidden #[path = ...] attribute inside budget-guarded module"
  [ "$bad_inline_mod" -eq 0 ] || fail_msg "$rel_path:$bad_inline_mod uses forbidden inline mod {...} declaration shadowing a budget-guarded directory"
  [ "$bad_c_inc" -eq 0 ]      || fail_msg "$rel_path:$bad_c_inc uses forbidden non-header #include inside budget-guarded host file"

  spec="$(module_budget_spec "$rel_path")"
  read -r limit kind <<EOF
$spec
EOF

  if [ "$kind" = "prod" ]; then
    prod_count=$((prod_count + 1))
    case "$rel_path" in
      crates/soh-core/src/*) core_prod_count=$((core_prod_count + 1)); core_prod_total=$((core_prod_total + lines)) ;;
      crates/soh-dict/src/*) dict_prod_count=$((dict_prod_count + 1)); dict_prod_total=$((dict_prod_total + lines)) ;;
      crates/soh-lm/src/*)   lm_prod_count=$((lm_prod_count + 1));     lm_prod_total=$((lm_prod_total + lines)) ;;
      crates/soh-ffi/src/*)  ffi_prod_count=$((ffi_prod_count + 1));   ffi_prod_total=$((ffi_prod_total + lines)) ;;
      macos/*)               mac_prod_count=$((mac_prod_count + 1));   mac_prod_total=$((mac_prod_total + lines)) ;;
      linux/*)               lin_prod_count=$((lin_prod_count + 1));   lin_prod_total=$((lin_prod_total + lines)) ;;
      windows/*)             win_prod_count=$((win_prod_count + 1));   win_prod_total=$((win_prod_total + lines)) ;;
    esac
    case "$rel_path" in
      crates/soh-core/src/engine.rs|crates/soh-core/src/engine/*)     engine_prod_count=$((engine_prod_count + 1));   ecr_prod_total=$((ecr_prod_total + lines)) ;;
      crates/soh-core/src/context.rs|crates/soh-core/src/context/*)   context_prod_count=$((context_prod_count + 1)); ecr_prod_total=$((ecr_prod_total + lines)) ;;
      crates/soh-core/src/ranking.rs|crates/soh-core/src/ranking/*)   ranking_prod_count=$((ranking_prod_count + 1)); ecr_prod_total=$((ecr_prod_total + lines)) ;;
      crates/soh-core/src/text.rs|crates/soh-core/src/text/*)         text_prod_count=$((text_prod_count + 1)) ;;
      crates/soh-core/src/generate.rs|crates/soh-core/src/generate/*) generate_prod_count=$((generate_prod_count + 1)) ;;
    esac
  elif [ "$kind" = "test" ]; then
    test_count=$((test_count + 1))
    verify_test_module_gated "$rel_path" "$abs_path"
  else
    test_count=$((test_count + 1))
    verify_host_test_isolated "$rel_path"
  fi

  [ "$MODE" != "verbose" ] || printf '  %-52s %5d / %5d (%s)\n' "$rel_path" "$lines" "$limit" "$kind"
  [ "$lines" -le "$limit" ] || fail_msg "$rel_path has $lines lines, exceeding ceiling $limit (+$((lines - limit)))"
done <<EOF
$discovered_rel_paths
EOF

[ "$engine_prod_count" -gt 0 ]  || fail_msg "no production .rs modules found in crates/soh-core/src/engine"
[ "$context_prod_count" -gt 0 ] || fail_msg "no production .rs modules found in crates/soh-core/src/context"
[ "$ranking_prod_count" -gt 0 ] || fail_msg "no production ranking module found in crates/soh-core/src/ranking*"
if [ -d "$CORE_SRC_DIR/text" ] || [ -f "$CORE_SRC_DIR/text.rs" ]; then
  [ "$text_prod_count" -gt 0 ] || fail_msg "no production .rs modules found in crates/soh-core/src/text*"
fi
if [ -d "$CORE_SRC_DIR/generate" ] || [ -f "$CORE_SRC_DIR/generate.rs" ]; then
  [ "$generate_prod_count" -gt 0 ] || fail_msg "no production .rs modules found in crates/soh-core/src/generate*"
fi
[ ! -d "$DICT_SRC_DIR" ] || [ "$dict_prod_count" -gt 0 ] || fail_msg "no production .rs modules found in crates/soh-dict/src"
[ ! -d "$LM_SRC_DIR" ]   || [ "$lm_prod_count" -gt 0 ]   || fail_msg "no production .rs modules found in crates/soh-lm/src"
[ ! -d "$FFI_SRC_DIR" ]  || [ "$ffi_prod_count" -gt 0 ]  || fail_msg "no production .rs modules found in crates/soh-ffi/src"
[ ! -d "$MACOS_DIR" ]    || [ "$mac_prod_count" -gt 0 ]  || fail_msg "no production .swift modules found in macos"
if [ -d "$LINUX_DIR/ibus" ]; then
  [ "$lin_prod_count" -gt 0 ] || fail_msg "no production .c/.h modules found in linux"
fi
[ ! -d "$WINDOWS_DIR" ]  || [ "$win_prod_count" -gt 0 ]  || fail_msg "no production .cpp/.c/.h modules found in windows"

check_total() {
  [ "$2" -le "$3" ] || fail_msg "aggregate production lines across $1 = $2, exceeding ceiling $3 (+$(($2 - $3)))"
}
check_total "engine/context/ranking" "$ecr_prod_total" "$MAX_ENGINE_CTX_RANK_PROD_TOTAL"
check_total "crates/soh-core/src"    "$core_prod_total" "$MAX_SOH_CORE_PROD_TOTAL"
check_total "crates/soh-dict/src"    "$dict_prod_total" "$MAX_SOH_DICT_PROD_TOTAL"
check_total "crates/soh-lm/src"      "$lm_prod_total"   "$MAX_SOH_LM_PROD_TOTAL"
check_total "crates/soh-ffi/src"     "$ffi_prod_total"  "$MAX_SOH_FFI_PROD_TOTAL"
check_total "macos"                  "$mac_prod_total"  "$MAX_MACOS_PROD_TOTAL"
check_total "linux"                  "$lin_prod_total"  "$MAX_LINUX_PROD_TOTAL"
check_total "windows"                "$win_prod_total"  "$MAX_WINDOWS_PROD_TOTAL"

if [ "$failures" -gt 0 ]; then
  echo "check-module-budgets: $failures budget violation(s). Prefer continuous signal calibration (lexicon, CRF transition costs, log-odds reading priors, or ScoringContext) over additive boolean clamp cascades." >&2
  exit 1
fi

if [ "$MODE" != "quiet" ]; then
  echo "core module line-count budgets: OK ($prod_count production modules <= ${STRICT_PROD_MAX}L: soh-core[$core_prod_count]=$core_prod_total/$MAX_SOH_CORE_PROD_TOTAL [ecr=$ecr_prod_total/$MAX_ENGINE_CTX_RANK_PROD_TOTAL], soh-dict[$dict_prod_count]=$dict_prod_total/$MAX_SOH_DICT_PROD_TOTAL, soh-lm[$lm_prod_count]=$lm_prod_total/$MAX_SOH_LM_PROD_TOTAL, soh-ffi[$ffi_prod_count]=$ffi_prod_total/$MAX_SOH_FFI_PROD_TOTAL, macos[$mac_prod_count]=$mac_prod_total/$MAX_MACOS_PROD_TOTAL, linux[$lin_prod_count]=$lin_prod_total/$MAX_LINUX_PROD_TOTAL, windows[$win_prod_count]=$win_prod_total/$MAX_WINDOWS_PROD_TOTAL; $test_count test modules)"
fi
