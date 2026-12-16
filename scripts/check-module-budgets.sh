#!/usr/bin/env bash
# Enforces line-count ceilings on core conversion, context, and ranking modules:
#   - crates/soh-core/src/engine/**/*.rs
#   - crates/soh-core/src/context/**/*.rs
#   - crates/soh-core/src/ranking.rs (and crates/soh-core/src/ranking/**/*.rs if split)
#
# Prevents additive boolean-clamp bloat (e.g. multi-thousand-line cascades in
# priors.rs or ranking.rs) from landing silently. Compatible with Bash 3.2+
# across macOS, Linux, and Windows Git Bash.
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

Checks per-module and aggregate production line-count ceilings for:
  crates/soh-core/src/engine/**/*.rs
  crates/soh-core/src/context/**/*.rs
  crates/soh-core/src/ranking.rs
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
    --quiet)
      MODE="quiet"
      shift
      ;;
    --verbose)
      MODE="verbose"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "check-module-budgets: error: unknown option: $1" >&2
      exit 2
      ;;
  esac
done

DEFAULT_NEW_PROD_MAX=1000
if [ -d "$ROOT/crates/soh-core/src/ranking" ]; then
  RANKING_PROD_MAX=1750
  MAX_PROD_TOTAL=14170
else
  RANKING_PROD_MAX=3200
  MAX_PROD_TOTAL=15600
fi

# Prints "<ceiling> <kind>" ("prod" or "test") for a repository-relative path.
module_budget_spec() {
  case "$1" in
    crates/soh-core/src/engine/beam.rs)        echo "1450 prod" ;;
    crates/soh-core/src/engine/lm_rerank.rs)   echo "850 prod" ;;
    crates/soh-core/src/engine/mod.rs)         echo "2050 prod" ;;
    crates/soh-core/src/engine/priors.rs)      echo "1400 prod" ;;
    crates/soh-core/src/engine/probes.rs)      echo "1050 prod" ;;
    crates/soh-core/src/engine/scoring_ctx.rs) echo "800 prod" ;;
    crates/soh-core/src/engine/shortlist.rs)   echo "850 prod" ;;
    crates/soh-core/src/engine/splice.rs)      echo "450 prod" ;;
    crates/soh-core/src/engine/stray.rs)       echo "1300 prod" ;;
    crates/soh-core/src/engine/veto.rs)        echo "1250 prod" ;;
    crates/soh-core/src/context/bias.rs)       echo "1500 prod" ;;
    crates/soh-core/src/context/mod.rs)        echo "750 prod" ;;
    crates/soh-core/src/context/work.rs)       echo "850 prod" ;;
    crates/soh-core/src/ranking.rs|crates/soh-core/src/ranking/mod.rs)
      echo "$RANKING_PROD_MAX prod"
      ;;
    crates/soh-core/src/engine/tests.rs)       echo "6000 test" ;;
    crates/soh-core/src/context/tests.rs)      echo "1200 test" ;;
    crates/soh-core/src/ranking/tests.rs)      echo "1500 test" ;;
    *)                                         echo "$DEFAULT_NEW_PROD_MAX prod" ;;
  esac
}

verify_test_module_gated() {
  local rel_path="$1" abs_path="$2" parent_path="" inner_gated parent_gated
  inner_gated="$(awk '
    {
      line = $0
      sub(/\r$/, "", line)
      if (line ~ /^[ \t]*#![ \t]*\[[ \t]*cfg[ \t]*\([ \t]*test[ \t]*\)[ \t]*\]/) {
        found = 1
        exit
      }
      if (line ~ /^[ \t]*$/ || line ~ /^[ \t]*\/\// || line ~ /^[ \t]*#!\[/) {
        next
      }
      exit
    }
    END { print found + 0 }
  ' "$abs_path")"
  if [ "$inner_gated" = "1" ]; then
    return 0
  fi

  case "$rel_path" in
    crates/soh-core/src/engine/tests.rs)
      parent_path="$ROOT/crates/soh-core/src/engine/mod.rs"
      ;;
    crates/soh-core/src/context/tests.rs)
      parent_path="$ROOT/crates/soh-core/src/context/mod.rs"
      ;;
    crates/soh-core/src/ranking/tests.rs)
      if [ -f "$ROOT/crates/soh-core/src/ranking/mod.rs" ]; then
        parent_path="$ROOT/crates/soh-core/src/ranking/mod.rs"
      else
        parent_path="$ROOT/crates/soh-core/src/ranking.rs"
      fi
      ;;
  esac

  if [ -z "$parent_path" ] || [ ! -f "$parent_path" ] || [ ! -r "$parent_path" ]; then
    fail_msg "$rel_path is not gated by #![cfg(test)] and parent module is missing"
    return 0
  fi

  parent_gated="$(awk '
    BEGIN { cfg_test = 0; gated = 0; ungated = 0 }
    {
      line = $0
      sub(/\r$/, "", line)
      if (line ~ /^[ \t]*$/ || line ~ /^[ \t]*\/\//) {
        next
      }
      if (line ~ /^[ \t]*#\[[ \t]*cfg[ \t]*\([ \t]*test[ \t]*\)[ \t]*\][ \t]*(pub(\([^)]*\))?[ \t]+)?mod[ \t]+tests[ \t]*(;|\{)/) {
        gated++
        cfg_test = 0
        next
      }
      if (line ~ /^[ \t]*#\[[ \t]*cfg[ \t]*\([ \t]*test[ \t]*\)[ \t]*\][ \t]*$/) {
        cfg_test = 1
        next
      }
      if (line ~ /^[ \t]*#\[/) {
        next
      }
      if (line ~ /^[ \t]*(pub(\([^)]*\))?[ \t]+)?mod[ \t]+tests[ \t]*(;|\{)/) {
        if (cfg_test == 1) {
          gated++
        } else {
          ungated++
        }
      }
      cfg_test = 0
    }
    END {
      if (gated >= 1 && ungated == 0) print 1
      else print 0
    }
  ' "$parent_path")"

  if [ "$parent_gated" != "1" ]; then
    fail_msg "$rel_path is classified as a test budget, so it must carry #![cfg(test)] or be declared solely under #[cfg(test)] mod tests; in its parent module"
  fi
}

failures=0
fail_msg() {
  echo "check-module-budgets: FAIL: $*" >&2
  failures=$((failures + 1))
}

ENGINE_DIR="$ROOT/crates/soh-core/src/engine"
CONTEXT_DIR="$ROOT/crates/soh-core/src/context"
RANKING_FILE="$ROOT/crates/soh-core/src/ranking.rs"
RANKING_DIR="$ROOT/crates/soh-core/src/ranking"

[ -d "$ENGINE_DIR" ] || fail_msg "missing directory crates/soh-core/src/engine under $ROOT"
[ -d "$CONTEXT_DIR" ] || fail_msg "missing directory crates/soh-core/src/context under $ROOT"
if [ ! -f "$RANKING_FILE" ] && [ ! -L "$RANKING_FILE" ] && [ ! -d "$RANKING_DIR" ]; then
  fail_msg "missing crates/soh-core/src/ranking.rs (or ranking/ directory) under $ROOT"
fi
if { [ -f "$RANKING_FILE" ] || [ -L "$RANKING_FILE" ]; } &&
   { [ -f "$RANKING_DIR/mod.rs" ] || [ -L "$RANKING_DIR/mod.rs" ]; }; then
  fail_msg "ambiguous ranking module: both crates/soh-core/src/ranking.rs and crates/soh-core/src/ranking/mod.rs exist"
fi

if [ "$failures" -gt 0 ]; then
  exit 1
fi

discovered_rel_paths="$(
  cd "$ROOT"
  {
    find crates/soh-core/src/engine -name '*.rs' \( -type f -o -type l \)
    find crates/soh-core/src/context -name '*.rs' \( -type f -o -type l \)
    if [ -f crates/soh-core/src/ranking.rs ] || [ -L crates/soh-core/src/ranking.rs ]; then
      echo "crates/soh-core/src/ranking.rs"
    fi
    if [ -d crates/soh-core/src/ranking ]; then
      find crates/soh-core/src/ranking -name '*.rs' \( -type f -o -type l \)
    fi
  } | sort -u
)"

prod_count=0
test_count=0
prod_total=0
engine_prod_count=0
context_prod_count=0
ranking_prod_count=0

while IFS= read -r rel_path; do
  [ -n "$rel_path" ] || continue
  abs_path="$ROOT/$rel_path"
  if [ ! -f "$abs_path" ] || [ ! -r "$abs_path" ]; then
    fail_msg "$rel_path is not a readable regular file"
    continue
  fi
  scan_out="$(awk '
    {
      line = $0
      sub(/\r$/, "", line)
      if (line !~ /^[ \t]*\/\//) {
        if (bad_inc == 0 && line ~ /(^|[^A-Za-z0-9_])include(_str|_bytes)?[ \t]*![ \t]*\(/) {
          bad_inc = NR
        }
        if (bad_path == 0 && line ~ /#!?[ \t]*\[[ \t]*path[ \t]*=/) {
          bad_path = NR
        }
      }
    }
    END {
      printf "%d %d %d\n", NR + 0, bad_inc + 0, bad_path + 0
    }
  ' "$abs_path")"
  read -r lines bad_inc bad_path <<EOF
$scan_out
EOF
  if [ "$bad_inc" -gt 0 ]; then
    fail_msg "$rel_path:$bad_inc uses forbidden include*!() macro inside budget-guarded module"
  fi
  if [ "$bad_path" -gt 0 ]; then
    fail_msg "$rel_path:$bad_path uses forbidden #[path = ...] attribute inside budget-guarded module"
  fi
  spec="$(module_budget_spec "$rel_path")"
  limit="${spec% *}"
  kind="${spec#* }"

  if [ "$kind" = "prod" ]; then
    prod_count=$((prod_count + 1))
    prod_total=$((prod_total + lines))
    case "$rel_path" in
      crates/soh-core/src/engine/*)  engine_prod_count=$((engine_prod_count + 1)) ;;
      crates/soh-core/src/context/*) context_prod_count=$((context_prod_count + 1)) ;;
      crates/soh-core/src/ranking*)  ranking_prod_count=$((ranking_prod_count + 1)) ;;
    esac
  else
    test_count=$((test_count + 1))
    verify_test_module_gated "$rel_path" "$abs_path"
  fi

  if [ "$MODE" = "verbose" ]; then
    printf '  %-42s %5d / %5d (%s)\n' "$rel_path" "$lines" "$limit" "$kind"
  fi

  if [ "$lines" -gt "$limit" ]; then
    over=$((lines - limit))
    fail_msg "$rel_path has $lines lines, exceeding ceiling $limit (+$over)"
  fi
done <<EOF
$discovered_rel_paths
EOF

[ "$engine_prod_count" -gt 0 ] || fail_msg "no production .rs modules found in crates/soh-core/src/engine"
[ "$context_prod_count" -gt 0 ] || fail_msg "no production .rs modules found in crates/soh-core/src/context"
[ "$ranking_prod_count" -gt 0 ] || fail_msg "no production ranking module found in crates/soh-core/src/ranking*"

if [ "$prod_total" -gt "$MAX_PROD_TOTAL" ]; then
  over=$((prod_total - MAX_PROD_TOTAL))
  fail_msg "aggregate production lines across engine/context/ranking = $prod_total, exceeding ceiling $MAX_PROD_TOTAL (+$over)"
fi

if [ "$failures" -gt 0 ]; then
  echo "check-module-budgets: $failures budget violation(s). Prefer continuous signal calibration (lexicon, CRF transition costs, log-odds reading priors, or ScoringContext) over additive boolean clamp cascades." >&2
  exit 1
fi

if [ "$MODE" != "quiet" ]; then
  echo "core module line-count budgets: OK ($prod_count production modules = $prod_total/$MAX_PROD_TOTAL lines, $test_count test modules)"
fi
