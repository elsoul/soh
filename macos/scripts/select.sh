#!/usr/bin/env bash
# Selects the Soh development input source, after recording the input source
# that is selected now so restore.sh can return to it.
#
# Selects the hiragana mode, or with --alphanumeric the alphanumeric mode
# ("Soh (dev) 英数"), in which every key goes to the application.
#
# This changes the user's current input source.
#
# Usage: macos/scripts/select.sh [--alphanumeric] [--dry-run]
# Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
target="$SOH_MODE_ID"
options=()
for arg in "$@"; do
  case "$arg" in
    --alphanumeric) target="$SOH_ROMAN_MODE_ID" ;;
    *) options+=("$arg") ;;
  esac
done
parse_common_options ${options[@]+"${options[@]}"}
ensure_imctl

save_previous_source
run "$SOH_IMCTL" select "$target"
echo "current input source: $("$SOH_IMCTL" current)"
echo "switch back with macos/scripts/restore.sh or the input menu."
