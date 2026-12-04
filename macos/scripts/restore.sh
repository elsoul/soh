#!/usr/bin/env bash
# Switches back from Soh to the input source that was selected before it
# (recorded by install.sh or select.sh), or to the ABC layout when nothing
# was recorded. Soh stays installed and enabled.
#
# This changes the user's current input source.
#
# Usage: macos/scripts/restore.sh [--dry-run]
# Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
parse_common_options "$@"
ensure_imctl

select_previous_source
echo "current input source: $("$SOH_IMCTL" current)"
