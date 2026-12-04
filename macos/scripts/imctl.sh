#!/usr/bin/env bash
# Runs the input source tool, building it first when needed.
#
#   macos/scripts/imctl.sh list            enabled input sources
#   macos/scripts/imctl.sh list --all      every installed input source
#   macos/scripts/imctl.sh current         the selected input source
#   macos/scripts/imctl.sh status <id>     sources of one input method
#
# list, current and status only read. register, enable, select and disable
# change the user's input source settings; prefer install.sh, select.sh,
# restore.sh and uninstall.sh for those. Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
ensure_imctl
exec "$SOH_IMCTL" "$@"
