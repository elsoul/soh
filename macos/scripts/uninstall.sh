#!/usr/bin/env bash
# Removes the Soh development input method of the current user:
# switch to another input source, disable Soh, stop its process, delete the
# bundle from ~/Library/Input Methods.
#
# This changes the user's input source settings. Each step is attempted even
# if an earlier one had nothing to do, so the script can be run again.
#
# Usage: macos/scripts/uninstall.sh [--dry-run]
# Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
parse_common_options "$@"
ensure_imctl

echo "== switch away"
if soh_is_selected; then
  select_previous_source ||
    echo "warning: could not switch away; pick another source in the input menu" >&2
else
  echo "Soh is not the current input source"
fi

echo "== disable"
for id in "${SOH_MODE_IDS[@]}" "$SOH_BUNDLE_ID"; do
  if source_is_enabled "$id"; then
    run "$SOH_IMCTL" disable "$id" || echo "warning: could not disable $id" >&2
  else
    echo "not enabled: $id"
  fi
done

echo "== stop process"
stop_soh_process

echo "== delete bundle"
case "$SOH_INSTALLED_APP" in
  "$HOME/Library/Input Methods/$SOH_APP_NAME.app") ;;
  *) die "refusing to delete unexpected path: $SOH_INSTALLED_APP" ;;
esac
if [ -e "$SOH_INSTALLED_APP" ]; then
  run rm -rf "$SOH_INSTALLED_APP"
else
  echo "not installed: $SOH_INSTALLED_APP"
fi

echo "== status"
if [ "$SOH_DRY_RUN" = 1 ]; then
  echo "dry-run: nothing was changed"
elif "$SOH_IMCTL" status "$SOH_BUNDLE_ID" 2>/dev/null; then
  echo "The entries above stay in the system's list until the next login."
  echo "Log out and log in again to finish the removal."
else
  echo "no Soh input source is registered"
fi
echo "current input source: $("$SOH_IMCTL" current)"
