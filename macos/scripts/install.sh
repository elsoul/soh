#!/usr/bin/env bash
# Installs the built development input method for the current user: copies
# target/macos/SohDev.app to ~/Library/Input Methods and registers it as an
# input source. It does not select it.
#
# The input method has two input modes, and each is an input source of its
# own: "Soh (dev)" (hiragana) and "Soh (dev) 英数" (alphanumeric).
#
# Enabling: the script asks the system to enable both and then looks at the
# user's list of enabled sources. On macOS 27.2 the request reports success
# and changes nothing; a source has to be added once in System Settings. The
# script says which ones are missing and prints the steps. That outcome is
# expected there and is not reported as a failure.
#
# This changes the user's input source settings. Build first with build.sh.
#
# Usage: macos/scripts/install.sh [--dry-run]
#   --dry-run  print the changing commands instead of running them
# Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
parse_common_options "$@"

[ -d "$SOH_APP" ] || die "missing $SOH_APP (run macos/scripts/build.sh)"
codesign --verify --strict "$SOH_APP" || die "$SOH_APP is not correctly signed; rebuild it"
ensure_imctl

# Remember where to go back to before anything changes.
save_previous_source

echo "== copy to $SOH_INSTALLED_APP"
# A running copy keeps the old binary loaded, so stop it first.
stop_soh_process
run mkdir -p "$SOH_INSTALL_DIR"
run rm -rf "$SOH_INSTALLED_APP"
run ditto "$SOH_APP" "$SOH_INSTALLED_APP"

echo "== register"
run "$SOH_IMCTL" register "$SOH_INSTALLED_APP"
# Launch the freshly installed bundle in the background so macOS IMKit
# reconnects the XPC service immediately after an in-place upgrade
# (observed on macOS 27.2 when replacing an active input method).
run open -g "$SOH_INSTALLED_APP"

if [ "$SOH_DRY_RUN" = 1 ]; then
  echo "dry-run: the next commands run only for sources that are not enabled yet"
  for id in "${SOH_MODE_IDS[@]}" "$SOH_BUNDLE_ID"; do
    run "$SOH_IMCTL" enable "$id"
  done
  echo "dry-run: nothing was changed"
  exit 0
fi

# The new sources can take a moment to appear in the system's list.
found=0
for _ in $(seq 1 20); do
  found=1
  for id in "${SOH_MODE_IDS[@]}"; do
    "$SOH_IMCTL" status "$id" >/dev/null 2>&1 || found=0
  done
  [ "$found" = 1 ] && break
  sleep 0.5
done
if [ "$found" != 1 ]; then
  cat >&2 <<EOF
error: the input modes did not both appear in the input source list:
  ${SOH_MODE_IDS[*]}
The bundle is in place at:
  $SOH_INSTALLED_APP
Log out and log in again, then run this script once more.
EOF
  exit 1
fi

echo "== enable"
for id in "${SOH_MODE_IDS[@]}"; do
  if source_in_user_list "$id"; then
    echo "already in the list of enabled input sources: $id"
  else
    # Right after registration a mode can report itself enabled while its
    # parent input method is disabled, so both are requested. Whether the
    # request took effect is decided below from the user's list, not from
    # the status of these calls.
    "$SOH_IMCTL" enable "$id" || true
    if ! source_is_enabled "$SOH_BUNDLE_ID"; then
      "$SOH_IMCTL" enable "$SOH_BUNDLE_ID" || true
    fi
  fi
done

echo "== status"
"$SOH_IMCTL" status "$SOH_BUNDLE_ID"
echo
missing=()
source_in_user_list "$SOH_MODE_ID" || missing+=("hiragana")
source_in_user_list "$SOH_ROMAN_MODE_ID" || missing+=("alphanumeric")

if [ "${#missing[@]}" = 0 ]; then
  echo "Installed, and both input modes are enabled. This script does not select them."
else
  cat <<EOF
Installed and registered. Not in the list of enabled input sources yet:
  ${missing[*]}
The system did not apply the request to enable them from this script (known
on macOS 27.2: the call reports success and nothing changes). Add them by
hand in

  System Settings > Keyboard > Input Sources > Edit > +

  Select Japanese: both sources appear at the top of the Japanese list
  (third-party sources are listed before Apple's built-in sources):

    hiragana:      "Soh (dev)"
    alphanumeric:  "Soh (dev) 英数"

  Add both. On macOS 27.2, adding one mode individually disables sibling
  modes of the same input method, so adding "Soh (dev)" alone leaves
  "Soh (dev) 英数" disabled. Afterwards "macos/scripts/imctl.sh list"
  shows what is enabled. Soh works with the hiragana mode alone; the
  alphanumeric mode is what lets you type half-width letters without leaving
  Soh.
EOF
fi
cat <<EOF

  select:        macos/scripts/select.sh   (or pick "Soh (dev)" in the input menu)
  alphanumeric:  pick "Soh (dev) 英数" in the input menu, or press 英数 (かな to return)
  switch back:   macos/scripts/restore.sh  (or pick another source in the input menu)
  remove:        macos/scripts/uninstall.sh
EOF

# Seen on macOS 27.2 after replacing a build that was already in use.
cat <<EOF

If this replaced an earlier build:
  - An application that was already open may type plain letters, as if Soh
    were not selected. Switch to another input source and back to Soh, then
    bring the application to the front again.
  - The menu bar, floating caret capsule, or System Settings may keep cached
    icons or the old mode list. Quit and reopen System Settings, and run
    "killall TextInputMenuAgent; killall -9 CursorUIViewService" (both start
    again by themselves; on macOS 27.2 CursorUIViewService ignores SIGTERM
    and keeps the old icon PDF mapped) or log in again.
  - If Soh disappears from the input menu or immediately snaps back to
    another source after replacing a build in the same login session, remove
    Soh from System Settings > Keyboard > Input Sources > Edit and add it
    again.
EOF
