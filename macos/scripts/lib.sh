# Sourced by the scripts in this directory: shared names, paths and helpers.
# Owner: macOS input.
set -euo pipefail

SOH_MACOS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOH_ROOT="$(cd "$SOH_MACOS_DIR/.." && pwd)"

# Development build identity. The bundle identifier is provisional; the
# release identifier is not decided. Keep in sync with
# macos/SohDev/Resources/Info.plist.
SOH_APP_NAME="SohDev"
SOH_BUNDLE_ID="com.elsoullabo.inputmethod.SohDev"
SOH_VERSION="0.1.0"
SOH_ICON_PNG="$SOH_ROOT/assets/brand/soh-icon-1024.png"
# The two input modes, each an input source of its own: hiragana, and
# alphanumeric (every key goes to the application).
SOH_MODE_ID="$SOH_BUNDLE_ID.Japanese"
SOH_ROMAN_MODE_ID="$SOH_BUNDLE_ID.Roman"
SOH_MODE_IDS=("$SOH_MODE_ID" "$SOH_ROMAN_MODE_ID")

# Lowest macOS the binaries are built for. See "対応OS" in
# docs/development/macos-dev-build.md for how the value was chosen. Only
# macOS 27.2 has been used so far.
SOH_DEPLOYMENT_TARGET="12.0"
SOH_SWIFT_TARGET="arm64-apple-macosx$SOH_DEPLOYMENT_TARGET"

SOH_OUT="$SOH_ROOT/target/macos"
SOH_APP="$SOH_OUT/$SOH_APP_NAME.app"
# The compiled system dictionary. It is not in the repository; when a build
# step has put it at SOH_DICT_SOURCE, build.sh copies it into the bundle's
# Resources under SOH_DICT_NAME, where the host looks for it at startup.
# Without it the bundle runs on the dictionary built into the core. Set
# SOH_DICT_SOURCE in the environment to take the file from somewhere else.
SOH_DICT_NAME="system.sohdict"
SOH_DICT_SOURCE="${SOH_DICT_SOURCE:-$SOH_ROOT/target/dict/$SOH_DICT_NAME}"
# The notices that have to travel with the system dictionary, which is made
# from third-party data (THIRD_PARTY_NOTICES.md; decision 0002, "ライセンスと
# 表示"). scripts/build-dictionary.sh writes them into a directory next to the
# dictionary. build.sh copies them into the bundle's Resources under
# SOH_NOTICES_NAME together with the dictionary, and refuses to bundle a
# dictionary that has none.
SOH_DICT_NOTICES="${SOH_DICT_NOTICES:-$(dirname "$SOH_DICT_SOURCE")/notices}"
# The compiled local small language model (M3-B). Not in the repository; when
# a build step has put it at SOH_LM_SOURCE, build.sh copies it into the
# bundle's Resources under SOH_LM_NAME together with SOH_LM_NOTICES, and
# refuses to bundle a model that has none. Without it the bundle runs without
# LM reranking and falls back to the base lattice + ranking result.
SOH_LM_NAME="system.sohlm"
SOH_LM_SOURCE="${SOH_LM_SOURCE:-$SOH_ROOT/target/lm/$SOH_LM_NAME}"
SOH_LM_NOTICES="${SOH_LM_NOTICES:-$(dirname "$SOH_LM_SOURCE")/notices}"
SOH_NOTICES_NAME="notices"
SOH_IMCTL="$SOH_OUT/bin/sohimctl"
SOH_INSTALL_DIR="$HOME/Library/Input Methods"
SOH_INSTALLED_APP="$SOH_INSTALL_DIR/$SOH_APP_NAME.app"
# The input source that was selected before Soh, for restore.sh.
SOH_PREVIOUS_FILE="$SOH_OUT/state/previous-input-source"
# Selected by restore.sh when no previous source was recorded.
SOH_FALLBACK_SOURCE="com.apple.keylayout.ABC"

SOH_DRY_RUN=0

die() {
  echo "error: $*" >&2
  exit 1
}

# Runs a command that changes something outside target/, or only prints it
# under --dry-run.
run() {
  if [ "$SOH_DRY_RUN" = 1 ]; then
    printf 'dry-run:'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

require_arm64() {
  [ "$(uname -m)" = "arm64" ] || die "this build supports arm64 (Apple silicon) only"
}

# Prints the names of the notice files in a directory, one per line: the
# regular, non-empty files directly in it. Prints nothing when the directory
# is missing or has none.
# Usage: notice_files <directory>
notice_files() {
  local file
  [ -d "$1" ] || return 0
  for file in "$1"/*; do
    if [ -f "$file" ] && [ -s "$file" ]; then
      basename "$file"
    fi
  done
}

# Prints "name<TAB>bytes<TAB>sha256" for every notice file in a directory, so
# that two sets of notices can be compared.
# Usage: notice_listing <directory>
notice_listing() {
  local name
  notice_files "$1" | while IFS= read -r name; do
    printf '%s\t%s\t%s\n' "$name" "$(wc -c <"$1/$name" | tr -d ' ')" \
      "$(shasum -a 256 "$1/$name" | awk '{ print $1 }')"
  done | LC_ALL=C sort
}

# Prints the sorted, deduplicated union of notice_listing across one or more
# directories.
# Usage: notice_union_listing <directory> [<directory>...]
notice_union_listing() {
  local dir
  for dir in "$@"; do
    notice_listing "$dir"
  done | LC_ALL=C sort -u
}

# Generates a macOS .icns app icon from assets/brand/soh-icon-1024.png via
# sips + iconutil. Writes into target/ only (no binary .icns checked into git).
# Usage: build_app_icns <output.icns>
build_app_icns() {
  local out_icns="$1"
  local work_dir iconset size two_x
  [ -f "$SOH_ICON_PNG" ] || die "missing app icon source: $SOH_ICON_PNG"
  work_dir="$(mktemp -d "${TMPDIR:-/tmp}/soh-icns.XXXXXX")"
  iconset="$work_dir/Soh.iconset"
  mkdir -p "$iconset"
  for size in 16 32 128 256 512; do
    two_x=$((size * 2))
    sips -z "$size" "$size" "$SOH_ICON_PNG" --out "$iconset/icon_${size}x${size}.png" >/dev/null
    sips -z "$two_x" "$two_x" "$SOH_ICON_PNG" --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
  done
  mkdir -p "$(dirname "$out_icns")"
  iconutil -c icns "$iconset" -o "$out_icns"
  rm -rf "$work_dir"
  [ -s "$out_icns" ] || die "failed to generate $out_icns"
}

# Builds the input source tool when it is missing or older than its source.
ensure_imctl() {
  local source="$SOH_MACOS_DIR/sohimctl/main.swift"
  if [ ! -x "$SOH_IMCTL" ] || [ "$source" -nt "$SOH_IMCTL" ]; then
    require_arm64
    mkdir -p "$(dirname "$SOH_IMCTL")"
    xcrun --sdk macosx swiftc -swift-version 6 -target "$SOH_SWIFT_TARGET" -O \
      "$source" -o "$SOH_IMCTL"
  fi
}

# Builds the core unless told not to, then copies the static library to
# target/macos/obj so that a core rebuild running at the same time cannot
# change the file while the Swift driver links it. Prints the copy's path.
# Usage: prepare_core_lib <1|0: build the core first>
prepare_core_lib() {
  local source="$SOH_ROOT/target/release/libsoh_ffi.a"
  local copy="$SOH_OUT/obj/libsoh_ffi.a"
  if [ "$1" = 1 ]; then
    "$SOH_ROOT/scripts/build-core.sh" >&2
  fi
  [ -f "$source" ] || die "missing $source (run scripts/build-core.sh)"
  mkdir -p "$(dirname "$copy")"
  cp "$source" "$copy"
  echo "core library sha256: $(shasum -a 256 "$copy" | awk '{ print $1 }')" >&2
  printf '%s\n' "$copy"
}

# True when the selected input source belongs to the Soh development build.
soh_is_selected() {
  case "$("$SOH_IMCTL" current)" in
    "$SOH_BUNDLE_ID" | "$SOH_BUNDLE_ID".*) return 0 ;;
    *) return 1 ;;
  esac
}

# True when the installed input source with exactly this id reports itself
# enabled. For an input mode this can be true while its input method is still
# disabled, so it does not mean the user can select it; see
# source_in_user_list.
source_is_enabled() {
  "$SOH_IMCTL" status "$1" 2>/dev/null |
    awk -F '\t' -v id="$1" '$5 == id && $2 == "enabled" { found = 1 } END { exit !found }'
}

# True when the input source with exactly this id is in the user's list of
# enabled input sources, the list the input menu shows.
source_in_user_list() {
  "$SOH_IMCTL" list |
    awk -F '\t' -v id="$1" '$5 == id { found = 1 } END { exit !found }'
}

# Records the selected input source so restore.sh can go back to it. Never
# records Soh itself.
save_previous_source() {
  local current
  current="$("$SOH_IMCTL" current)"
  if soh_is_selected; then
    echo "current input source is already Soh; keeping the recorded previous source"
    return 0
  fi
  echo "recording previous input source: $current"
  if [ "$SOH_DRY_RUN" = 1 ]; then
    echo "dry-run: would write $SOH_PREVIOUS_FILE"
    return 0
  fi
  mkdir -p "$(dirname "$SOH_PREVIOUS_FILE")"
  printf '%s\n' "$current" >"$SOH_PREVIOUS_FILE"
}

# Selects the recorded previous input source, or the fallback layout.
select_previous_source() {
  local target="$SOH_FALLBACK_SOURCE"
  if [ -s "$SOH_PREVIOUS_FILE" ]; then
    target="$(head -n 1 "$SOH_PREVIOUS_FILE")"
  else
    echo "no recorded previous input source; using $target"
  fi
  if ! run "$SOH_IMCTL" select "$target"; then
    [ "$target" != "$SOH_FALLBACK_SOURCE" ] || return 1
    echo "could not select $target; trying $SOH_FALLBACK_SOURCE"
    run "$SOH_IMCTL" select "$SOH_FALLBACK_SOURCE"
  fi
}

# Stops the running input method process of the current user, if any.
stop_soh_process() {
  if pgrep -u "$(id -u)" -x "$SOH_APP_NAME" >/dev/null 2>&1; then
    run pkill -u "$(id -u)" -x "$SOH_APP_NAME" || true
  else
    echo "no running $SOH_APP_NAME process"
  fi
}

# Parses the options every script that changes settings accepts.
parse_common_options() {
  local arg
  for arg in "$@"; do
    case "$arg" in
      --dry-run) SOH_DRY_RUN=1 ;;
      *) die "unknown option: $arg" ;;
    esac
  done
}
