#!/usr/bin/env bash
# Builds the Soh development input method for macOS.
#
#   target/macos/SohDev.app   input method bundle, arm64, ad-hoc signed
#   target/macos/bin/sohimctl input source tool used by the other scripts
#
# When target/dict/system.sohdict exists (scripts/build-dictionary.sh makes
# it), it is copied into the bundle as the system dictionary, together with
# the notices in target/dict/notices/. When target/lm/system.sohlm exists,
# it is copied into the bundle as the local small language model, together
# with the notices in target/lm/notices/. Both are made from third-party
# data/weights, so bundling either without its notices stops the build.
# Without them the bundle runs on the built-in dictionary and/or without LM
# reranking, neither of which needs notices.
#
# Usage: macos/scripts/build.sh [--release] [--skip-core]
#   --release    optimize the Swift host and leave out the DEBUG checks
#                (default: debug host; the core is always a release build)
#   --skip-core  reuse target/release/libsoh_ffi.a instead of rebuilding it
#
# This only writes under target/. It does not install or register anything.
# Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

configuration=debug
build_core=1
for arg in "$@"; do
  case "$arg" in
    --release) configuration=release ;;
    --debug) configuration=debug ;;
    --skip-core) build_core=0 ;;
    *) die "unknown option: $arg (see the header of this script)" ;;
  esac
done

require_arm64

# Checked before anything is built or removed: third-party data or weights are
# never put into a bundle without the notices that have to accompany them.
if [ -f "$SOH_DICT_SOURCE" ] && [ -z "$(notice_files "$SOH_DICT_NOTICES")" ]; then
  die "the system dictionary $SOH_DICT_SOURCE has no notices in $SOH_DICT_NOTICES.
It is made from third-party data and must not be bundled without them
(THIRD_PARTY_NOTICES.md). Run scripts/build-dictionary.sh again, which writes
both, or remove the dictionary file to build without it."
fi
if [ -f "$SOH_LM_SOURCE" ] && [ -z "$(notice_files "$SOH_LM_NOTICES")" ]; then
  die "the language model $SOH_LM_SOURCE has no notices in $SOH_LM_NOTICES.
It is made from third-party weights and must not be bundled without them
(THIRD_PARTY_NOTICES.md). Rebuild the model with its notices, or remove the
model file to build without LM reranking."
fi

core_lib="$(prepare_core_lib "$build_core")"

sdk="$(xcrun --sdk macosx --show-sdk-path)"
swift_flags=(-sdk "$sdk" -target "$SOH_SWIFT_TARGET" -swift-version 6)
if [ "$configuration" = debug ]; then
  host_flags=(-Onone -D DEBUG)
else
  host_flags=(-O)
fi

contents="$SOH_APP/Contents"
rm -rf "$SOH_APP"
mkdir -p "$contents/MacOS" "$contents/Resources/en.lproj" "$contents/Resources/ja.lproj" \
  "$SOH_OUT/bin" "$SOH_OUT/tools"

echo "== host ($configuration, $SOH_SWIFT_TARGET)"
# The core is linked in statically; -dead_strip drops the parts of the Rust
# standard library the core does not use. Accelerate provides cblas_sgemm for
# the optional local small LM reranker.
xcrun swiftc "${swift_flags[@]}" "${host_flags[@]}" \
  -module-name "$SOH_APP_NAME" \
  -import-objc-header "$SOH_ROOT/include/soh_core.h" \
  "$SOH_MACOS_DIR"/SohDev/*.swift \
  "$core_lib" \
  -Xlinker -framework -Xlinker Accelerate \
  -Xlinker -dead_strip \
  -o "$contents/MacOS/$SOH_APP_NAME"

echo "== resources"
resources="$SOH_MACOS_DIR/SohDev/Resources"
cp "$resources/Info.plist" "$contents/Info.plist"
plutil -replace LSMinimumSystemVersion -string "$SOH_DEPLOYMENT_TARGET" "$contents/Info.plist"
printf 'APPL????' >"$contents/PkgInfo"
cp "$resources/InfoPlist.strings" "$contents/Resources/en.lproj/InfoPlist.strings"
cp "$resources/InfoPlist.strings" "$contents/Resources/ja.lproj/InfoPlist.strings"
xcrun swiftc "${swift_flags[@]}" -O "$SOH_MACOS_DIR/tools/make-icon.swift" \
  -o "$SOH_OUT/tools/make-icon"
# One input menu icon per input mode: hiragana and alphanumeric.
"$SOH_OUT/tools/make-icon" "$contents/Resources/SohDevIcon.pdf"
"$SOH_OUT/tools/make-icon" "$contents/Resources/SohDevIconRoman.pdf" A
# Application bundle icon (.icns) compiled from assets/brand/soh-icon-1024.png.
build_app_icns "$contents/Resources/Soh.icns"

notices="$contents/Resources/$SOH_NOTICES_NAME"
expected_notice_dirs=()
copy_notices() {
  local src_dir="$1" label="$2" name
  mkdir -p "$notices"
  while IFS= read -r name; do
    if [ -f "$notices/$name" ] && ! cmp -s "$src_dir/$name" "$notices/$name"; then
      die "notice filename collision with different content: $name ($src_dir)"
    fi
    cp "$src_dir/$name" "$notices/$name"
  done < <(notice_files "$src_dir")
  expected_notice_dirs+=("$src_dir")
  echo "bundled notices ($label): $src_dir"
  notice_listing "$src_dir" | while IFS=$'\t' read -r name bytes sha; do
    echo "  $name ($bytes bytes, sha256 $sha)"
  done
}

echo "== system dictionary"
# Copied before signing, so that the signature covers it. The host opens it
# once, when the process starts, and never while a key is handled.
if [ -f "$SOH_DICT_SOURCE" ]; then
  cp "$SOH_DICT_SOURCE" "$contents/Resources/$SOH_DICT_NAME"
  echo "bundled: $SOH_DICT_SOURCE"
  echo "  sha256: $(shasum -a 256 "$contents/Resources/$SOH_DICT_NAME" | awk '{ print $1 }')"
  echo "  bytes:  $(wc -c <"$contents/Resources/$SOH_DICT_NAME" | tr -d ' ')"
  copy_notices "$SOH_DICT_NOTICES" "dictionary"
else
  echo "not bundled: $SOH_DICT_SOURCE does not exist"
  echo "  the bundle will run on the dictionary built into the core"
fi

echo "== local language model"
# Copied before signing, so that the signature covers it. The host loads it
# asynchronously on a background queue at startup and never blocks typing.
if [ -f "$SOH_LM_SOURCE" ]; then
  cp "$SOH_LM_SOURCE" "$contents/Resources/$SOH_LM_NAME"
  echo "bundled: $SOH_LM_SOURCE"
  echo "  sha256: $(shasum -a 256 "$contents/Resources/$SOH_LM_NAME" | awk '{ print $1 }')"
  echo "  bytes:  $(wc -c <"$contents/Resources/$SOH_LM_NAME" | tr -d ' ')"
  copy_notices "$SOH_LM_NOTICES" "language model"
else
  echo "not bundled: $SOH_LM_SOURCE does not exist"
  echo "  the bundle will run without LM reranking (base lattice + ranking)"
fi

if [ "${#expected_notice_dirs[@]}" -gt 0 ]; then
  [ "$(notice_listing "$notices")" = "$(notice_union_listing "${expected_notice_dirs[@]}")" ] &&
    [ -n "$(notice_files "$notices")" ] ||
    die "the bundled notices in $notices do not match ${expected_notice_dirs[*]}"
fi

bundle_id="$(plutil -extract CFBundleIdentifier raw "$contents/Info.plist")"
[ "$bundle_id" = "$SOH_BUNDLE_ID" ] ||
  die "Info.plist has $bundle_id but lib.sh expects $SOH_BUNDLE_ID"

echo "== sign (ad hoc)"
# No entitlements: an input method needs none for what this build does.
codesign --force --sign - --identifier "$SOH_BUNDLE_ID" --timestamp=none "$SOH_APP"
codesign --verify --strict "$SOH_APP"

echo "== input source tool"
xcrun swiftc "${swift_flags[@]}" -O "$SOH_MACOS_DIR/sohimctl/main.swift" -o "$SOH_IMCTL"

echo "built: $SOH_APP"
echo "built: $SOH_IMCTL"
echo "next: macos/scripts/check.sh (static checks). Installing is a separate step."
