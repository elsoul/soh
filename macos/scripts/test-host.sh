#!/usr/bin/env bash
# Builds and runs the host harness: the real input controller and the real
# core, driven by synthetic key events against a fake text client. It opens
# no window, starts no input method server and does not touch the system's
# input sources.
#
# A pass here is not a native input check; see docs/development/macos-dev-build.md.
#
# Usage: macos/scripts/test-host.sh [--skip-core]
# Owner: macOS input.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

build_core=1
for arg in "$@"; do
  case "$arg" in
    --skip-core) build_core=0 ;;
    *) die "unknown option: $arg" ;;
  esac
done
require_arm64

core_lib="$(prepare_core_lib "$build_core")"

# The app's sources, minus its entry point and the real candidate panel,
# which the harness replaces with a recording double.
sources=()
for file in "$SOH_MACOS_DIR"/SohDev/*.swift; do
  case "$(basename "$file")" in
    main.swift | CandidatePanel.swift) ;;
    *) sources+=("$file") ;;
  esac
done

harness="$SOH_OUT/tests/host-harness"
mkdir -p "$(dirname "$harness")"
xcrun --sdk macosx swiftc -swift-version 6 -target "$SOH_SWIFT_TARGET" -Onone -D DEBUG \
  -module-name SohHostHarness \
  -import-objc-header "$SOH_ROOT/include/soh_core.h" \
  "${sources[@]}" "$SOH_MACOS_DIR"/tests/HostHarness/*.swift \
  "$core_lib" \
  -Xlinker -framework -Xlinker Accelerate \
  -Xlinker -dead_strip \
  -o "$harness"

# The contexts of the harness run on the dictionary built into the core, and
# the engine's fallback to it is always exercised. When a system dictionary
# and/or compiled local LM has been built, the harness is told where they are
# and runs additional scenarios on them.
env_args=()
if [ -f "$SOH_DICT_SOURCE" ]; then
  env_args+=("SOH_TEST_DICTIONARY=$SOH_DICT_SOURCE")
fi
if [ -f "$SOH_LM_SOURCE" ]; then
  env_args+=("SOH_TEST_LM=$SOH_LM_SOURCE")
fi
if [ "${#env_args[@]}" -gt 0 ]; then
  env "${env_args[@]}" "$harness"
else
  "$harness"
fi
