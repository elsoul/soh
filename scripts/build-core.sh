#!/usr/bin/env bash
# Builds the core static library used by the macOS host and the acceptance
# runner. Output: target/release/libsoh_ffi.a. Owner: integration lead.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$SOH_ROOT"
cargo build --release -p soh-ffi "$@"
test -f target/release/libsoh_ffi.a
echo "built: $SOH_ROOT/target/release/libsoh_ffi.a"
