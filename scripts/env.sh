# Sourced by build scripts. Finds cargo without assuming a login shell PATH.
# Owner: integration lead.
set -euo pipefail

SOH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SOH_ROOT

if ! command -v cargo >/dev/null 2>&1; then
  for dir in "$HOME/.cargo/bin" /opt/homebrew/opt/rustup/bin /usr/local/opt/rustup/bin; do
    if [ -x "$dir/cargo" ]; then
      PATH="$dir:$PATH"
      break
    fi
  done
fi
if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found. Install rustup (https://rustup.rs) first." >&2
  exit 1
fi
export PATH
