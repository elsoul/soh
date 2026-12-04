#!/usr/bin/env bash
# Fetches the source data of the system dictionary into downloads/dict/mozc/
# (ignored by Git). The files, the upstream revision and their SHA-256 are
# pinned in scripts/dictionary/manifest.tsv. Nothing fetched is executed.
#
#   scripts/fetch-dictionary.sh            fetch what is missing, then verify
#   scripts/fetch-dictionary.sh --verify   verify only; no network access
#
# Exit status: 0 when every file matches the manifest, 1 otherwise.
# Owner: integration lead. See docs/decisions/0002-candidate-generation-foundation.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$ROOT/scripts/dictionary/manifest.tsv"
DEST="${SOH_DICT_SOURCE_DIR:-$ROOT/downloads/dict/mozc}"

mode=fetch
case "${1:-}" in
  --verify) mode=verify ;;
  -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
  '') ;;
  *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

base="$(awk -F'\t' '$1=="@source" {print $2}' "$MANIFEST")"
rev="$(awk -F'\t' '$1=="@source" {print $3}' "$MANIFEST")"
if [ -z "$base" ] || [ -z "$rev" ]; then
  echo "error: no @source line in $MANIFEST" >&2; exit 2
fi

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

fail=0
count=0
while IFS=$'\t' read -r path bytes sha use; do
  case "$path" in ''|\#*|@source) continue ;; esac
  out="$DEST/$path"
  count=$((count + 1))
  if [ "$mode" = fetch ] && { [ ! -f "$out" ] || [ "$(sha256_of "$out")" != "$sha" ]; }; then
    mkdir -p "$(dirname "$out")"
    tmp="$out.part"
    if ! curl -fsSL --retry 3 -o "$tmp" "$base/$rev/$path"; then
      echo "fetch failed: $path" >&2; rm -f "$tmp"; fail=1; continue
    fi
    mv "$tmp" "$out"
  fi
  if [ ! -f "$out" ]; then
    echo "missing: $path" >&2; fail=1; continue
  fi
  actual="$(sha256_of "$out")"
  size="$(wc -c < "$out" | tr -d ' ')"
  if [ "$actual" != "$sha" ] || [ "$size" != "$bytes" ]; then
    echo "mismatch: $path (expected $bytes bytes $sha, got $size bytes $actual)" >&2
    mv "$out" "$out.rejected"
    fail=1
  fi
done < "$MANIFEST"

if [ "$fail" != 0 ]; then
  echo "dictionary source: NOT verified ($DEST)" >&2
  exit 1
fi
echo "dictionary source: $count files verified at $rev ($DEST)"
