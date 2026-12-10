#!/usr/bin/env bash
# Fetches the source data of the system dictionary into downloads/dict/
# (ignored by Git):
#   - Mozc OSS dictionary data & rules (scripts/dictionary/manifest.tsv)
#   - SudachiDict 20261015 CSV archives & Apache-2.0 / BSD-3-Clause notices
#     (scripts/dictionary/sudachi-manifest.tsv, skipped when SOH_WITHOUT_SUDACHI=1)
# Nothing fetched is executed.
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
SUDACHI_MANIFEST="$ROOT/scripts/dictionary/sudachi-manifest.tsv"
SUDACHI_DEST="${SOH_SUDACHI_SOURCE_DIR:-$ROOT/downloads/dict/sudachi}"

mode=fetch
case "${1:-}" in
  --verify) mode=verify ;;
  -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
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

if [ "${SOH_WITHOUT_SUDACHI:-0}" != "1" ] && [ -f "$SUDACHI_MANIFEST" ]; then
  notice_base="$(awk -F'\t' '$1=="@notice_source" {print $2}' "$SUDACHI_MANIFEST")"
  notice_rev="$(awk -F'\t' '$1=="@notice_source" {print $3}' "$SUDACHI_MANIFEST")"
  data_base="$(awk -F'\t' '$1=="@data_source" {print $2}' "$SUDACHI_MANIFEST")"
  data_ver="$(awk -F'\t' '$1=="@data_source" {print $3}' "$SUDACHI_MANIFEST")"
  if [ -z "$notice_base" ] || [ -z "$notice_rev" ] || [ -z "$data_base" ] || [ -z "$data_ver" ]; then
    echo "error: missing @notice_source or @data_source in $SUDACHI_MANIFEST" >&2
    exit 2
  fi

  s_fail=0
  s_count=0
  while IFS=$'\t' read -r path bytes sha use csv_name csv_bytes csv_sha; do
    case "$path" in ''|\#*|@*) continue ;; esac
    out="$SUDACHI_DEST/$path"
    s_count=$((s_count + 1))
    if [ "$use" = notice ]; then
      url="$notice_base/$notice_rev/$path"
    else
      url="$data_base/$data_ver/$path"
    fi
    if [ "$mode" = fetch ] && { [ ! -f "$out" ] || [ "$(sha256_of "$out")" != "$sha" ]; }; then
      mkdir -p "$(dirname "$out")"
      tmp="$out.part"
      if ! curl -fsSL --retry 3 -o "$tmp" "$url"; then
        echo "fetch failed: sudachi/$path" >&2; rm -f "$tmp"; s_fail=1; continue
      fi
      mv "$tmp" "$out"
    fi
    if [ ! -f "$out" ]; then
      echo "missing: sudachi/$path" >&2; s_fail=1; continue
    fi
    actual="$(sha256_of "$out")"
    size="$(wc -c < "$out" | tr -d ' ')"
    if [ "$actual" != "$sha" ] || [ "$size" != "$bytes" ]; then
      echo "mismatch: sudachi/$path (expected $bytes bytes $sha, got $size bytes $actual)" >&2
      mv "$out" "$out.rejected"
      s_fail=1
      continue
    fi
    if [ -n "${csv_name:-}" ]; then
      csv_out="$SUDACHI_DEST/$csv_name"
      if [ ! -f "$csv_out" ] || [ "$(wc -c < "$csv_out" | tr -d ' ')" != "$csv_bytes" ]; then
        if command -v unzip >/dev/null 2>&1; then
          unzip -oq "$out" "$csv_name" -d "$SUDACHI_DEST"
        elif [ -x "/usr/bin/unzip" ]; then
          /usr/bin/unzip -oq "$out" "$csv_name" -d "$SUDACHI_DEST"
        elif command -v python3 >/dev/null 2>&1 || command -v python >/dev/null 2>&1; then
          py_bin="$(command -v python3 || command -v python)"
          z_arg="$out"
          d_arg="$SUDACHI_DEST"
          if command -v cygpath >/dev/null 2>&1; then
            z_arg="$(cygpath -w "$out")"
            d_arg="$(cygpath -w "$SUDACHI_DEST")"
          fi
          "$py_bin" -c 'import os, shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf, zf.open(sys.argv[2]) as src, open(os.path.join(sys.argv[3], os.path.basename(sys.argv[2])), "wb") as dst:
    shutil.copyfileobj(src, dst)' "$z_arg" "$csv_name" "$d_arg"
        else
          tar -xf "$out" -C "$SUDACHI_DEST" "$csv_name"
        fi
      fi
      if [ ! -f "$csv_out" ]; then
        echo "missing extracted CSV: sudachi/$csv_name" >&2; s_fail=1; continue
      fi
      csv_actual="$(sha256_of "$csv_out")"
      csv_size="$(wc -c < "$csv_out" | tr -d ' ')"
      if [ "$csv_actual" != "$csv_sha" ] || [ "$csv_size" != "$csv_bytes" ]; then
        echo "mismatch: sudachi/$csv_name (expected $csv_bytes bytes $csv_sha, got $csv_size bytes $csv_actual)" >&2
        mv "$csv_out" "$csv_out.rejected"
        s_fail=1
      fi
    fi
  done < "$SUDACHI_MANIFEST"

  if [ "$s_fail" != 0 ]; then
    echo "sudachi source: NOT verified ($SUDACHI_DEST)" >&2
    exit 1
  fi
  echo "sudachi source: $s_count files (+ extracted CSVs) verified at $data_ver ($SUDACHI_DEST)"
fi
