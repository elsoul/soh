#!/usr/bin/env bash
# Builds the system dictionary the host loads at startup:
#   target/dict/system.sohdict   compiled by soh-dict from the pinned source data
#   target/dict/notices/         the upstream license and dictionary notice, to
#                                be shipped next to the dictionary
#   target/dict/label.txt        the dictionary label (data revision and hash)
#
# The source data is third-party and is not in this repository. Run
# scripts/fetch-dictionary.sh first (network), or pass --fetch here.
# macos/scripts/build.sh copies target/dict/system.sohdict into the bundle
# when it exists; without it the app runs on the built-in synthetic dictionary.
#
# Owner: integration lead. See docs/decisions/0002-candidate-generation-foundation.md.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$SOH_ROOT"

SOURCE="${SOH_DICT_SOURCE_DIR:-$SOH_ROOT/downloads/dict/mozc}"
OUT="$SOH_ROOT/target/dict"
MANIFEST="$SOH_ROOT/scripts/dictionary/manifest.tsv"

if [ "${1:-}" = "--fetch" ]; then
  scripts/fetch-dictionary.sh
else
  scripts/fetch-dictionary.sh --verify
fi

rev="$(awk -F'\t' '$1=="@source" {print $3}' "$MANIFEST")"
label="mozc-oss@${rev:0:8}"

RANKING_DIR="${SOH_RANKING_DIR:-$SOH_ROOT/data/ranking}"
SUPPLEMENT="${SOH_SUPPLEMENT_DICT:-$SOH_ROOT/data/dictionary/supplement.tsv}"
ranking_args=()
if [ -f "$SUPPLEMENT" ]; then
  ranking_args+=(--extra-words "$SUPPLEMENT")
fi
if [ -f "$RANKING_DIR/word-pairs.tsv" ]; then
  ranking_args+=(--ranking-pairs "$RANKING_DIR/word-pairs.tsv")
fi
if [ -f "$RANKING_DIR/word-preferences.tsv" ]; then
  ranking_args+=(--ranking-preferences "$RANKING_DIR/word-preferences.tsv")
fi

rm -rf "$OUT/notices"
mkdir -p "$OUT/notices"
cargo run --release -q -p soh-dict -- from-mozc \
  --source "$SOURCE" --output "$OUT/system.sohdict.part" --label "$label" \
  "${ranking_args[@]}"
cargo run --release -q -p soh-dict -- verify "$OUT/system.sohdict.part"
mv "$OUT/system.sohdict.part" "$OUT/system.sohdict"

# The notices that must travel with the data (decision 0002, "ライセンスと表示").
while IFS=$'\t' read -r path bytes sha use; do
  [ "$use" = notice ] || continue
  name="mozc-$(echo "$path" | tr '/' '_')"
  cp "$SOURCE/$path" "$OUT/notices/$name"
done < "$MANIFEST"

cargo run --release -q -p soh-dict -- info "$OUT/system.sohdict" | tee "$OUT/info.txt"
echo "built: $OUT/system.sohdict"
