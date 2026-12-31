#!/usr/bin/env bash
# Wraps a built macOS installer package (`Soh-<version>-universal.pkg`) into a
# branded macOS disk image (`target/packages/Soh-<version>-universal.dmg`) with:
#   - Custom Soh volume icon (`.VolumeIcon.icns` generated from assets/brand/soh-icon-1024.png)
#   - Custom Soh Finder icon applied to `Install Soh.pkg` inside the DMG
#     (preserving the exact .pkg data-fork bytes, signature, and stapled ticket)
#   - Optional Developer ID codesigning of the `.dmg` (`--sign-app <identity>`)
#   - Verification via `hdiutil verify` + read-only mount SHA-256 parity check
#
# Usage:
#   macos/scripts/package-dmg.sh [options]
#
# Options:
#   --version <ver>        Release version string (default: 0.8.3)
#   --pkg <path>           Input .pkg path (default: target/packages/Soh-<ver>-universal.pkg)
#   --sign-app <identity>  Developer ID Application signing identity for .dmg (default: unsigned)
#   -h, --help             Show this help
#
# Writes only under target/. Does not install onto the local machine.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

version="$SOH_VERSION"
input_pkg=""
sign_app=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || die "--version requires a value"
      version="$2"
      shift 2
      ;;
    --pkg)
      [ "$#" -ge 2 ] || die "--pkg requires a value"
      input_pkg="$2"
      shift 2
      ;;
    --sign-app)
      [ "$#" -ge 2 ] || die "--sign-app requires an identity"
      sign_app="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,19p' "$0"
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

require_arm64

PKG_DIR="$SOH_ROOT/target/packages"
if [ -z "$input_pkg" ]; then
  input_pkg="$PKG_DIR/Soh-${version}-universal.pkg"
fi
[ -f "$input_pkg" ] || die "missing input package: $input_pkg (run macos/scripts/package-pkg.sh first)"

REL_OUT="$SOH_ROOT/target/macos-release"
DMG_WORK="$REL_OUT/dmg-work"
FINAL_DMG="$PKG_DIR/Soh-${version}-universal.dmg"
RW_DMG="$DMG_WORK/Soh-${version}-rw.dmg"
VOL_NAME="Soh ${version}"
MOUNT_DIR=""

cleanup() {
  if [ -n "$MOUNT_DIR" ] && [ -d "$MOUNT_DIR" ]; then
    hdiutil detach "$MOUNT_DIR" -force >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

rm -rf "$DMG_WORK"
mkdir -p "$DMG_WORK/stage/.background" "$DMG_WORK/art" "$DMG_WORK/mount" "$REL_OUT/tools" "$PKG_DIR"

echo "== compile icon & Retina DMG artwork helpers"
sdk="$(xcrun --sdk macosx --show-sdk-path)"
swift_flags=(-sdk "$sdk" -target "$SOH_SWIFT_TARGET" -swift-version 6)
ICON_TOOL="$REL_OUT/tools/set-file-icon"
ART_TOOL="$REL_OUT/tools/make-installer-art"
xcrun swiftc "${swift_flags[@]}" -O "$SOH_MACOS_DIR/tools/set-file-icon.swift" -o "$ICON_TOOL"
xcrun swiftc "${swift_flags[@]}" -O "$SOH_MACOS_DIR/tools/make-installer-art.swift" -o "$ART_TOOL"

VOL_ICNS="$DMG_WORK/Soh.icns"
build_app_icns "$VOL_ICNS"
"$ART_TOOL" render "$SOH_ICON_PNG" "$version" "$DMG_WORK/art"
DMG_BG_DPI="$(sips -g dpiWidth "$DMG_WORK/art/dmg-background.png" | awk '/dpiWidth:/ { print $2 }')"
[ "$DMG_BG_DPI" = "144.000" ] || die "expected 144.000 DPI on dmg-background.png, got $DMG_BG_DPI"

ORIG_SHA="$(shasum -a 256 "$input_pkg" | awk '{ print $1 }')"

echo "== stage DMG contents & Retina background"
cp "$input_pkg" "$DMG_WORK/stage/Install Soh.pkg"
cp "$DMG_WORK/art/dmg-background.png" "$DMG_WORK/stage/.background/background.png"
cat >"$DMG_WORK/stage/README.txt" <<EOF
Soh ${version} — 意図を読む、日本語入力。 / Japanese input that reads intent.
https://soh.elsoul.nl

インストール手順 / Installation
================================
1. 「Install Soh.pkg」をダブルクリックしてインストールします。
   Double-click "Install Soh.pkg" to install Soh to /Library/Input Methods/Soh.app.

2. インストール完了と同時に「Soh かんたん初期設定」ウィザードが自動で開きます。
   画面の「はい」ボタンに沿って進めるだけで、すぐに入力を開始できます。
   "Soh Easy Setup" opens automatically when installation finishes — follow the
   on-screen button to enable and switch to Soh immediately.

3. すぐ表示されない場合は macOS を一度ログアウトして再ログインしてください。
   If Soh does not appear immediately, log out and log back in once.

100% On-Device: Zero network calls, zero telemetry, zero screen capture.
Apache-2.0 License — ELSOUL LABO B.V.
EOF

# Compute safe read-write HFS+ image size (payload + 32 MiB headroom for icons & metadata).
STAGE_KB="$(du -sk "$DMG_WORK/stage" | awk '{ print $1 }')"
DMG_MB=$(( (STAGE_KB / 1024) + 32 ))

echo "== create writable DMG (${DMG_MB} MiB), apply custom icons, and write Finder .DS_Store layout"
hdiutil create \
  -size "${DMG_MB}m" \
  -fs HFS+ \
  -volname "$VOL_NAME" \
  -srcfolder "$DMG_WORK/stage" \
  -format UDRW \
  "$RW_DMG" >/dev/null

# Mount at canonical /Volumes/<VOL_NAME> when free so Finder bookmark/alias records
# embed the exact /Volumes/<VOL_NAME>/.background/background.png path end users mount.
if [ ! -e "/Volumes/$VOL_NAME" ]; then
  MOUNT_DIR="/Volumes/$VOL_NAME"
else
  MOUNT_DIR="$DMG_WORK/mount"
fi
hdiutil attach "$RW_DMG" -mountpoint "$MOUNT_DIR" -nobrowse -noverify -noautoopen >/dev/null

# Apply custom Soh icon to Install Soh.pkg (resource fork/FinderInfo only; preserves .pkg bytes),
# bespoke dark-slate guide icon to README.txt, and Soh volume icon to the mounted root.
"$ICON_TOOL" "$VOL_ICNS" "$MOUNT_DIR/Install Soh.pkg"
"$ICON_TOOL" "$DMG_WORK/art/readme-icon.png" "$MOUNT_DIR/README.txt"
"$ICON_TOOL" "$VOL_ICNS" "$MOUNT_DIR"
# Ensure .VolumeIcon.icns is explicitly present alongside NSWorkspace metadata.
if [ ! -f "$MOUNT_DIR/.VolumeIcon.icns" ]; then
  cp "$VOL_ICNS" "$MOUNT_DIR/.VolumeIcon.icns"
fi

# Generate macOS Foundation bookmarkData + HFS+ Alias v2 and write deterministic .DS_Store.
"$ART_TOOL" bookmark "$MOUNT_DIR/.background/background.png" "$DMG_WORK/bg-bookmark.bin"
python3 "$SOH_MACOS_DIR/tools/write_ds_store.py" \
  --mount-dir "$MOUNT_DIR" \
  --vol-name "$VOL_NAME" \
  --bookmark-file "$DMG_WORK/bg-bookmark.bin" \
  --output "$MOUNT_DIR/.DS_Store"

chflags hidden "$MOUNT_DIR/.background" "$MOUNT_DIR/.VolumeIcon.icns" 2>/dev/null || true
if command -v SetFile >/dev/null 2>&1; then
  SetFile -a C "$MOUNT_DIR" || true
  SetFile -a V "$MOUNT_DIR/.VolumeIcon.icns" || true
  SetFile -a V "$MOUNT_DIR/.background" || true
fi

# Prevent macOS fseventsd from writing active log files inside the read-only DMG.
rm -rf "$MOUNT_DIR/.fseventsd" "$MOUNT_DIR/.Trashes" 2>/dev/null || true
mkdir -p "$MOUNT_DIR/.fseventsd"
touch "$MOUNT_DIR/.fseventsd/no_log"
chflags hidden "$MOUNT_DIR/.fseventsd" 2>/dev/null || true

# Verify Install Soh.pkg data fork SHA-256 is byte-for-byte identical after icon tagging.
STAGED_SHA="$(shasum -a 256 "$MOUNT_DIR/Install Soh.pkg" | awk '{ print $1 }')"
[ "$STAGED_SHA" = "$ORIG_SHA" ] || die "Install Soh.pkg SHA-256 changed after icon apply ($STAGED_SHA != $ORIG_SHA)"

sync
hdiutil detach "$MOUNT_DIR" >/dev/null
MOUNT_DIR=""

echo "== convert to compressed read-only UDZO DMG"
rm -f "$FINAL_DMG" "${FINAL_DMG}.sha256"
hdiutil convert "$RW_DMG" -format UDZO -imagekey zlib-level=9 -o "$FINAL_DMG" >/dev/null
rm -f "$RW_DMG"

if [ -n "$sign_app" ]; then
  echo "== sign DMG ($sign_app)"
  codesign --force --sign "$sign_app" --timestamp "$FINAL_DMG"
  codesign --verify --verbose=2 "$FINAL_DMG"
fi

echo "== verify final DMG integrity & mounted payload"
hdiutil verify "$FINAL_DMG" >/dev/null
VERIFY_MOUNT="$DMG_WORK/verify-mount"
mkdir -p "$VERIFY_MOUNT"
MOUNT_DIR="$VERIFY_MOUNT"
hdiutil attach "$FINAL_DMG" -mountpoint "$VERIFY_MOUNT" -readonly -nobrowse >/dev/null
[ -f "$VERIFY_MOUNT/Install Soh.pkg" ] || die "missing Install Soh.pkg in final DMG"
[ -s "$VERIFY_MOUNT/.VolumeIcon.icns" ] || die "missing .VolumeIcon.icns in final DMG"
[ -s "$VERIFY_MOUNT/.DS_Store" ] || die "missing .DS_Store layout in final DMG"
[ -s "$VERIFY_MOUNT/.background/background.png" ] || die "missing .background/background.png in final DMG"
FINAL_PKG_SHA="$(shasum -a 256 "$VERIFY_MOUNT/Install Soh.pkg" | awk '{ print $1 }')"
[ "$FINAL_PKG_SHA" = "$ORIG_SHA" ] || die "final DMG Install Soh.pkg SHA-256 mismatch"
xattr -p com.apple.FinderInfo "$VERIFY_MOUNT/Install Soh.pkg" >/dev/null 2>&1 || die "missing custom icon FinderInfo on Install Soh.pkg"
xattr -p com.apple.FinderInfo "$VERIFY_MOUNT/README.txt" >/dev/null 2>&1 || die "missing custom icon FinderInfo on README.txt"
hdiutil detach "$VERIFY_MOUNT" >/dev/null
MOUNT_DIR=""

(cd "$PKG_DIR" && shasum -a 256 "$(basename "$FINAL_DMG")" >"$(basename "$FINAL_DMG").sha256")

echo
echo "built disk image: $FINAL_DMG"
echo "size:             $(wc -c <"$FINAL_DMG" | tr -d ' ') bytes"
echo "sha256:           $(cat "${FINAL_DMG}.sha256")"
echo "inner pkg sha256: $ORIG_SHA (exact match verified)"
if [ -z "$sign_app" ]; then
  echo "signing:          unsigned dmg (pass --sign-app for Developer ID signing)"
fi
