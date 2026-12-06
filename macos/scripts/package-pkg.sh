#!/usr/bin/env bash
# Builds the production macOS release bundle (`Soh.app`) and packages it into a
# distributable macOS installer package (`target/packages/Soh-<version>-arm64.pkg`).
#
# Installs to `/Library/Input Methods/Soh.app` with:
#   - Release-optimized Swift host (`-O`) + statically linked Rust core
#   - Hinomaru ruby app icon (`Soh.icns` generated from assets/brand/soh-icon-1024.png)
#   - Bundled system dictionary (`system.sohdict`) + 102.4 MB local LM (`system.sohlm`)
#     when present in target/dict/ and target/lm/, strictly accompanied by notices
#   - Apache-2.0 LICENSE, NOTICE, and THIRD_PARTY_NOTICES.md
#   - Static security/privacy verification (zero networking, zero screen capture)
#
# Usage:
#   macos/scripts/package-pkg.sh [options]
#
# Options:
#   --version <ver>        Release version string (default: 0.3.4)
#   --build-number <num>   Numeric CFBundleVersion (default: 34)
#   --skip-core            Reuse target/release/libsoh_ffi.a
#   --allow-minimal        Allow building without target/dict or target/lm (testing only)
#   --sign-app <identity>  Developer ID Application signing identity (default: ad-hoc `-`)
#   --sign-pkg <identity>  Developer ID Installer signing identity (default: unsigned)
#   -h, --help             Show this help
#
# Writes only under target/. Does not install onto the local machine.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

version="$SOH_VERSION"
build_number="34"
build_core=1
allow_minimal=0
sign_app="-"
sign_pkg=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || die "--version requires a value"
      version="$2"
      shift 2
      ;;
    --build-number)
      [ "$#" -ge 2 ] || die "--build-number requires a value"
      build_number="$2"
      shift 2
      ;;
    --skip-core)
      build_core=0
      shift
      ;;
    --allow-minimal)
      allow_minimal=1
      shift
      ;;
    --sign-app)
      [ "$#" -ge 2 ] || die "--sign-app requires an identity"
      sign_app="$2"
      shift 2
      ;;
    --sign-pkg)
      [ "$#" -ge 2 ] || die "--sign-pkg requires an identity"
      sign_pkg="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

require_arm64

REL_APP_NAME="Soh"
REL_BUNDLE_ID="com.elsoullabo.inputmethod.Soh"
REL_OUT="$SOH_ROOT/target/macos-release"
REL_APP="$REL_OUT/$REL_APP_NAME.app"
PKG_DIR="$SOH_ROOT/target/packages"
PKG_WORK="$REL_OUT/pkg-work"
COMPONENT_PKG="$PKG_WORK/Soh-component.pkg"
FINAL_PKG="$PKG_DIR/Soh-${version}-arm64.pkg"

if [ "$allow_minimal" = 0 ]; then
  [ -f "$SOH_DICT_SOURCE" ] || die "missing $SOH_DICT_SOURCE (run scripts/build-dictionary.sh --fetch, or pass --allow-minimal)"
  [ -f "$SOH_LM_SOURCE" ] || die "missing $SOH_LM_SOURCE (run scripts/build-lm.sh --fetch, or pass --allow-minimal)"
fi

if [ -f "$SOH_DICT_SOURCE" ] && [ -z "$(notice_files "$SOH_DICT_NOTICES")" ]; then
  die "system dictionary $SOH_DICT_SOURCE has no notices in $SOH_DICT_NOTICES"
fi
if [ -f "$SOH_LM_SOURCE" ] && [ -z "$(notice_files "$SOH_LM_NOTICES")" ]; then
  die "language model $SOH_LM_SOURCE has no notices in $SOH_LM_NOTICES"
fi

core_lib="$(prepare_core_lib "$build_core")"

sdk="$(xcrun --sdk macosx --show-sdk-path)"
swift_flags=(-sdk "$sdk" -target "$SOH_SWIFT_TARGET" -swift-version 6)

contents="$REL_APP/Contents"
rm -rf "$REL_APP" "$PKG_WORK"
mkdir -p "$contents/MacOS" "$contents/Resources/en.lproj" "$contents/Resources/ja.lproj" \
  "$REL_OUT/tools" "$PKG_DIR" "$PKG_WORK/scripts" "$PKG_WORK/resources" "$PKG_WORK/payload/Library/Input Methods"

echo "== compile release host ($REL_APP_NAME $version, $SOH_SWIFT_TARGET)"
xcrun swiftc "${swift_flags[@]}" -O \
  -module-name "$REL_APP_NAME" \
  -import-objc-header "$SOH_ROOT/include/soh_core.h" \
  "$SOH_MACOS_DIR"/SohDev/*.swift \
  "$core_lib" \
  -Xlinker -framework -Xlinker Accelerate \
  -Xlinker -dead_strip \
  -o "$contents/MacOS/$REL_APP_NAME"

echo "== compile release resources & Hinomaru ruby app icon"
resources="$SOH_MACOS_DIR/SohDev/Resources"
cp "$resources/Info.plist" "$contents/Info.plist"
plutil -replace CFBundleExecutable -string "$REL_APP_NAME" "$contents/Info.plist"
plutil -replace CFBundleIdentifier -string "$REL_BUNDLE_ID" "$contents/Info.plist"
plutil -replace CFBundleName -string "Soh" "$contents/Info.plist"
plutil -replace CFBundleDisplayName -string "Soh" "$contents/Info.plist"
plutil -replace CFBundleShortVersionString -string "$version" "$contents/Info.plist"
plutil -replace CFBundleVersion -string "$build_number" "$contents/Info.plist"
plutil -replace CFBundleIconFile -string "Soh" "$contents/Info.plist"
plutil -replace LSMinimumSystemVersion -string "$SOH_DEPLOYMENT_TARGET" "$contents/Info.plist"
plutil -replace InputMethodConnectionName -string "${REL_BUNDLE_ID}_Connection" "$contents/Info.plist"
plutil -replace TISInputSourceID -string "$REL_BUNDLE_ID" "$contents/Info.plist"
plutil -replace tsInputMethodIconFileKey -string "SohIcon.pdf" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Japanese.TISInputSourceID' -string "${REL_BUNDLE_ID}.Japanese" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Japanese.tsInputModeMenuIconFileKey' -string "SohIcon.pdf" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Japanese.tsInputModeAlternateMenuIconFileKey' -string "SohIcon.pdf" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Japanese.tsInputModePaletteIconFileKey' -string "SohIcon.pdf" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Roman.TISInputSourceID' -string "${REL_BUNDLE_ID}.Roman" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Roman.tsInputModeMenuIconFileKey' -string "SohIconRoman.pdf" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Roman.tsInputModeAlternateMenuIconFileKey' -string "SohIconRoman.pdf" "$contents/Info.plist"
plutil -replace 'ComponentInputModeDict.tsInputModeListKey.com\.apple\.inputmethod\.Roman.tsInputModePaletteIconFileKey' -string "SohIconRoman.pdf" "$contents/Info.plist"
printf 'APPL????' >"$contents/PkgInfo"

cat >"$contents/Resources/en.lproj/InfoPlist.strings" <<EOF
CFBundleName = "Soh";
CFBundleDisplayName = "Soh";
"com.apple.inputmethod.Japanese" = "Soh";
"${REL_BUNDLE_ID}.Japanese" = "Soh";
"com.apple.inputmethod.Roman" = "Soh \U82f1\U6570";
"${REL_BUNDLE_ID}.Roman" = "Soh \U82f1\U6570";
EOF
cp "$contents/Resources/en.lproj/InfoPlist.strings" "$contents/Resources/ja.lproj/InfoPlist.strings"

xcrun swiftc "${swift_flags[@]}" -O "$SOH_MACOS_DIR/tools/make-icon.swift" \
  -o "$REL_OUT/tools/make-icon"
"$REL_OUT/tools/make-icon" "$contents/Resources/SohIcon.pdf"
"$REL_OUT/tools/make-icon" "$contents/Resources/SohIconRoman.pdf" A
build_app_icns "$contents/Resources/Soh.icns"

# Include helper CLI inside the bundle for clean postinstall registration.
xcrun swiftc "${swift_flags[@]}" -O "$SOH_MACOS_DIR/sohimctl/main.swift" \
  -o "$contents/Resources/sohimctl"

notices="$contents/Resources/$SOH_NOTICES_NAME"
expected_notice_dirs=()
copy_notices() {
  local src_dir="$1" name
  mkdir -p "$notices"
  while IFS= read -r name; do
    if [ -f "$notices/$name" ] && ! cmp -s "$src_dir/$name" "$notices/$name"; then
      die "notice filename collision with different content: $name ($src_dir)"
    fi
    cp "$src_dir/$name" "$notices/$name"
  done < <(notice_files "$src_dir")
  expected_notice_dirs+=("$src_dir")
}

if [ -f "$SOH_DICT_SOURCE" ]; then
  cp "$SOH_DICT_SOURCE" "$contents/Resources/$SOH_DICT_NAME"
  copy_notices "$SOH_DICT_NOTICES"
  echo "bundled dictionary: $(wc -c <"$contents/Resources/$SOH_DICT_NAME" | tr -d ' ') bytes"
fi
if [ -f "$SOH_LM_SOURCE" ]; then
  cp "$SOH_LM_SOURCE" "$contents/Resources/$SOH_LM_NAME"
  copy_notices "$SOH_LM_NOTICES"
  echo "bundled local LM:   $(wc -c <"$contents/Resources/$SOH_LM_NAME" | tr -d ' ') bytes"
fi
if [ "${#expected_notice_dirs[@]}" -gt 0 ]; then
  [ "$(notice_listing "$notices")" = "$(notice_union_listing "${expected_notice_dirs[@]}")" ] ||
    die "bundled notices mismatch"
fi

# Bundle project license & notices in Resources/legal/.
mkdir -p "$contents/Resources/legal"
cp "$SOH_ROOT/LICENSE" "$contents/Resources/legal/LICENSE"
cp "$SOH_ROOT/NOTICE" "$contents/Resources/legal/NOTICE"
cp "$SOH_ROOT/THIRD_PARTY_NOTICES.md" "$contents/Resources/legal/THIRD_PARTY_NOTICES.md"

# Strip removable xattrs (such as quarantine) before signing. Note: on macOS 27+,
# SIP-managed com.apple.provenance cannot be removed by xattr -cr and causes
# pkgbuild to store 0-byte AppleDouble BOM entries that macOS Installer merges
# cleanly without writing ._* sidecars; we verify zero extracted ._* files below.
xattr -cr "$REL_APP"

echo "== sign app bundle ($sign_app)"
if [ "$sign_app" = "-" ]; then
  codesign --force --sign - --identifier "${REL_BUNDLE_ID}.sohimctl" --timestamp=none "$contents/Resources/sohimctl"
  codesign --force --sign - --identifier "$REL_BUNDLE_ID" --timestamp=none "$REL_APP"
else
  codesign --force --options runtime --sign "$sign_app" --identifier "${REL_BUNDLE_ID}.sohimctl" --timestamp "$contents/Resources/sohimctl"
  codesign --force --options runtime --sign "$sign_app" --identifier "$REL_BUNDLE_ID" --timestamp "$REL_APP"
fi
codesign --verify --deep --strict "$REL_APP"

echo "== static security & privacy checks on $REL_APP"
plutil -lint "$contents/Info.plist"
plutil -lint "$contents/Resources/en.lproj/InfoPlist.strings"
plutil -lint "$contents/Resources/ja.lproj/InfoPlist.strings"
[ -s "$contents/Resources/Soh.icns" ] || die "missing Soh.icns"
[ "$(lipo -archs "$contents/MacOS/$REL_APP_NAME")" = "arm64" ] || die "expected arm64-only executable"
libs="$(otool -L "$contents/MacOS/$REL_APP_NAME" | tail -n +2 | awk '{ print $1 }')"
bad_libs="$(echo "$libs" | grep -v -E '^(/usr/lib/|/System/Library/Frameworks/)' || true)"
[ -z "$bad_libs" ] || die "unexpected non-system libraries: $bad_libs"
net_libs="$(echo "$libs" | grep -i -E 'CFNetwork|Network\.framework|libnetwork|libcurl|WebKit|libresolv|MultipeerConnectivity' || true)"
[ -z "$net_libs" ] || die "networking libraries linked: $net_libs"
imports="$(nm -u "$contents/MacOS/$REL_APP_NAME" | awk '{ print $NF }')"
net_syms="$(echo "$imports" | grep -E '^_(socket|connect|bind|listen|accept|send|sendto|sendmsg|recv|recvfrom|recvmsg|getaddrinfo|gethostbyname|getnameinfo|res_[a-z_0-9]+|nw_[a-z_0-9]+|CFSocket[A-Za-z]*|CFStream[A-Za-z]*|CFHost[A-Za-z]*|CFHTTP[A-Za-z]*|CFURLConnection[A-Za-z]*|curl_[a-z_]+)$|NSURLSession|NSURLConnection|NSStream|NSNetService|NWConnection|URLSession' || true)"
[ -z "$net_syms" ] || die "networking symbols imported: $net_syms"
cap_syms="$(echo "$imports" | grep -E 'CGWindowListCreateImage|CGDisplayCreateImage|CGDisplayStream|SCStream|SCShareableContent|SCScreenshot|AXUIElement|AXIsProcessTrusted|AXObserver|CGEventTap|CGEventPost|IOHIDManager|CGRequestScreenCaptureAccess|CGPreflightScreenCaptureAccess' || true)"
[ -z "$cap_syms" ] || die "capture/Accessibility symbols imported: $cap_syms"
echo "release bundle security checks: PASS (0 network symbols, 0 capture symbols)"

echo "== stage installer package"
ditto --norsrc "$REL_APP" "$PKG_WORK/payload/Library/Input Methods/$REL_APP_NAME.app"
xattr -cr "$PKG_WORK/payload"
codesign --verify --strict "$PKG_WORK/payload/Library/Input Methods/$REL_APP_NAME.app"

cat >"$PKG_WORK/scripts/preinstall" <<'EOF'
#!/bin/sh
set -eu
# Stop any running Soh input method process and wait briefly for its
# synchronous SIGTERM personal-learning flush before replacing the bundle.
pkill -x Soh 2>/dev/null || true
i=0
while [ "$i" -lt 20 ] && pgrep -x Soh >/dev/null 2>&1; do
  sleep 0.1
  i=$((i + 1))
done
exit 0
EOF
chmod 0755 "$PKG_WORK/scripts/preinstall"

cat >"$PKG_WORK/scripts/postinstall" <<'EOF'
#!/bin/sh
set -eu
APP="/Library/Input Methods/Soh.app"
IMCTL="$APP/Contents/Resources/sohimctl"
# Register with LaunchServices so macOS discovers the input method promptly.
LSREG="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [ -x "$LSREG" ]; then
  "$LSREG" -f "$APP" >/dev/null 2>&1 || true
fi
# Ask the active console user's Text Input Sources service to register Soh.app.
CONSOLE_USER="$(stat -f%Su /dev/console 2>/dev/null || true)"
if [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ] && [ -x "$IMCTL" ]; then
  CONSOLE_UID="$(id -u "$CONSOLE_USER" 2>/dev/null || true)"
  if [ -n "$CONSOLE_UID" ]; then
    launchctl asuser "$CONSOLE_UID" "$IMCTL" register "$APP" >/dev/null 2>&1 || true
    # Relaunch Soh.app in the background so in-place upgrades reconnect IMKit
    # immediately after preinstall stopped the previous process.
    launchctl asuser "$CONSOLE_UID" /usr/bin/open -g "$APP" >/dev/null 2>&1 || true
  fi
fi
exit 0
EOF
chmod 0755 "$PKG_WORK/scripts/postinstall"

# Disable bundle relocation so Soh.app always lands in /Library/Input Methods/.
pkgbuild --analyze --root "$PKG_WORK/payload" "$PKG_WORK/components.plist" >/dev/null
plutil -replace 0.BundleIsRelocatable -bool false "$PKG_WORK/components.plist"

pkgbuild \
  --root "$PKG_WORK/payload" \
  --component-plist "$PKG_WORK/components.plist" \
  --scripts "$PKG_WORK/scripts" \
  --identifier "$REL_BUNDLE_ID" \
  --version "$version" \
  --install-location "/" \
  "$COMPONENT_PKG"

cp "$SOH_ROOT/LICENSE" "$PKG_WORK/resources/LICENSE.txt"
[ -f "$SOH_ICON_PNG" ] || die "missing app icon source: $SOH_ICON_PNG"
# Keep 96x96 icon outside resources/ and inline as a data URI into welcome/conclusion HTML,
# because productbuild --resources only archives files referenced directly in distribution.xml.
sips -z 96 96 "$SOH_ICON_PNG" --out "$PKG_WORK/soh-icon-96.png" >/dev/null
ICON_96_B64="$(base64 <"$PKG_WORK/soh-icon-96.png" | tr -d '\r\n')"
[ -n "$ICON_96_B64" ] || die "failed to encode soh-icon-96.png"
sips -z 180 180 "$SOH_ICON_PNG" --out "$PKG_WORK/resources/soh-installer-bg.png" >/dev/null

cat >"$PKG_WORK/resources/welcome.html" <<EOF
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><style>
body { font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif; font-size: 13px; line-height: 1.55; color: #1d1d20; }
.hero { display: flex; align-items: center; gap: 14px; margin-bottom: 12px; }
.hero img { width: 56px; height: 56px; border-radius: 13px; }
h1 { font-size: 18px; margin: 0 0 3px 0; }
.sub { color: #555; margin: 0; }
code { background: #f1f1f3; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
</style></head>
<body>
<div class="hero">
  <img src="data:image/png;base64,${ICON_96_B64}" alt="Soh icon"/>
  <div>
    <h1>Soh ${version}</h1>
    <p class="sub">意図を読む、日本語入力。 / Japanese input that reads intent.</p>
  </div>
</div>
<p>Local-first Japanese IME powered by Rust and an on-device language model.</p>
<ul>
  <li><strong>100% On-Device:</strong> Zero network calls, zero telemetry, zero screen capture.</li>
  <li><strong>Install Location:</strong> <code>/Library/Input Methods/Soh.app</code></li>
  <li><strong>System Requirements:</strong> macOS ${SOH_DEPLOYMENT_TARGET}+ (Apple Silicon arm64)</li>
</ul>
</body></html>
EOF

cat >"$PKG_WORK/resources/conclusion.html" <<EOF
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><style>
body { font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif; font-size: 13px; line-height: 1.55; color: #1d1d20; }
.hero { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
.hero img { width: 44px; height: 44px; border-radius: 10px; }
h1 { font-size: 17px; margin: 0; }
ol { padding-left: 20px; }
li { margin-bottom: 6px; }
code { background: #f1f1f3; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
</style></head>
<body>
<div class="hero">
  <img src="data:image/png;base64,${ICON_96_B64}" alt="Soh icon"/>
  <h1>Soh has been installed. / インストールが完了しました。</h1>
</div>
<p>Enable Soh in macOS System Settings (システム設定 &gt; キーボード &gt; 入力ソース):</p>
<ol>
  <li>Open <strong>System Settings &rarr; Keyboard &rarr; Text Input &rarr; Input Sources &rarr; Edit… &rarr; +</strong>.</li>
  <li>Select <strong>Japanese (日本語)</strong> and add both <strong>Soh</strong> and <strong>Soh 英数</strong>.</li>
  <li>If Soh does not appear immediately, log out and log back in once so macOS refreshes Input Method registration.</li>
</ol>
<p>Uninstall anytime by removing <code>/Library/Input Methods/Soh.app</code>.</p>
</body></html>
EOF

cat >"$PKG_WORK/distribution.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>Soh ${version}</title>
  <organization>com.elsoullabo</organization>
  <domains enable_localSystem="true"/>
  <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
  <background file="soh-installer-bg.png" mime-type="image/png" alignment="bottomleft" scaling="none"/>
  <background-darkAqua file="soh-installer-bg.png" mime-type="image/png" alignment="bottomleft" scaling="none"/>
  <welcome file="welcome.html" mime-type="text/html"/>
  <license file="LICENSE.txt" mime-type="text/plain"/>
  <conclusion file="conclusion.html" mime-type="text/html"/>
  <choices-outline>
    <line choice="default">
      <line choice="com.elsoullabo.inputmethod.Soh"/>
    </line>
  </choices-outline>
  <choice id="default"/>
  <choice id="com.elsoullabo.inputmethod.Soh" visible="false">
    <pkg-ref id="com.elsoullabo.inputmethod.Soh"/>
  </choice>
  <pkg-ref id="com.elsoullabo.inputmethod.Soh" version="${version}" onConclusion="none">Soh-component.pkg</pkg-ref>
</installer-gui-script>
EOF

rm -f "$FINAL_PKG" "${FINAL_PKG}.sha256"
productbuild_args=(
  --distribution "$PKG_WORK/distribution.xml"
  --package-path "$PKG_WORK"
  --resources "$PKG_WORK/resources"
)
if [ -n "$sign_pkg" ]; then
  productbuild_args+=(--sign "$sign_pkg" --timestamp)
fi
productbuild "${productbuild_args[@]}" "$FINAL_PKG"

echo "== verify extracted package payload & signature"
VERIFY_DIR="$(mktemp -d "${TMPDIR:-/tmp}/soh-pkg-verify.XXXXXX")"
trap 'rm -rf "${VERIFY_DIR:-}"' EXIT
pkgutil --expand-full "$FINAL_PKG" "$VERIFY_DIR/full"
[ -s "$VERIFY_DIR/full/Resources/soh-installer-bg.png" ] || die "missing soh-installer-bg.png in expanded package"
grep -q 'data:image/png;base64,' "$VERIFY_DIR/full/Resources/welcome.html" || die "welcome.html missing inline Soh icon data URI"
grep -q 'data:image/png;base64,' "$VERIFY_DIR/full/Resources/conclusion.html" || die "conclusion.html missing inline Soh icon data URI"
stray_sidecars="$(find "$VERIFY_DIR/full/Soh-component.pkg/Payload" -name '._*' || true)"
if [ -n "$stray_sidecars" ]; then
  die "extracted package payload contains AppleDouble sidecar files: $stray_sidecars"
fi
codesign --verify --deep --strict "$VERIFY_DIR/full/Soh-component.pkg/Payload/Library/Input Methods/$REL_APP_NAME.app"
rm -rf "$VERIFY_DIR"
VERIFY_DIR=""
echo "extracted payload verification: PASS (0 ._* sidecars, inline icons + bg verified, deep strict codesign OK)"

(cd "$PKG_DIR" && shasum -a 256 "$(basename "$FINAL_PKG")" >"$(basename "$FINAL_PKG").sha256")

echo
echo "built package: $FINAL_PKG"
echo "size:          $(wc -c <"$FINAL_PKG" | tr -d ' ') bytes"
echo "sha256:        $(cat "${FINAL_PKG}.sha256")"
if [ -z "$sign_pkg" ]; then
  echo "signing:       unsigned pkg / ad-hoc app signature (pass --sign-app and --sign-pkg for Developer ID signing)"
fi
