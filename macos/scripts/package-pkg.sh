#!/usr/bin/env bash
# Builds the production macOS release bundle (`Soh.app`) and packages it into a
# distributable macOS installer package (`target/packages/Soh-<version>-universal.pkg`).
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
#   --version <ver>        Release version string (default: 0.8.3)
#   --build-number <num>   Numeric CFBundleVersion (default: 83)
#   --skip-core            Reuse both target/<triple>/release/libsoh_ffi.a archives
#   --allow-minimal        Allow building without target/dict or target/lm (testing only)
#   --sign-app <identity>  Developer ID Application signing identity (default: ad-hoc `-`)
#   --sign-pkg <identity>  Developer ID Installer signing identity (default: unsigned)
#   -h, --help             Show this help
#
# Writes only under target/. Does not install onto the local machine.
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

version="$SOH_VERSION"
build_number="83"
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
FINAL_PKG="$PKG_DIR/Soh-${version}-universal.pkg"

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

# Some standalone Command Line Tools only ship arm64 Swift back-deployment libraries.
intel_min="${SOH_INTEL_MIN:-$SOH_DEPLOYMENT_TARGET}"
case "$intel_min" in
  "$SOH_DEPLOYMENT_TARGET"|14.0) ;;
  *) die "unsupported Intel deployment target: $intel_min" ;;
esac
echo "Minimum macOS: arm64 $SOH_DEPLOYMENT_TARGET, x86_64 $intel_min"
export MACOSX_DEPLOYMENT_TARGET="$SOH_DEPLOYMENT_TARGET"
mkdir -p "$REL_OUT"
core_lib="$REL_OUT/libsoh_ffi.a"
archives=()
for triple in aarch64-apple-darwin x86_64-apple-darwin; do
  if [ "$build_core" = 1 ]; then
    (cd "$SOH_ROOT" && cargo build --locked --release -p soh-ffi --target "$triple")
  fi
  archives+=("$SOH_ROOT/target/$triple/release/libsoh_ffi.a")
done
lipo -create "${archives[@]}" -output "$core_lib"

# Only shipped binaries need both slices. Artwork tools run on the build host.
compile_universal() {
  local output="$1" arch minimum
  shift
  for arch in arm64 x86_64; do
    minimum="$SOH_DEPLOYMENT_TARGET"
    if [ "$arch" = x86_64 ]; then minimum="$intel_min"; fi
    xcrun swiftc -sdk "$sdk" -target "$arch-apple-macosx$minimum" \
      -swift-version 6 -O "$@" -o "$output.$arch"
  done
  lipo -create "$output.arm64" "$output.x86_64" -output "$output"
  rm "$output.arm64" "$output.x86_64"
}

sdk="$(xcrun --sdk macosx --show-sdk-path)"
swift_flags=(-sdk "$sdk" -target "$SOH_SWIFT_TARGET" -swift-version 6)

contents="$REL_APP/Contents"
rm -rf "$REL_APP" "$PKG_WORK"
mkdir -p "$contents/MacOS" "$contents/Resources/en.lproj" "$contents/Resources/ja.lproj" \
  "$REL_OUT/tools" "$PKG_DIR" "$PKG_WORK/scripts" "$PKG_WORK/resources" "$PKG_WORK/payload/Library/Input Methods"

echo "== compile release host ($REL_APP_NAME $version, universal)"
compile_universal "$contents/MacOS/$REL_APP_NAME" \
  -module-name "$REL_APP_NAME" \
  -import-objc-header "$SOH_ROOT/include/soh_core.h" \
  "$SOH_MACOS_DIR"/SohDev/*.swift \
  "$core_lib" \
  -Xlinker -framework -Xlinker Accelerate \
  -Xlinker -dead_strip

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
compile_universal "$contents/Resources/sohimctl" "$SOH_MACOS_DIR/sohimctl/main.swift"

echo "== compile Soh Easy Setup Wizard (Contents/Helpers/Soh Setup.app)"
SETUP_APP="$contents/Helpers/Soh Setup.app"
SETUP_CONTENTS="$SETUP_APP/Contents"
mkdir -p "$SETUP_CONTENTS/MacOS" "$SETUP_CONTENTS/Resources/en.lproj" "$SETUP_CONTENTS/Resources/ja.lproj"
compile_universal "$SETUP_CONTENTS/MacOS/SohSetup" "$SOH_MACOS_DIR"/SohSetup/*.swift
cp "$contents/Resources/Soh.icns" "$SETUP_CONTENTS/Resources/Soh.icns"
printf 'APPL????' >"$SETUP_CONTENTS/PkgInfo"
cat >"$SETUP_CONTENTS/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>Soh Easy Setup</string>
  <key>CFBundleExecutable</key>
  <string>SohSetup</string>
  <key>CFBundleIconFile</key>
  <string>Soh</string>
  <key>CFBundleIdentifier</key>
  <string>${REL_BUNDLE_ID}.Setup</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Soh Setup</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${version}</string>
  <key>CFBundleVersion</key>
  <string>${build_number}</string>
  <key>LSMinimumSystemVersion</key>
  <string>${SOH_DEPLOYMENT_TARGET}</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF
cat >"$SETUP_CONTENTS/Resources/en.lproj/InfoPlist.strings" <<'EOF'
CFBundleName = "Soh Setup";
CFBundleDisplayName = "Soh Easy Setup";
EOF
cat >"$SETUP_CONTENTS/Resources/ja.lproj/InfoPlist.strings" <<'EOF'
CFBundleName = "Soh かんたん初期設定";
CFBundleDisplayName = "Soh かんたん初期設定";
EOF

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

for plist in "$contents/Info.plist" "$SETUP_CONTENTS/Info.plist"; do
  plutil -replace LSMinimumSystemVersionByArchitecture -json \
    "{\"arm64\":\"$SOH_DEPLOYMENT_TARGET\",\"x86_64\":\"$intel_min\"}" "$plist"
done

echo "== sign app bundle ($sign_app)"
if [ "$sign_app" = "-" ]; then
  codesign --force --sign - --identifier "${REL_BUNDLE_ID}.sohimctl" --timestamp=none "$contents/Resources/sohimctl"
  codesign --force --sign - --identifier "${REL_BUNDLE_ID}.Setup" --timestamp=none "$SETUP_APP"
  codesign --force --sign - --identifier "$REL_BUNDLE_ID" --timestamp=none "$REL_APP"
else
  codesign --force --options runtime --sign "$sign_app" --identifier "${REL_BUNDLE_ID}.sohimctl" --timestamp "$contents/Resources/sohimctl"
  codesign --force --options runtime --sign "$sign_app" --identifier "${REL_BUNDLE_ID}.Setup" --timestamp "$SETUP_APP"
  codesign --force --options runtime --sign "$sign_app" --identifier "$REL_BUNDLE_ID" --timestamp "$REL_APP"
fi
codesign --verify --deep --strict "$REL_APP"

echo "== static security & privacy checks on $REL_APP and Soh Setup.app"
plutil -lint "$contents/Info.plist"
plutil -lint "$contents/Resources/en.lproj/InfoPlist.strings"
plutil -lint "$contents/Resources/ja.lproj/InfoPlist.strings"
plutil -lint "$SETUP_CONTENTS/Info.plist"
plutil -lint "$SETUP_CONTENTS/Resources/en.lproj/InfoPlist.strings"
plutil -lint "$SETUP_CONTENTS/Resources/ja.lproj/InfoPlist.strings"
[ -s "$contents/Resources/Soh.icns" ] || die "missing Soh.icns"
for check_bin in "$contents/MacOS/$REL_APP_NAME" "$SETUP_CONTENTS/MacOS/SohSetup" "$contents/Resources/sohimctl"; do
  case "$(lipo -archs "$check_bin")" in
    "arm64 x86_64"|"x86_64 arm64") ;;
    *) die "expected arm64 and x86_64: $check_bin" ;;
  esac
  lipo -info "$check_bin"
  for arch in arm64 x86_64; do
    libs="$(otool -arch "$arch" -L "$check_bin" | tail -n +2 | awk '{ print $1 }')"
    bad_libs="$(echo "$libs" | grep -v -E '^(/usr/lib/|/System/Library/Frameworks/)' || true)"
    [ -z "$bad_libs" ] || die "unexpected non-system libraries in $check_bin: $bad_libs"
    net_libs="$(echo "$libs" | grep -i -E 'CFNetwork|Network\.framework|libnetwork|libcurl|WebKit|libresolv|MultipeerConnectivity' || true)"
    [ -z "$net_libs" ] || die "networking libraries linked in $check_bin: $net_libs"
    imports="$(nm -arch "$arch" -u "$check_bin" | awk '{ print $NF }')"
    net_syms="$(echo "$imports" | grep -E '^_(socket|connect|bind|listen|accept|send|sendto|sendmsg|recv|recvfrom|recvmsg|getaddrinfo|gethostbyname|getnameinfo|res_[a-z_0-9]+|nw_[a-z_0-9]+|CFSocket[A-Za-z]*|CFStream[A-Za-z]*|CFHost[A-Za-z]*|CFHTTP[A-Za-z]*|CFURLConnection[A-Za-z]*|curl_[a-z_]+)$|NSURLSession|NSURLConnection|NSStream|NSNetService|NWConnection|URLSession' || true)"
    [ -z "$net_syms" ] || die "networking symbols imported in $check_bin: $net_syms"
    cap_syms="$(echo "$imports" | grep -E 'CGWindowListCreateImage|CGDisplayCreateImage|CGDisplayStream|SCStream|SCShareableContent|SCScreenshot|AXUIElement|AXIsProcessTrusted|AXObserver|CGEventTap|CGEventPost|IOHIDManager|CGRequestScreenCaptureAccess|CGPreflightScreenCaptureAccess' || true)"
    [ -z "$cap_syms" ] || die "capture/Accessibility symbols imported in $check_bin: $cap_syms"
  done
done
"$SETUP_CONTENTS/MacOS/SohSetup" --test-ui-headless --bundle "$REL_APP" >/dev/null
echo "release bundle + Soh Setup.app security & UI checks: PASS (0 network symbols, 0 capture symbols)"

echo "== stage installer package"
ditto --norsrc "$REL_APP" "$PKG_WORK/payload/Library/Input Methods/$REL_APP_NAME.app"
xattr -cr "$PKG_WORK/payload"
codesign --verify --strict "$PKG_WORK/payload/Library/Input Methods/$REL_APP_NAME.app"

cat >"$PKG_WORK/scripts/preinstall" <<EOF
#!/bin/sh
set -eu
minimum=${SOH_DEPLOYMENT_TARGET%%.*}
intel_minimum=${intel_min%%.*}
EOF
cat >>"$PKG_WORK/scripts/preinstall" <<'EOF'
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != 1 ]; then
  minimum=$intel_minimum
fi
version="$(sw_vers -productVersion)"
if [ "${version%%.*}" -lt "$minimum" ]; then
  echo "Soh requires macOS $minimum or later on this Mac" >&2
  exit 1
fi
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
# Ask the active console user's Text Input Sources service to register & enable Soh.app,
# and automatically launch the Easy Setup Wizard on interactive GUI Installer runs.
CONSOLE_USER="$(stat -f%Su /dev/console 2>/dev/null || true)"
if [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ] && [ -x "$IMCTL" ]; then
  CONSOLE_UID="$(id -u "$CONSOLE_USER" 2>/dev/null || true)"
  if [ -n "$CONSOLE_UID" ]; then
    launchctl asuser "$CONSOLE_UID" "$IMCTL" register "$APP" >/dev/null 2>&1 || true
    launchctl asuser "$CONSOLE_UID" "$IMCTL" enable "com.elsoullabo.inputmethod.Soh" >/dev/null 2>&1 || true
    launchctl asuser "$CONSOLE_UID" "$IMCTL" enable "com.elsoullabo.inputmethod.Soh.Japanese" >/dev/null 2>&1 || true
    launchctl asuser "$CONSOLE_UID" "$IMCTL" enable "com.elsoullabo.inputmethod.Soh.Roman" >/dev/null 2>&1 || true
    # Relaunch Soh.app in the background so in-place upgrades reconnect IMKit
    # immediately after preinstall stopped the previous process.
    launchctl asuser "$CONSOLE_UID" /usr/bin/open -g "$APP" >/dev/null 2>&1 || true
    if [ "${COMMAND_LINE_INSTALL:-0}" != "1" ] && [ -d "$APP/Contents/Helpers/Soh Setup.app" ]; then
      launchctl asuser "$CONSOLE_UID" /usr/bin/open "$APP/Contents/Helpers/Soh Setup.app" >/dev/null 2>&1 || true
    fi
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

mkdir -p "$PKG_WORK/resources/en.lproj" "$PKG_WORK/resources/ja.lproj" "$PKG_WORK/art"
cp "$SOH_ROOT/LICENSE" "$PKG_WORK/resources/LICENSE.txt"
cp "$SOH_ROOT/LICENSE" "$PKG_WORK/resources/en.lproj/LICENSE.txt"
cp "$SOH_ROOT/LICENSE" "$PKG_WORK/resources/ja.lproj/LICENSE.txt"
[ -f "$SOH_ICON_PNG" ] || die "missing app icon source: $SOH_ICON_PNG"

# Render 144.0 DPI (2x Retina, 172x84 pt) Light & Dark bottom-left sidebar lockups
# via CoreGraphics so PNG DPI metadata from soh-icon-1024.png (25 DPI) can never
# blow up the background behind Installer.app's sidebar or header.
xcrun swiftc "${swift_flags[@]}" -O "$SOH_MACOS_DIR/tools/make-installer-art.swift" \
  -o "$REL_OUT/tools/make-installer-art"
"$REL_OUT/tools/make-installer-art" render "$SOH_ICON_PNG" "$version" "$PKG_WORK/art"
cp "$PKG_WORK/art/pkg-bg-light.png" "$PKG_WORK/resources/pkg-bg-light.png"
cp "$PKG_WORK/art/pkg-bg-dark.png" "$PKG_WORK/resources/pkg-bg-dark.png"

for bg_png in "$PKG_WORK/resources/pkg-bg-light.png" "$PKG_WORK/resources/pkg-bg-dark.png"; do
  bg_dpi="$(sips -g dpiWidth "$bg_png" | awk '/dpiWidth:/ { print $2 }')"
  [ "$bg_dpi" = "144.000" ] || die "expected 144.000 DPI on $bg_png, got $bg_dpi"
done

# Note: macOS Installer.app renders HTML via Cocoa NSAttributedString (not WKWebView):
#   - Never use <img> data URIs (NSAttributedString renders a broken `[ ? ]` attachment).
#   - Never hardcode CSS `color` or `background` (Dark Mode inverts text color only,
#     which turns light `code { background: ... }` blocks white-on-white unreadable).
SHARED_HTML_STYLE='body { font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Helvetica Neue", sans-serif; font-size: 13px; line-height: 1.62; margin: 4px 2px; }
h1 { font-size: 18px; font-weight: 700; margin: 0 0 4px 0; }
p { margin: 0 0 10px 0; }
ul, ol { margin: 6px 0 12px 0; padding-left: 20px; }
li { margin-bottom: 7px; }
code { font-family: Menlo, Monaco, monospace; font-size: 12px; font-weight: 600; }'

cat >"$PKG_WORK/resources/en.lproj/welcome.html" <<EOF
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><style>${SHARED_HTML_STYLE}</style></head>
<body>
<h1>Soh ${version} &mdash; Japanese input that reads intent.</h1>
<p>Local-first Japanese Input Method for macOS powered by a memory-safe Rust core and an on-device 100% Apache-2.0 language model (<strong>Soh-LM v5</strong>).</p>
<ul>
  <li><strong>100% On-Device Privacy:</strong> Zero network calls, zero telemetry, and no screen-capture or Accessibility permissions required.</li>
  <li><strong>Context-Aware &amp; Fast:</strong> Sub-millisecond keystroke response (&lt; 1 ms) and ~12&ndash;20 ms contextual conversion with pollution-free personal learning.</li>
  <li><strong>Install Location:</strong> <code>/Library/Input Methods/Soh.app</code></li>
  <li><strong>System Requirements:</strong> macOS ${SOH_DEPLOYMENT_TARGET} or later (Apple Silicon), macOS ${intel_min}+ (Intel)</li>
</ul>
</body></html>
EOF

cat >"$PKG_WORK/resources/ja.lproj/welcome.html" <<EOF
<!DOCTYPE html>
<html lang="ja">
<head><meta charset="utf-8"><style>${SHARED_HTML_STYLE}</style></head>
<body>
<h1>Soh ${version} &mdash; 意図を読む、日本語入力。</h1>
<p>メモリ安全な Rust 変換コアと 100% Apache-2.0 のオンデバイス言語モデル（<strong>Soh-LM v5</strong>）を搭載した、完全オフラインの macOS 用日本語入力メソッドです。</p>
<ul>
  <li><strong>完全オンデバイス（通信 0 バイト）：</strong>入力内容やテレメトリの外部送信は一切なく、画面収録・アクセシビリティ権限も不要です。</li>
  <li><strong>文脈を読む高速変換：</strong>毎打鍵 1 ms 未満・変換約 12〜20 ms で直前の文脈に沿った自然な候補を選び、誤学習で普段の変換を壊しません。</li>
  <li><strong>インストール先：</strong><code>/Library/Input Methods/Soh.app</code></li>
  <li><strong>動作環境：</strong>macOS ${SOH_DEPLOYMENT_TARGET} 以降（Apple Silicon）、macOS ${intel_min} 以降（Intel）</li>
</ul>
</body></html>
EOF
cp "$PKG_WORK/resources/en.lproj/welcome.html" "$PKG_WORK/resources/welcome.html"

cat >"$PKG_WORK/resources/en.lproj/conclusion.html" <<EOF
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><style>${SHARED_HTML_STYLE}</style></head>
<body>
<h1>Soh ${version} has been installed.</h1>
<p><strong>Soh Easy Setup</strong> has opened automatically to guide input-source activation in one click.</p>
<ol>
  <li>Follow the button in the <strong>Soh Easy Setup</strong> window (if macOS asks to confirm Input Sources, add <strong>Japanese &rarr; Soh</strong> and <strong>Soh 英数</strong> &mdash; the wizard detects it automatically and switches to Soh).</li>
  <li>Try typing right inside the wizard&rsquo;s test box, then click <strong>Done</strong>.</li>
</ol>
<p>You can reopen the wizard anytime at <code>/Library/Input Methods/Soh.app/Contents/Helpers/Soh Setup.app</code>. To uninstall, remove <code>/Library/Input Methods/Soh.app</code>.</p>
</body></html>
EOF

cat >"$PKG_WORK/resources/ja.lproj/conclusion.html" <<EOF
<!DOCTYPE html>
<html lang="ja">
<head><meta charset="utf-8"><style>${SHARED_HTML_STYLE}</style></head>
<body>
<h1>Soh ${version} のインストールが完了しました。</h1>
<p><strong>「Soh かんたん初期設定」ウィザード</strong>が自動で開きました。画面のボタンに沿って進めるだけで、すぐに入力を開始できます：</p>
<ol>
  <li>自動で開いた<strong>「Soh かんたん初期設定」</strong>のボタンを押します（macOS の入力ソース画面が開いた場合は<strong>「日本語」&rarr;「Soh」「Soh 英数」</strong>を追加すると、ウィザードが自動検知して Soh に切り替えます）。</li>
  <li>ウィザード内の試し打ち欄で変換を確認し、<strong>「完了」</strong>を押せば設定完了です。</li>
</ol>
<p>初期設定ウィザードは <code>/Library/Input Methods/Soh.app/Contents/Helpers/Soh Setup.app</code> からいつでも再起動できます。アンインストールする場合は <code>/Library/Input Methods/Soh.app</code> を削除してください。</p>
</body></html>
EOF
cp "$PKG_WORK/resources/en.lproj/conclusion.html" "$PKG_WORK/resources/conclusion.html"

cat >"$PKG_WORK/distribution.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>Soh ${version}</title>
  <organization>com.elsoullabo</organization>
  <domains enable_localSystem="true"/>
  <options customize="never" require-scripts="false" hostArchitectures="arm64,x86_64"/>
  <background file="pkg-bg-light.png" mime-type="image/png" alignment="bottomleft" scaling="none"/>
  <background-darkAqua file="pkg-bg-dark.png" mime-type="image/png" alignment="bottomleft" scaling="none"/>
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
[ -s "$VERIFY_DIR/full/Resources/pkg-bg-light.png" ] || die "missing pkg-bg-light.png in expanded package"
[ -s "$VERIFY_DIR/full/Resources/pkg-bg-dark.png" ] || die "missing pkg-bg-dark.png in expanded package"
[ -s "$VERIFY_DIR/full/Resources/en.lproj/welcome.html" ] || die "missing en.lproj/welcome.html in expanded package"
[ -s "$VERIFY_DIR/full/Resources/ja.lproj/welcome.html" ] || die "missing ja.lproj/welcome.html in expanded package"
for html_f in \
  "$VERIFY_DIR/full/Resources/en.lproj/welcome.html" \
  "$VERIFY_DIR/full/Resources/ja.lproj/welcome.html" \
  "$VERIFY_DIR/full/Resources/en.lproj/conclusion.html" \
  "$VERIFY_DIR/full/Resources/ja.lproj/conclusion.html"; do
  if grep -qiE '<img|background(-color)?:' "$html_f"; then
    die "installer HTML $html_f contains forbidden <img> or hardcoded CSS background (breaks Dark Mode / NSAttributedString)"
  fi
done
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
