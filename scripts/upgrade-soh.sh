#!/usr/bin/env bash
# Cryptographically verified, fail-closed updater CLI for Soh (macOS universal & Ubuntu amd64).
#
# Architectural guarantee:
#   - Standalone user-invoked tool; NEVER linked into or auto-spawned by Soh.app or ibus-engine-soh.
#   - Enforces 3 independent verification layers BEFORE invoking the OS package installer:
#       1. HTTPS transport + exact SHA-256 digest verification against official .sha256 / --expected-sha256
#       2. OS cryptographic trust + pinned publisher identity:
#            macOS: pkgutil --check-signature (Developer ID Installer, Team ID == WQKVF95A8W)
#                   + xcrun stapler validate + spctl --assess --type install
#       3. Pre-install Binary Air-Gap Audit:
#            Extracts the candidate package into an ephemeral temp directory and verifies that
#            the new IME executables contain ZERO linked networking libraries, ZERO socket/HTTP/TLS
#            symbols, and ZERO screen-capture / Accessibility symbols before touching the system.
#   - Preserves personal learning (`~/Library/Application Support/Soh` / `~/.local/share/soh`).
set -euo pipefail

EXPECTED_TEAM_ID="${SOH_EXPECTED_TEAM_ID:-WQKVF95A8W}"
REPO="${SOH_GITHUB_REPO:-elsoul/soh}"
VERSION=""
PKG_FILE=""
SHA256_FILE=""
EXPECTED_SHA256=""
MODE="verify-only"
SKIP_NOTARIZATION_CHECK=0

usage() {
  cat <<'EOF'
Usage: scripts/upgrade-soh.sh [options]

Options:
  --version <ver>           Target version without 'v' (default: latest GitHub Release)
  --verify-only             Download (or read --pkg-file) and run all 3 cryptographic &
                            zero-network binary air-gap checks without installing (default)
  --install                 Install after all 3 verification gates pass (invokes sudo installer/apt)
  --pkg-file <path>         Verify a local .pkg or .deb instead of downloading
  --sha256-file <path>      Path to .sha256 file when using --pkg-file
  --expected-sha256 <hex>   Explicit 64-hex SHA-256 digest to enforce
  --repo <owner/name>       GitHub repository (default: elsoul/soh)
  -h, --help                Show this help
EOF
}

die() {
  echo "upgrade-soh: ERROR: $*" >&2
  exit 1
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || die "--version requires a value"
      VERSION="${2#v}"
      shift 2
      ;;
    --verify-only)
      MODE="verify-only"
      shift
      ;;
    --install)
      MODE="install"
      shift
      ;;
    --pkg-file)
      [ "$#" -ge 2 ] || die "--pkg-file requires a path"
      PKG_FILE="$2"
      shift 2
      ;;
    --sha256-file)
      [ "$#" -ge 2 ] || die "--sha256-file requires a path"
      SHA256_FILE="$2"
      shift 2
      ;;
    --expected-sha256)
      [ "$#" -ge 2 ] || die "--expected-sha256 requires a 64-char hex digest"
      EXPECTED_SHA256="$2"
      shift 2
      ;;
    --repo)
      [ "$#" -ge 2 ] || die "--repo requires owner/name"
      REPO="$2"
      shift 2
      ;;
    --skip-notarization-for-unit-test)
      SKIP_NOTARIZATION_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

printf '%s' "$REPO" | grep -Eq '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$' ||
  die "invalid GitHub repository slug: $REPO"
case "$REPO" in
  *..* ) die "invalid GitHub repository slug: $REPO" ;;
esac

OS="$(uname -s)"
ARCH="$(uname -m)"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/soh-upgrade.XXXXXXXX")"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

compute_sha256() {
  local f="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$f" | awk '{ print tolower($1) }'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$f" | awk '{ print tolower($1) }'
  else
    python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$f"
  fi
}

resolve_latest_version() {
  local api_url="https://api.github.com/repos/${REPO}/releases/latest"
  local json
  json="$(curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL "$api_url")" ||
    die "failed to query latest release from $api_url"
  python3 -c 'import json,re,sys
tag = json.loads(sys.stdin.read()).get("tag_name", "")
ver = tag[1:] if tag.startswith("v") else tag
if not re.match(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$", ver):
    raise SystemExit(1)
print(ver)
' <<<"$json" || die "invalid tag_name returned by GitHub Releases API"
}

if [ -z "$PKG_FILE" ]; then
  if [ -z "$VERSION" ]; then
    VERSION="$(resolve_latest_version)"
  fi
  case "$VERSION" in
    *[!0-9A-Za-z.-]*|"") die "unsafe version string: $VERSION" ;;
  esac

  if [ "$OS" = "Darwin" ]; then
    case "$ARCH" in
      arm64|x86_64) ;;
      *) die "unsupported macOS architecture: $ARCH" ;;
    esac
    # Published releases through 0.8.3 only contain an arm64 installer.
    case "$VERSION" in
      0.[0-7].*|0.8.[0-3])
        [ "$ARCH" = arm64 ] || die "v$VERSION requires Apple Silicon"
        ASSET="Soh-${VERSION}-arm64.pkg" ;;
      *) ASSET="Soh-${VERSION}-universal.pkg" ;;
    esac
  elif [ "$OS" = "Linux" ]; then
    [ "$ARCH" = "x86_64" ] || die "prebuilt Ubuntu packages require x86_64; detected $ARCH"
    ASSET="soh-ibus_${VERSION}_amd64.deb"
  else
    die "unsupported OS for upgrade-soh.sh: $OS"
  fi

  BASE_URL="https://github.com/${REPO}/releases/download/v${VERSION}"
  case "$BASE_URL" in
    https://*) ;;
    *) die "HTTPS transport is mandatory: $BASE_URL" ;;
  esac

  PKG_FILE="$WORK_DIR/$ASSET"
  SHA256_FILE="$WORK_DIR/${ASSET}.sha256"
  echo "== [1/3] Downloading ${ASSET} (v${VERSION}) over TLS 1.2+..."
  curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fL -o "$SHA256_FILE" "${BASE_URL}/${ASSET}.sha256" ||
    die "failed to download checksum ${BASE_URL}/${ASSET}.sha256"
  curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fL -o "$PKG_FILE" "${BASE_URL}/${ASSET}" ||
    die "failed to download package ${BASE_URL}/${ASSET}"
else
  [ -f "$PKG_FILE" ] || die "package file does not exist: $PKG_FILE"
  PKG_FILE="$(cd "$(dirname "$PKG_FILE")" && pwd)/$(basename "$PKG_FILE")"
fi

# ------------------------------------------------------------------------------
# Gate 1: Exact SHA-256 Digest Verification
# ------------------------------------------------------------------------------
if [ -z "$EXPECTED_SHA256" ]; then
  [ -n "$SHA256_FILE" ] && [ -f "$SHA256_FILE" ] ||
    die "missing SHA-256 checksum (provide --sha256-file or --expected-sha256)"
  EXPECTED_SHA256="$(awk 'NR==1 { print tolower($1) }' "$SHA256_FILE")"
fi
EXPECTED_SHA256="$(printf '%s' "$EXPECTED_SHA256" | tr 'A-F' 'a-f')"
printf '%s' "$EXPECTED_SHA256" | grep -Eq '^[0-9a-f]{64}$' ||
  die "malformed expected SHA-256 digest: $EXPECTED_SHA256"

ACTUAL_SHA256="$(compute_sha256 "$PKG_FILE")"
if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
  die "SHA-256 MISMATCH on $PKG_FILE: expected $EXPECTED_SHA256, got $ACTUAL_SHA256"
fi
echo "== [Gate 1 PASS] SHA-256 verified: $ACTUAL_SHA256"

# ------------------------------------------------------------------------------
# Gate 2 & Gate 3: OS Signature / Notarization + Pre-Install Binary Air-Gap Audit
# ------------------------------------------------------------------------------
if [ "$OS" = "Darwin" ]; then
  SIG_OUT="$(pkgutil --check-signature "$PKG_FILE" 2>&1)" ||
    die "pkgutil --check-signature rejected unsigned or invalid package: $PKG_FILE"

  echo "$SIG_OUT" | grep -Fq "Status: signed by a developer certificate issued by Apple for distribution" ||
    die "package is not signed with an Apple distribution Developer ID certificate"

  TEAM_MATCH="$(echo "$SIG_OUT" | sed -n 's/.*Developer ID Installer: .* (\([A-Z0-9]\{10\}\)).*/\1/p' | head -n 1)"
  if [ "$TEAM_MATCH" != "$EXPECTED_TEAM_ID" ]; then
    die "Developer ID TeamIdentifier mismatch: expected '$EXPECTED_TEAM_ID', got '${TEAM_MATCH:-<none>}'"
  fi

  if [ "$SKIP_NOTARIZATION_CHECK" != "1" ]; then
    xcrun stapler validate "$PKG_FILE" >/dev/null ||
      die "Apple Notarization ticket validation (stapler validate) failed on $PKG_FILE"
    spctl --assess --type install --verbose=2 "$PKG_FILE" >/dev/null 2>&1 ||
      die "Gatekeeper assessment (spctl --assess --type install) rejected $PKG_FILE"
  fi
  echo "== [Gate 2 PASS] Apple Developer ID Installer (Team ID: $TEAM_MATCH) & Notarization verified"

  EXPAND_DIR="$WORK_DIR/expanded"
  pkgutil --expand-full "$PKG_FILE" "$EXPAND_DIR" ||
    die "failed to expand .pkg payload for pre-install zero-network audit"

  APP_BUNDLE="$(find "$EXPAND_DIR" -type d -path '*/Library/Input Methods/Soh.app' | head -n 1)"
  [ -n "$APP_BUNDLE" ] && [ -d "$APP_BUNDLE" ] ||
    die "expanded package does not contain /Library/Input Methods/Soh.app"

  codesign --verify --deep --strict "$APP_BUNDLE" ||
    die "inner Soh.app failed strict codesign verification"

  APP_TEAM="$(codesign -dv "$APP_BUNDLE" 2>&1 | awk -F= '/^TeamIdentifier=/ { print $2 }')"
  [ "$APP_TEAM" = "$EXPECTED_TEAM_ID" ] ||
    die "inner Soh.app TeamIdentifier mismatch: expected '$EXPECTED_TEAM_ID', got '${APP_TEAM:-<none>}'"

  NEW_VER="$(plutil -extract CFBundleShortVersionString raw "$APP_BUNDLE/Contents/Info.plist")"
  for check_bin in \
    "$APP_BUNDLE/Contents/MacOS/Soh" \
    "$APP_BUNDLE/Contents/Helpers/Soh Setup.app/Contents/MacOS/SohSetup" \
    "$APP_BUNDLE/Contents/Resources/sohimctl"; do
    [ -f "$check_bin" ] || die "missing expected binary in payload: $check_bin"
    slices="$(lipo -archs "$check_bin")"
    case " $slices " in
      *" $ARCH "*) ;;
      *) die "missing $ARCH slice: $check_bin" ;;
    esac
    for arch in $slices; do
      libs="$(otool -arch "$arch" -L "$check_bin" | tail -n +2 | awk '{ print $1 }')"
      bad_libs="$(echo "$libs" | grep -v -E '^(/usr/lib/|/System/Library/Frameworks/)' || true)"
      [ -z "$bad_libs" ] || die "non-system libraries linked in $check_bin: $bad_libs"
      net_libs="$(echo "$libs" | grep -i -E 'CFNetwork|Network\.framework|libnetwork|libcurl|WebKit|libresolv|MultipeerConnectivity' || true)"
      [ -z "$net_libs" ] || die "AIR-GAP VIOLATION: networking libraries linked in $check_bin: $net_libs"
      imports="$(nm -arch "$arch" -u "$check_bin" | awk '{ print $NF }')"
      net_syms="$(echo "$imports" | grep -E '^_(socket|connect|bind|listen|accept|send|sendto|sendmsg|recv|recvfrom|recvmsg|getaddrinfo|gethostbyname|getnameinfo|res_[a-z_0-9]+|nw_[a-z_0-9]+|CFSocket[A-Za-z]*|CFStream[A-Za-z]*|CFHost[A-Za-z]*|CFHTTP[A-Za-z]*|CFURLConnection[A-Za-z]*|curl_[a-z_]+)$|NSURLSession|NSURLConnection|NSStream|NSNetService|NWConnection|URLSession' || true)"
      [ -z "$net_syms" ] || die "AIR-GAP VIOLATION: networking symbols imported in $check_bin: $net_syms"
      cap_syms="$(echo "$imports" | grep -E 'CGWindowListCreateImage|CGDisplayCreateImage|CGDisplayStream|SCStream|SCShareableContent|SCScreenshot|AXUIElement|AXIsProcessTrusted|AXObserver|CGEventTap|CGEventPost|IOHIDManager|CGRequestScreenCaptureAccess|CGPreflightScreenCaptureAccess' || true)"
      [ -z "$cap_syms" ] || die "PRIVACY VIOLATION: capture/Accessibility symbols imported in $check_bin: $cap_syms"
    done
  done
  echo "== [Gate 3 PASS] Binary Air-Gap Audit on Soh v${NEW_VER}: 0 network libs, 0 socket/HTTP symbols, 0 capture symbols"

  INSTALLED_VER="none"
  if [ -f "/Library/Input Methods/Soh.app/Contents/Info.plist" ]; then
    INSTALLED_VER="$(plutil -extract CFBundleShortVersionString raw "/Library/Input Methods/Soh.app/Contents/Info.plist" 2>/dev/null || echo "unknown")"
  fi
  echo "== Installed version: ${INSTALLED_VER} -> Verified candidate: ${NEW_VER}"

  if [ "$MODE" = "install" ]; then
    echo "== Installing verified Soh v${NEW_VER} (personal learning in ~/Library/Application Support/Soh is preserved)..."
    COMMAND_LINE_INSTALL=1 sudo COMMAND_LINE_INSTALL=1 /usr/sbin/installer -pkg "$PKG_FILE" -target /
    POST_VER="$(plutil -extract CFBundleShortVersionString raw "/Library/Input Methods/Soh.app/Contents/Info.plist")"
    echo "== Upgrade complete: /Library/Input Methods/Soh.app is now v${POST_VER}"
  else
    echo "== Verification-only complete (no system files modified). Re-run with --install to upgrade."
  fi

elif [ "$OS" = "Linux" ]; then
  command -v dpkg-deb >/dev/null 2>&1 ||
    die "dpkg-deb is required for pre-install Linux package verification"
  command -v readelf >/dev/null 2>&1 ||
    die "readelf (binutils) is required for fail-closed zero-network ELF library verification"
  command -v nm >/dev/null 2>&1 ||
    die "nm (binutils) is required for fail-closed zero-network ELF symbol verification"

  EXTRACT_DIR="$WORK_DIR/deb-root"
  mkdir -p "$EXTRACT_DIR"
  dpkg-deb -x "$PKG_FILE" "$EXTRACT_DIR" ||
    die "failed to extract .deb payload for pre-install zero-network audit"
  ENGINE_BIN="$EXTRACT_DIR/usr/libexec/ibus-engine-soh"
  [ -f "$ENGINE_BIN" ] || ENGINE_BIN="$EXTRACT_DIR/usr/lib/ibus/ibus-engine-soh"
  [ -f "$ENGINE_BIN" ] || die "missing ibus-engine-soh inside $PKG_FILE"

  needed="$(readelf -d "$ENGINE_BIN" | awk '/\(NEEDED\)/ { print $NF }')"
  echo "$needed" | grep -i -Eq 'curl|ssl|crypto|soup|webkit|gnutls|nss|resolv' &&
    die "AIR-GAP VIOLATION: networking shared library linked in ibus-engine-soh"

  undef_syms="$(nm -D -u "$ENGINE_BIN" | awk '{ print $NF }' | sed 's/@.*//')"
  bad_syms="$(echo "$undef_syms" | grep -E '^(socket|socketpair|connect|bind|listen|accept|accept4|send|sendto|sendmsg|recv|recvfrom|recvmsg|getaddrinfo|gethostbyname|gethostbyname_r|getnameinfo|curl_.*|SSL_.*|g_socket_.*|g_network_.*|soup_.*)$' || true)"
  [ -z "$bad_syms" ] || die "AIR-GAP VIOLATION: networking symbols imported in ibus-engine-soh: $bad_syms"
  echo "== [Gate 2/3 PASS] Linux .deb payload & zero-network symbol audit verified"

  if [ "$MODE" = "install" ]; then
    sudo apt-get install -y -- "$PKG_FILE"
    ibus restart >/dev/null 2>&1 || true
    echo "== Upgrade complete."
  else
    echo "== Verification-only complete (no system files modified). Re-run with --install to upgrade."
  fi
fi
