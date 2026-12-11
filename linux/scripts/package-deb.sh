#!/usr/bin/env bash
# Packages the built Linux IBus engine (`target/linux/libexec/ibus-engine-soh`),
# system dictionary, 102.4 MB local LM, notices, and Hinomaru ruby icons into a
# Debian/Ubuntu binary package (`target/packages/soh-ibus_<version>_<arch>.deb`).
#
# Run `linux/scripts/build.sh` and `linux/scripts/check.sh` on Ubuntu first, then:
#   linux/scripts/package-deb.sh [--version 0.7.0] [--arch amd64]
#
# Use `--stage-only` to stage and validate the package tree, control metadata,
# icons, and legal files without invoking `dpkg-deb` (works on non-Linux hosts
# for packaging verification when `--allow-missing-binary` is also passed).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE_SRC="$ROOT/target/linux"
PKG_DIR="$ROOT/target/packages"
WORK="$STAGE_SRC/deb-work"
VERSION="0.7.0"
RELEASE_DATE="${SOH_RELEASE_DATE:-2026-12-11}"
ARCH=""
STAGE_ONLY=0
ALLOW_MISSING_BIN=0
ALLOW_MINIMAL=0

die() {
  echo "error: $*" >&2
  exit 1
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || die "--version requires a value"
      VERSION="$2"
      shift 2
      ;;
    --arch)
      [ "$#" -ge 2 ] || die "--arch requires a value (amd64 or arm64)"
      ARCH="$2"
      shift 2
      ;;
    --stage-only)
      STAGE_ONLY=1
      shift
      ;;
    --allow-missing-binary)
      ALLOW_MISSING_BIN=1
      shift
      ;;
    --allow-minimal)
      ALLOW_MINIMAL=1
      shift
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

if [ -z "$ARCH" ]; then
  if command -v dpkg >/dev/null 2>&1; then
    ARCH="$(dpkg --print-architecture)"
  else
    case "$(uname -m)" in
      x86_64|amd64) ARCH="amd64" ;;
      aarch64|arm64) ARCH="arm64" ;;
      *) die "cannot detect Debian architecture for $(uname -m); pass --arch" ;;
    esac
  fi
fi

BIN_SRC="$STAGE_SRC/libexec/ibus-engine-soh"
if [ -f "$ROOT/target/dict/system.sohdict" ]; then
  DICT_SRC="$ROOT/target/dict/system.sohdict"
  DICT_NOTICES="$ROOT/target/dict/notices"
else
  DICT_SRC="$STAGE_SRC/share/soh/system.sohdict"
  DICT_NOTICES="$STAGE_SRC/share/soh/notices"
fi
if [ -f "$ROOT/target/lm/system.sohlm" ]; then
  LM_SRC="$ROOT/target/lm/system.sohlm"
  LM_NOTICES="$ROOT/target/lm/notices"
else
  LM_SRC="$STAGE_SRC/share/soh/system.sohlm"
  LM_NOTICES="$STAGE_SRC/share/soh/notices"
fi

ICON_SVG="$ROOT/assets/brand/logos/soh-symbol-ruby.svg"
ICON_PNG="$ROOT/assets/brand/soh-icon-1024.png"

[ -f "$ICON_SVG" ] || die "missing $ICON_SVG"
[ -f "$ICON_PNG" ] || die "missing $ICON_PNG"

if [ "$ALLOW_MISSING_BIN" = 0 ] && [ ! -x "$BIN_SRC" ]; then
  die "missing $BIN_SRC (run linux/scripts/build.sh on Ubuntu first)"
fi

if [ "$ALLOW_MINIMAL" = 0 ]; then
  [ -f "$DICT_SRC" ] || die "missing system.sohdict (run scripts/build-dictionary.sh --fetch, or pass --allow-minimal)"
  [ -f "$LM_SRC" ] || die "missing system.sohlm (run scripts/build-lm.sh --fetch, or pass --allow-minimal)"
fi

if [ -f "$DICT_SRC" ]; then
  for req_notice in \
    mozc-LICENSE \
    mozc-src_data_dictionary_oss_README.txt \
    sudachi-LICENSE-2.0.txt \
    sudachi-LEGAL; do
    [ -f "$DICT_NOTICES/$req_notice" ] ||
      die "system.sohdict ($DICT_SRC) must be accompanied by $req_notice in $DICT_NOTICES"
  done
fi
if [ -f "$LM_SRC" ]; then
  if { [ -f "$LM_NOTICES/llm-jp-3-Apache-2.0-LICENSE" ] &&
       { [ -f "$LM_NOTICES/soh-lm-v5-NOTICE.txt" ] || [ -f "$LM_NOTICES/soh-lm-v4-NOTICE.txt" ] || [ -f "$LM_NOTICES/soh-lm-v2-NOTICE.txt" ]; }; } ||
     [ -f "$LM_NOTICES/rinna-LICENSE" ]; then
    :
  else
    die "system.sohlm ($LM_SRC) must be accompanied by recognized LM license notices in $LM_NOTICES (llm-jp-3-Apache-2.0-LICENSE + soh-lm-v{2,4,5}-NOTICE.txt or rinna-LICENSE)"
  fi
fi

PKG_NAME="soh-ibus"
PKG_ROOT="$WORK/${PKG_NAME}_${VERSION}_${ARCH}"
OUT_DEB="$PKG_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"

rm -rf "$PKG_ROOT"
mkdir -p \
  "$PKG_ROOT/DEBIAN" \
  "$PKG_ROOT/usr/bin" \
  "$PKG_ROOT/usr/libexec" \
  "$PKG_ROOT/usr/share/applications" \
  "$PKG_ROOT/usr/share/ibus/component" \
  "$PKG_ROOT/usr/share/metainfo" \
  "$PKG_ROOT/usr/share/soh/notices" \
  "$PKG_ROOT/usr/share/icons/hicolor/scalable/apps" \
  "$PKG_ROOT/usr/share/icons/hicolor/128x128/apps" \
  "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps" \
  "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps" \
  "$PKG_ROOT/usr/share/doc/${PKG_NAME}" \
  "$PKG_DIR"

if [ -x "$BIN_SRC" ]; then
  install -m 0755 "$BIN_SRC" "$PKG_ROOT/usr/libexec/ibus-engine-soh"
fi
install -m 0755 "$ROOT/linux/scripts/soh-setup.sh" "$PKG_ROOT/usr/bin/soh-setup"
install -m 0644 "$ROOT/linux/ibus/nl.elsoul.soh.setup.desktop" "$PKG_ROOT/usr/share/applications/nl.elsoul.soh.setup.desktop"

sed -e "s|@EXEC_PATH@|/usr/libexec/ibus-engine-soh|g" \
    -e "s|@VERSION@|$VERSION|g" \
    -e "s|@ICON_PATH@|/usr/share/icons/hicolor/scalable/apps/soh.svg|g" \
    "$ROOT/linux/ibus/soh.xml.in" > "$PKG_ROOT/usr/share/ibus/component/soh.xml"
chmod 0644 "$PKG_ROOT/usr/share/ibus/component/soh.xml"

sed -e "s|@VERSION@|$VERSION|g" \
    -e "s|@RELEASE_DATE@|$RELEASE_DATE|g" \
    "$ROOT/linux/ibus/nl.elsoul.soh.ibus.metainfo.xml.in" \
    > "$PKG_ROOT/usr/share/metainfo/nl.elsoul.soh.ibus.metainfo.xml"
chmod 0644 "$PKG_ROOT/usr/share/metainfo/nl.elsoul.soh.ibus.metainfo.xml"

if [ -f "$DICT_SRC" ]; then
  install -m 0644 "$DICT_SRC" "$PKG_ROOT/usr/share/soh/system.sohdict"
  if [ -d "$DICT_NOTICES" ]; then
    install -m 0644 "$DICT_NOTICES/"* "$PKG_ROOT/usr/share/soh/notices/"
  fi
fi

if [ -f "$LM_SRC" ]; then
  install -m 0644 "$LM_SRC" "$PKG_ROOT/usr/share/soh/system.sohlm"
  if [ -d "$LM_NOTICES" ]; then
    install -m 0644 "$LM_NOTICES/"* "$PKG_ROOT/usr/share/soh/notices/"
  fi
fi

# Install Hinomaru ruby vector and hicolor PNG icons.
install -m 0644 "$ICON_SVG" "$PKG_ROOT/usr/share/icons/hicolor/scalable/apps/soh.svg"
resize_png() {
  local sz="$1" dst="$2"
  if command -v python3 >/dev/null 2>&1 && python3 -c "import PIL" >/dev/null 2>&1; then
    python3 -c 'import sys; from PIL import Image; sz = int(sys.argv[1]); im = Image.open(sys.argv[2]); im.resize((sz, sz), Image.Resampling.LANCZOS).save(sys.argv[3])' "$sz" "$ICON_PNG" "$dst"
  elif command -v sips >/dev/null 2>&1; then
    sips -z "$sz" "$sz" "$ICON_PNG" --out "$dst" >/dev/null
  elif command -v convert >/dev/null 2>&1; then
    convert "$ICON_PNG" -resize "${sz}x${sz}" "$dst"
  else
    cp "$ICON_PNG" "$dst"
  fi
  chmod 0644 "$dst"
}
resize_png 128 "$PKG_ROOT/usr/share/icons/hicolor/128x128/apps/soh.png"
resize_png 256 "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps/soh.png"
resize_png 512 "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps/soh.png"

# Install Apache-2.0 copyright & 4-way third-party notices.
cat > "$PKG_ROOT/usr/share/doc/${PKG_NAME}/copyright" <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: Soh
Upstream-Contact: ELSOUL LABO B.V. <https://soh.elsoul.nl>
Source: https://github.com/elsoul/soh

Files: *
Copyright: 2026 ELSOUL LABO B.V.
License: Apache-2.0
 On Debian/Ubuntu systems, the complete text of the Apache License, Version 2.0
 can be found in "/usr/share/common-licenses/Apache-2.0" and in
 "/usr/share/doc/soh-ibus/LICENSE".

Files: usr/share/soh/system.sohdict
License: BSD-3-Clause and Apache-2.0 and others
 Compiled from Mozc OSS dictionary data (BSD-3-Clause / IPAdic / Okinawa PD /
 Unicode CLDR) and SudachiDict 20261015 supplementary vocabulary (Apache-2.0 /
 UniDic BSD-3-Clause). See /usr/share/soh/notices/mozc-LICENSE,
 /usr/share/soh/notices/sudachi-LICENSE-2.0.txt,
 /usr/share/soh/notices/sudachi-LEGAL, and
 /usr/share/doc/soh-ibus/THIRD_PARTY_NOTICES.md.

Files: usr/share/soh/system.sohlm
License: Apache-2.0 (Soh-LM v5 / Soh-LM v4 / Soh-LM v2) or Apache-2.0 and MIT (Soh-LM v1 / baseline rinna)
 Compiled local LM weights:
  - Default (v0.7.0): Soh-LM v5 (or Soh-LM v4 / Soh-LM v2; 102.4 MB Q8_0 .sohlm v2,
    100% Apache-2.0 initialized from llm-jp/llm-jp-3-150m).
    See /usr/share/soh/notices/llm-jp-3-Apache-2.0-LICENSE and
    /usr/share/soh/notices/soh-lm-v5-NOTICE.txt (or soh-lm-v{4,2}-NOTICE.txt).
  - Optional (--v1 / --baseline-rinna): Soh-LM v1 (39.2 MB Apache-2.0 +
    rinna/japanese-gpt2-xsmall MIT) or baseline rinna MIT.
    See /usr/share/soh/notices/rinna-LICENSE and
    /usr/share/soh/notices/soh-lm-v1-NOTICE.txt when bundled.
 See also /usr/share/doc/soh-ibus/THIRD_PARTY_NOTICES.md.
EOF
chmod 0644 "$PKG_ROOT/usr/share/doc/${PKG_NAME}/copyright"
install -m 0644 "$ROOT/LICENSE" "$PKG_ROOT/usr/share/doc/${PKG_NAME}/LICENSE"
install -m 0644 "$ROOT/NOTICE" "$PKG_ROOT/usr/share/doc/${PKG_NAME}/NOTICE"
install -m 0644 "$ROOT/THIRD_PARTY_NOTICES.md" "$PKG_ROOT/usr/share/doc/${PKG_NAME}/THIRD_PARTY_NOTICES.md"

INSTALLED_SIZE_KB="$(du -sk "$PKG_ROOT/usr" | awk '{print $1}')"

DEB_DEPENDS="ibus (>= 1.5), libglib2.0-0t64 | libglib2.0-0, libibus-1.0-5"
if [ -x "$BIN_SRC" ] && command -v ldd >/dev/null 2>&1; then
  if ldd "$BIN_SRC" 2>/dev/null | grep -q 'libopenblas'; then
    DEB_DEPENDS="${DEB_DEPENDS}, libopenblas0 | libopenblas0-pthread | libopenblas0-openmp"
  fi
fi

cat > "$PKG_ROOT/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_SIZE_KB}
Maintainer: ELSOUL LABO B.V. <labo@elsoul.nl>
Homepage: https://soh.elsoul.nl
Depends: ${DEB_DEPENDS}
Recommends: zenity, python3
Description: Japanese input that reads intent (on-device Rust IME + 102 MB LM)
 Soh (ソウ) is a 100% on-device, zero-network Japanese input method for Ubuntu /
 IBus powered by a memory-safe Rust conversion core and a 102.4 MB Apache-2.0
 quantized language model (Soh-LM v5) that scores reading-exact candidates
 conditioned on your preceding paragraph context with pollution-free personal
 learning.
 .
 One-Click Easy Setup after installation:
  - Open "Soh Easy Setup" (Soh かんたん初期設定) from Applications and click Yes,
    OR run "soh-setup --yes" as your normal user to add and activate Soh automatically.
 .
 Publisher: ELSOUL LABO B.V. (https://soh.elsoul.nl)
 License: Apache-2.0 (code, Soh-LM v5 weights & SudachiDict); BSD-3-Clause (Mozc & UniDic dictionary data).
EOF
chmod 0644 "$PKG_ROOT/DEBIAN/control"

cat > "$PKG_ROOT/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
touch /usr/share/ibus/component /usr/share/ibus/component/soh.xml 2>/dev/null || true
if command -v ibus >/dev/null 2>&1; then
  ibus write-cache --system >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
if [ "$1" = "configure" ]; then
  if [ -n "${2:-}" ]; then
    echo "soh-ibus: upgraded from $2. To activate the updated engine in your desktop session, open 'Soh Easy Setup' or run as your normal user:"
  else
    echo "soh-ibus: installed. To enable & activate Soh in one step, open 'Soh Easy Setup' (Soh かんたん初期設定) from Applications or run as your normal user:"
  fi
  echo "  soh-setup --yes"
  if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ]; then
    USER_HOME="$(getent passwd "$SUDO_USER" 2>/dev/null | cut -d: -f6 || true)"
    if [ -n "$USER_HOME" ] && [ -f "$USER_HOME/.local/share/ibus/component/soh.xml" ]; then
      echo "soh-ibus: note: detected manual user component $USER_HOME/.local/share/ibus/component/soh.xml"
      echo "  remove it (and ~/.config/environment.d/60-soh-ibus.conf) so IBus uses /usr/libexec/ibus-engine-soh from this package."
    fi
  fi
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postinst"

cat > "$PKG_ROOT/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if command -v ibus >/dev/null 2>&1; then
  ibus write-cache --system >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postrm"

if command -v xmllint >/dev/null 2>&1; then
  xmllint --noout "$PKG_ROOT/usr/share/ibus/component/soh.xml"
  xmllint --noout "$PKG_ROOT/usr/share/metainfo/nl.elsoul.soh.ibus.metainfo.xml"
fi
if command -v appstreamcli >/dev/null 2>&1; then
  appstreamcli validate --no-net "$PKG_ROOT/usr/share/metainfo/nl.elsoul.soh.ibus.metainfo.xml"
fi
if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "$PKG_ROOT/usr/share/applications/nl.elsoul.soh.setup.desktop"
fi

echo "staged deb tree: $PKG_ROOT (Installed-Size: ${INSTALLED_SIZE_KB} KB)"

if [ "$STAGE_ONLY" = 1 ]; then
  echo "stage-only mode complete (dpkg-deb skipped)"
  exit 0
fi

command -v dpkg-deb >/dev/null 2>&1 ||
  die "dpkg-deb not found (run on Ubuntu/Debian, or pass --stage-only to verify staging)"

rm -f "$OUT_DEB" "${OUT_DEB}.sha256"
dpkg-deb --root-owner-group --build "$PKG_ROOT" "$OUT_DEB"
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$PKG_DIR" && sha256sum "$(basename "$OUT_DEB")" >"$(basename "$OUT_DEB").sha256")
else
  (cd "$PKG_DIR" && shasum -a 256 "$(basename "$OUT_DEB")" >"$(basename "$OUT_DEB").sha256")
fi

echo
echo "built package: $OUT_DEB"
echo "size:          $(wc -c <"$OUT_DEB" | tr -d ' ') bytes"
echo "sha256:        $(cat "${OUT_DEB}.sha256")"
