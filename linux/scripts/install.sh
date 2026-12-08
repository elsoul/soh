#!/usr/bin/env bash
# Installs ibus-engine-soh and its data files on Ubuntu / Linux.
#
# Usage:
#   sudo linux/scripts/install.sh            # recommended on Ubuntu 26.04 (GNOME/IBus)
#   linux/scripts/install.sh --user          # rootless install into ~/.local
#   linux/scripts/install.sh --allow-minimal # allow installing without system.sohdict
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="$ROOT/target/linux"
BIN_SRC="$STAGE/libexec/ibus-engine-soh"
DATA_SRC="$STAGE/share/soh"
XML_TMPL="$ROOT/linux/ibus/soh.xml.in"
ICON_SRC="$ROOT/assets/brand/logos/soh-symbol-ruby.svg"
VERSION="0.5.0"

mode="system"
allow_minimal=0
for arg in "$@"; do
  case "$arg" in
    --system) mode="system" ;;
    --user) mode="user" ;;
    --allow-minimal) allow_minimal=1 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ "$(uname -s)" != "Linux" ]; then
  echo "error: linux/scripts/install.sh must run on Linux." >&2
  exit 2
fi

if [ ! -x "$BIN_SRC" ]; then
  echo "error: $BIN_SRC not found. Run linux/scripts/build.sh first." >&2
  exit 2
fi

if [ "$allow_minimal" = 0 ] && [ ! -f "$DATA_SRC/system.sohdict" ]; then
  echo "error: $DATA_SRC/system.sohdict not found (build dictionary via scripts/build-dictionary.sh --fetch before linux/scripts/build.sh, or pass --allow-minimal)." >&2
  exit 2
fi

if [ "$mode" = "system" ]; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "error: --system install requires root (run with sudo, or pass --user)." >&2
    exit 1
  fi
  EXEC_DIR="/usr/local/libexec"
  BIN_DIR="/usr/local/bin"
  APP_DIR="/usr/local/share/applications"
  DATA_DIR="/usr/local/share/soh"
  COMP_DIR="/usr/share/ibus/component"
  ICON_DIR="/usr/local/share/icons/hicolor/scalable/apps"
else
  EXEC_DIR="${HOME}/.local/libexec"
  BIN_DIR="${HOME}/.local/bin"
  APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/soh"
  COMP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/ibus/component"
  ICON_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
fi

install -d -m 0755 "$EXEC_DIR" "$BIN_DIR" "$APP_DIR" "$DATA_DIR" "$COMP_DIR" "$ICON_DIR"
install -m 0755 "$BIN_SRC" "$EXEC_DIR/ibus-engine-soh"
install -m 0755 "$ROOT/linux/scripts/soh-setup.sh" "$BIN_DIR/soh-setup"
sed -e "s|/usr/bin/soh-setup|$BIN_DIR/soh-setup|g" \
    "$ROOT/linux/ibus/nl.elsoul.soh.setup.desktop" > "$APP_DIR/nl.elsoul.soh.setup.desktop"
chmod 0644 "$APP_DIR/nl.elsoul.soh.setup.desktop"
if [ -f "$ICON_SRC" ]; then
  install -m 0644 "$ICON_SRC" "$ICON_DIR/soh.svg"
fi

if [ -f "$DATA_SRC/system.sohdict" ]; then
  install -m 0644 "$DATA_SRC/system.sohdict" "$DATA_DIR/system.sohdict"
fi
if [ -f "$DATA_SRC/system.sohlm" ]; then
  install -m 0644 "$DATA_SRC/system.sohlm" "$DATA_DIR/system.sohlm"
fi
if [ -d "$DATA_SRC/notices" ]; then
  rm -rf "$DATA_DIR/notices"
  install -d -m 0755 "$DATA_DIR/notices"
  install -m 0644 "$DATA_SRC/notices/"* "$DATA_DIR/notices/"
fi

sed -e "s|@EXEC_PATH@|$EXEC_DIR/ibus-engine-soh|g" \
    -e "s|@VERSION@|$VERSION|g" \
    -e "s|@ICON_PATH@|$ICON_DIR/soh.svg|g" \
    "$XML_TMPL" > "$COMP_DIR/soh.xml"
chmod 0644 "$COMP_DIR/soh.xml"

if [ "$mode" = "user" ]; then
  ENV_DIR="${HOME}/.config/environment.d"
  install -d -m 0755 "$ENV_DIR"
  cat > "$ENV_DIR/60-soh-ibus.conf" <<EOF
IBUS_COMPONENT_PATH=/usr/share/ibus/component:${COMP_DIR}
EOF
  chmod 0644 "$ENV_DIR/60-soh-ibus.conf"
  echo "wrote: $ENV_DIR/60-soh-ibus.conf (log out and back in for GNOME/systemd to pick up IBUS_COMPONENT_PATH)"
fi

if command -v ibus >/dev/null 2>&1; then
  if [ "$mode" = "system" ]; then
    ibus write-cache --system >/dev/null 2>&1 || true
  else
    ibus write-cache >/dev/null 2>&1 || true
  fi
fi

cat <<EOF

Installed ibus-engine-soh ($mode mode):
  binary:    $EXEC_DIR/ibus-engine-soh
  data:      $DATA_DIR
  component: $COMP_DIR/soh.xml

Next steps on Ubuntu (run as your normal desktop user, NOT sudo):
  - One-click setup (GUI wizard or CLI):
      $BIN_DIR/soh-setup          # interactive GUI wizard
      $BIN_DIR/soh-setup --yes    # instant 1-command activation
EOF
