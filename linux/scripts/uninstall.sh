#!/usr/bin/env bash
# Removes installed ibus-engine-soh binary, component XML, and shared data.
# Preserves user personal learning (~/.local/share/soh/learning.sohlearn)
# unless --purge-learning is passed explicitly.
#
# Usage:
#   sudo linux/scripts/uninstall.sh [--system]
#   linux/scripts/uninstall.sh --user [--purge-learning]
set -euo pipefail

mode="system"
purge_learning=0
for arg in "$@"; do
  case "$arg" in
    --system) mode="system" ;;
    --user) mode="user" ;;
    --purge-learning) purge_learning=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [ "$mode" = "system" ]; then
  if [ "$(id -u)" -ne 0 ]; then
    echo "error: --system uninstall requires root (run with sudo, or pass --user)." >&2
    exit 1
  fi
  rm -f /usr/local/libexec/ibus-engine-soh \
        /usr/local/bin/soh-setup \
        /usr/local/share/applications/nl.elsoul.soh.setup.desktop \
        /usr/share/ibus/component/soh.xml \
        /usr/local/share/icons/hicolor/scalable/apps/soh.svg
  rm -rf /usr/local/share/soh
  if command -v ibus >/dev/null 2>&1; then
    ibus write-cache --system >/dev/null 2>&1 || true
  fi
  echo "removed system ibus-engine-soh installation"
else
  DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/soh"
  COMP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/ibus/component"
  rm -f "${HOME}/.local/libexec/ibus-engine-soh" \
        "${HOME}/.local/bin/soh-setup" \
        "${XDG_DATA_HOME:-$HOME/.local/share}/applications/nl.elsoul.soh.setup.desktop" \
        "$COMP_DIR/soh.xml" \
        "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps/soh.svg" \
        "${HOME}/.config/environment.d/60-soh-ibus.conf" \
        "$DATA_DIR/system.sohdict" \
        "$DATA_DIR/system.sohlm"
  rm -rf "$DATA_DIR/notices"
  if [ "$purge_learning" = 1 ]; then
    rm -f "$DATA_DIR/learning.sohlearn"
    echo "purged personal learning file: $DATA_DIR/learning.sohlearn"
  else
    echo "preserved personal learning file (if any): $DATA_DIR/learning.sohlearn"
  fi
  if command -v ibus >/dev/null 2>&1; then
    ibus write-cache >/dev/null 2>&1 || true
  fi
  echo "removed user ibus-engine-soh installation"
fi
