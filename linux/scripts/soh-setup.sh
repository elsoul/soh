#!/usr/bin/env bash
# Soh Easy Setup Wizard & 1-Click Activation Helper for Ubuntu / Linux (IBus + GNOME).
#
# Supports:
#   soh-setup              Interactive GUI wizard (Zenity on GNOME/Ubuntu, terminal fallback)
#   soh-setup --yes        Non-interactive 1-command activation (for CLI & AI agents)
#   soh-setup --status     Check IBus & GNOME Input Sources status (exit 0 when enabled)
#   soh-setup --dry-run    Print actions without changing user settings
#
# Zero network calls, zero telemetry, zero user text logging.
set -euo pipefail

ORIG_ARGS=("$@")
MODE="interactive"
DRY_RUN=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --yes|-y|--auto)
      MODE="yes"
      shift
      ;;
    --status)
      MODE="status"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
usage: soh-setup [--yes | --status | --dry-run]
  (no flags)   Launch the interactive Soh Easy Setup Wizard (GUI on Ubuntu Desktop).
  --yes, -y    Enable and select Soh immediately without interactive prompts.
  --status     Print current IBus & GNOME input-source registration status.
  --dry-run    Show what changes would be performed without modifying settings.
EOF
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ] && [ "$DRY_RUN" = 0 ]; then
  echo "soh-setup: re-running as desktop user '$SUDO_USER' so user session settings take effect..."
  SUDO_UID="$(id -u "$SUDO_USER")"
  USER_BUS="/run/user/${SUDO_UID}/bus"
  FWD_ENV=()
  [ -S "$USER_BUS" ] && FWD_ENV+=("DBUS_SESSION_BUS_ADDRESS=unix:path=${USER_BUS}")
  for v in DISPLAY WAYLAND_DISPLAY XAUTHORITY LANG LC_MESSAGES SOH_SETUP_LANG; do
    val="${!v:-}"
    [ -n "$val" ] && FWD_ENV+=("${v}=${val}")
  done
  if [ "${#FWD_ENV[@]}" -gt 0 ]; then
    exec sudo -u "$SUDO_USER" env "${FWD_ENV[@]}" "$0" "${ORIG_ARGS[@]}"
  else
    exec sudo -u "$SUDO_USER" "$0" "${ORIG_ARGS[@]}"
  fi
fi

IS_JA=0
case "${SOH_SETUP_LANG:-${LC_MESSAGES:-${LANG:-}}}" in
  ja*|JA*) IS_JA=1 ;;
esac

has_gui() {
  { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; } && command -v zenity >/dev/null 2>&1
}

gnome_has_soh() {
  command -v gsettings >/dev/null 2>&1 || return 1
  local raw
  raw="$(gsettings get org.gnome.desktop.input-sources sources 2>/dev/null || true)"
  case "$raw" in
    *"('ibus', 'soh')"*|*'("ibus", "soh")'*) return 0 ;;
    *) return 1 ;;
  esac
}

ibus_has_soh() {
  command -v ibus >/dev/null 2>&1 || return 1
  ibus list-engine 2>/dev/null | grep -q -E '(^|[[:space:]])soh([[:space:]]|-|$)'
}

print_status() {
  local comp="missing"
  for p in /usr/share/ibus/component/soh.xml /usr/local/share/ibus/component/soh.xml "${HOME:-}/.local/share/ibus/component/soh.xml"; do
    if [ -f "$p" ]; then
      comp="$p"
      break
    fi
  done
  local ibus_reg="false"
  ibus_has_soh && ibus_reg="true"
  local gnome_enabled="false"
  gnome_has_soh && gnome_enabled="true"
  echo "component=$comp"
  echo "ibus_registered=$ibus_reg"
  echo "gnome_input_source_enabled=$gnome_enabled"
  if [ "$gnome_enabled" = "true" ] || [ "$ibus_reg" = "true" ]; then
    return 0
  fi
  return 1
}

if [ "$MODE" = "status" ]; then
  print_status
  exit $?
fi

run_cmd() {
  if [ "$DRY_RUN" = 1 ]; then
    printf 'dry-run:'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

activate_soh() {
  # 1. Clean up stale manual ~/.local component ONLY if system /usr/libexec/ibus-engine-soh
  #    exists and the user XML points to a missing binary.
  local user_xml="${HOME:-}/.local/share/ibus/component/soh.xml"
  if [ -x /usr/libexec/ibus-engine-soh ] && [ -f "$user_xml" ]; then
    local user_exec
    user_exec="$(sed -n 's|.*<exec>\(.*\)</exec>.*|\1|p' "$user_xml" | head -n 1 || true)"
    if [ -n "$user_exec" ] && [ ! -x "$user_exec" ]; then
      run_cmd rm -f "$user_xml"
    fi
  fi

  # 2. Select IBus as the user's input method framework when im-config is present.
  if command -v im-config >/dev/null 2>&1; then
    run_cmd im-config -n ibus >/dev/null 2>&1 || true
  fi

  # 3. Refresh user IBus cache and restart/start IBus daemon in desktop sessions.
  if command -v ibus >/dev/null 2>&1; then
    run_cmd ibus write-cache >/dev/null 2>&1 || true
    if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
      if pgrep -u "$(id -u)" -x ibus-daemon >/dev/null 2>&1; then
        run_cmd ibus restart >/dev/null 2>&1 || true
      elif command -v ibus-daemon >/dev/null 2>&1; then
        run_cmd ibus-daemon -drx >/dev/null 2>&1 || true
      fi
      [ "$DRY_RUN" = 1 ] || sleep 0.4
    fi
  fi

  # 4. Append ('ibus', 'soh') to GNOME org.gnome.desktop.input-sources safely via python3,
  #    preserving JIS ('jp') / international keyboard layouts when `sources` starts empty.
  if command -v gsettings >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    local current_sources mru_sources updated_sources
    current_sources="$(gsettings get org.gnome.desktop.input-sources sources 2>/dev/null || true)"
    mru_sources="$(gsettings get org.gnome.desktop.input-sources mru-sources 2>/dev/null || true)"
    if [ -n "$current_sources" ]; then
      updated_sources="$(python3 - "$current_sources" "$mru_sources" <<'PY'
import ast, os, sys

def parse_pairs(raw: str):
    raw = raw.strip()
    if raw.startswith("@a(ss)"):
        raw = raw[len("@a(ss)"):].strip()
    if not raw:
        return []
    try:
        parsed = ast.literal_eval(raw)
    except Exception:
        return []
    if not isinstance(parsed, (list, tuple)):
        return []
    out = []
    for entry in parsed:
        if (
            isinstance(entry, (list, tuple))
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], str)
        ):
            out.append((entry[0], entry[1]))
    return out

def detect_default_xkb():
    kb_path = "/etc/default/keyboard"
    layout = ""
    variant = ""
    if os.path.isfile(kb_path):
        try:
            with open(kb_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("XKBLAYOUT="):
                        layout = line.split("=", 1)[1].strip().strip('"').strip("'").split(",")[0].strip()
                    elif line.startswith("XKBVARIANT="):
                        variant = line.split("=", 1)[1].strip().strip('"').strip("'").split(",")[0].strip()
        except Exception:
            pass
    if layout:
        return ("xkb", f"{layout}+{variant}" if variant else layout)
    return ("xkb", "us")

items = parse_pairs(sys.argv[1])
if not items:
    mru = [p for p in parse_pairs(sys.argv[2]) if p[0] == "xkb"]
    items = [mru[0]] if mru else [detect_default_xkb()]
target = ("ibus", "soh")
if target not in items:
    items.append(target)
print("[" + ", ".join(f"({k!r}, {v!r})" for k, v in items) + "]")
PY
)"
      if [ -n "$updated_sources" ]; then
        run_cmd gsettings set org.gnome.desktop.input-sources sources "$updated_sources" || true
      fi
    fi
  fi

  # 5. Switch active IBus engine to Soh immediately when a session daemon is reachable.
  if command -v ibus >/dev/null 2>&1 && { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; }; then
    run_cmd ibus engine soh >/dev/null 2>&1 || true
  fi
}

if [ "$MODE" = "yes" ] || [ "$DRY_RUN" = 1 ]; then
  activate_soh
  if [ "$IS_JA" = 1 ]; then
    echo "✓ Soh の初期設定が完了しました（Super + Space で切り替え可能）。"
  else
    echo "✓ Soh setup complete (switch anytime with Super + Space)."
  fi
  exit 0
fi

# Interactive Wizard (GUI via Zenity on Ubuntu Desktop, or clean terminal prompt)
if has_gui; then
  if [ "$IS_JA" = 1 ]; then
    zenity --question \
      --title="Soh かんたん初期設定" \
      --window-icon="soh" \
      --width=460 \
      --ok-label="はい、Soh を有効にする" \
      --cancel-label="キャンセル" \
      --text="<b>Soh（ソウ）— 意図を読む、日本語入力。</b>\n\n完全オンデバイス（外部通信 0 バイト・102.4 MB Soh-LM v5）の日本語入力を、Ubuntu の入力ソースへ自動で追加して今すぐ使えるようにしますか？" || exit 0
  else
    zenity --question \
      --title="Soh Easy Setup" \
      --window-icon="soh" \
      --width=460 \
      --ok-label="Yes, Enable Soh Now" \
      --cancel-label="Cancel" \
      --text="<b>Soh — Japanese input that reads intent.</b>\n\nAdd Soh (100% on-device, 0 network bytes, 102.4 MB Soh-LM v5) to your Ubuntu Input Sources and make it ready to type now?" || exit 0
  fi

  activate_soh

  # Discard any text entered in the live test box so zero user text is ever logged or stored.
  if [ "$IS_JA" = 1 ]; then
    zenity --entry \
      --title="Soh 設定完了" \
      --window-icon="soh" \
      --width=460 \
      --ok-label="完了（使い始める）" \
      --cancel-label="閉じる" \
      --text="<b>✓ 設定が完了しました！Soh で日本語を入力できます。</b>\n\n「Super + Space」（または画面右上の入力メニュー）でいつでも切り替えられます。\n下の欄で今すぐ試し打ちできます：" >/dev/null 2>&1 || true
  else
    zenity --entry \
      --title="Soh Setup Complete" \
      --window-icon="soh" \
      --width=460 \
      --ok-label="Done — Start Typing" \
      --cancel-label="Close" \
      --text="<b>✓ All set! Soh is enabled and ready to type.</b>\n\nSwitch input sources anytime with Super + Space (or the top-right input menu).\nTry typing Japanese right below:" >/dev/null 2>&1 || true
  fi
  exit 0
fi

# Terminal interactive fallback
if [ "$IS_JA" = 1 ]; then
  printf 'Soh を入力ソースに追加して今すぐ有効化しますか？ [Y/n]: '
else
  printf 'Add Soh to your input sources and activate it now? [Y/n]: '
fi
IFS= read -r ans || ans="y"
case "$ans" in
  ""|[Yy]*)
    activate_soh
    if [ "$IS_JA" = 1 ]; then
      echo "✓ 設定完了！Soh が有効になりました（Super + Space で切り替えられます）。"
    else
      echo "✓ All set! Soh is now enabled (switch anytime with Super + Space)."
    fi
    ;;
  *)
    echo "Skipped."
    ;;
esac
