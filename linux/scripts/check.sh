#!/usr/bin/env bash
# Static security, privacy, and packaging checks for the Linux IBus build.
# Mirrors macos/scripts/check.sh. Static checks only; does not exercise live input.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/target/linux"
BIN="$OUT/libexec/ibus-engine-soh"
DATA_DIR="$OUT/share/soh"
XML="$OUT/share/ibus/component/soh.xml"

fail=0
err() { echo "FAIL: $*" >&2; fail=1; }

echo "== 1. binary & version check"
if [ ! -x "$BIN" ]; then
  err "missing executable: $BIN (run linux/scripts/build.sh first)"
  exit 1
fi
ver_out="$("$BIN" --version)"
echo "$ver_out"
if ! printf '%s\n' "$ver_out" | grep -q 'soh-core ABI 6'; then
  err "unexpected ABI version output: $ver_out"
fi

echo "== 2. component XML"
if [ ! -f "$XML" ]; then
  err "missing component XML: $XML"
else
  if command -v xmllint >/dev/null 2>&1; then
    xmllint --noout "$XML" || err "invalid XML: $XML"
  fi
  grep -q '<name>soh</name>' "$XML" || err "missing engine name 'soh' in $XML"
  grep -q '<language>ja</language>' "$XML" || err "missing language 'ja' in $XML"
  grep -q '<license>Apache-2.0</license>' "$XML" || err "expected Apache-2.0 license in $XML"
  grep -q '<icon>' "$XML" || err "missing <icon> in $XML"
  echo "$XML: OK"
fi

echo "== 3. linked shared libraries"
if command -v ldd >/dev/null 2>&1; then
  libs="$(ldd "$BIN")"
  echo "$libs"
  if printf '%s\n' "$libs" | grep -E 'libcurl|libssl|libcrypto|libsoup|libnghttp2|libgnutls|libXtst|libX11|libwayland-client' >/dev/null; then
    err "unexpected networking/X11-capture library linked"
  fi
fi

echo "== 4. host source privacy & zero-direct-IO audit"
HOST_SRCS=("$ROOT/linux/ibus/soh_ibus_logic.c" "$ROOT/linux/ibus/soh_ibus_learner.c" "$ROOT/linux/ibus/soh_ibus_engine.c" "$ROOT/linux/ibus/main.c")
if grep -n -E '\b(socket|socketpair|connect|bind|listen|sendto|sendmsg|getaddrinfo|getnameinfo|dlopen|dlsym|fopen|open|unlink|remove|rename)[[:space:]]*\(|\b(curl_|SSL_|soup_session)' "${HOST_SRCS[@]}" >/dev/null; then
  grep -n -E '\b(socket|socketpair|connect|bind|listen|sendto|sendmsg|getaddrinfo|getnameinfo|dlopen|dlsym|fopen|open|unlink|remove|rename)[[:space:]]*\(|\b(curl_|SSL_|soup_session)' "${HOST_SRCS[@]}" >&2
  err "unexpected direct networking, dynamic-loader, or file I/O call in linux/ibus host sources"
else
  echo "host sources: zero direct networking, dynamic-loader, or file I/O calls"
fi
if command -v nm >/dev/null 2>&1; then
  net_syms="$(nm -u "$BIN" | grep -E ' (socket|socketpair|connect|bind|listen|sendto|sendmsg|getaddrinfo|getnameinfo|gethostbyname|SSL_connect|curl_easy_init|soup_session_new)(@|$)' || true)"
  if [ -n "$net_syms" ]; then
    printf '%s\n' "$net_syms" >&2
    err "unexpected networking symbol imported by $BIN"
  else
    echo "imported networking symbols: none"
  fi
fi

# Verify no preedit/commit/candidate/surrounding strings are ever passed to printf/fprintf/g_message/g_debug.
if grep -n -E '(printf|g_message|g_debug|g_warning|g_print).*(\bpreedit\b|\bcommit\b|\bcand\b|\bsurrounding\b|\bslice_ptr\b)' "${HOST_SRCS[@]}" >/dev/null; then
  grep -n -E '(printf|g_message|g_debug|g_warning|g_print).*(\bpreedit\b|\bcommit\b|\bcand\b|\bsurrounding\b|\bslice_ptr\b)' "${HOST_SRCS[@]}" >&2
  err "possible user text logging in linux/ibus host sources"
else
  echo "host sources: zero user-text logging"
fi

echo "== 5. third-party notices"
if [ -f "$DATA_DIR/system.sohdict" ]; then
  for req_notice in \
    mozc-LICENSE \
    mozc-src_data_dictionary_oss_README.txt \
    sudachi-LICENSE-2.0.txt \
    sudachi-LEGAL; do
    [ -f "$DATA_DIR/notices/$req_notice" ] || err "system.sohdict staged without $req_notice notice"
  done
  echo "dictionary staged with mozc + sudachi notices: OK"
fi
if [ -f "$DATA_DIR/system.sohlm" ]; then
  if [ -f "$DATA_DIR/notices/llm-jp-3-Apache-2.0-LICENSE" ] && [ -f "$DATA_DIR/notices/soh-lm-v5-NOTICE.txt" ]; then
    echo "language model staged with Soh-LM v5 + llm-jp-3 Apache-2.0 notices: OK"
  elif [ -f "$DATA_DIR/notices/llm-jp-3-Apache-2.0-LICENSE" ] && [ -f "$DATA_DIR/notices/soh-lm-v4-NOTICE.txt" ]; then
    echo "language model staged with Soh-LM v4 + llm-jp-3 Apache-2.0 notices: OK"
  elif [ -f "$DATA_DIR/notices/llm-jp-3-Apache-2.0-LICENSE" ] && [ -f "$DATA_DIR/notices/soh-lm-v2-NOTICE.txt" ]; then
    echo "language model staged with Soh-LM v2 + llm-jp-3 Apache-2.0 notices: OK"
  elif [ -f "$DATA_DIR/notices/rinna-LICENSE" ]; then
    if [ -f "$DATA_DIR/notices/soh-lm-v1-NOTICE.txt" ]; then
      echo "language model staged with Soh-LM v1 + rinna notices: OK"
    else
      echo "language model staged with rinna notice: OK"
    fi
  else
    err "system.sohlm staged without recognized LM license notice (rinna-LICENSE or llm-jp-3-Apache-2.0-LICENSE + soh-lm-v{2,4,5}-NOTICE.txt)"
  fi
fi

echo "== 6. core module line-count budgets"
"$ROOT/scripts/check-module-budgets.sh" || err "core module line-count budgets"

if [ "$fail" != 0 ]; then
  echo "static checks FAILED" >&2
  exit 1
fi
echo "linux static checks passed (build and static checks only; no live GNOME/IBus input was exercised)"
