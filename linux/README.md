# Soh for Linux (Ubuntu 26.04 LTS / IBus)

`ibus-engine-soh` connects Ubuntu's native **IBus** input method framework (GNOME Wayland / X11) directly to Soh's shared Rust conversion core (`libsoh_ffi.a`, C ABI v6) — bringing `B0+P` + System A + `B2` work context + `B3-Ctx` local small LM + `M4` controllable personal learning to Linux with **zero network access** and **zero user-text logging**.

---

## 1. Prerequisites (Ubuntu 26.04 LTS)

```bash
sudo apt update
sudo apt install -y \
  build-essential pkg-config curl git python3 \
  libibus-1.0-dev libglib2.0-dev libopenblas-dev
```

Install Rust (`rustup`, matching `rust-toolchain.toml`):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
```

*(Note: `libopenblas-dev` is optional. When present, `linux/scripts/build.sh` automatically enables `--features cblas` and sizes `OPENBLAS_NUM_THREADS` to `clamp(nproc/2, 1, 6)` unless overridden — measured at p50 `19.1 ms` / p95 `22.8 ms` on AMD Ryzen 9 5950X. Without `libopenblas-dev`, `soh-lm` automatically uses runtime-dispatched **AVX2+FMA** kernels on x86_64 CPUs.)*

---

## 2. Build Dictionary, Local LM, and `ibus-engine-soh`

```bash
# 1. Fetch & compile pinned open-source system dictionary (~95 MB)
./scripts/build-dictionary.sh --fetch

# 2. Fetch & compile pinned MIT local small LM (~39 MB Q8_0)
#    (requires python3 + safetensors/numpy or pre-built target/lm/system.sohlm)
./scripts/build-lm.sh --fetch --skip-pytorch-verify

# 3. Build libsoh_ffi.a + ibus-engine-soh + stage notices
./linux/scripts/build.sh

# 4. Run static security/privacy checks & headless host harness
./linux/scripts/check.sh
./linux/scripts/test-host.sh --skip-core
```

*(If you already built `target/dict/system.sohdict` and `target/lm/system.sohlm` on another machine, their binary formats are platform-independent — copy them plus `notices/` into `target/dict/` and `target/lm/` and skip steps 1–2.)*

---

## 3. Install & Enable on Ubuntu 26.04 (GNOME)

```bash
# System install (recommended so GNOME/IBus discovers soh.xml immediately):
sudo ./linux/scripts/install.sh

# Refresh IBus cache & restart IBus as your normal desktop user (NOT sudo):
ibus write-cache && ibus restart
ibus list-engine | grep -i soh
```

Then open **Settings → Keyboard → Input Sources → + → Japanese → Soh** (switch input sources anytime with `Super+Space`).

*(For a rootless install under `~/.local`, run `./linux/scripts/install.sh --user`; log out and back in once so `systemd --user` picks up `~/.config/environment.d/60-soh-ibus.conf`.)*

---

## 4. Keybindings & Panel Controls

- **Mode toggle**: `Zenkaku/Hankaku`, `Eisu`, `Muhenkan` (Direct / commits open conversion, matching macOS `英数`), `Henkan` (Hiragana when idle), or top-bar menu `ひらがな (あ)` / `直接入力 (A)`
- **Convert / Next candidate**: `Space` / `Henkan` / `↓` (`Shift+Space` / `↑` previous; `Page Up` / `Page Down` page jump; `1`–`9` or click to pick)
- **Segment focus & resize**: `←` / `→` move focus, `Shift+←` / `Shift+→` (or `Ctrl+I` / `Ctrl+O`) shrink/extend segment
- **Script forms (while composing/converting)**:
  - `F6` / `Ctrl+J`: ひらがな
  - `F7` / `Ctrl+K`: カタカナ
  - `F8` / `Ctrl+;`: 半角カタカナ
  - `F9` / `Ctrl+L`: 全角英数
  - `F10` / `Ctrl+:`: 半角英数
- **Personal learning controls (IBus panel menu)**:
  - `個人学習を有効にする` (ON/OFF toggle)
  - `直前の学習を取り消す` (1-step undo)
  - `個人学習をすべてリセット` (clears memory + deletes `~/.local/share/soh/learning.sohlearn`)

---

## 5. Privacy & Security Guarantees

- **Zero network access**: verified statically in `linux/scripts/check.sh` (no HTTP/TLS/socket code in Soh).
- **Zero user-text logging**: `--debug` logs only static status codes, ABI/dictionary/LM labels, and non-text counts.
- **5-layer password/private cutoff**: whenever IBus reports `IBUS_INPUT_PURPOSE_PASSWORD`, `IBUS_INPUT_PURPOSE_PIN`, or `IBUS_INPUT_HINT_PRIVATE`, Soh clears features/context/adaptation and detaches both the LM and personal learner.
- **Local-only `0600` persistence**: personal learning is stored strictly at `${XDG_DATA_HOME:-$HOME/.local/share}/soh/learning.sohlearn` (`0700` dir / `0600` file, atomic rename on background thread, flushed cleanly on `SIGTERM`/`SIGINT`).

---

## 6. Uninstall

```bash
sudo ./linux/scripts/uninstall.sh
# User's ~/.local/share/soh/learning.sohlearn is preserved unless explicitly removed.
```
