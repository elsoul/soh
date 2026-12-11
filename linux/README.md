# Soh for Linux (Ubuntu 26.04 LTS / IBus)

`ibus-engine-soh` connects Ubuntu's native **IBus** input method framework (GNOME Wayland / X11) directly to Soh's shared Rust conversion core (`libsoh_ffi.a`, C ABI v6) — bringing `B0+P` + System A + `B2` work context + `B3-Ctx` local small LM + `M4` controllable personal learning to Linux with **zero network access** and **zero user-text logging**.

---

## 1. Prerequisites (Ubuntu 26.04 LTS)

```bash
sudo apt update
sudo apt install -y \
  build-essential pkg-config curl git python3 \
  libibus-1.0-dev libglib2.0-dev
```

Install Rust (`rustup`, matching `rust-toolchain.toml`):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
```

*(Note: Zero external BLAS library is required. By default `linux/scripts/build.sh` compiles Soh's built-in bounded multi-threaded (default up to 4 threads via `std::thread`, override with `SOH_LM_THREADS`) L1-tiled `3×4` AVX2+FMA Q8 GEMM + parallel `lm_head` kernel on x86_64 — measured on AMD Ryzen 9 5950X with `Soh-LM v2` (`102.4 MB`) at `13.65 ms` p50 / `20.28 ms` p95 / `21.03 ms` p99 idle (`23.46 ms` p50 / `34.03 ms` p95 / `35.14 ms` max even under 16-thread CPU saturation) with `0` timeouts against the `80 ms` budget. Pass `--cblas` if you want to link optional `libopenblas-dev`.)*

---

## 2. Build Dictionary, Local LM, and `ibus-engine-soh`

```bash
# 1. Fetch & compile pinned open-source system dictionary (~109 MB, rules 15)
./scripts/build-dictionary.sh --fetch

# 2. Fetch SHA-256 verified Soh-LM v5 (102.4 MB Q8_0, 100% Apache-2.0; no Python required)
#    (or pass `--v4`, `--v2`, or `--v1` for the compact 39.2 MB Soh-LM v1 model)
./scripts/build-lm.sh --fetch

# 3. Build libsoh_ffi.a + ibus-engine-soh + stage notices (zero-dep AVX2+FMA default)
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

# Enable & activate Soh in GNOME Input Sources + IBus in one step (as your normal user, NOT sudo):
soh-setup --yes      # or run `soh-setup` / open "Soh Easy Setup" from Applications for the GUI wizard
```

Switch input sources anytime with `Super+Space` (or the top-right input menu).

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
