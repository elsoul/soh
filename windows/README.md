# Soh for Windows 10 / 11 (x64)

Native Windows Text Services Framework (TSF) Japanese IME powered by Soh's zero-network Rust core and 102.4 MB on-device `Soh-LM v2` language model (AVX2+FMA accelerated, zero external BLAS/runtime DLLs).

## Quick Install

1. Download `Soh-<version>-x64-setup.exe` from [GitHub Releases](https://github.com/elsoul/soh/releases).
2. Double-click the installer and follow the wizard (Japanese / English).
3. Keep **"Set Soh as my active Japanese input method now"** checked on the Finish screen and click **Finish** — Soh becomes active immediately (switch anytime via `Win + Space`).
4. Toggle Hiragana (`あ`) ↔ Direct (`A`) with **`半角/全角`**, **`Alt + \``**, **`Ctrl + Space`**, or by clicking the taskbar **`あ` / `A`** button.

## Uninstall

Open **Settings → Apps → Installed apps → Soh → Uninstall**. The uninstaller stops `soh-server.exe`, cleanly unregisters `soh_tsf.dll` (`regsvr32 /u /s`), and removes `C:\Program Files\Soh`.

## Building from Source (Windows x64)

Prerequisites:
- Rust stable (`x86_64-pc-windows-msvc`)
- Visual Studio 2022 Build Tools (Desktop development with C++)
- Inno Setup 6 (`ISCC.exe`, optional — required only for `.exe` installer packaging)

```powershell
# 1. Fetch/build dictionary and verified Soh-LM v2 (Git Bash or WSL, or copy target/dict & target/lm)
bash ./scripts/fetch-dictionary.sh
bash ./scripts/build-dictionary.sh
bash ./scripts/build-lm.sh --fetch

# 2. Build soh_ffi.lib, soh-server.exe, soh_tsf.dll, and run headless verification harness
pwsh -File windows/scripts/build.ps1

# 3. Package one-click installer (target/packages/Soh-0.5.0-x64-setup.exe)
pwsh -File windows/scripts/package-installer.ps1 -Version 0.5.0
```

## Architecture & Signing

See [`docs/architecture/windows-tsf.md`](../docs/architecture/windows-tsf.md) for the two-process TSF COM + Named Pipe design, AppContainer security descriptor, 5-layer password-field isolation, and Azure Artifact Signing (`ELSOUL LABO B.V.`) CI integration.
