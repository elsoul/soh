# Secure Zero-Network Update Architecture

## Non-Negotiable Air-Gap Invariant

Soh's runtime input-method binaries **never** link networking frameworks, **never** import socket/HTTP/TLS/DNS symbols, and **never** spawn background polling daemons:

- **macOS**: `/Library/Input Methods/Soh.app/Contents/MacOS/Soh`, `SohSetup`, and `sohimctl` (`macos/scripts/check.sh`, `macos/scripts/package-pkg.sh`)
- **Ubuntu Linux**: `/usr/libexec/ibus-engine-soh` (`linux/scripts/check.sh`)
- **Windows 10/11**: `soh_tsf.dll` and `soh-server.exe` (`windows/scripts/build.ps1` `dumpbin /imports`)

Every update channel operates **strictly outside** the IME process and preserves personal learning (`~/Library/Application Support/Soh`, `~/.local/share/soh`, `%LOCALAPPDATA%\Soh`) across upgrades.

---

## Phase 1 Channels (OS-Native Cryptographically Verified Updates)

### 1. macOS (Apple Silicon `arm64`)

1. **Homebrew Cask** ([packaging/homebrew/Casks/soh.rb](../../packaging/homebrew/Casks/soh.rb)):
   - Generated deterministically by [render-update-channels.py](../../scripts/release/render-update-channels.py).
   - Pins exact SHA-256 of the Apple Notarized `Soh-<version>-arm64.pkg` (`Developer ID Installer: ELSOUL LABO B.V. (WQKVF95A8W)`).
   - `brew upgrade --cask soh` runs `preinstall` (graceful `SIGTERM` personal-learning flush) and `postinstall` (`lsregister` + `sohimctl` + background `open -g` live XPC reconnect) without touching `~/Library/Application Support/Soh` (`zap trash:` only executes on explicit `brew uninstall --zap`).
2. **Standalone Three-Gate Verified CLI** ([upgrade-soh.sh](../../scripts/upgrade-soh.sh)):
   - User-invoked standalone script enforcing three independent fail-closed checks **before** `sudo installer -pkg ... -target /` can execute:
     1. **Gate 1 (Digest)**: HTTPS TLS 1.2+ fetch + exact 64-hex SHA-256 verification.
     2. **Gate 2 (Publisher & Notarization)**: `pkgutil --check-signature` Apple distribution chain + exact `TeamIdentifier == WQKVF95A8W` + `xcrun stapler validate` + `spctl --assess --type install`.
     3. **Gate 3 (Pre-Install Binary Air-Gap Audit)**: Expands the `.pkg` into an ephemeral temp directory, verifies `codesign --verify --deep --strict` (`TeamIdentifier=WQKVF95A8W`), and inspects `otool -L` and `nm -u` on `Soh`, `SohSetup`, and `sohimctl` to mechanically prove **0 networking libraries, 0 socket/HTTP symbols, and 0 screen-capture/Accessibility symbols** prior to installation.

### 2. Ubuntu / Debian Linux (`amd64`)

- **Static GPG-Signed APT Repository** ([build-apt-repo.sh](../../scripts/release/build-apt-repo.sh)):
  - Generates `pool/main/s/soh-ibus/`, `Packages`, `Packages.gz`, `Release`, and GPG-signed `InRelease` + `Release.gpg` + `elsoul-soh-archive-keyring.gpg`.
  - Users configure `[arch=amd64 signed-by=/etc/apt/keyrings/elsoul-soh.gpg]` and update via `sudo apt update && sudo apt upgrade soh-ibus`.
  - [upgrade-soh.sh](../../scripts/upgrade-soh.sh) also supports `.deb` SHA-256 + `readelf`/`nm -D` zero-network symbol verification prior to `apt-get install`.

### 3. Windows 10/11 (`x64`)

- **WinGet Multi-File Manifest v1.6.0** (`ELSOUL.Soh`):
  - Rendered deterministically by [render-update-channels.py](../../scripts/release/render-update-channels.py) (`ELSOUL.Soh.yaml`, `ELSOUL.Soh.installer.yaml`, `ELSOUL.Soh.locale.en-US.yaml`, `ELSOUL.Soh.locale.ja-JP.yaml`) with pinned `InstallerSha256` and `/VERYSILENT /SUPPRESSMSGBOXES /NORESTART` switches once the Azure Artifact Signing Authenticode `.exe` is attached.
