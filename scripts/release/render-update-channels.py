#!/usr/bin/env python3
"""Render deterministic OS package-manager manifests for Soh.

Generates:
  1. Homebrew Cask (`packaging/homebrew/Casks/soh.rb`)
  2. WinGet multi-file manifests (`packaging/winget/manifests/e/ELSOUL/Soh/<ver>/`)
     when `--windows-sha256` is supplied.
  3. Canonical JSON release manifest (`--manifest-out`) with SHA-256 digests and
     pinned platform signing identities (`TeamIdentifier = WQKVF95A8W`).

Zero changes to Soh's IME binaries; preserves the strict binary air-gap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
APPLE_TEAM_ID = "WQKVF95A8W"
APPLE_BUNDLE_ID = "com.elsoullabo.inputmethod.Soh"
DEFAULT_REPO = "elsoul/soh"


def validate_repo(repo: str) -> str:
    if not REPO_RE.match(repo) or ".." in repo:
        raise ValueError(f"invalid GitHub owner/repo: {repo!r}")
    return repo


def validate_version(version: str) -> str:
    if not SEMVER_RE.match(version):
        raise ValueError(f"invalid semantic version: {version!r}")
    return version


def validate_sha256(digest: str, label: str) -> str:
    norm = digest.strip().lower()
    if not SHA256_RE.match(norm):
        raise ValueError(f"invalid SHA-256 for {label}: {digest!r}")
    return norm


def render_homebrew_cask(version: str, pkg_sha256: str, repo: str = DEFAULT_REPO) -> str:
    validate_version(version)
    validate_repo(repo)
    pkg_sha256 = validate_sha256(pkg_sha256, "macOS .pkg")
    return f'''cask "soh" do
  version "{version}"
  sha256 "{pkg_sha256}"

  url "https://github.com/{repo}/releases/download/v#{{version}}/Soh-#{{version}}-universal.pkg",
      verified: "github.com/{repo}/"
  name "Soh"
  desc "Local-first, zero-network Japanese input method powered by an on-device LM"
  homepage "https://soh.elsoul.nl/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :monterey"

  pkg "Soh-#{{version}}-universal.pkg"

  # Normal upgrades (`brew upgrade --cask soh`) run preinstall/postinstall in-place,
  # flushing and preserving ~/Library/Application Support/Soh personal learning.
  uninstall quit:    "{APPLE_BUNDLE_ID}",
            pkgutil: "{APPLE_BUNDLE_ID}"

  zap trash: [
    "~/Library/Application Support/Soh",
    "~/Library/Preferences/{APPLE_BUNDLE_ID}.plist",
  ]
end
'''


def render_winget_manifests(
    version: str,
    exe_sha256: str,
    repo: str = DEFAULT_REPO,
) -> dict[str, str]:
    validate_version(version)
    validate_repo(repo)
    exe_sha256 = validate_sha256(exe_sha256, "Windows .exe")
    upper_sha = exe_sha256.upper()
    url = f"https://github.com/{repo}/releases/download/v{version}/Soh-{version}-x64-setup.exe"

    version_yaml = f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.1.6.0.schema.json
PackageIdentifier: ELSOUL.Soh
PackageVersion: {version}
DefaultLocale: en-US
ManifestType: version
ManifestVersion: 1.6.0
"""

    installer_yaml = f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.1.6.0.schema.json
PackageIdentifier: ELSOUL.Soh
PackageVersion: {version}
Platform:
  - Windows.Desktop
MinimumOSVersion: 10.0.19041.0
InstallerType: inno
Scope: machine
InstallModes:
  - interactive
  - silent
  - silentWithProgress
InstallerSwitches:
  Silent: /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
  SilentWithProgress: /SILENT /SUPPRESSMSGBOXES /NORESTART
UpgradeBehavior: install
Installers:
  - Architecture: x64
    InstallerUrl: {url}
    InstallerSha256: {upper_sha}
ManifestType: installer
ManifestVersion: 1.6.0
"""

    locale_en_yaml = f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.1.6.0.schema.json
PackageIdentifier: ELSOUL.Soh
PackageVersion: {version}
PackageLocale: en-US
Publisher: ELSOUL LABO B.V.
PublisherUrl: https://elsoul.nl
PublisherSupportUrl: https://github.com/{repo}/issues
PrivacyUrl: https://soh.elsoul.nl
PackageName: Soh
PackageUrl: https://soh.elsoul.nl
License: Apache-2.0
LicenseUrl: https://github.com/{repo}/blob/main/LICENSE
ShortDescription: Fast, zero-network on-device Japanese IME powered by Rust and a local language model.
Moniker: soh
Tags:
  - ime
  - japanese
  - input-method
  - local-first
  - privacy
ManifestType: defaultLocale
ManifestVersion: 1.6.0
"""

    locale_ja_yaml = f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.locale.1.6.0.schema.json
PackageIdentifier: ELSOUL.Soh
PackageVersion: {version}
PackageLocale: ja-JP
Publisher: ELSOUL LABO B.V.
PackageName: Soh
License: Apache-2.0
ShortDescription: 完全オンデバイス・通信ゼロの高速日本語入力メソッド（Rust + ローカル言語モデル）
ManifestType: locale
ManifestVersion: 1.6.0
"""

    return {
        "ELSOUL.Soh.yaml": version_yaml,
        "ELSOUL.Soh.installer.yaml": installer_yaml,
        "ELSOUL.Soh.locale.en-US.yaml": locale_en_yaml,
        "ELSOUL.Soh.locale.ja-JP.yaml": locale_ja_yaml,
    }


def build_release_manifest(
    version: str,
    macos_pkg_sha256: str,
    macos_dmg_sha256: str | None = None,
    linux_deb_sha256: str | None = None,
    windows_exe_sha256: str | None = None,
    repo: str = DEFAULT_REPO,
) -> dict[str, object]:
    validate_version(version)
    validate_repo(repo)
    base = f"https://github.com/{repo}/releases/download/v{version}"
    platforms: dict[str, object] = {
        "macos-arm64": {
            "artifact": f"Soh-{version}-universal.pkg",
            "url": f"{base}/Soh-{version}-universal.pkg",
            "sha256": validate_sha256(macos_pkg_sha256, "macOS .pkg"),
            "bundle_id": APPLE_BUNDLE_ID,
            "team_id": APPLE_TEAM_ID,
            "notarized": True,
            "zero_network_binary_gate": True,
        }
    }
    platforms["macos-x86_64"] = platforms["macos-arm64"]
    if macos_dmg_sha256:
        platforms["macos-arm64-dmg"] = {
            "artifact": f"Soh-{version}-universal.dmg",
            "url": f"{base}/Soh-{version}-universal.dmg",
            "sha256": validate_sha256(macos_dmg_sha256, "macOS .dmg"),
            "team_id": APPLE_TEAM_ID,
            "notarized": True,
        }
        platforms["macos-x86_64-dmg"] = platforms["macos-arm64-dmg"]
    if linux_deb_sha256:
        platforms["linux-amd64"] = {
            "artifact": f"soh-ibus_{version}_amd64.deb",
            "url": f"{base}/soh-ibus_{version}_amd64.deb",
            "sha256": validate_sha256(linux_deb_sha256, "Linux .deb"),
            "package": "soh-ibus",
            "zero_network_binary_gate": True,
        }
    if windows_exe_sha256:
        platforms["windows-x64"] = {
            "artifact": f"Soh-{version}-x64-setup.exe",
            "url": f"{base}/Soh-{version}-x64-setup.exe",
            "sha256": validate_sha256(windows_exe_sha256, "Windows .exe"),
            "publisher": "ELSOUL LABO B.V.",
            "authenticode_required": True,
            "zero_network_binary_gate": True,
        }
    return {
        "schema_version": 1,
        "product": "Soh",
        "version": version,
        "tag": f"v{version}",
        "repository": f"https://github.com/{repo}",
        "platforms": platforms,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True, help="Release version without leading v (e.g. 0.4.0)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo (default: elsoul/soh)")
    ap.add_argument("--macos-pkg-sha256", required=True, help="SHA-256 of Soh-<ver>-universal.pkg")
    ap.add_argument("--macos-dmg-sha256", default=None, help="Optional SHA-256 of Soh-<ver>-universal.dmg")
    ap.add_argument("--linux-deb-sha256", default=None, help="Optional SHA-256 of soh-ibus_<ver>_amd64.deb")
    ap.add_argument("--windows-exe-sha256", default=None, help="Optional SHA-256 of Soh-<ver>-x64-setup.exe")
    ap.add_argument(
        "--homebrew-out",
        type=Path,
        default=Path("packaging/homebrew/Casks/soh.rb"),
        help="Output path for Homebrew Cask ruby file",
    )
    ap.add_argument(
        "--winget-root",
        type=Path,
        default=Path("packaging/winget/manifests"),
        help="Root directory for WinGet manifests (written when --windows-exe-sha256 is set)",
    )
    ap.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("packaging/release-manifest.json"),
        help="Output path for canonical release manifest JSON",
    )
    args = ap.parse_args()

    cask_text = render_homebrew_cask(args.version, args.macos_pkg_sha256, repo=args.repo)
    args.homebrew_out.parent.mkdir(parents=True, exist_ok=True)
    args.homebrew_out.write_text(cask_text, encoding="utf-8")

    if args.windows_exe_sha256:
        winget_dir = args.winget_root / "e" / "ELSOUL" / "Soh" / args.version
        winget_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in render_winget_manifests(
            args.version, args.windows_exe_sha256, repo=args.repo
        ).items():
            (winget_dir / fname).write_text(content, encoding="utf-8")

    manifest = build_release_manifest(
        version=args.version,
        macos_pkg_sha256=args.macos_pkg_sha256,
        macos_dmg_sha256=args.macos_dmg_sha256,
        linux_deb_sha256=args.linux_deb_sha256,
        windows_exe_sha256=args.windows_exe_sha256,
        repo=args.repo,
    )
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
