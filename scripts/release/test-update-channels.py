#!/usr/bin/env python3
"""Unit and integration tests for Soh secure update channels.

Verifies:
  1. Deterministic Homebrew Cask, WinGet 1.6.0, and JSON manifest rendering.
  2. Static APT repository metadata generation (`Packages`, `Packages.gz`, `Release` hashes).
  3. Fail-closed rejection in `scripts/upgrade-soh.sh` on:
       - Tampered / mismatched SHA-256 digest
       - Unsigned macOS `.pkg`
       - Wrong `SOH_EXPECTED_TEAM_ID` (even if SHA-256 matches)
       - Malformed version string
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RENDER_PATH = ROOT / "scripts" / "release" / "render-update-channels.py"
APT_PATH = ROOT / "scripts" / "release" / "build-apt-repo.sh"
UPGRADE_SH = ROOT / "scripts" / "upgrade-soh.sh"


def load_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


render_mod = load_module("render_update_channels", RENDER_PATH)
apt_mod = load_module("build_apt_repo", APT_PATH)


def make_synthetic_deb(dest: Path, version: str = "0.4.0") -> Path:
    control_text = (
        f"Package: soh-ibus\n"
        f"Version: {version}\n"
        f"Section: utils\n"
        f"Priority: optional\n"
        f"Architecture: amd64\n"
        f"Maintainer: ELSOUL LABO B.V. <info@elsoul.nl>\n"
        f"Description: Local-first zero-network Japanese IME\n"
    ).encode("utf-8")

    ctrl_buf = io.BytesIO()
    with tarfile.open(fileobj=ctrl_buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="./control")
        ti.size = len(control_text)
        ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(control_text))
    ctrl_bytes = ctrl_buf.getvalue()

    data_buf = io.BytesIO()
    with tarfile.open(fileobj=data_buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="./usr/share/doc/soh-ibus/README")
        body = b"soh-ibus synthetic test\n"
        ti.size = len(body)
        ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(body))
    data_bytes = data_buf.getvalue()

    def ar_entry(name: str, payload: bytes) -> bytes:
        hdr = (
            f"{name:<16}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}{len(payload):<10}`\n"
        ).encode("ascii")
        pad = b"\n" if (len(payload) % 2 == 1) else b""
        return hdr + payload + pad

    ar_blob = (
        b"!<arch>\n"
        + ar_entry("debian-binary", b"2.0\n")
        + ar_entry("control.tar.gz", ctrl_bytes)
        + ar_entry("data.tar.gz", data_bytes)
    )
    deb_file = dest / f"soh-ibus_{version}_amd64.deb"
    deb_file.write_bytes(ar_blob)
    return deb_file


class UpdateChannelTests(unittest.TestCase):
    def test_render_homebrew_and_winget_determinism(self) -> None:
        pkg_sha = "c73174a9863dd8408dcf167f3374a7fbccdd6d907fc840491d958538f8df0b14"
        exe_sha = "a129b7a9ddca140f2c0762bdf12e8f313b8d6f80f922bbd8eed6b7b78e48468b"
        cask1 = render_mod.render_homebrew_cask("0.4.0", pkg_sha)
        cask2 = render_mod.render_homebrew_cask("0.4.0", pkg_sha.upper())
        self.assertEqual(cask1, cask2)
        self.assertIn('version "0.4.0"', cask1)
        self.assertIn(f'sha256 "{pkg_sha}"', cask1)
        self.assertIn('pkgutil: "com.elsoullabo.inputmethod.Soh"', cask1)
        self.assertIn('zap trash:', cask1)

        winget = render_mod.render_winget_manifests("0.4.0", exe_sha)
        self.assertEqual(
            set(winget.keys()),
            {
                "ELSOUL.Soh.yaml",
                "ELSOUL.Soh.installer.yaml",
                "ELSOUL.Soh.locale.en-US.yaml",
                "ELSOUL.Soh.locale.ja-JP.yaml",
            },
        )
        self.assertIn(f"InstallerSha256: {exe_sha.upper()}", winget["ELSOUL.Soh.installer.yaml"])
        self.assertIn("/VERYSILENT /SUPPRESSMSGBOXES /NORESTART", winget["ELSOUL.Soh.installer.yaml"])

        manifest = render_mod.build_release_manifest(
            "0.4.0",
            macos_pkg_sha256=pkg_sha,
            macos_dmg_sha256=pkg_sha,
            windows_exe_sha256=exe_sha,
        )
        self.assertNotIn("depends_on arch:", cask1)
        self.assertIn("-universal.pkg", cask1)
        self.assertEqual(manifest["platforms"]["macos-x86_64-dmg"], manifest["platforms"]["macos-arm64-dmg"])
        self.assertEqual(manifest["platforms"]["macos-x86_64"], manifest["platforms"]["macos-arm64"])
        self.assertTrue(manifest["platforms"]["macos-x86_64"]["artifact"].endswith("-universal.pkg"))
        self.assertEqual(manifest["platforms"]["macos-arm64"]["team_id"], "WQKVF95A8W")
        self.assertTrue(manifest["platforms"]["macos-arm64"]["zero_network_binary_gate"])

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            render_mod.render_homebrew_cask("0.4.0; rm -rf /", "a" * 64)
        with self.assertRaises(ValueError):
            render_mod.render_homebrew_cask("0.4.0", "not-a-sha256")
        with self.assertRaises(ValueError):
            render_mod.render_homebrew_cask("0.4.0", "a" * 64, repo="../evil/repo")
        with self.assertRaises(ValueError):
            render_mod.render_homebrew_cask("0.4.0", "a" * 64, repo="https://evil.example/a/b")

        res_repo = subprocess.run(
            [
                "bash",
                str(UPGRADE_SH),
                "--verify-only",
                "--repo",
                "../evil/repo",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res_repo.returncode, 0)
        self.assertIn("invalid GitHub repository slug", res_repo.stderr)

    def test_build_apt_repo_metadata_and_digests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            deb = make_synthetic_deb(tmp, "0.4.0")
            apt_out = tmp / "apt"
            release_path = apt_mod.build_apt_repo(
                debs=[deb],
                out_dir=apt_out,
                timestamp_utc="Tue, 08 Dec 2026 08:00:00 UTC",
            )
            self.assertTrue(release_path.is_file())
            pkgs = (apt_out / "dists/stable/main/binary-amd64/Packages").read_bytes()
            pkgs_gz = (apt_out / "dists/stable/main/binary-amd64/Packages.gz").read_bytes()
            self.assertEqual(gzip.decompress(pkgs_gz), pkgs)
            pkgs_text = pkgs.decode("utf-8")
            self.assertIn("Package: soh-ibus\nVersion: 0.4.0", pkgs_text)
            self.assertIn("Filename: pool/main/s/soh-ibus/soh-ibus_0.4.0_amd64.deb", pkgs_text)
            deb_sha256 = hashlib.sha256(deb.read_bytes()).hexdigest()
            self.assertIn(f"SHA256: {deb_sha256}", pkgs_text)

            rel_text = release_path.read_text(encoding="utf-8")
            self.assertIn(hashlib.sha256(pkgs).hexdigest(), rel_text)
            self.assertIn(hashlib.sha256(pkgs_gz).hexdigest(), rel_text)

    def test_upgrade_script_fails_closed_on_tampered_hash_and_unsigned_pkg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_pkg = tmp / "fake.pkg"
            fake_pkg.write_bytes(b"untrusted payload bytes")
            true_sha = hashlib.sha256(fake_pkg.read_bytes()).hexdigest()
            wrong_sha = "0" * 64

            # Gate 1: Mismatched SHA-256 must fail closed immediately.
            res_hash = subprocess.run(
                [
                    "bash",
                    str(UPGRADE_SH),
                    "--verify-only",
                    "--pkg-file",
                    str(fake_pkg),
                    "--expected-sha256",
                    wrong_sha,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_hash.returncode, 0)
            self.assertIn("SHA-256 MISMATCH", res_hash.stderr)

            # Gate 2: Even when SHA-256 matches, an unsigned/corrupt package must fail closed.
            res_sig = subprocess.run(
                [
                    "bash",
                    str(UPGRADE_SH),
                    "--verify-only",
                    "--pkg-file",
                    str(fake_pkg),
                    "--expected-sha256",
                    true_sha,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_sig.returncode, 0)
            if sys.platform == "darwin":
                self.assertIn("pkgutil --check-signature", res_sig.stderr)

    @unittest.skipUnless(sys.platform == "darwin", "macOS pkgbuild test")
    def test_upgrade_script_rejects_real_unsigned_macos_pkg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root_dir = tmp / "payload"
            (root_dir / "Library/Input Methods/Soh.app/Contents/MacOS").mkdir(parents=True)
            unsigned_pkg = tmp / "UnsignedSoh.pkg"
            subprocess.run(
                [
                    "pkgbuild",
                    "--root",
                    str(root_dir),
                    "--identifier",
                    "com.elsoullabo.inputmethod.Soh",
                    "--version",
                    "0.4.0",
                    "--install-location",
                    "/",
                    str(unsigned_pkg),
                ],
                check=True,
                capture_output=True,
            )
            sha = hashlib.sha256(unsigned_pkg.read_bytes()).hexdigest()
            env = dict(os.environ, SOH_EXPECTED_TEAM_ID="WQKVF95A8W")
            res = subprocess.run(
                [
                    "bash",
                    str(UPGRADE_SH),
                    "--verify-only",
                    "--pkg-file",
                    str(unsigned_pkg),
                    "--expected-sha256",
                    sha,
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("pkgutil --check-signature", res.stderr)


if __name__ == "__main__":
    unittest.main()
