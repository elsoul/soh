#!/usr/bin/env python3
"""Build a static, optionally GPG-signed Debian/Ubuntu APT repository for soh-ibus.

Produces standard APT metadata without requiring dpkg-scanpackages on the build host
(works identically on Ubuntu CI and macOS release preparation hosts):
  <out>/pool/main/s/soh-ibus/soh-ibus_<ver>_amd64.deb
  <out>/dists/stable/main/binary-amd64/Packages
  <out>/dists/stable/main/binary-amd64/Packages.gz
  <out>/dists/stable/Release
  <out>/dists/stable/InRelease       (when --gpg-key is provided)
  <out>/dists/stable/Release.gpg     (when --gpg-key is provided)
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import shutil
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path


def parse_ar_members(data: bytes) -> dict[str, bytes]:
    if not data.startswith(b"!<arch>\n"):
        raise ValueError("not a valid Debian ar archive (missing !<arch> header)")
    pos = 8
    members: dict[str, bytes] = {}
    while pos + 60 <= len(data):
        header = data[pos : pos + 60]
        name = header[0:16].decode("ascii", errors="replace").strip()
        if name.endswith("/"):
            name = name[:-1]
        size_str = header[48:58].decode("ascii").strip()
        if header[58:60] != b"`\n":
            raise ValueError(f"corrupt ar member header at offset {pos}")
        size = int(size_str)
        body_start = pos + 60
        body_end = body_start + size
        if body_end > len(data):
            raise ValueError(f"truncated ar member {name!r}")
        members[name] = data[body_start:body_end]
        pos = body_end + (size % 2)
    return members


def extract_deb_control(deb_path: Path) -> str:
    raw = deb_path.read_bytes()
    members = parse_ar_members(raw)
    control_member = None
    for name, payload in members.items():
        if name.startswith("control.tar"):
            control_member = (name, payload)
            break
    if control_member is None:
        raise ValueError(f"no control.tar* found in {deb_path}")
    name, payload = control_member
    mode = "r:*"
    if name.endswith(".zst"):
        proc = subprocess.run(
            ["zstd", "-d", "--stdout"],
            input=payload,
            capture_output=True,
            check=True,
        )
        payload = proc.stdout
        mode = "r:"
    with tarfile.open(fileobj=BytesIO(payload), mode=mode) as tf:
        for member in tf.getmembers():
            norm = member.name.lstrip("./")
            if norm == "control":
                extracted = tf.extractfile(member)
                if extracted is None:
                    break
                return extracted.read().decode("utf-8").strip()
    raise ValueError(f"missing control file inside {deb_path}")


def hashes(data: bytes) -> tuple[str, str, str]:
    return (
        hashlib.md5(data).hexdigest(),
        hashlib.sha1(data).hexdigest(),
        hashlib.sha256(data).hexdigest(),
    )


def build_apt_repo(
    debs: list[Path],
    out_dir: Path,
    suite: str = "stable",
    component: str = "main",
    arch: str = "amd64",
    gpg_key: str | None = None,
    timestamp_utc: str | None = None,
) -> Path:
    if not debs:
        raise ValueError("at least one .deb package is required")

    pool_rel = Path("pool") / component / "s" / "soh-ibus"
    bin_rel = Path("dists") / suite / component / f"binary-{arch}"
    (out_dir / pool_rel).mkdir(parents=True, exist_ok=True)
    (out_dir / bin_rel).mkdir(parents=True, exist_ok=True)

    stanzas: list[str] = []
    for deb in sorted(debs, key=lambda p: p.name):
        dest = out_dir / pool_rel / deb.name
        if deb.resolve() != dest.resolve():
            shutil.copy2(deb, dest)
        raw = dest.read_bytes()
        control = extract_deb_control(dest)
        md5, sha1, sha256 = hashes(raw)
        rel_filename = (pool_rel / deb.name).as_posix()
        stanza = (
            f"{control}\n"
            f"Filename: {rel_filename}\n"
            f"Size: {len(raw)}\n"
            f"MD5sum: {md5}\n"
            f"SHA1: {sha1}\n"
            f"SHA256: {sha256}\n"
        )
        stanzas.append(stanza)

    packages_bytes = ("\n".join(stanzas) + "\n").encode("utf-8")
    packages_path = out_dir / bin_rel / "Packages"
    packages_gz_path = out_dir / bin_rel / "Packages.gz"
    packages_path.write_bytes(packages_bytes)

    gz_buf = BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, mtime=0) as gz:
        gz.write(packages_bytes)
    packages_gz_bytes = gz_buf.getvalue()
    packages_gz_path.write_bytes(packages_gz_bytes)

    date_str = timestamp_utc or dt.datetime.now(dt.timezone.utc).strftime(
        "%a, %d %b %Y %H:%M:%S UTC"
    )
    rel_entries = [
        (f"{component}/binary-{arch}/Packages", packages_bytes),
        (f"{component}/binary-{arch}/Packages.gz", packages_gz_bytes),
    ]
    md5_lines = []
    sha256_lines = []
    for rel_name, blob in rel_entries:
        md5, _, sha256 = hashes(blob)
        md5_lines.append(f" {md5} {len(blob):16d} {rel_name}")
        sha256_lines.append(f" {sha256} {len(blob):16d} {rel_name}")

    release_text = (
        "Origin: ELSOUL LABO B.V.\n"
        "Label: Soh APT Repository\n"
        f"Suite: {suite}\n"
        f"Codename: {suite}\n"
        f"Date: {date_str}\n"
        f"Architectures: {arch}\n"
        f"Components: {component}\n"
        "Description: Signed APT repository for Soh (zero-network local Japanese IME)\n"
        "MD5Sum:\n"
        + "\n".join(md5_lines)
        + "\nSHA256:\n"
        + "\n".join(sha256_lines)
        + "\n"
    )
    release_dir = out_dir / "dists" / suite
    release_path = release_dir / "Release"
    release_path.write_text(release_text, encoding="utf-8")

    if gpg_key:
        subprocess.run(
            [
                "gpg",
                "--batch",
                "--yes",
                "--local-user",
                gpg_key,
                "--armor",
                "--detach-sign",
                "--output",
                str(release_dir / "Release.gpg"),
                str(release_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "gpg",
                "--batch",
                "--yes",
                "--local-user",
                gpg_key,
                "--clearsign",
                "--output",
                str(release_dir / "InRelease"),
                str(release_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "gpg",
                "--batch",
                "--yes",
                "--export",
                "--output",
                str(out_dir / "elsoul-soh-archive-keyring.gpg"),
                gpg_key,
            ],
            check=True,
        )

    return release_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deb", type=Path, action="append", required=True, help="Path to .deb file(s)")
    ap.add_argument("--out", type=Path, required=True, help="Output APT repository root directory")
    ap.add_argument("--suite", default="stable")
    ap.add_argument("--component", default="main")
    ap.add_argument("--arch", default="amd64")
    ap.add_argument("--gpg-key", default=None, help="Optional GPG key ID/fingerprint for signing")
    ap.add_argument("--date", default=None, help="Optional fixed RFC-2822 UTC Date string")
    args = ap.parse_args()

    build_apt_repo(
        debs=args.deb,
        out_dir=args.out,
        suite=args.suite,
        component=args.component,
        arch=args.arch,
        gpg_key=args.gpg_key,
        timestamp_utc=args.date,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
