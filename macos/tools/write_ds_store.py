#!/usr/bin/env python3
"""Deterministic headless macOS Finder `.DS_Store` writer for Soh `.dmg` images.

Writes a single-leaf `Bud1` `.DS_Store` configuring Finder Icon View, window
bounds (660x420 content area), hidden toolbar/sidebar/statusbar/pathbar,
Retina `.background/background.png` picture bookmark (`pBBk`) + HFS+ Alias v2
(`icvp.backgroundImageAlias`), and exact icon positions (`Iloc`) — with zero
dependency on GUI `Finder` / AppleScript / TCC Automation permissions so local
builds and headless GitHub Actions macOS runners produce identical layouts.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import plistlib
import struct
import time

MAC_EPOCH_OFFSET = 2082844800  # Seconds between 1904-01-01 and 1970-01-01


def _encode_pascal(text: str, field_len: int) -> bytes:
    raw = text.encode("utf-8")[: field_len - 1]
    return bytes([len(raw)]) + raw + b"\x00" * (field_len - 1 - len(raw))


def _alias_tag(tag_type: int, payload: bytes) -> bytes:
    out = struct.pack(">hH", tag_type, len(payload)) + payload
    if len(payload) % 2 == 1:
        out += b"\x00"
    return out


def build_hfs_alias_v2(mount_dir: Path, vol_name: str, bg_rel: str) -> bytes:
    """Build a minimal macOS Carbon AliasRecord v2 pointing to `<mount_dir>/<bg_rel>`."""
    bg_path = mount_dir / bg_rel
    parent_path = bg_path.parent

    vol_stat = os.stat(mount_dir)
    parent_stat = os.stat(parent_path)
    bg_stat = os.stat(bg_path)

    vol_ctime = int(getattr(vol_stat, "st_birthtime", vol_stat.st_mtime)) + MAC_EPOCH_OFFSET
    bg_ctime = int(getattr(bg_stat, "st_birthtime", bg_stat.st_mtime)) + MAC_EPOCH_OFFSET

    parent_cnid = int(parent_stat.st_ino) & 0xFFFFFFFF
    file_cnid = int(bg_stat.st_ino) & 0xFFFFFFFF
    fname = bg_path.name

    # Extra tags: 0 = parent dir name, 1 = CNID path, 2 = Carbon path,
    # 14 = UTF-16 filename, 15 = UTF-16 volname, 18 = POSIX path inside volume,
    # 19 = volume mount point POSIX path, -1 = end.
    tags = bytearray()
    tags += _alias_tag(0, parent_path.name.encode("utf-8"))
    tags += _alias_tag(1, struct.pack(">I", parent_cnid))

    fname_u16 = fname.encode("utf-16-be")
    tags += _alias_tag(14, struct.pack(">H", len(fname)) + fname_u16)
    vol_u16 = vol_name.encode("utf-16-be")
    tags += _alias_tag(15, struct.pack(">H", len(vol_name)) + vol_u16)

    posix_rel = "/" + bg_rel.lstrip("/")
    tags += _alias_tag(18, posix_rel.encode("utf-8"))
    tags += _alias_tag(19, f"/Volumes/{vol_name}".encode("utf-8"))
    tags += struct.pack(">hH", -1, 0)

    total_size = 150 + len(tags)
    header = struct.pack(
        ">4sHHH28sI2sHI64sII4s4shhI2s10s",
        b"\x00\x00\x00\x00",  # userType
        total_size,
        2,  # Alias version 2
        0,  # aliasKind = 0 (file)
        _encode_pascal(vol_name, 28),
        vol_ctime & 0xFFFFFFFF,
        b"H+",  # HFS+ signature
        5,  # removable/ejectable disk image type
        parent_cnid,
        _encode_pascal(fname, 64),
        file_cnid,
        bg_ctime & 0xFFFFFFFF,
        b"\x00\x00\x00\x00",
        b"\x00\x00\x00\x00",
        -1,  # nlvlFrom
        -1,  # nlvlTo
        0x00000D02,  # volume attributes
        b"\x00\x00",  # FS ID
        b"\x00" * 10,
    )
    assert len(header) == 150, f"unexpected alias header size {len(header)}"
    return header + bytes(tags)


def encode_record(filename: str, code: bytes, dtype: bytes, value: object) -> bytes:
    assert len(code) == 4 and len(dtype) == 4
    fn_u16 = filename.encode("utf-16-be")
    out = bytearray()
    out += struct.pack(">I", len(fn_u16) // 2)
    out += fn_u16
    out += code
    out += dtype
    if dtype == b"bool":
        out += b"\x01" if value else b"\x00"
    elif dtype in (b"long", b"shor"):
        out += struct.pack(">I", int(value))
    elif dtype == b"type":
        assert isinstance(value, (bytes, bytearray)) and len(value) == 4
        out += bytes(value)
    elif dtype == b"blob":
        assert isinstance(value, (bytes, bytearray))
        out += struct.pack(">I", len(value)) + bytes(value)
    elif dtype == b"ustr":
        assert isinstance(value, str)
        u = value.encode("utf-16-be")
        out += struct.pack(">I", len(u) // 2) + u
    else:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    return bytes(out)


def build_bud1_ds_store(records: list[tuple[str, bytes, bytes, object]]) -> bytes:
    # Sort case-insensitively by UTF-16BE code units, then 4-char record code.
    sorted_recs = sorted(
        records,
        key=lambda r: (r[0].lower().encode("utf-16-be"), r[1]),
    )

    leaf_body = bytearray()
    leaf_body += struct.pack(">II", 0, len(sorted_recs))
    for fn, code, dtype, val in sorted_recs:
        leaf_body += encode_record(fn, code, dtype, val)

    # Choose power-of-two leaf block size (at least 4096 = 2^12).
    leaf_pow = 12
    while (1 << leaf_pow) < len(leaf_body):
        leaf_pow += 1
    leaf_size = 1 << leaf_pow
    leaf_offset = leaf_size  # aligned to 2^leaf_pow (e.g. 0x1000)

    alloc_pow = 11  # 2048 bytes for allocator directory
    alloc_size = 1 << alloc_pow
    alloc_offset = leaf_offset + leaf_size  # e.g. 0x2000 (multiple of 0x800)

    dsdb_pow = 5  # 32 bytes
    dsdb_offset = 0x0040  # multiple of 32; 0x0000..0x0020 is Bud1 header

    # Block table: 0 = allocator block, 1 = DSDB superblock, 2 = root B-tree leaf
    block_addrs = [
        alloc_offset | alloc_pow,
        dsdb_offset | dsdb_pow,
        leaf_offset | leaf_pow,
    ]

    # Compute exact buddy free lists covering unused intervals up to 2^31.
    used_intervals = sorted([
        (0x0000, 0x0020),  # Bud1 prologue
        (dsdb_offset, dsdb_offset + (1 << dsdb_pow)),
        (leaf_offset, leaf_offset + leaf_size),
        (alloc_offset, alloc_offset + alloc_size),
    ])

    free_buckets: list[list[int]] = [[] for _ in range(32)]

    def add_free_range(start: int, end: int) -> None:
        cur = start
        while cur < end:
            rem = end - cur
            # Largest 2^k dividing cur (or 2^30 if cur == 0) that fits in rem
            max_k = 30
            while max_k > 5 and ((cur & ((1 << max_k) - 1)) != 0 or (1 << max_k) > rem):
                max_k -= 1
            while (1 << max_k) > rem:
                max_k -= 1
            free_buckets[max_k].append(cur)
            cur += 1 << max_k

    cursor = 0
    limit = 1 << (leaf_pow + 1)  # e.g. 0x2000 -> cover up to next power of two
    while limit < alloc_offset + alloc_size:
        limit <<= 1
    for u_start, u_end in used_intervals:
        if cursor < u_start:
            add_free_range(cursor, u_start)
        cursor = u_end
    if cursor < limit:
        add_free_range(cursor, limit)
    p = limit
    k = 0
    while (1 << k) < p:
        k += 1
    while k < 31:
        free_buckets[k].append(1 << k)
        k += 1

    # Serialize allocator block (Block 0)
    alloc_buf = bytearray()
    alloc_buf += struct.pack(">II", len(block_addrs), 0)
    padded_addrs = block_addrs + [0] * (256 - len(block_addrs))
    for a in padded_addrs:
        alloc_buf += struct.pack(">I", a)
    # Directory table: 1 entry -> "DSDB" -> block_id 1
    alloc_buf += struct.pack(">IB4sI", 1, 4, b"DSDB", 1)
    # 32 free-list buckets (k = 0..31)
    for bucket in free_buckets:
        alloc_buf += struct.pack(">I", len(bucket))
        for off in bucket:
            alloc_buf += struct.pack(">I", off)
    assert len(alloc_buf) <= alloc_size, "allocator block overflow"
    alloc_buf += b"\x00" * (alloc_size - len(alloc_buf))

    # Serialize DSDB superblock (Block 1)
    dsdb_buf = struct.pack(">IIIII", 2, 0, len(sorted_recs), 1, leaf_size)
    dsdb_buf += b"\x00" * ((1 << dsdb_pow) - len(dsdb_buf))

    # Assemble full Bud1 file (4-byte alignment prefix + arena)
    arena_len = alloc_offset + alloc_size
    arena = bytearray(arena_len)
    # Bud1 prologue at arena offset 0x0000..0x0020
    arena[0:32] = struct.pack(
        ">4sIII16s",
        b"Bud1",
        alloc_offset,
        alloc_size,
        alloc_offset,
        b"\x00" * 16,
    )
    arena[dsdb_offset : dsdb_offset + len(dsdb_buf)] = dsdb_buf
    arena[leaf_offset : leaf_offset + len(leaf_body)] = leaf_body
    arena[alloc_offset : alloc_offset + alloc_size] = alloc_buf

    return struct.pack(">I", 1) + bytes(arena)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mount-dir", required=True)
    parser.add_argument("--vol-name", required=True)
    parser.add_argument("--bookmark-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    mount_dir = Path(args.mount_dir)
    bookmark_bytes = Path(args.bookmark_file).read_bytes()
    alias_bytes = build_hfs_alias_v2(mount_dir, args.vol_name, ".background/background.png")

    # Window outer bounds: 660x420 content + 28pt titlebar = 660x448
    win_left, win_top = 180, 120
    win_w, win_h = 660, 448

    bwsp = plistlib.dumps(
        {
            "ContainerShowSidebar": False,
            "PreviewPaneVisibility": False,
            "ShowPathbar": False,
            "ShowSidebar": False,
            "ShowStatusBar": False,
            "ShowTabView": False,
            "ShowToolbar": False,
            "WindowBounds": f"{{{{{win_left}, {win_top}}}, {{{win_w}, {win_h}}}}}",
        },
        fmt=plistlib.FMT_BINARY,
    )

    icvp = plistlib.dumps(
        {
            "arrangeBy": "none",
            "backgroundColorBlue": 0.133,
            "backgroundColorGreen": 0.098,
            "backgroundColorRed": 0.090,
            "backgroundImageAlias": alias_bytes,
            "backgroundType": 2,
            "gridOffsetX": 0.0,
            "gridOffsetY": 0.0,
            "gridSpacing": 100.0,
            "iconSize": 96.0,
            "labelOnBottom": True,
            "showIconPreview": True,
            "showItemInfo": False,
            "textSize": 13.0,
            "viewOptionsVersion": 1,
        },
        fmt=plistlib.FMT_BINARY,
    )

    fwi0 = struct.pack(
        ">hhhh4sHBB",
        win_top,
        win_left,
        win_top + win_h,
        win_left + win_w,
        b"icnv",
        0,
        0,
        0,
    )

    def iloc(x: int, y: int) -> bytes:
        return struct.pack(">IIII", x, y, 0xFFFFFFFF, 0)

    records: list[tuple[str, bytes, bytes, object]] = [
        (".", b"ICVO", b"bool", True),
        (".", b"bwsp", b"blob", bwsp),
        (".", b"fwi0", b"blob", fwi0),
        (".", b"fwsw", b"long", 170),
        (".", b"fwvh", b"shor", 420),
        (".", b"icvp", b"blob", icvp),
        (".", b"pBBk", b"blob", bookmark_bytes),
        (".", b"vSrn", b"long", 1),
        ("Install Soh.pkg", b"Iloc", b"blob", iloc(205, 198)),
        ("README.txt", b"Iloc", b"blob", iloc(455, 198)),
        # Park dot-entries far off-canvas so even users with AppleShowAllFiles=TRUE
        # see only the two clean stage icons inside the 660x420 window.
        (".VolumeIcon.icns", b"Iloc", b"blob", iloc(980, 900)),
        (".background", b"Iloc", b"blob", iloc(980, 980)),
        (".fseventsd", b"Iloc", b"blob", iloc(980, 1060)),
        (".Trashes", b"Iloc", b"blob", iloc(980, 1140)),
    ]

    ds_bytes = build_bud1_ds_store(records)
    Path(args.output).write_bytes(ds_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
