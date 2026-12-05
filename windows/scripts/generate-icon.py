#!/usr/bin/env python3
"""Generate multi-resolution Windows ICO from Soh's official 1024x1024 brand icon."""

from pathlib import Path
import sys
from PIL import Image


SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "assets/brand/soh-icon-1024.png"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "windows/assets/soh.ico"

    if not src.is_file():
        print(f"error: source icon not found: {src}", file=sys.stderr)
        return 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGBA")
    # Save multi-resolution ICO with high-quality Lanczos resampling.
    im.save(dst, format="ICO", sizes=SIZES)
    print(f"generated {dst} ({dst.stat().st_size} bytes, sizes={[s[0] for s in SIZES]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
