#!/usr/bin/env python3
"""Generate HiDPI 24-bit BMP wizard artwork for Soh's Windows Inno Setup installer.

Outputs:
  - windows/assets/wizard-sidebar.bmp (328x628, 2x HiDPI of Inno Setup 164x314)
  - windows/assets/wizard-small.bmp   (110x110, 2x HiDPI of Inno Setup 55x55)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFilter


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    scale = 4
    w, h = size[0] * scale, size[1] * scale
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius * scale, fill=255)
    return mask.resize(size, Image.Resampling.LANCZOS)


def paste_rounded_icon(
    canvas: Image.Image,
    icon_src: Image.Image,
    box: tuple[int, int, int],
    radius: int,
    shadow_blur: int = 12,
) -> None:
    x, y, sz = box
    resized = icon_src.resize((sz, sz), Image.Resampling.LANCZOS)
    mask = rounded_mask((sz, sz), radius)

    # Drop shadow
    pad = shadow_blur * 2 + 6
    sh = Image.new("RGBA", (sz + pad * 2, sz + pad * 2), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh)
    sh_draw.rounded_rectangle(
        (pad, pad + 4, pad + sz - 1, pad + sz + 3),
        radius=radius,
        fill=(0, 0, 0, 135),
    )
    sh = sh.filter(ImageFilter.GaussianBlur(shadow_blur))
    canvas.alpha_composite(sh, (x - pad, y - pad))

    # Rounded icon
    clipped = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    clipped.paste(resized, (0, 0), mask)

    # Subtle 1px specular border
    border = Image.new("RGBA", (sz * 2, sz * 2), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(border)
    bdraw.rounded_rectangle(
        (1, 1, sz * 2 - 2, sz * 2 - 2),
        radius=radius * 2,
        outline=(255, 255, 255, 58),
        width=2,
    )
    border = border.resize((sz, sz), Image.Resampling.LANCZOS)
    clipped.alpha_composite(border)
    canvas.alpha_composite(clipped, (x, y))


def generate_sidebar(icon_src: Image.Image) -> Image.Image:
    w, h = 328, 628
    canvas = Image.new("RGBA", (w, h), (18, 19, 26, 255))
    px = canvas.load()

    # Deep obsidian vertical gradient + warm Hinomaru ruby ambient glow around icon
    cx, cy = w * 0.5, 210.0
    max_r = 250.0
    for y in range(h):
        t = y / (h - 1)
        br = 16.0 + 7.0 * t
        bg = 17.0 + 8.0 * t
        bb = 23.0 + 12.0 * t
        for x in range(w):
            d = math.hypot(x - cx, y - cy)
            if d < max_r:
                g = (1.0 - d / max_r) ** 2.1
                r = min(255, int(br + 54.0 * g))
                gr = min(255, int(bg + 13.0 * g))
                b = min(255, int(bb + 18.0 * g))
            else:
                r, gr, b = int(br), int(bg), int(bb)
            px[x, y] = (r, gr, b, 255)

    # Subtle architectural accent rings behind the icon
    ring_layer = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(ring_layer)
    for rad, alpha in ((175, 26), (235, 15)):
        rdraw.ellipse(
            (int(cx * 2 - rad * 2), int(cy * 2 - rad * 2), int(cx * 2 + rad * 2), int(cy * 2 + rad * 2)),
            outline=(232, 82, 95, alpha),
            width=2,
        )
    # Bottom ruby accent bar
    rdraw.rounded_rectangle((72 * 2, (h - 46) * 2, (w - 72) * 2, (h - 42) * 2), radius=4, fill=(214, 56, 70, 190))
    ring_layer = ring_layer.resize((w, h), Image.Resampling.LANCZOS)
    canvas.alpha_composite(ring_layer)

    icon_sz = 148
    paste_rounded_icon(
        canvas,
        icon_src,
        ((w - icon_sz) // 2, int(cy - icon_sz // 2), icon_sz),
        radius=34,
        shadow_blur=16,
    )
    return canvas.convert("RGB")


def generate_small(icon_src: Image.Image) -> Image.Image:
    # Inno Setup top-right header sits on a white header bar in modern WizardStyle.
    w, h = 110, 110
    canvas = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    icon_sz = 92
    paste_rounded_icon(
        canvas,
        icon_src,
        ((w - icon_sz) // 2, (h - icon_sz) // 2, icon_sz),
        radius=21,
        shadow_blur=5,
    )
    return canvas.convert("RGB")


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "assets/brand/soh-icon-1024.png"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "windows/assets"

    if not src.is_file():
        print(f"error: source icon not found: {src}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    icon_src = Image.open(src).convert("RGBA")

    sidebar_path = out_dir / "wizard-sidebar.bmp"
    small_path = out_dir / "wizard-small.bmp"
    generate_sidebar(icon_src).save(sidebar_path, format="BMP")
    generate_small(icon_src).save(small_path, format="BMP")

    print(f"generated {sidebar_path} ({sidebar_path.stat().st_size} bytes)")
    print(f"generated {small_path} ({small_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
