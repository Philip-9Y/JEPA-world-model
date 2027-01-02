"""Generate the JEPA-Grasp software icon (inspired by the white/silver arm photo).

Creates assets/jepa_grasp_icon.png (512) and assets/jepa_grasp_icon.ico (multi-size)
with Pillow only. Run:
  .\.venv\Scripts\python.exe scripts\make_jepa_icon.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"


def _rounded_mask(size: int, radius: int) -> Image.Image:
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    return m


def make(size: int = 1024) -> Image.Image:
    S = 1024
    # dark navy gradient rounded-square background
    bg = Image.new("RGB", (S, S), "#081625")
    px = bg.load()
    for y in range(S):
        for x in range(0, S, 8):
            t = (x * 0.35 + y) / (S * 1.35)
            r = int(8 + 14 * t); g = int(24 + 30 * t); b = int(42 + 48 * t)
            for k in range(8):
                if x + k < S:
                    px[x + k, y] = (r, g, b)
    im = bg.convert("RGBA")
    # soft blue halo behind arm
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((120, 180, 820, 880), fill=(45, 125, 200, 60))
    glow = glow.filter(ImageFilter.GaussianBlur(110))
    im.alpha_composite(glow)
    d = ImageDraw.Draw(im)

    silver = (226, 233, 242, 255)
    silver_hi = (255, 255, 255, 255)
    silver_lo = (168, 181, 197, 255)
    black = (17, 23, 32, 255)
    black2 = (37, 45, 58, 255)
    accent = (255, 146, 54, 255)

    def capsule(a, b, width, fill, outline=None, ow=0):
        if outline:
            d.line([a, b], fill=outline, width=width + ow * 2)
            for p in (a, b): d.ellipse((p[0]-width/2-ow, p[1]-width/2-ow, p[0]+width/2+ow, p[1]+width/2+ow), fill=outline)
        d.line([a, b], fill=fill, width=width)
        for p in (a, b): d.ellipse((p[0]-width/2, p[1]-width/2, p[0]+width/2, p[1]+width/2), fill=fill)

    def joint(c, r):
        x, y = c
        d.ellipse((x-r, y-r, x+r, y+r), fill=black)
        d.ellipse((x-r*.82, y-r*.82, x+r*.82, y+r*.82), fill=black2)
        d.ellipse((x-r*.62, y-r*.62, x+r*.62, y+r*.62), fill=(59, 70, 85, 255))
        d.ellipse((x-r*.44, y-r*.44, x+r*.44, y+r*.44), fill=black)
        for dx, dy in [(-.48, -.48), (.48, -.48), (-.48, .48), (.48, .48)]:
            d.ellipse((x + dx*r*.62 - 6, y + dy*r*.62 - 6, x + dx*r*.62 + 6, y + dy*r*.62 + 6), fill=(150, 163, 180, 255))

    # base: silver housing + black foot
    d.rounded_rectangle((430, 800, 800, 940), radius=26, fill=black)
    d.rounded_rectangle((465, 770, 765, 900), radius=24, fill=silver_lo)
    d.rounded_rectangle((485, 755, 745, 875), radius=22, fill=silver)
    d.rounded_rectangle((510, 760, 720, 800), radius=16, fill=(245, 248, 252, 255))
    # black side accent on base
    d.rounded_rectangle((720, 800, 780, 835), radius=12, fill=black2)

    # lower link (from base shoulder up-right)
    a = (640, 680); b = (790, 420)
    capsule(a, b, 104, silver, outline=black2, ow=10)
    capsule((a[0]-26, a[1]-8), (b[0]-26, b[1]-8), 22, silver_hi)
    capsule((a[0]+34, a[1]+14), (b[0]+34, b[1]+14), 16, silver_lo)
    joint(a, 104)
    joint(b, 94)

    # upper link (left-up)
    c = (450, 300)
    capsule(b, c, 88, silver, outline=black2, ow=9)
    capsule((b[0]-18, b[1]-26), (c[0]+10, c[1]-26), 20, silver_hi)
    capsule((b[0]+30, b[1]+12), (c[0]+38, c[1]+12), 14, silver_lo)
    joint(c, 80)

    # small wrist + gripper hub
    w = (380, 365)
    d.line([c, w], fill=black2, width=58)
    d.line([c, w], fill=silver_lo, width=40)
    d.ellipse((w[0]-62, w[1]-62, w[0]+62, w[1]+62), fill=black)
    d.ellipse((w[0]-47, w[1]-47, w[0]+47, w[1]+47), fill=black2)
    d.ellipse((w[0]-22, w[1]-22, w[0]+22, w[1]+22), fill=(75, 87, 104, 255))

    # two curved gripper fingers (black body + silver tip)
    def finger(points, width=44):
        for i in range(len(points)-1):
            d.line([points[i], points[i+1]], fill=black, width=width + 10)
            for p in (points[i], points[i+1]): d.ellipse((p[0]-width/2-5, p[1]-width/2-5, p[0]+width/2+5, p[1]+width/2+5), fill=black)
        for i in range(len(points)-1):
            d.line([points[i], points[i+1]], fill=silver, width=width)
            for p in (points[i], points[i+1]): d.ellipse((p[0]-width/2, p[1]-width/2, p[0]+width/2, p[1]+width/2), fill=silver)
    finger([(340, 390), (295, 455), (285, 535), (315, 590)])
    finger([(405, 410), (385, 490), (405, 560), (450, 595)])
    # darker gripper tips
    d.ellipse((285, 555, 335, 610), fill=black2); d.ellipse((415, 560, 465, 610), fill=black2)

    # orange cube being grasped (accent, like a small grasp target)
    cx, cy, r = 565, 630, 62
    d.polygon([(cx, cy-r), (cx+r, cy-r*.38), (cx+r, cy+r*.42), (cx, cy+r), (cx-r, cy+r*.42), (cx-r, cy-r*.38)], fill=accent)
    d.polygon([(cx, cy-r), (cx+r, cy-r*.38), (cx, cy), (cx-r, cy-r*.38)], fill=(255, 190, 100, 255))
    d.polygon([(cx-r, cy-r*.38), (cx, cy), (cx, cy+r), (cx-r, cy+r*.42)], fill=(214, 108, 32, 255))
    d.polygon([(cx+r, cy-r*.38), (cx, cy), (cx, cy+r), (cx+r, cy+r*.42)], fill=(244, 133, 43, 255))

    # subtle bottom brand mark
    d.rounded_rectangle((80, 880, 250, 940), radius=16, fill=(18, 48, 78, 220))
    d.text((104, 893), "JEPA", fill=(169, 221, 255, 255))

    im = im.resize((size, size), Image.Resampling.LANCZOS)
    mask = _rounded_mask(size, int(size * .20))
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0)); out.paste(im, (0, 0), mask)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    im = make(1024)
    im.save(OUT / "jepa_grasp_icon.png")
    im.resize((512, 512), Image.Resampling.LANCZOS).save(OUT / "jepa_grasp_icon_512.png")
    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    im.save(OUT / "jepa_grasp_icon.ico", format="ICO", sizes=sizes)
    print("wrote", OUT / "jepa_grasp_icon.png", OUT / "jepa_grasp_icon.ico")


if __name__ == "__main__":
    main()
