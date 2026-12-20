"""Generate every image / sound the redesigned UI needs (run once; the results are committed with the game).

    python tools/make_ui_assets.py                 # all UI shapes + backgrounds + sounds + portraits
    python tools/make_ui_assets.py --portrait-size 768

Writes into assets/ui/ (never touches assets/characters/ or assets/sounds/):
  shapes/  rr.png (rounded-rect 9-slice), rr_stroke.png (outline 9-slice), shadow.png and glow.png
           (soft 9-slices), circle.png, ring.png, chevron.png (arrow icon, points right)
  bg/      gradient.png, vignette.png, noise.png (tile), grid.png (tile), spot.png (radial light)
  sfx/     move.wav, click.wav (short, quiet UI ticks)
  portraits/ high-resolution copies of the character PNGs for the menu / Characters page, made from
           ../characters_original/ (fit inside a transparent square, centred, no crop, LANCZOS).
           If an original is missing, the 256 px game sprite is used instead (upscaled, with a note).

Only Pillow and numpy are needed. Everything is drawn procedurally: no downloaded art.
"""
import argparse
import math
import os
import struct
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UI = os.path.join(ROOT, "assets", "ui")
ORIGINALS = os.path.join(os.path.dirname(ROOT), "characters_original")
SPRITES = os.path.join(ROOT, "assets", "characters")

# 9-slice geometry shared with ui_kit.py (keep in sync): texture size and corner size in pixels
RR_TEX, RR_CORNER = 128, 32           # rr.png / rr_stroke.png: corner radius == RR_CORNER
SOFT_TEX, SOFT_PAD, SOFT_RADIUS = 256, 64, 32   # shadow.png / glow.png: blur margin + inner radius


def _save(img, *parts):
    path = os.path.join(UI, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, optimize=True)
    print(f"  {os.path.relpath(path, ROOT):40s} {img.size[0]}x{img.size[1]}  {os.path.getsize(path) / 1024:6.1f} KB")


def _supersampled(size, draw_fn, ss=4):
    """Draw white-on-transparent at ss x the size, then downsample with LANCZOS (smooth anti-aliasing)."""
    big = Image.new("L", (size[0] * ss, size[1] * ss), 0)
    draw_fn(ImageDraw.Draw(big), ss)
    alpha = big.resize(size, Image.LANCZOS)
    out = Image.new("RGBA", size, (255, 255, 255, 0))
    out.putalpha(alpha)
    return out


# ---------------------------------------------------------------- shapes
def make_shapes():
    s = RR_TEX
    _save(_supersampled((s, s), lambda d, k: d.rounded_rectangle((0, 0, s * k - 1, s * k - 1), RR_CORNER * k, 255)),
          "shapes", "rr.png")
    stroke = 5

    def ring_rr(d, k):
        d.rounded_rectangle((0, 0, s * k - 1, s * k - 1), RR_CORNER * k, 255)
        d.rounded_rectangle((stroke * k, stroke * k, (s - stroke) * k - 1, (s - stroke) * k - 1),
                            (RR_CORNER - stroke) * k, 0)
    _save(_supersampled((s, s), ring_rr), "shapes", "rr_stroke.png")

    # soft shadow / glow: a rounded rect inset by SOFT_PAD, blurred; the 9-slice border is SOFT_PAD + SOFT_RADIUS
    t = SOFT_TEX
    base = Image.new("L", (t, t), 0)
    ImageDraw.Draw(base).rounded_rectangle((SOFT_PAD, SOFT_PAD, t - SOFT_PAD - 1, t - SOFT_PAD - 1), SOFT_RADIUS, 255)
    soft = base.filter(ImageFilter.GaussianBlur(22))
    img = Image.new("RGBA", (t, t), (255, 255, 255, 0))
    img.putalpha(soft)
    _save(img, "shapes", "glow.png")
    shadow = Image.new("RGBA", (t, t), (0, 0, 0, 0))
    shadow.putalpha(soft)
    _save(shadow, "shapes", "shadow.png")

    c = 256
    _save(_supersampled((c, c), lambda d, k: d.ellipse((0, 0, c * k - 1, c * k - 1), 255)), "shapes", "circle.png")

    def ring(d, k):
        w = 12 * k
        d.ellipse((0, 0, c * k - 1, c * k - 1), 255)
        d.ellipse((w, w, c * k - 1 - w, c * k - 1 - w), 0)
    _save(_supersampled((c, c), ring), "shapes", "ring.png")

    def chevron(d, k):   # ">" shape drawn as two thick round-capped strokes, centred in the square
        w = 22 * k
        pts = [(0.38 * c * k, 0.22 * c * k), (0.64 * c * k, 0.5 * c * k), (0.38 * c * k, 0.78 * c * k)]
        d.line(pts, fill=255, width=w, joint="curve")
        for x, y in (pts[0], pts[2]):
            d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), 255)
    _save(_supersampled((c, c), chevron), "shapes", "chevron.png")


# ---------------------------------------------------------------- backgrounds
def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def make_backgrounds():
    w, h = 640, 360
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / (w - 1), y / (h - 1)
    bg, surface, prim = _hex("#0B0F1A"), _hex("#1A2442"), _hex("#3B82F6")
    # a soft light from the upper right plus a faint blue bloom low on the left: dark navy overall
    d1 = np.sqrt(((u - 0.78) * 1.6) ** 2 + (v - 0.30) ** 2)
    d2 = np.sqrt(((u - 0.12) * 1.6) ** 2 + (v - 0.95) ** 2)
    k1 = np.clip(1 - d1 / 0.95, 0, 1) ** 2.2
    k2 = np.clip(1 - d2 / 0.75, 0, 1) ** 2.5
    rgb = bg[None, None] + (surface - bg)[None, None] * k1[..., None] + (prim - bg)[None, None] * (0.10 * k2)[..., None]
    _save(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB"), "bg", "gradient.png")

    # vignette: transparent centre, dark edges (alpha only)
    s = 512
    y, x = np.mgrid[0:s, 0:s].astype(np.float32) / (s - 1)
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.7071
    a = np.clip((r - 0.45) / 0.55, 0, 1) ** 1.6 * 235
    vig = np.zeros((s, s, 4), np.uint8)
    vig[..., 3] = a.astype(np.uint8)
    vig[..., :3] = (4, 6, 12)
    _save(Image.fromarray(vig, "RGBA"), "bg", "vignette.png")

    # film-grain noise tile (white, very low alpha), seeded so the file is reproducible
    rng = np.random.default_rng(7)
    n = 256
    g = rng.normal(0.0, 1.0, (n, n))
    noise = np.zeros((n, n, 4), np.uint8)
    noise[..., :3] = 255
    noise[..., 3] = np.clip(np.abs(g) * 9, 0, 40).astype(np.uint8)
    _save(Image.fromarray(noise, "RGBA"), "bg", "noise.png")

    # grid tile: thin lines with a brighter dot at the crossing (tiles seamlessly)
    t = 128
    grid = Image.new("RGBA", (t, t), (255, 255, 255, 0))
    d = ImageDraw.Draw(grid)
    d.line((0, 0, t - 1, 0), fill=(255, 255, 255, 26), width=2)
    d.line((0, 0, 0, t - 1), fill=(255, 255, 255, 26), width=2)
    d.ellipse((-4, -4, 4, 4), fill=(255, 255, 255, 70))
    for cx, cy in ((t, 0), (0, t), (t, t)):
        d.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(255, 255, 255, 70))
    _save(grid, "bg", "grid.png")

    # radial spot (white, alpha falls off smoothly): showroom light and card glow
    s = 512
    y, x = np.mgrid[0:s, 0:s].astype(np.float32) / (s - 1)
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.5
    a = np.clip(1 - r, 0, 1) ** 2.0 * 255
    spot = np.zeros((s, s, 4), np.uint8)
    spot[..., :3] = 255
    spot[..., 3] = a.astype(np.uint8)
    _save(Image.fromarray(spot, "RGBA"), "bg", "spot.png")


# ---------------------------------------------------------------- sounds
def _write_wav(name, samples, rate=44100):
    path = os.path.join(UI, "sfx", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = np.clip(samples, -1, 1)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(b"".join(struct.pack("<h", int(v * 32767)) for v in data))
    print(f"  {os.path.relpath(path, ROOT):40s} {len(samples) / rate * 1000:.0f} ms  {os.path.getsize(path) / 1024:.1f} KB")


def make_sounds():
    rate = 44100

    def tick(freq, dur, decay, level):
        t = np.arange(int(rate * dur)) / rate
        env = np.exp(-t / decay) * np.clip(t / 0.002, 0, 1)
        return level * env * (np.sin(2 * math.pi * freq * t) + 0.25 * np.sin(2 * math.pi * freq * 2.01 * t))
    _write_wav("move.wav", tick(1650, 0.05, 0.009, 0.35))
    _write_wav("click.wav", tick(980, 0.08, 0.016, 0.45) + tick(1960, 0.08, 0.008, 0.15))


# ---------------------------------------------------------------- portraits
def fit_square(img, size):
    """Fit inside a transparent size x size canvas, centred, no crop, LANCZOS."""
    img = img.convert("RGBA")
    k = size / max(img.size)
    w, h = max(1, round(img.width * k)), max(1, round(img.height * k))
    small = img.resize((w, h), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(small, ((size - w) // 2, (size - h) // 2))
    return canvas


def make_portraits(size):
    # the file names come from the CHARACTERS table in ursina_app.py (players and their enemies)
    sys.path.insert(0, ROOT)
    names = []
    try:
        import ast
        src = open(os.path.join(ROOT, "ursina_app.py"), encoding="utf-8").read()
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CHARACTERS":
                table = ast.literal_eval(node.value)
                for info in table.values():
                    names += [info["file"], info["enemy_file"]]
    except Exception as exc:  # pragma: no cover
        print("could not read CHARACTERS from ursina_app.py:", exc)
    for fname in names:
        src = os.path.join(ORIGINALS, fname)
        if not os.path.isfile(src):
            src = os.path.join(SPRITES, fname)
            if not os.path.isfile(src):
                print(f"  skip {fname}: no original and no sprite")
                continue
            print(f"  note: {fname} has no original in characters_original/, upscaling the 256 px sprite")
        _save(fit_square(Image.open(src), size), "portraits", fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portrait-size", type=int, default=512)
    ap.add_argument("--skip-portraits", action="store_true")
    args = ap.parse_args()
    print("shapes:")
    make_shapes()
    print("backgrounds:")
    make_backgrounds()
    print("sounds:")
    make_sounds()
    if not args.skip_portraits:
        print(f"portraits ({args.portrait_size} px):")
        make_portraits(args.portrait_size)


if __name__ == "__main__":
    main()
