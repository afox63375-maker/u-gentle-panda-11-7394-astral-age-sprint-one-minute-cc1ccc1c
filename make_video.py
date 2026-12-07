#!/usr/bin/env python3
"""Astra's Sigil — procedural video generator for the Astral Age pilot.

Every pixel is generated here from scratch with numpy + PIL: nebula noise,
starfields, a hooded traveller silhouette, sigils, chrome geometry and a
synthwave sun. No footage, no stock, no borrowed art. Renders 8 shots of
3.75 s each (30 s total at 24 fps, 1080x1920) and pipes raw frames to ffmpeg.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 24
SHOT_SECONDS = 3.75
N_SHOTS = 8
FRAMES_PER_SHOT = int(SHOT_SECONDS * FPS)  # 90
TOTAL_FRAMES = N_SHOTS * FRAMES_PER_SHOT  # 720

FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ---------------------------------------------------------------- palettes
def build_lut(stops):
    """stops: list of (position 0..1, (r, g, b)). Returns a 256x3 uint8 table."""
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.stack([np.interp(xs, pos, cols[:, c]) for c in range(3)], axis=1)
    return np.clip(lut, 0, 255).astype(np.uint8)


PALETTES = {
    "violet": [(0.00, (6, 4, 22)), (0.30, (32, 12, 68)), (0.55, (88, 30, 110)),
               (0.75, (168, 54, 120)), (0.90, (238, 120, 110)), (1.00, (255, 205, 150))],
    "teal": [(0.00, (3, 10, 26)), (0.30, (10, 40, 70)), (0.55, (16, 92, 110)),
             (0.78, (40, 160, 150)), (0.92, (150, 220, 190)), (1.00, (255, 240, 190))],
    "magenta": [(0.00, (10, 3, 26)), (0.30, (52, 10, 72)), (0.55, (110, 24, 96)),
                (0.78, (190, 60, 120)), (0.92, (250, 140, 140)), (1.00, (255, 220, 170))],
    "sunset": [(0.00, (12, 4, 30)), (0.30, (60, 16, 70)), (0.55, (130, 40, 80)),
               (0.78, (220, 90, 70)), (0.92, (255, 170, 90)), (1.00, (255, 230, 160))],
    "aurora": [(0.00, (4, 8, 30)), (0.30, (14, 34, 76)), (0.55, (24, 70, 110)),
               (0.78, (60, 130, 140)), (0.92, (140, 220, 190)), (1.00, (230, 250, 220))],
}


def nebula(seed, palette_name, brightness=1.0):
    """Soft multi-octave noise clouds mapped through a colour palette.

    Built at half resolution (clouds are soft by nature) then upscaled.
    """
    rng = np.random.default_rng(seed)
    hw, hh = W // 2, H // 2
    acc = np.zeros((hh, hw), dtype=np.float32)
    total = 0.0
    for gw, gh, amp in ((26, 46, 1.0), (13, 23, 0.55), (52, 92, 0.20)):
        small = (rng.random((gh, gw)) * 255).astype(np.uint8)
        layer = np.asarray(
            Image.fromarray(small).resize((hw, hh), Image.BICUBIC),
            dtype=np.float32) / 255.0
        acc += amp * np.power(layer, 1.5)
        total += amp
    n = acc / total
    n = (n - n.min()) / (n.max() - n.min() + 1e-6)
    n = np.clip(n * brightness, 0.0, 1.0)
    lut = build_lut(PALETTES[palette_name])
    img = Image.fromarray(lut[(n * 255).astype(np.uint8)])
    return img.resize((W, H), Image.BICUBIC)


def starfield(seed, count=430, dim=0.75):
    """Sharp glowing stars on a black canvas, returned as an RGB image."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    xs = rng.integers(0, W, count)
    ys = rng.integers(0, H, count)
    br = (rng.random(count) ** 2.2) * 255.0 * dim
    rad = rng.choice([1, 1, 1, 2, 2, 3], count)
    tint = rng.random(count)
    for x, y, b, r, tn in zip(xs, ys, br, rad, tint):
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        yy, xx = np.mgrid[y0 - y:y1 - y, x0 - x:x1 - x]
        g = np.exp(-(xx ** 2 + yy ** 2) / max(0.5, (r * 0.75)) ** 2)
        arr[y0:y1, x0:x1, 0] += g * b * (0.85 + 0.15 * tn)
        arr[y0:y1, x0:x1, 1] += g * b * (0.85 + 0.15 * (1 - tn))
        arr[y0:y1, x0:x1, 2] += g * b
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def soft_glow(layer, radius=24):
    """Blur a layer at half size for speed, then bring it back up."""
    w, h = layer.size
    small = layer.resize((max(1, w // 2), max(1, h // 2)), Image.BICUBIC)
    return small.filter(ImageFilter.GaussianBlur(max(1, radius // 2))).resize((w, h), Image.BICUBIC)


# ---------------------------------------------------------------- figures
def draw_traveller(scale, pose="idle", rim=(120, 220, 255), seed=7,
                  cx=None, feet_y=None):
    """A hooded traveller silhouette as an RGBA full-canvas layer.

    scale: figure height as a fraction of H. pose: idle | raise | cast | hold.
    The figure is drawn dark with a thin neon rim-light halo behind it, plus
    two faint glowing eyes inside the hood. cx / feet_y place the figure.
    """
    cx = W // 2 if cx is None else cx
    feet = int(H * 0.88) if feet_y is None else feet_y
    hgt = int(H * scale)
    u = hgt / 100.0  # local unit: figure is 100 units tall

    def P(x, y):
        return (cx + x * u, feet + y * u)

    # Cloak: wide shoulders flaring to a wavy hem at the feet.
    cloak = [P(-15, -74), P(-13, -78), P(0, -80), P(13, -78), P(15, -74),
             P(24, -40), P(30, -6), P(26, 0), P(13, -3), P(0, 0),
             P(-13, -3), P(-26, 0), P(-30, -6), P(-24, -40)]
    hood = [P(-9, -96), P(-7, -104), P(0, -108), P(7, -104), P(9, -96),
            P(8, -84), P(-8, -84)]
    # Arms depend on the pose; each arm is its own polygon.
    arms = []
    if pose == "raise":
        arms = [[P(12, -72), P(24, -92), P(24, -104), P(20, -108),
                 P(16, -96), P(10, -78)]]
        hand = P(22, -106)
    elif pose == "cast":
        arms = [[P(-12, -72), P(-30, -80), P(-42, -76), P(-40, -70), P(-14, -66)],
                [P(12, -72), P(30, -80), P(42, -76), P(40, -70), P(14, -66)]]
        hand = None
    elif pose == "hold":
        arms = [[P(-12, -70), P(-20, -52), P(-8, -44), P(0, -46), P(8, -44),
                 P(20, -52), P(12, -70)]]
        hand = P(0, -46)
    else:  # idle
        arms = [[P(-13, -72), P(-19, -44), P(-16, -20), P(-11, -22), P(-10, -48)],
                [P(13, -72), P(19, -44), P(16, -20), P(11, -22), P(10, -48)]]
        hand = None
    shapes = [cloak, hood] + arms

    # Rim-light halo: the same shapes in neon, lightly blurred, drawn first.
    halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dh = ImageDraw.Draw(halo)
    for shape in shapes:
        dh.polygon(shape, fill=rim + (255,))
    halo = soft_glow(halo, 8)

    # The dark body itself, drawn on top so only a thin rim shows.
    body = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(body)
    for shape in shapes:
        d.polygon(shape, fill=(10, 7, 24, 255))
    # Hood opening: a deeper shadow with two glowing eyes.
    d.ellipse([P(-5.5, -97)[0], P(-5.5, -97)[1], P(5.5, -86)[0], P(5.5, -86)[1]],
              fill=(2, 2, 8, 255))
    for ex in (-2.6, 2.6):
        exx, eyy = P(ex, -92)
        d.ellipse([exx - 1.6 * u, eyy - 1.6 * u, exx + 1.6 * u, eyy + 1.6 * u],
                  fill=(190, 240, 255, 255))
    return Image.alpha_composite(halo, body), hand


def sigil_layer(diameter, color=(150, 230, 255), seed=3, spokes=12):
    """Concentric glowing rune rings: circles, spokes, ticks and a star."""
    rng = np.random.default_rng(seed)
    s = Image.new("RGBA", (diameter, diameter), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    c = diameter / 2.0
    for frac, width in ((0.48, 5), (0.40, 3), (0.30, 4), (0.16, 3)):
        r = c * frac
        d.ellipse([c - r, c - r, c + r, c + r], outline=color + (255,), width=width)
    for k in range(spokes):
        a = 2 * math.pi * k / spokes
        x0, y0 = c + math.cos(a) * c * 0.30, c + math.sin(a) * c * 0.30
        x1, y1 = c + math.cos(a) * c * 0.48, c + math.sin(a) * c * 0.48
        d.line([x0, y0, x1, y1], fill=color + (255,), width=3)
    # Five-pointed star in the middle.
    star = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        r = c * (0.28 if k % 2 == 0 else 0.12)
        star.append((c + math.cos(a) * r, c + math.sin(a) * r))
    d.polygon(star, outline=color + (255,))
    # Rune ticks: short random strokes on the outer ring.
    for _ in range(26):
        a = rng.random() * 2 * math.pi
        r0 = c * 0.42
        x0, y0 = c + math.cos(a) * r0, c + math.sin(a) * r0
        ln = rng.uniform(6, 18)
        ang = a + rng.uniform(-0.9, 0.9)
        d.line([x0, y0, x0 + math.cos(ang) * ln, y0 + math.sin(ang) * ln],
               fill=color + (230,), width=2)
    glow = soft_glow(s, 20)
    return Image.alpha_composite(glow, s)


def synthwave_sun(diameter, seed=11):
    """A striped 80s sun: gradient disc with widening horizontal gaps."""
    rng = np.random.default_rng(seed)
    grad = np.zeros((diameter, diameter, 3), dtype=np.uint8)
    ys = np.linspace(0, 1, diameter)[:, None]
    top = np.array([255, 214, 90], dtype=np.float32)
    bot = np.array([255, 60, 140], dtype=np.float32)
    mix = np.clip(ys, 0, 1)
    col = (top[None, None, :] * (1 - mix) + bot[None, None, :] * mix)
    grad[:] = col.astype(np.uint8)
    yy, xx = np.mgrid[0:diameter, 0:diameter]
    mask = (xx - diameter / 2) ** 2 + (yy - diameter / 2) ** 2 <= (diameter / 2) ** 2
    img = Image.fromarray(grad)
    alpha = Image.fromarray((mask * 255).astype(np.uint8))
    img.putalpha(alpha)
    d = ImageDraw.Draw(img)
    # Cut stripes out of the lower half, thicker towards the bottom.
    y = diameter * 0.52
    gap = 4
    while y < diameter:
        d.rectangle([0, y, diameter, y + gap], fill=(0, 0, 0, 0))
        y += gap + 16
        gap += 5
    glow = soft_glow(img, 26)
    return Image.alpha_composite(glow, img)


def chrome_planet(diameter, seed=5):
    """A banded chrome planet with a tilted ring."""
    rng = np.random.default_rng(seed)
    grad = np.zeros((diameter, diameter, 3), dtype=np.float32)
    ys = np.linspace(0, 1, diameter)[:, None]
    bands = (0.5 + 0.5 * np.sin(ys * 28 + 0.6 * np.sin(ys * 9)))[:, :, None]
    light = 0.55 + 0.45 * np.cos(np.linspace(0, math.pi, diameter))[None, :, None]
    base = np.array([200, 205, 225], dtype=np.float32)
    grad = base[None, None, :] * (0.35 + 0.65 * bands) * light
    grad[:, :, 0] *= 1.05
    grad[:, :, 2] *= 0.95
    yy, xx = np.mgrid[0:diameter, 0:diameter]
    mask = (xx - diameter / 2) ** 2 + (yy - diameter / 2) ** 2 <= (diameter / 2) ** 2
    img = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8))
    img.putalpha(Image.fromarray((mask * 255).astype(np.uint8)))
    ring = Image.new("RGBA", (diameter * 2, diameter * 2), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ring)
    cx = cy = diameter
    dr.ellipse([cx - diameter * 0.95, cy - diameter * 0.16,
                cx + diameter * 0.95, cy + diameter * 0.16],
               outline=(235, 240, 255, 220), width=7)
    ring = ring.rotate(-18, resample=Image.BICUBIC, center=(cx, cy))
    ring = ring.crop((diameter // 2, diameter // 2,
                      diameter // 2 + diameter, diameter // 2 + diameter))
    out = Image.alpha_composite(Image.new("RGBA", (diameter, diameter), (0, 0, 0, 0)), img)
    out = Image.alpha_composite(out, ring)
    return soft_glow(out, 10)


def crystal_spire(x_base, y_base, height, width, hue_top, hue_bot):
    """One faceted crystal spire as an RGBA layer."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    tip = (x_base, y_base - height)
    left = (x_base - width // 2, y_base)
    right = (x_base + width // 2, y_base)
    mid = (x_base + width // 6, y_base - height * 0.55)
    grad = np.zeros((height, width, 3), dtype=np.uint8)
    ys = np.linspace(0, 1, height)[:, None, None]
    top = np.array(hue_top, dtype=np.float32)
    bot = np.array(hue_bot, dtype=np.float32)
    col = top[None, None, :] * (1 - ys) + bot[None, None, :] * ys
    grad[:] = col.astype(np.uint8)
    mask = Image.new("L", (width, height), 0)
    dm = ImageDraw.Draw(mask)
    dm.polygon([(width // 2, 0), (0, height), (width, height)], fill=255)
    gimg = Image.fromarray(grad)
    gimg.putalpha(mask)
    layer.paste(gimg, (x_base - width // 2, y_base - height), gimg)
    d.line([tip, mid], fill=(255, 255, 255, 220), width=3)
    d.line([tip, left], fill=(255, 255, 255, 160), width=2)
    d.line([tip, right], fill=(255, 255, 255, 160), width=2)
    return soft_glow(layer, 8)


def aurora_layer(seed=21):
    """Wavy translucent aurora bands across the upper sky."""
    rng = np.random.default_rng(seed)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    colors = [(90, 255, 190, 115), (120, 200, 255, 100), (200, 120, 255, 90)]
    for bi, col in enumerate(colors):
        y0 = 380 + bi * 260 + rng.integers(-40, 40)
        amp = rng.uniform(60, 130)
        per = rng.uniform(500, 900)
        ph = rng.uniform(0, 6)
        pts = []
        for x in range(0, W + 40, 40):
            y = y0 + amp * math.sin(2 * math.pi * x / per + ph) \
                + 0.4 * amp * math.sin(4 * math.pi * x / per + ph * 2)
            pts.append((x, y))
        d.line(pts, fill=col, width=90, joint="curve")
    return soft_glow(layer, 40)


def grid_floor(horizon, color=(80, 230, 255)):
    """A neon perspective grid floor below the horizon line."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    vx = W // 2
    for k in range(-14, 15):
        d.line([vx + k * 46, horizon, vx + k * 320, H], fill=color + (210,), width=3)
    for i in range(12):
        f = (i / 11.0) ** 2
        y = horizon + int((H - horizon) * f)
        d.line([0, y, W, y], fill=color + (170,), width=3)
    d.line([0, horizon, W, horizon], fill=(255, 120, 220, 200), width=3)
    return soft_glow(layer, 6)


# ---------------------------------------------------------------- shots
def zoom_crop(img, t, z0, z1, cx=0.5, cy=0.5):
    """Slow push-in / pull-out: crop a shrinking window, resize back up."""
    z = z0 + (z1 - z0) * t
    w, h = img.size
    cw, ch = int(w / z), int(h / z)
    x0 = int(min(max(cx * w - cw / 2, 0), w - cw))
    y0 = int(min(max(cy * h - ch / 2, 0), h - ch))
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BICUBIC)


def build_shot(index):
    """Returns a frame(t) -> RGB Image function for shot `index` (t in 0..1)."""
    if index == 0:  # OPENING: traveller before a giant nebula + chrome planet
        bg = nebula(101, "violet")
        bg = ImageChops.add(bg, starfield(102, 430))
        planet = chrome_planet(560, seed=5)
        bg.paste(planet, (W - 640, 150), planet)
        sig = sigil_layer(760, color=(150, 230, 255), seed=3)
        bg.paste(sig, ((W - 760) // 2, 620), sig)
        glow = soft_glow(sig, 30)
        bright = bg.copy()
        bright.paste(glow, ((W - 760) // 2, 620), glow)
        fig, _ = draw_traveller(0.52, "idle", rim=(150, 220, 255))
        base, bright = bg, bright

        def frame(t):
            img = Image.blend(base, bright, 0.25 + 0.25 * math.sin(t * math.pi))
            img.paste(fig, (0, int(6 * math.sin(t * math.pi * 2))), fig)
            return zoom_crop(img, t, 1.00, 1.06, cy=0.55)

    elif index == 1:  # CAUSEWAY: crystal path, neon grid horizon
        bg = nebula(201, "teal")
        bg = ImageChops.add(bg, starfield(202, 380))
        sun = synthwave_sun(430, seed=11)
        bg.paste(sun, ((W - 430) // 2, 300), sun)
        horizon = 1180
        floor = grid_floor(horizon)
        bg = Image.alpha_composite(bg.convert("RGBA"), floor).convert("RGB")
        # A glowing crystal path down the middle.
        path = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dp = ImageDraw.Draw(path)
        dp.polygon([(W // 2 - 60, horizon), (W // 2 + 60, horizon),
                    (W // 2 + 300, H), (W // 2 - 300, H)],
                   fill=(120, 240, 255, 140))
        bg = Image.alpha_composite(bg.convert("RGBA"), soft_glow(path, 16)).convert("RGB")
        bright = ImageChops.add(bg, starfield(203, 200, dim=1.0))
        fig, _ = draw_traveller(0.40, "idle", rim=(120, 240, 255))
        base = bg

        def frame(t):
            img = Image.blend(base, bright, 0.3 + 0.2 * math.sin(t * math.pi * 2))
            bob = int(5 * abs(math.sin(t * math.pi * 4)))
            img.paste(fig, (0, -bob), fig)
            return zoom_crop(img, t, 1.00, 1.07, cy=0.6)

    elif index == 2:  # CLOSE-UP: raised hand, a rune sigil forming
        bg = nebula(301, "magenta")
        bg = ImageChops.add(bg, starfield(302, 300))
        fig, hand = draw_traveller(0.95, "raise", rim=(255, 150, 230),
                                   cx=int(W * 0.32), feet_y=2250)
        bright = bg.copy()
        base = bg

        def frame(t):
            img = base.copy()
            # The sigil grows at the raised hand as the spell forms.
            dia = int(160 + 380 * t)
            sig = sigil_layer(dia, color=(255, 190, 120), seed=9)
            hx, hy = hand
            img.paste(sig, (int(hx - dia / 2), int(hy - dia / 2)), sig)
            img = Image.blend(img, bright, 0.15 + 0.15 * t)
            img.paste(fig, (0, 0), fig)
            # Re-paste the sigil over the hand so it glows in front.
            img.paste(sig, (int(hx - dia / 2), int(hy - dia / 2)), sig)
            return zoom_crop(img, t, 1.02, 1.10, cy=0.45)

    elif index == 3:  # SPIRES: crystal spires + chrome shapes + synthwave sun
        bg = nebula(401, "sunset")
        bg = ImageChops.add(bg, starfield(402, 320))
        sun = synthwave_sun(700, seed=12)
        bg.paste(sun, ((W - 700) // 2, 260), sun)
        spires = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for spec in [(180, 1500, 700, 260, (255, 190, 120), (90, 30, 90)),
                     (430, 1500, 900, 330, (255, 150, 200), (70, 20, 80)),
                     (700, 1500, 780, 300, (180, 220, 255), (50, 30, 100)),
                     (920, 1500, 640, 240, (255, 210, 140), (90, 40, 70))]:
            sp = crystal_spire(*spec)
            spires = Image.alpha_composite(spires, sp)
        bg = Image.alpha_composite(bg.convert("RGBA"), spires).convert("RGB")
        # Floating chrome octahedrons.
        for (ox, oy, s) in [(300, 700, 90), (760, 560, 70), (560, 900, 60)]:
            gem = Image.new("RGBA", (s, s), (0, 0, 0, 0))
            dg = ImageDraw.Draw(gem)
            dg.polygon([(s // 2, 0), (s, s // 2), (s // 2, s), (0, s // 2)],
                       fill=(210, 220, 240, 235), outline=(255, 255, 255, 255))
            dg.line([s // 2, 0, s // 2, s], fill=(255, 255, 255, 200), width=2)
            dg.line([0, s // 2, s, s // 2], fill=(255, 255, 255, 200), width=2)
            bg.paste(soft_glow(gem, 6), (ox, oy), soft_glow(gem, 6))
            bg.paste(gem, (ox, oy), gem)
        fig, _ = draw_traveller(0.20, "idle", rim=(255, 180, 120))
        base = bg

        def frame(t):
            img = base.copy()
            img.paste(fig, (0, int(4 * math.sin(t * math.pi * 2))), fig)
            return zoom_crop(img, t, 1.08, 1.00, cy=0.55)

    elif index == 4:  # CASTING: burst of light, spiral of stars
        bg = nebula(501, "violet")
        bg = ImageChops.add(bg, starfield(502, 500))
        fig, _ = draw_traveller(0.50, "cast", rim=(180, 240, 255))
        # A spiral of stars around the caster, revealed as the spell fires.
        spiral = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ds = ImageDraw.Draw(spiral)
        for k in range(120):
            a = k * 0.42
            r = 40 + k * 6.5
            x = W // 2 + math.cos(a) * r
            y = H * 0.52 + math.sin(a) * r * 1.5
            ds.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 240, 200, 255))
        spiral = soft_glow(spiral, 6)
        base = bg

        def frame(t):
            img = base.copy()
            burst = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            db = ImageDraw.Draw(burst)
            r = int(60 + 900 * t)
            db.ellipse([W // 2 - r, int(H * 0.52) - r, W // 2 + r, int(H * 0.52) + r],
                       outline=(255, 250, 220, int(200 * (1 - t * 0.6))), width=10)
            img = Image.alpha_composite(img.convert("RGBA"), burst).convert("RGB")
            img = Image.alpha_composite(
                img.convert("RGBA"),
                Image.blend(Image.new("RGBA", (W, H), (0, 0, 0, 0)), spiral,
                            min(1.0, t * 1.4))).convert("RGB")
            glow_a = 0.35 + 0.45 * math.sin(t * math.pi)
            white = Image.new("RGB", (W, H), (255, 244, 214))
            img = Image.blend(img, white, max(0.0, glow_a * 0.18))
            img.paste(fig, (0, 0), fig)
            return zoom_crop(img, t, 1.00, 1.05, cy=0.52)

    elif index == 5:  # VISTA: tiny traveller on a cliff, aurora overhead
        bg = nebula(601, "aurora")
        bg = ImageChops.add(bg, starfield(602, 460))
        bg = Image.alpha_composite(bg.convert("RGBA"), aurora_layer(21)).convert("RGB")
        cliff = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dc = ImageDraw.Draw(cliff)
        dc.polygon([(0, 1920), (0, 1560), (220, 1500), (520, 1540), (760, 1500),
                    (1080, 1580), (1080, 1920)], fill=(8, 6, 20, 255))
        dc.line([(0, 1560), (220, 1500), (520, 1540), (760, 1500), (1080, 1580)],
                fill=(120, 230, 200, 200), width=3)
        bg = Image.alpha_composite(bg.convert("RGBA"), soft_glow(cliff, 8)).convert("RGB")
        fig, _ = draw_traveller(0.22, "idle", rim=(140, 255, 210), feet_y=1540)
        base = bg

        def frame(t):
            img = base.copy()
            img.paste(fig, (0, int(3 * math.sin(t * math.pi * 2))), fig)
            return zoom_crop(img, t, 1.10, 1.00, cy=0.5)

    elif index == 6:  # PORTAL: a sigil gate opens, the traveller steps in
        bg = nebula(701, "magenta")
        bg = ImageChops.add(bg, starfield(702, 420))
        sig = sigil_layer(980, color=(170, 240, 255), seed=13)
        bg.paste(sig, ((W - 980) // 2, 480), sig)
        glow = soft_glow(sig, 34)
        bright = bg.copy()
        bright.paste(glow, ((W - 980) // 2, 480), glow)
        fig, _ = draw_traveller(0.30, "idle", rim=(170, 240, 255))
        base, bright = bg, bright

        def frame(t):
            img = Image.blend(base, bright, 0.3 + 0.4 * math.sin(t * math.pi))
            # The traveller drifts up towards the gate as the shot plays.
            lift = int(-160 * t)
            img.paste(fig, (0, lift), fig)
            return zoom_crop(img, t, 1.00, 1.12, cy=0.5)

    else:  # CLOSING: traveller returns, holding a glowing crystal + title
        bg = nebula(801, "violet")
        bg = ImageChops.add(bg, starfield(802, 430))
        planet = chrome_planet(480, seed=5)
        bg.paste(planet, (-40, 1300), planet)
        sig = sigil_layer(760, color=(150, 230, 255), seed=3)
        bg.paste(sig, ((W - 760) // 2, 620), sig)
        fig, hand = draw_traveller(0.52, "hold", rim=(150, 220, 255))
        base = bg
        # Held crystal at the hands.
        cry = Image.new("RGBA", (160, 220), (0, 0, 0, 0))
        dcry = ImageDraw.Draw(cry)
        dcry.polygon([(80, 0), (150, 70), (130, 210), (30, 210), (10, 70)],
                     fill=(140, 230, 255, 235), outline=(255, 255, 255, 255))
        dcry.line([80, 0, 80, 210], fill=(255, 255, 255, 220), width=3)
        dcry.line([10, 70, 150, 70], fill=(255, 255, 255, 180), width=2)
        cry_glow = soft_glow(cry, 14)
        hx, hy = hand
        # Title card, drawn once on the base.
        title = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dt = ImageDraw.Draw(title)
        f_big = ImageFont.truetype(FONT_SERIF, 118)
        f_small = ImageFont.truetype(FONT_SANS, 34)
        dt.text((W // 2, 330), "ASTRAL AGE", font=f_big, anchor="mm",
                fill=(255, 236, 190, 255), stroke_width=2,
                stroke_fill=(120, 60, 160, 255))
        dt.line([W // 2 - 260, 420, W // 2 + 260, 420], fill=(255, 200, 120, 230), width=3)
        dt.text((W // 2, 470), "EPISODE ONE  ·  STAR MAGIC", font=f_small,
                anchor="mm", fill=(200, 230, 255, 255))
        title = soft_glow(title, 4)

        def frame(t):
            img = base.copy()
            img.paste(title, (0, 0), title)
            pulse = 0.6 + 0.4 * math.sin(t * math.pi * 4)
            cg = cry_glow.copy()
            cg.putalpha(cg.split()[3].point(lambda p: int(p * pulse)))
            img.paste(cg, (int(hx - 80), int(hy - 110)), cg)
            img.paste(cry, (int(hx - 80), int(hy - 110)), cry)
            img.paste(fig, (0, int(5 * math.sin(t * math.pi * 2))), fig)
            # Crystal again in front of the hands so it reads as held.
            img.paste(cg, (int(hx - 80), int(hy - 110)), cg)
            img.paste(cry, (int(hx - 80), int(hy - 110)), cry)
            return zoom_crop(img, t, 1.00, 1.05, cy=0.55)

    return frame


# ---------------------------------------------------------------- driver
def preview(out_dir):
    """Render one mid-shot frame per shot at half size for a visual check."""
    os.makedirs(out_dir, exist_ok=True)
    tiles = []
    for i in range(N_SHOTS):
        frame = build_shot(i)(0.5)
        small = frame.resize((270, 480), Image.LANCZOS)
        small.save(os.path.join(out_dir, f"preview-{i}.png"))
        tiles.append(small)
    sheet = Image.new("RGB", (270 * 4 + 12, 480 * 2 + 8), (0, 0, 0))
    for k, tile in enumerate(tiles):
        sheet.paste(tile, ((k % 4) * 274, (k // 4) * 484))
    sheet.save(os.path.join(out_dir, "preview-sheet.png"))
    print("preview sheet:", os.path.join(out_dir, "preview-sheet.png"))


def render(video_path, audio_path):
    """Render all 720 frames and pipe them to ffmpeg with the audio track."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "pipe:0",
        "-i", audio_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k",
        "-shortest", "-movflags", "+faststart",
        video_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for i in range(N_SHOTS):
            fn = build_shot(i)
            for f in range(FRAMES_PER_SHOT):
                t = (f + 0.5) / FRAMES_PER_SHOT
                frame = fn(t)
                proc.stdin.write(frame.tobytes())
            print(f"shot {i + 1}/8 done", flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with code {proc.returncode}")
    print("wrote", video_path)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "render"
    here = os.path.dirname(os.path.abspath(__file__))
    if mode == "preview":
        preview(os.path.join(here, "preview"))
    else:
        render(os.path.join(here, "video.mp4"), os.path.join(here, "audio.wav"))
