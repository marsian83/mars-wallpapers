"""Shared helpers for round 2: sRGB-space compositing, cairo masks, noise, halftone, grain, save."""
import argparse
import math
import os
import sys

import cairo
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "gen-src"))
import common  # noqa: E402

OUT = os.path.join(ROOT, "gen2")
PREV = os.path.join(ROOT, "prev2")

PAL = {
    "bg": "#121212",
    "s1": "#1C1C1C",
    "s2": "#2A2A2A",
    "fg": "#E0E0E0",
    "orange": "#FF8A4C",
    "blue": "#78A9FF",
    "warm": "#FFB454",
    "red": "#EE5396",
    "yellow": "#F1C21B",
    "teal": "#3DDBD9",
    "purple": "#BE95FF",
}


def C(name, k=1.0):
    h = PAL.get(name, name).lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]) * k


def lerp(a, b, t):
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def args(name):
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", default=os.path.join(OUT, name + ".png"))
    return p.parse_args()


def grid(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return x, y


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def ramp(t, stops):
    """stops: list of (pos, rgb). t: array -> HxWx3."""
    t = np.asarray(t, dtype=np.float32)
    out = np.zeros(t.shape + (3,), np.float32)
    ps = [s[0] for s in stops]
    cs = [np.asarray(s[1], np.float32) for s in stops]
    for c in range(3):
        out[..., c] = np.interp(t, ps, [cc[c] for cc in cs])
    return out


def noise(w, h, scale, octaves=5, seed=0, persistence=0.5):
    return common.value_noise(w, h, scale, octaves, seed, persistence).astype(np.float32)


def blur(a, sigma):
    return common.blur(a, sigma).astype(np.float32)


def mask(w, h, fn, ss=1):
    """Run fn(ctx) on an A8 cairo surface, return float mask HxW in 0..1."""
    W, H = w * ss, h * ss
    surf = cairo.ImageSurface(cairo.FORMAT_A8, W, H)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    if ss != 1:
        ctx.scale(ss, ss)
    ctx.set_source_rgba(0, 0, 0, 1)
    fn(ctx)
    surf.flush()
    stride = surf.get_stride()
    a = np.ndarray((H, stride), np.uint8, surf.get_data())[:, :W].astype(np.float32) / 255.0
    if ss != 1:
        a = a.reshape(h, ss, w, ss).mean(axis=(1, 3))
    return a


def comp(img, m, color, alpha=1.0):
    m = np.clip(np.asarray(m, np.float32) * alpha, 0, 1)
    if m.ndim == 2:
        m = m[..., None]
    img *= (1 - m)
    img += m * np.asarray(color, np.float32)
    return img


def add(img, color, amt):
    amt = np.asarray(amt, np.float32)
    if amt.ndim == 2:
        amt = amt[..., None]
    img += amt * np.asarray(color, np.float32)
    return img


def screen(img, color, amt):
    amt = np.asarray(amt, np.float32)
    if amt.ndim == 2:
        amt = amt[..., None]
    c = np.clip(np.asarray(color, np.float32) * amt, 0, 1)
    img[:] = 1 - (1 - np.clip(img, 0, 1)) * (1 - c)
    return img


def spline(ctx, pts, closed=False, tension=0.5, start=True):
    """Catmull-Rom through pts as cubic beziers. start=False continues the current path."""
    n = len(pts)
    if n < 2:
        return
    P = [np.asarray(p, float) for p in pts]
    if closed:
        P = [P[-1]] + P + [P[0], P[1]]
    else:
        P = [P[0]] + P + [P[-1]]
    if start:
        ctx.move_to(*P[1])
    else:
        ctx.line_to(*P[1])
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        c1 = p1 + (p2 - p0) * tension / 3
        c2 = p2 - (p3 - p1) * tension / 3
        ctx.curve_to(*c1, *c2, *p2)
    if closed:
        ctx.close_path()


def poly(ctx, pts):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()


def halftone(tone, cell, angle_deg=45.0, x=None, y=None, shape="dot"):
    """AA halftone mask from tone (0..1 coverage)."""
    h, w = tone.shape
    if x is None:
        x, y = grid(w, h)
    a = math.radians(angle_deg)
    u = (x * math.cos(a) + y * math.sin(a)) / cell
    v = (-x * math.sin(a) + y * math.cos(a)) / cell
    if shape == "line":
        d = np.abs(v - np.round(v)) * cell
        half = np.clip(tone, 0, 1) * cell * 0.5
        return np.clip(half - d + 0.5, 0, 1)
    fu = u - np.round(u)
    fv = v - np.round(v)
    d = np.sqrt(fu * fu + fv * fv) * cell
    r = np.sqrt(np.clip(tone, 0, 1) / math.pi) * cell * 1.0
    return np.clip(r - d + 0.5, 0, 1)


def grain(img, amt, seed=0, scale=1.0):
    rng = np.random.default_rng(seed + 5)
    h, w = img.shape[:2]
    g = rng.standard_normal((h, w)).astype(np.float32)
    if scale > 1:
        g = blur(g, scale * 0.5) * scale
    img += g[..., None] * amt
    return img


def stars(w, h, density, seed, size=1.0, bright=1.0):
    return common.stars(w, h, density, seed, size, bright).astype(np.float32)


def vignette(img, x, y, w, h, amt=0.35, power=2.2):
    d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    img *= (1 - amt * d ** power)[..., None]
    return img


def save(img, path, seed=0):
    h, w = img.shape[:2]
    s = np.clip(img, 0, 1) * 255.0
    rng = np.random.default_rng(seed + 991)
    s += rng.random(s.shape, dtype=np.float32) + rng.random(s.shape, dtype=np.float32) - 1.0
    out = np.clip(np.round(s), 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = Image.fromarray(out, "RGB")
    im.save(path, compress_level=6)
    os.makedirs(PREV, exist_ok=True)
    pv = im.resize((1600, int(1600 * h / w)), Image.LANCZOS)
    pv.save(os.path.join(PREV, os.path.splitext(os.path.basename(path))[0] + ".jpg"), quality=90)
    print(path)


def color_canvas(w, h, bg="#000000"):
    """A colour cairo canvas for flat vector work; returns (surface, ctx)."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    set_col(ctx, bg)
    ctx.paint()
    return surf, ctx


def set_col(ctx, col, alpha=1.0):
    c = C(col) if isinstance(col, str) else np.asarray(col)
    ctx.set_source_rgba(float(c[0]), float(c[1]), float(c[2]), alpha)


def canvas_array(surf):
    surf.flush()
    h, w = surf.get_height(), surf.get_width()
    a = np.ndarray((h, surf.get_stride() // 4, 4), np.uint8, surf.get_data())[:, :w]
    return a[..., [2, 1, 0]].astype(np.float32) / 255.0
