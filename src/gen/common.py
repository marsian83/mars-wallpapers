import argparse
import json
import os

import numpy as np
from PIL import Image

MARS = {
    "bg": "#121212",
    "bg_alt": "#1C1C1C",
    "surface": "#2A2A2A",
    "overlay": "#444444",
    "fg": "#E0E0E0",
    "accent": "#FF8A4C",
    "accent_dim": "#C9683A",
    "accent_alt": "#78A9FF",
    "red": "#EE5396",
    "amber": "#FFB454",
    "purple": "#BE95FF",
    "teal": "#3DDBD9",
}

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "gen")


def srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


class Palette:
    def __init__(self, colors):
        self.hex = dict(colors)

    def __getattr__(self, name):
        if name == "hex":
            raise AttributeError
        return srgb_to_lin(hexrgb(self.hex[name]))


def args(default_name, extra=None):
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--scheme", help="JSON file with the scheme colour keys")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=os.path.join(OUT, default_name + ".png"))
    if extra:
        extra(p)
    a = p.parse_args()
    colors = dict(MARS)
    if a.scheme:
        with open(a.scheme) as f:
            colors.update(json.load(f))
    a.pal = Palette(colors)
    return a


def canvas(w, h, color):
    return np.ones((h, w, 3)) * color


def grid(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    return x, y


def mix(img, color, alpha):
    a = np.asarray(alpha)[..., None] if np.ndim(alpha) == 2 else alpha
    return img * (1 - a) + np.asarray(color) * a


def add(img, color, amount):
    a = np.asarray(amount)[..., None] if np.ndim(amount) == 2 else amount
    return img + np.asarray(color) * a


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def value_noise(w, h, scale, octaves=5, seed=0, persistence=0.5, lacunarity=2.0):
    rng = np.random.default_rng(seed)
    total = np.zeros((h, w))
    amp, freq, norm = 1.0, 1.0, 0.0
    for _ in range(octaves):
        gw = int(np.ceil(w / scale * freq)) + 3
        gh = int(np.ceil(h / scale * freq)) + 3
        g = rng.random((gh, gw))
        layer = np.asarray(
            Image.fromarray(g.astype(np.float32), mode="F").resize(
                (int(gw * scale / freq), int(gh * scale / freq)), Image.BICUBIC
            )
        )
        ox = rng.integers(0, max(1, layer.shape[1] - w))
        oy = rng.integers(0, max(1, layer.shape[0] - h))
        total += amp * layer[oy:oy + h, ox:ox + w]
        norm += amp
        amp *= persistence
        freq *= lacunarity
    return total / norm


def blur(a, sigma):
    if a.ndim == 3:
        return np.stack([blur(a[..., i], sigma) for i in range(a.shape[2])], -1)
    h, w = a.shape
    pad = int(3 * sigma) + 1
    p = np.pad(a, pad, mode="reflect")
    fy = np.fft.rfftfreq(p.shape[1])
    fx = np.fft.fftfreq(p.shape[0])
    k = np.exp(-2 * (np.pi * sigma) ** 2 * (fx[:, None] ** 2 + fy[None, :] ** 2))
    r = np.fft.irfft2(np.fft.rfft2(p) * k, s=p.shape)
    return r[pad:pad + h, pad:pad + w]


def stars(w, h, density, seed, rmax=1.6, bright=1.0, mask=None):
    rng = np.random.default_rng(seed)
    n = int(w * h * density)
    xs = rng.random(n) * w
    ys = rng.random(n) * h
    mag = rng.random(n) ** 6 * bright
    field = np.zeros((h, w))
    xi = xs.astype(int)
    yi = ys.astype(int)
    fx = xs - xi
    fy = ys - yi
    for dx, wxv in ((0, 1 - fx), (1, fx)):
        for dy, wyv in ((0, 1 - fy), (1, fy)):
            np.add.at(field, (np.clip(yi + dy, 0, h - 1), np.clip(xi + dx, 0, w - 1)), mag * wxv * wyv)
    glow = blur(field, rmax) * 6
    field = field + glow
    if mask is not None:
        field *= mask
    return field


def save(img, path, seed=0, top_quiet=True):
    h, w = img.shape[:2]
    srgb = lin_to_srgb(img) * 255.0
    rng = np.random.default_rng(seed + 991)
    srgb += (rng.random(srgb.shape) + rng.random(srgb.shape) - 1.0)
    out = np.clip(np.round(srgb), 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(out, "RGB").save(path, optimize=False, compress_level=6)
    print(path)


DATA = os.path.join(os.path.dirname(HERE), "data")
MOLA_URL = "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/mgsl_300x/"
MOLA_FILES = {4: "meg004/megt90n000cb.img", 16: "meg016/megt90n000eb.img"}
MOLA_SOURCE = {
    "name": "MGS MOLA Mission Experiment Gridded Data Record (MEGDR), NASA PDS Geosciences Node",
    "licence": "Public domain (NASA/JPL/GSFC, US Government work)",
}


def mola(ppd=4):
    path = os.path.join(DATA, os.path.basename(MOLA_FILES[ppd]))
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(MOLA_URL + MOLA_FILES[ppd], path)
    return np.fromfile(path, ">i2").reshape(180 * ppd, 360 * ppd).astype(np.float64)


def sample_equirect(dem, lat, lon):
    h, w = dem.shape
    ppd = w / 360.0
    fy = (90.0 - lat) * ppd - 0.5
    fx = (np.mod(lon, 360.0)) * ppd - 0.5
    y0 = np.clip(np.floor(fy).astype(int), 0, h - 2)
    x0 = np.floor(fx).astype(int)
    ty = np.clip(fy - y0, 0, 1)
    tx = fx - x0
    x0 %= w
    x1 = (x0 + 1) % w
    a = dem[y0, x0] * (1 - tx) + dem[y0, x1] * tx
    b = dem[y0 + 1, x0] * (1 - tx) + dem[y0 + 1, x1] * tx
    return a * (1 - ty) + b * ty


def ortho(x, y, cx, cy, r, lat0, lon0, tilt=0.0):
    """Orthographic projection inverse: screen -> (mask, lat, lon, normal z)."""
    X = (x - cx) / r
    Y = -(y - cy) / r
    if tilt:
        c, s_ = np.cos(tilt), np.sin(tilt)
        X, Y = X * c - Y * s_, X * s_ + Y * c
    rho2 = X * X + Y * Y
    mask = rho2 <= 1.0
    Z = np.sqrt(np.clip(1 - rho2, 0, 1))
    p0, l0 = np.radians(lat0), np.radians(lon0)
    lat = np.arcsin(np.clip(Z * np.sin(p0) + Y * np.cos(p0), -1, 1))
    lon = l0 + np.arctan2(X, Z * np.cos(p0) - Y * np.sin(p0))
    return mask, np.degrees(lat), np.degrees(lon), Z
