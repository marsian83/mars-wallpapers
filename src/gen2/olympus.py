"""Olympus Mons from the south at a low sun, ray-marched over NASA MOLA 128 px/deg topography, in ember tones.

Also writes a 16-bit depth map (near = white, linear in camera distance) beside the image.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib2 import OUT, ramp, smoothstep, grain, save, blur, noise  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(SCRATCH, "data", "mola128")
CACHE = os.path.join(SCRATCH, "data", "olympus-cache")
MOLA_URL = "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/mgsl_300x/meg128/"
TILE = "megt44n180hb.img"
TILE_LAT_MAX, TILE_LON_MIN, PPD = 44.0, 180.0, 128
TILE_SHAPE = (5632, 11520)

R_MARS = 3396.19
KM_DEG = R_MARS * math.pi / 180.0
LAT0, LON0 = 18.3, 226.7
CELL = 0.44
X0, X1, Y0, Y1 = -800.0, 800.0, -600.0, 1100.0
HREF = -1.5

VARIANTS = {
    "a": dict(name="olympus", sun_az=215.0, sun_el=12.0, aim=(0.0, -115.0, 10.0), pitch=31.0, heading=0.0, dist=620.0, vfov=30.0, exag=4.0),
    "b": dict(name="olympus-b", sun_az=140.0, sun_el=10.0, aim=(0.0, -115.0, 10.0), pitch=31.0, heading=0.0, dist=620.0, vfov=30.0, exag=4.0),
}

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--variant", default="a", choices=sorted(VARIANTS))
    p.add_argument("--out", default=None)
    p.add_argument("--depth-out", default=None)
    a = p.parse_args()
    v = VARIANTS[a.variant]
    if a.out is None:
        a.out = os.path.join(OUT, v["name"] + ".png")
    if a.depth_out is None:
        a.depth_out = os.path.splitext(a.out)[0] + "-depth.png"
    return a, v


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def mola_tile():
    path = os.path.join(DATA, TILE)
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(MOLA_URL + TILE, path)
    raw = np.memmap(path, ">i2", "r", shape=TILE_SHAPE)
    return raw


def bilinear(grid, fy, fx):
    h, w = grid.shape
    fy = np.clip(fy, 0, h - 1.001)
    fx = np.clip(fx, 0, w - 1.001)
    y0 = fy.astype(np.int32)
    x0 = fx.astype(np.int32)
    ty = (fy - y0).astype(np.float32)
    tx = (fx - x0).astype(np.float32)
    i = y0 * w + x0
    g = grid.ravel()
    a = g[i] * (1 - tx) + g[i + 1] * tx
    b = g[i + w] * (1 - tx) + g[i + w + 1] * tx
    return a * (1 - ty) + b * ty


def heal_seam(a, r, n=24):
    """The MEGDR is stitched from 16-degree bands; some columns step at the joins. Spread the step over 2n rows."""
    if not (8 <= r < a.shape[0] - 8):
        return
    g = ((a[r - 2] - a[r - 6]) / 4 + (a[r + 5] - a[r + 1]) / 4) / 2
    j = (a[r] + a[r + 1]) / 2 - (a[r - 2] + a[r - 1]) / 2 - 2 * g
    j = np.convolve(j, np.ones(5) / 5, mode="same")
    for k in range(n):
        w = 0.5 * (1 - k / n)
        a[r + k] -= j * w
        a[r - 1 - k] += j * w


def load_dem():
    """MOLA heights (km) on a local isotropic km grid centred on the caldera; row 0 is the south edge."""
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, f"local-{CELL:.2f}.npy")
    if os.path.exists(cache):
        return np.load(cache, allow_pickle=False)
    raw = mola_tile()
    lat_a, lat_b = 4.0, 36.0
    lon_a, lon_b = 206.0, 246.0
    r0 = int((TILE_LAT_MAX - lat_b) * PPD)
    r1 = int((TILE_LAT_MAX - lat_a) * PPD)
    c0 = int((lon_a - TILE_LON_MIN) * PPD)
    c1 = int((lon_b - TILE_LON_MIN) * PPD)
    crop = np.asarray(raw[r0:r1, c0:c1], np.float32) / 1000.0
    for lat in (16.0, 32.0):
        heal_seam(crop, int((TILE_LAT_MAX - lat) * PPD) - r0)
    ny = int(round((Y1 - Y0) / CELL)) + 1
    nx = int(round((X1 - X0) / CELL)) + 1
    Y = Y0 + np.arange(ny, dtype=np.float64) * CELL
    X = X0 + np.arange(nx, dtype=np.float64) * CELL
    lat = LAT0 + Y / KM_DEG
    out = np.empty((ny, nx), np.float32)
    for j in range(ny):
        lon = LON0 + X / (KM_DEG * math.cos(math.radians(lat[j])))
        fy = np.full(nx, (lat_b - lat[j]) * PPD - 0.5)
        fx = (lon - lon_a) * PPD - 0.5
        out[j] = bilinear(crop, fy, fx)
    np.save(cache, out, allow_pickle=False)
    return out


def resize(a, shape):
    return np.array(Image.fromarray(a.astype(np.float32), "F").resize((shape[1], shape[0]), Image.BICUBIC), np.float32)


def lic(vy, vx, noise_img, steps, step, block=384):
    """Line integral convolution of noise_img along (vy, vx), in grid cells, a band of rows at a time."""
    h, w = noise_img.shape
    pad = int(steps * step) + 3
    out = np.empty_like(noise_img)
    xx = np.arange(w, dtype=np.float32)[None, :]
    for r0 in range(0, h, block):
        r1 = min(h, r0 + block)
        a0, a1 = max(0, r0 - pad), min(h, r1 + pad)
        nb, by, bx = noise_img[a0:a1], vy[a0:a1], vx[a0:a1]
        yy = np.arange(r0 - a0, r1 - a0, dtype=np.float32)[:, None] + np.zeros((1, w), np.float32)
        acc = nb[r0 - a0:r1 - a0].copy()
        wsum = 1.0
        for sgn in (1.0, -1.0):
            py, px = yy.copy(), xx + np.zeros_like(yy)
            for k in range(steps):
                py += sgn * bilinear(by, py, px) * step
                px += sgn * bilinear(bx, py, px) * step
                wk = 1.0 - (k + 1) / (steps + 1)
                acc += wk * bilinear(nb, py, px)
                wsum += wk
        out[r0:r1] = acc / wsum
    return out


def detail_dem(H, seed, up=2):
    """Upsample the DEM and add lava-flow streaks that run downhill, plus fine roughness. Returns km."""
    h, w = H.shape
    H2 = resize(H, (h * up, w * up))
    hb = blur(H, 2.5)
    gy, gx = np.gradient(hb, CELL)
    slope = np.sqrt(gx * gx + gy * gy)
    dvy = -gy / (slope + 1e-4)
    dvx = -gx / (slope + 1e-4)
    dvy2 = resize(dvy, H2.shape)
    dvx2 = resize(dvx, H2.shape)
    nrm = np.sqrt(dvy2 ** 2 + dvx2 ** 2) + 1e-6
    dvy2 /= nrm
    dvx2 /= nrm
    rng = np.random.default_rng(seed)
    wn = rng.standard_normal(H2.shape).astype(np.float32)
    base = blur(wn, 2.2) * 2.0 + blur(rng.standard_normal(H2.shape).astype(np.float32), 5.0) * 4.0
    streak = lic(dvy2, dvx2, base, 12, 1.5)
    streak /= streak.std() + 1e-6
    streak = np.tanh(1.6 * streak)
    sl2 = resize(slope, H2.shape)
    flank = smoothstep(0.004, 0.03, sl2) * (1 - smoothstep(0.35, 0.6, sl2))
    plains = 1 - flank
    fine = (noise(H2.shape[1], H2.shape[0], 6, 4, seed + 7) - 0.5).astype(np.float32)
    H2 += streak * (0.010 * flank + 0.004 * plains) + fine * 0.003
    return H2


def shadow_grid(Z, az, el, cell, soft_deg=1.3, n=5):
    """Soft cast shadows on the height grid Z (world units, exaggerated) for a sun at azimuth az, elevation el."""
    h, w = Z.shape
    s = np.array([math.sin(math.radians(az)), math.cos(math.radians(az))])
    p = np.array([s[1], -s[0]])
    diag = math.hypot(h, w)
    m = int(diag) + 2
    uu = (np.arange(m, dtype=np.float32) - m / 2)
    U, V = np.meshgrid(uu, uu)
    cx, cy = w / 2, h / 2
    fx = cx + U * s[0] + V * p[0]
    fy = cy + U * s[1] + V * p[1]
    inside = (fx >= 0) & (fx <= w - 1) & (fy >= 0) & (fy <= h - 1)
    R = bilinear(Z, fy, fx)
    R[~inside] = -1e9
    lit = np.zeros_like(R)
    for k in range(n):
        e = math.radians(el + soft_deg * ((k + 0.5) / n - 0.5) * 2)
        te = math.tan(e) * cell
        K = R - uu[None, :] * te
        hz = np.maximum.accumulate(K[:, ::-1], axis=1)[:, ::-1]
        hz = np.concatenate([hz[:, 1:], np.full((m, 1), -1e9, np.float32)], axis=1)
        hz = hz + uu[None, :] * te
        lit += smoothstep(-0.15, 0.15, R - hz)
    lit /= n
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    du = (xx - cx) * s[0] + (yy - cy) * s[1] + m / 2
    dv = (xx - cx) * p[0] + (yy - cy) * p[1] + m / 2
    return bilinear(lit, dv, du)


def vnoise_grad(x, y, seed):
    """Value noise in [0, 1] on a unit lattice, with its analytic gradient."""
    xi = np.floor(x)
    yi = np.floor(y)
    xf = (x - xi).astype(np.float32)
    yf = (y - yi).astype(np.float32)
    xi = xi.astype(np.int64)
    yi = yi.astype(np.int64)

    def h(i, j):
        v = (i * 374761393 + j * 668265263 + seed * 1442695041) & 0xFFFFFFFF
        v = ((v ^ (v >> 13)) * 1274126177) & 0xFFFFFFFF
        v = v ^ (v >> 16)
        return (v & 0xFFFF).astype(np.float32) / 65535.0

    a, b, c, d = h(xi, yi), h(xi + 1, yi), h(xi, yi + 1), h(xi + 1, yi + 1)
    u = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
    w = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
    du = 30 * xf * xf * (xf * (xf - 2) + 1)
    dw = 30 * yf * yf * (yf * (yf - 2) + 1)
    k = a - b - c + d
    val = a + (b - a) * u + (c - a) * w + k * u * w
    gx = du * ((b - a) + k * w)
    gy = dw * ((c - a) + k * u)
    return val, gx, gy


def bump(X, Y, foot, seed, waves=(0.45, 0.22, 0.11), amp=0.035):
    """Fine lava roughness below the DEM's resolution: the gradient (dh/dx, dh/dy) of a fractal, faded by pixel footprint."""
    gx = np.zeros_like(X, dtype=np.float32)
    gy = np.zeros_like(X, dtype=np.float32)
    patch, _, _ = vnoise_grad(X / 7.0 + 11.3, Y / 7.0 - 4.1, seed + 101)
    for o, wl in enumerate(waves):
        fade = 1 - smoothstep(wl * 0.6, wl * 1.6, foot)
        if not np.any(fade > 0):
            continue
        ca, sa = math.cos(0.7 * o + 0.3), math.sin(0.7 * o + 0.3)
        xr = (X * ca - Y * sa) / wl
        yr = (X * sa + Y * ca) / wl
        _, nx, ny = vnoise_grad(xr + 17.0 * o, yr - 9.0 * o, seed + o)
        nx, ny = nx * ca + ny * sa, -nx * sa + ny * ca
        g = amp * fade * (0.55 + 0.9 * patch)
        gx += nx * g
        gy += ny * g
    return gx, gy


class Scene:
    def __init__(self, Z2, Z2b, cell2):
        self.Z2, self.Z2b, self.cell2 = Z2, Z2b, cell2
        self.zmax = float(Z2.max()) + 0.5
        self.zmin = float(Z2.min()) - 0.5

    def idx(self, X, Y):
        return (Y - Y0) / self.cell2, (X - X0) / self.cell2

    def height(self, X, Y, fine=None):
        fy, fx = self.idx(X, Y)
        if fine is None:
            return bilinear(self.Z2, fy, fx)
        return bilinear(self.Z2, fy, fx) * fine + bilinear(self.Z2b, fy, fx) * (1 - fine)

    def inside(self, X, Y):
        return (X > X0) & (X < X1) & (Y > Y0) & (Y < Y1)


def march(scene, O, D, t_start, t_end, rel, abs_min, chunk_check=4):
    """First hit of each ray with the height field, from t_start; inf where none."""
    n = D.shape[0]
    t = t_start.astype(np.float32).copy()
    hit = np.full(n, np.inf, np.float32)
    act = np.nonzero(np.isfinite(t))[0]
    prev = t.copy()
    while act.size:
        ta = t[act]
        dt = np.maximum(abs_min, rel * ta)
        prev[act] = ta
        ta = ta + dt
        t[act] = ta
        d = D[act]
        X = O[0] + d[:, 0] * ta
        Y = O[1] + d[:, 1] * ta
        Zr = O[2] + d[:, 2] * ta
        below = Zr <= scene.height(X, Y)
        gone = (ta > t_end[act]) | ~scene.inside(X, Y) & (d[:, 2] >= 0)
        out = ~scene.inside(X, Y)
        if below.any():
            hi = act[below & ~out]
            lo_t = prev[hi]
            hi_t = t[hi]
            dd = D[hi]
            for _ in range(10):
                mid = 0.5 * (lo_t + hi_t)
                X = O[0] + dd[:, 0] * mid
                Y = O[1] + dd[:, 1] * mid
                b = O[2] + dd[:, 2] * mid <= scene.height(X, Y)
                hi_t = np.where(b, mid, hi_t)
                lo_t = np.where(b, lo_t, mid)
            hit[hi] = hi_t
        act = act[~(below | gone | out)]
    return hit


def camera(v, W, H, zaim):
    hd, pt = math.radians(v["heading"]), math.radians(v["pitch"])
    f = np.array([math.sin(hd) * math.cos(pt), math.cos(hd) * math.cos(pt), -math.sin(pt)])
    A = np.array([v["aim"][0], v["aim"][1], zaim])
    C = A - f * v["dist"]
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    fl = (H / 2) / math.tan(math.radians(v["vfov"]) / 2)
    return C, f, r, u, fl


def rays(C, f, r, u, fl, xs, ys, W, H):
    px = (xs - W / 2 + 0.5)
    py = (ys - H / 2 + 0.5)
    D = f[None, :] * fl + r[None, :] * px[:, None] - u[None, :] * py[:, None]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    return D.astype(np.float32)


def slab(C, D, zmax, zmin):
    dz = D[:, 2].astype(np.float64)
    with np.errstate(divide="ignore"):
        t0 = np.where(dz < 0, (zmax - C[2]) / dz, 0.0)
        t1 = np.where(dz < 0, (zmin - C[2]) / dz, 4000.0)
    return np.maximum(t0, 0).astype(np.float32), np.minimum(t1, 4000.0).astype(np.float32)


def render_hits(scene, v, W, H):
    C, f, r, u, fl = camera(v, W, H, (v["aim"][2] - HREF) * v["exag"])
    q = 4
    cw, ch = (W + q - 1) // q, (H + q - 1) // q
    yy, xx = np.mgrid[0:ch, 0:cw]
    D = rays(C, f, r, u, fl, (xx.ravel() * q + q / 2).astype(np.float64), (yy.ravel() * q + q / 2).astype(np.float64), W, H)
    t0, t1 = slab(C, D, scene.zmax, scene.zmin)
    tc = march(scene, C, D, t0, t1, 0.0025, 0.15).reshape(ch, cw)
    log(f"coarse pass {cw}x{ch}")
    tp = np.pad(np.where(np.isfinite(tc), tc, 1e9), 1, mode="edge")
    tmin = np.min([tp[1 + dy:1 + dy + ch, 1 + dx:1 + dx + cw] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    tmin = np.repeat(np.repeat(tmin, q, 0), q, 1)[:H, :W]
    yy, xx = np.mgrid[0:H, 0:W]
    D = rays(C, f, r, u, fl, xx.ravel().astype(np.float64), yy.ravel().astype(np.float64), W, H)
    t0, t1 = slab(C, D, scene.zmax, scene.zmin)
    ts = np.maximum(t0, tmin.ravel() * 0.965)
    ts = np.where(tmin.ravel() > 1e8, t0, ts)
    Ps = C[None, :] + D * ts[:, None]
    under = Ps[:, 2] <= scene.height(Ps[:, 0], Ps[:, 1])
    log(f"fine starts under terrain: {int(under.sum())}")
    ts = np.where(under, t0, ts)
    t = march(scene, C, D, ts, t1, 0.0012, 0.05)
    log(f"fine pass {W}x{H}")
    return C, f, D, t, fl


def main():
    a, v = parse()
    W, H = a.width, a.height
    exag = v["exag"]
    log(f"variant {a.variant} {W}x{H}")
    Hkm = load_dem()
    log(f"dem {Hkm.shape}")
    c2 = os.path.join(CACHE, f"detail-{CELL:.2f}-{a.seed}.npy")
    if os.path.exists(c2):
        H2 = np.load(c2, allow_pickle=False)
    else:
        H2 = detail_dem(Hkm, a.seed)
        np.save(c2, H2, allow_pickle=False)
    log(f"detail {H2.shape}")
    cell2 = CELL * (Hkm.shape[1] - 1) / (H2.shape[1] - 1)
    Z2 = ((H2 - HREF) * exag).astype(np.float32)
    Z2b = blur(Z2, 2.0)
    Z1 = ((Hkm - HREF) * exag).astype(np.float32)
    sh = shadow_grid(Z1, v["sun_az"], v["sun_el"], CELL).astype(np.float32)
    log("shadows")
    scene = Scene(Z2, Z2b, cell2)
    C, f, D, t, fl = render_hits(scene, v, W, H)
    miss = ~np.isfinite(t)
    tt = np.where(miss, np.nanmax(np.where(miss, 0, t)), t)
    P = C[None, :] + D * tt[:, None]
    X, Y = P[:, 0], P[:, 1]

    foot = tt / fl / np.clip(-D[:, 2], 0.15, 1.0)
    e = np.maximum(foot * 1.2, cell2 * 0.75)
    fine = (1 - smoothstep(cell2 * 1.2, cell2 * 3.5, foot)).astype(np.float32)
    hx = (scene.height(X + e, Y, fine) - scene.height(X - e, Y, fine)) / (2 * e)
    hy = (scene.height(X, Y + e, fine) - scene.height(X, Y - e, fine)) / (2 * e)
    bx, by = bump(X, Y, foot, a.seed)
    hx = hx + bx * exag * 0.25
    hy = hy + by * exag * 0.25
    n = np.stack([-hx, -hy, np.ones_like(hx)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)

    az, el = math.radians(v["sun_az"]), math.radians(v["sun_el"])
    L = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)], np.float32)
    ndl = n @ L
    fy, fx = (Y - Y0) / CELL, (X - X0) / CELL
    shadow = bilinear(sh, fy, fx)
    Zb = bilinear(blur(Z1, 6.0), fy, fx)
    Zc = bilinear(Z1, fy, fx)
    cavity = np.clip((Zc - Zb) / (2.0 * exag) + 0.5, 0, 1)

    k = np.clip(ndl, 0, 1) * shadow / 0.12
    sky = (0.5 + 0.5 * n[:, 2]) * (0.5 + 0.5 * cavity)
    fill = np.clip(n @ np.array([-L[0], -L[1], 0.6], np.float32) / 1.2, 0, 1)
    lum = 0.0052 * k ** 2.4 + 0.012 * sky + 0.008 * fill

    img_l = lum.reshape(H, W)
    depth = tt.reshape(H, W)
    dn = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
    img_l = img_l * (1 - 0.85 * smoothstep(0.25, 0.85, dn))

    tone = 1 - np.exp(-img_l * 3.0)
    tb = blur(tone, W / 60.0)
    tone = np.clip(tb + (tone - tb) * 1.3, 0, 1)

    cyx = np.mgrid[0:H, 0:W].astype(np.float32)
    ny_ = (cyx[0] / H - 0.5) * 2
    nx_ = (cyx[1] / W - 0.5) * 2 * (W / H) / 1.7778
    centre = np.exp(-(nx_ ** 2 / 0.45 + (ny_ - 0.05) ** 2 / 0.35))
    tone = tone * (1 - 0.18 * centre)

    stops = [
        (0.00, (0.040, 0.028, 0.024)),
        (0.08, (0.071, 0.045, 0.036)),
        (0.20, (0.140, 0.062, 0.040)),
        (0.38, (0.380, 0.140, 0.065)),
        (0.58, (0.780, 0.330, 0.150)),
        (0.74, (1.000, 0.541, 0.298)),
        (0.88, (1.000, 0.706, 0.329)),
        (1.00, (1.000, 0.890, 0.780)),
    ]
    img = ramp(tone, stops)

    dn = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
    fog = 1 - np.exp(-np.clip(depth - depth.min(), 0, None) / 700.0)
    fog = np.maximum(fog, smoothstep(0.35, 0.95, dn) * 0.94)
    haze = np.array([0.075, 0.042, 0.034], np.float32)
    img = img * (1 - fog[..., None] * 0.8) + haze * fog[..., None] * 0.8

    x, y = cyx[1], cyx[0]
    d = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
    img *= (1 - 0.38 * d ** 2.2)[..., None]
    grain(img, 0.012, a.seed)
    save(img, a.out, a.seed)

    dpath = a.depth_out
    if dpath:
        near, far = float(depth.min()), float(depth.max())
        dv = (1 - (depth - near) / (far - near)).astype(np.float32)
        dp = np.pad(dv, 2, mode="edge")
        grown = dv.copy()
        for dy in range(5):
            for dx in range(5):
                np.maximum(grown, dp[dy:dy + H, dx:dx + W], out=grown)
        hh, hw = H // 2, W // 2
        half = grown[:hh * 2, :hw * 2].reshape(hh, 2, hw, 2).mean(axis=(1, 3))
        half = blur(half, 0.7)
        d16 = np.clip(np.round(half * 65535), 0, 65535).astype(np.uint16)
        Image.fromarray(d16).save(dpath)
        print(dpath, f"near {near:.1f} km, far {far:.1f} km")
    log("done")


if __name__ == "__main__":
    main()
