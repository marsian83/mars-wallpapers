"""Linocut print: Phobos, huge and grooved, hangs over the long shield of Olympus Mons (profile from MOLA, heights exaggerated)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib2 import C, args, grid, comp, add, noise, blur, smoothstep, grain, save, common

a = args("phobos")
W, H = a.width, a.height
s = W / 3840
x, y = grid(W, H)
rng = np.random.default_rng(a.seed)

paper = C("#141313")
img = np.ones((H, W, 3), np.float32) * paper
pn = noise(W, H, 60 * s, 4, a.seed + 50)
img *= (0.96 + 0.08 * pn)[..., None]
rough = (noise(W, H, 9 * s, 3, a.seed + 51) - 0.5) * 0.35


def carve(phase, tone, gain=1.0):
    """White-line cut: a stripe per unit of phase, as wide as the tone asks. AA from the phase gradient."""
    gy, gx = np.gradient(phase)
    fw = np.sqrt(gx * gx + gy * gy) + 1e-6
    d = np.abs(phase - np.round(phase))
    tone = np.clip(tone, 0, 1)
    half = tone * 0.5 * gain + rough * 0.08 * np.sqrt(tone)
    half = np.clip(half, 0, None)
    return np.clip((half - d) / fw + 0.5, 0, 1) * np.clip(2 * half / fw, 0, 1)


# Olympus Mons from MOLA, along 18.4 N
dem = common.mola(16)
LON0, LON1 = 216.5, 236.0
lons = LON0 + (x[0] / W) * (LON1 - LON0)
prof = common.sample_equirect(dem, np.full_like(lons, 18.4, dtype=np.float64), lons.astype(np.float64)) / 1000.0
prof = np.convolve(np.pad(prof, 40, mode="edge"), np.ones(81) / 81, mode="same")[40:-40]
BASE = 2040 * s
KM = 16 * s
ridge = (BASE - (prof + 2.5) * KM).astype(np.float32)
ridge += (noise(W, 1, 30 * s, 3, a.seed + 3)[0] - 0.5) * 6 * s

# sky: carved horizontal streaks, densest at the horizon
sky = y < ridge[None, :]
hz_d = np.clip((ridge[None, :] - y) / (1000 * s), 0, 1)
sky_tone = (1 - hz_d) ** 3 * 0.5 * (0.6 + 0.6 * noise(W, H, 400 * s, 3, a.seed + 4))
sky_phase = (y + 30 * s * np.sin(x / (900 * s))) / (16 * s)
sl = carve(sky_phase, sky_tone) * sky
comp(img, sl, C("red", 0.8))

# Phobos
PX, PY, PR = 2650 * s, 780 * s, 640 * s
dx = (x - PX) / PR
dy = (y - PY) / PR
th = np.arctan2(dy, dx)
rmod = 1 + 0.07 * np.sin(2 * th + 0.6) + 0.035 * np.sin(3 * th + 2.1) + 0.02 * np.sin(5 * th + 0.4)
ex = dx / (1.12 * rmod)
ey = dy / (0.92 * rmod)
rr2 = ex * ex + ey * ey
body = np.clip((1 - np.sqrt(rr2)) * PR * 0.95 + 0.5, 0, 1)
nz = np.sqrt(np.clip(1 - rr2, 0, 1))
nx, ny = ex, ey
L = np.array([-0.75, 0.35, 0.56])
L /= np.linalg.norm(L)
lam = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
tone = lam ** 0.8
# grooves: parallel chains running across the moon
gdir = np.array([0.55, -0.83, 0.1])
gp = nx * gdir[0] + ny * gdir[1] + nz * gdir[2]
grooves = (np.abs(np.sin(gp * 38)) ** 12) * smoothstep(-0.2, 0.4, nx * 0.3 - ny)
tone *= 1 - 0.55 * grooves
# craters, Stickney the big one on the lit side
craters = [(-0.42, 0.18, 0.40)] + [(rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(0.04, 0.16)) for _ in range(26)]
for cx, cy, cr in craters:
    if cx * cx + cy * cy > 0.85:
        continue
    qx = (ex - cx) / cr
    qy = (ey - cy) / cr
    q = np.sqrt(qx * qx + qy * qy)
    inside = smoothstep(1.0, 0.92, q)
    shade = (qx * L[0] + qy * L[1])
    tone = tone * (1 - inside * 0.5 * np.clip(-shade + 0.1, 0, 1) - inside * 0.08) + inside * np.clip(shade, 0, 1) * 0.25
    rim = np.exp(-((q - 1.02) / 0.07) ** 2)
    tone = tone + rim * 0.25 * np.clip(-(qx * L[0] + qy * L[1]) + 0.4, 0, 1)
tone = np.clip(tone, 0, 1)
# carve along the moon's own latitude rings, tilted
tilt = math.radians(28)
ty = ny * math.cos(tilt) + nx * math.sin(tilt)
lat_ph = np.arcsin(np.clip(ty, -1, 1)) / math.pi * 58
moon_ink = carve(lat_ph, tone ** 1.2 * 0.82)
comp(img, body, C("#0f0e0e"))
comp(img, moon_ink * body, C("fg", 0.88))
limb = np.clip(1 - np.abs(np.sqrt(rr2) - 0.985) * PR / 3, 0, 1) * smoothstep(0.0, 0.4, lam)
comp(img, limb, C("fg"), 0.7)

# a few carved stars, away from the moon
st = np.zeros((H, W), np.float32)
for _ in range(160):
    sx, sy = rng.uniform(0, W), rng.uniform(150 * s, 1300 * s)
    if math.hypot(sx - PX, sy - PY) < PR * 1.35:
        continue
    r0 = rng.uniform(1.5, 4.5) * s
    d = np.hypot(x[int(max(0, sy - 12)):int(sy + 12), int(max(0, sx - 12)):int(sx + 12)] - sx,
                 y[int(max(0, sy - 12)):int(sy + 12), int(max(0, sx - 12)):int(sx + 12)] - sy)
    st[int(max(0, sy - 12)):int(sy + 12), int(max(0, sx - 12)):int(sx + 12)] = np.maximum(
        st[int(max(0, sy - 12)):int(sy + 12), int(max(0, sx - 12)):int(sx + 12)], np.clip(r0 - d + 0.5, 0, 1))
comp(img, st, C("fg"), 0.8)

# the mountain: dark block, carved along lines that follow its own skyline
mtn = smoothstep(-0.7, 0.7, y - ridge[None, :])
comp(img, mtn, C("#100f0f"))
depth = np.clip((y - ridge[None, :]) / (H - ridge[None, :] + 1e-3), 0, 1)
slope = np.gradient(blur(ridge[None, :].repeat(8, 0), 6 * s)[4])
lit = np.clip(0.35 - slope[None, :] * 0.9, 0, 1)
mt_tone = np.clip(lit * (1 - depth) ** 1.6 * 1.0 + (noise(W, H, 160 * s, 4, a.seed + 6) - 0.5) * 0.25 * (1 - depth), 0, 1)
mt_tone *= smoothstep(1.0, 0.25, depth)
mt_phase = (y - ridge[None, :]) / (13 * s) * (1 + depth * 0.8) ** 0.0 + 0.0
mt_phase = np.log1p(np.clip(y - ridge[None, :], 0, None) / (12 * s)) * 9
mink = carve(mt_phase, mt_tone)
comp(img, mink * mtn, C("orange"))
edge = np.clip(1 - np.abs(y - ridge[None, :] - 2.5 * s) / (2.2 * s), 0, 1) * lit * 2
comp(img, np.clip(edge, 0, 1), C("orange"), 0.9)

grain(img, 0.01, a.seed)
save(img, a.out, a.seed)
