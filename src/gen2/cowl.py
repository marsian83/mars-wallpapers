"""A fighting machine's cowl fills the frame, looking down at you; the heat-ray eye is charging. Gritty orange duotone, halftone and scan lines."""
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sdf as S
from lib2 import C, args, grid, add, noise, blur, smoothstep, ramp, halftone, grain, save

a = args("cowl")
W, H = a.width, a.height
s = W / 3840
RW, RH = W // 2, H // 2

TENT = []
rr = np.random.default_rng(a.seed)
for i, (tx, tz) in enumerate(((-1.05, -0.55), (-0.62, -0.85), (-0.2, -0.95), (0.22, -0.92), (0.65, -0.8), (1.08, -0.5), (-0.4, -0.2), (0.45, -0.25))):
    pts = []
    ph = rr.uniform(0, 6.28)
    for k in range(10):
        t = k / 9
        yy = -0.40 - t * 2.6
        xx = tx + 0.35 * math.sin(ph + t * 5.0) * t + tx * 0.35 * t
        zz = tz - 0.9 * t + 0.25 * math.cos(ph + t * 4.0) * t
        pts.append((xx, yy, zz))
    TENT.append(pts)
LEGS = [((-1.35, -0.3, 0.5), (-2.9, -1.2, 0.9), (-3.6, -7, 1.6)),
        ((1.35, -0.3, 0.5), (2.9, -1.2, 0.9), (3.6, -7, 1.6)),
        ((0.0, -0.35, 1.2), (0.0, -1.7, 2.8), (0.0, -7, 3.5))]
CORE = (0.0, -0.06, -1.40)


def body_sdf(p):
    car = S.ellipsoid(p, (0, 0.15, 0), (2.35, 0.6, 1.75))
    dome = S.ellipsoid(p, (0, 0.62, 0.3), (1.3, 0.55, 1.1))
    d = S.smin(car, dome, 0.25)
    q = (p[0], p[1], p[2] * 2.35 / 1.75)
    d = S.smin(d, S.torus_y(q, (0, -0.1, 0), 2.28, 0.12) * 0.7, 0.05)
    skirt = S.ellipsoid(p, (0, -0.28, 0.15), (1.8, 0.32, 1.35))
    d = S.smin(d, skirt, 0.15)
    brow = S.ellipsoid(p, (0, 0.30, -1.45), (0.95, 0.13, 0.42))
    d = S.smin(d, brow, 0.12)
    d = S.smax(d, -S.sphere(p, (0, -0.06, -1.95), 0.56), 0.05)
    for k in range(5):
        slot = S.box(p, (0, -0.36 - k * 0.0, -1.2 + k * 0.0), (0.06, 0.03, 0.4), 0.01)
        slot = S.box(p, ((k - 2) * 0.16, -0.40, -1.25), (0.035, 0.09, 0.35), 0.01)
        d = S.smax(d, -slot, 0.01)
    d = np.minimum(d, S.torus_z(p, (0, -0.06, -1.48), 0.4, 0.075))
    # crest fin along the top
    d = S.smin(d, S.box(p, (0, 1.12, 0.35), (0.04, 0.12, 0.7), 0.02), 0.08)
    # generator arm and the box it carries, right side
    return d


def tent_sdf(p):
    d = np.full(p[0].shape, 1e9)
    for pts in TENT:
        for k in range(len(pts) - 1):
            r0 = 0.06 * (1 - k / 10) + 0.012
            r1 = 0.06 * (1 - (k + 1) / 10) + 0.012
            d = np.minimum(d, S.capsule(p, pts[k], pts[k + 1], (r0, r1)))
    return d


def leg_sdf(p):
    d = np.full(p[0].shape, 1e9)
    for hip, knee, foot in LEGS:
        d = np.minimum(d, S.capsule(p, hip, knee, (0.2, 0.17)))
        d = np.minimum(d, S.capsule(p, knee, foot, (0.17, 0.12)))
        d = np.minimum(d, S.sphere(p, knee, 0.26))
    return d


def core_sdf(p):
    return S.sphere(p, CORE, 0.25)


def scene(p):
    return np.minimum(np.minimum(body_sdf(p), tent_sdf(p)), np.minimum(leg_sdf(p), core_sdf(p)))


CAM, TGT, FOV = (0.3, -1.3, -3.2), (0.05, -0.05, 0), 1.3
ro, rd = S.camera(RW, RH, CAM, TGT, fov=FOV)
t, hit = S.march(scene, ro, rd, tmax=25, steps=160)
pts = ro[None] + rd * t[:, None]
lum = np.zeros(RW * RH)
emis = np.zeros(RW * RH)
cool = np.zeros(RW * RH)
hi = np.where(hit)[0]
P = pts[hi]
n = S.normals(scene, P)
q = (P[:, 0], P[:, 1], P[:, 2])
mb, mt, ml, mc = body_sdf(q), tent_sdf(q), leg_sdf(q), core_sdf(q)
mat = np.argmin(np.stack([mb, mt, ml, mc]), 0)
ao = S.ambient_occlusion(scene, P, n, 0.05)
V = -rd[hi]
# key: fire light from below and in front
L1 = np.array([-0.35, -0.75, -0.55]); L1 /= np.linalg.norm(L1)
# rim: cold sky from above and behind
L2 = np.array([0.25, 0.85, 0.45]); L2 /= np.linalg.norm(L2)
d1 = np.clip(n @ L1, 0, 1)
d2 = np.clip(n @ L2, 0, 1)
h1 = (L1[None] + V); h1 /= np.linalg.norm(h1, axis=1, keepdims=True)
sp1 = np.clip(np.sum(n * h1, 1), 0, 1) ** 40
fres = (1 - np.clip(np.sum(n * V, 1), 0, 1)) ** 3
# the eye core lights its surroundings
dc = P - np.array(CORE)
dist = np.linalg.norm(dc, axis=1)
lc = -dc / dist[:, None]
dcore = np.clip(np.sum(n * lc, 1), 0, 1) / (1 + (dist / 0.6) ** 2)
# panel seams on the carapace: radial and concentric grooves
ang = np.arctan2(P[:, 0], P[:, 2] - 0.2)
rad = np.hypot(P[:, 0], (P[:, 2] - 0.2) * 1.3)
seam = np.maximum(np.exp(-((np.sin(ang * 9) ) / 0.05) ** 2), np.exp(-((np.sin(rad * 7.5)) / 0.06) ** 2)) * (mat == 0) * (P[:, 1] > -0.15)
rivet = (np.sin(ang * 54) > 0.93) * (np.abs(np.sin(rad * 7.5 + 0.35)) < 0.12) * (mat == 0) * (P[:, 1] > -0.15)
wear = 0.9 + 0.2 * np.sin(P[:, 0] * 3.1 + np.sin(P[:, 2] * 2.3) * 2) * np.sin(P[:, 1] * 2.7 + P[:, 2] * 1.9)
base = np.where(mat == 1, 0.35, np.where(mat == 2, 0.35, 0.7)) * wear
val = base * (0.30 * d1 * (0.4 + 0.6 * ao) + 0.03 * ao) + 0.5 * sp1 * (mat != 1) + 2.2 * dcore * (0.5 + 0.5 * ao) + 0.55 * d2 * ao * base + 0.25 * fres * ao
val *= (1 - 0.6 * seam)
val += 0.35 * rivet * d1
lum[hi] = val
cool[hi] = (d2 * 0.25 + fres * 0.35) * ao * (mat != 3)
emis[hi] = (mat == 3) * (1.4 + 0.6 * np.clip(np.sum(n * V, 1), 0, 1) ** 2)

lum = lum.reshape(RH, RW).astype(np.float32)
cool = cool.reshape(RH, RW).astype(np.float32)
emis = emis.reshape(RH, RW).astype(np.float32)
hitm = hit.reshape(RH, RW).astype(np.float32)


def up(arr):
    return np.asarray(Image.fromarray(arr, "F").resize((W, H), Image.BICUBIC))


lum, cool, emis, hitm = up(lum), up(cool), up(emis), np.clip(up(hitm), 0, 1)
x, y = grid(W, H)

# background: smoke lit from below, embers
sm = noise(W, H, 420 * s, 6, a.seed + 1)
sm2 = noise(W, H, 120 * s, 5, a.seed + 2)
bgv = (0.05 + 0.22 * smoothstep(0.35, 0.8, sm * 0.7 + sm2 * 0.4)) * (0.35 + 0.9 * smoothstep(400 * s, H, y))
bgv *= (1 - hitm)
v = lum * hitm + bgv

# eye position on screen, for glow
cpos = np.array(CORE) - ro
f = np.array(TGT) - ro
f /= np.linalg.norm(f)
r_ = np.cross([0, 1, 0], f); r_ /= np.linalg.norm(r_)
u_ = np.cross(f, r_)
zc = cpos @ f
ex = (cpos @ r_) / zc / FOV * H + W / 2
ey = -(cpos @ u_) / zc / FOV * H + H / 2
er = np.hypot(x - ex, y - ey)
glow = np.exp(-er / (140 * s)) * 0.8 + np.exp(-er / (600 * s)) * 0.35
ang_ = np.arctan2(y - ey, x - ex)
rays = (0.5 + 0.5 * np.cos(ang_ * 7 + 0.4)) ** 10 * np.exp(-er / (700 * s)) * 0.15
v = v + glow * 0.6 + rays

levels = np.array([0.0, 0.06, 0.16, 0.32, 0.55, 0.8, 1.2])
vq = np.clip(v, 0, 1.2)
idx = np.clip(np.searchsorted(levels, vq) - 1, 0, len(levels) - 2)
lo, hi_ = levels[idx], levels[idx + 1]
fr = (vq - lo) / (hi_ - lo)
vp = lo + (hi_ - lo) * smoothstep(0.42, 0.58, fr)
v = (vp * 0.8 + vq * 0.2) * hitm + v * (1 - hitm)
img = ramp(np.clip(v, 0, 1.2) / 1.2, [(0, C("#0a090a")), (0.12, C("#1a0e0c")), (0.3, C("#4a2016")), (0.55, C("#c0562e")), (0.75, C("orange")), (1.0, C("#FFE0B0"))])
add(img, C("blue"), np.clip(cool, 0, 1) * 0.35)
iris = 0.75 + 0.25 * np.cos(er / (9 * s) * 2 * math.pi) * smoothstep(20 * s, 60 * s, er)
pupil = 1 - smoothstep(14 * s, 8 * s, np.abs(x - ex)) * smoothstep(150 * s, 120 * s, np.abs(y - ey)) * 0.92
img *= (1 - (1 - pupil) * hitm * (emis > 0.1))[..., None]
add(img, C("#FFF4D0"), np.clip(emis * hitm * iris * pupil, 0, 1.5))
add(img, C("yellow"), np.exp(-er / (60 * s)) * 0.15)

# print grit: a coarse halftone in the midtones, scan lines, dust
mid = smoothstep(0.08, 0.3, v) * smoothstep(0.85, 0.5, v)
dots = halftone(np.clip(v, 0, 1) * 0.9, 9 * s, 22, x, y)
img *= (1 - 0.35 * mid * (1 - dots))[..., None]
scan = 0.5 + 0.5 * np.sin(y * 2 * math.pi / (4 * s))
img *= (1 - 0.07 * scan)[..., None]
rng = np.random.default_rng(a.seed + 4)
speck = (rng.random((H, W)) > 0.9993).astype(np.float32)
speck = blur(speck, 0.8 * s) * 4
add(img, C("warm"), np.clip(speck, 0, 1) * 0.35)
img *= (1 - 0.4 * smoothstep(0.55, 1.25, np.hypot((x - W / 2) / W, (y - H / 2) / H) * 1.6))[..., None]
grain(img, 0.035, a.seed, scale=1.5)
save(img, a.out, a.seed)
