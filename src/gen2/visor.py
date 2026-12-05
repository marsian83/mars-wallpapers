"""An astronaut's helmet, close and turned three-quarters; the visor holds the whole Martian sunset: blue sun, dunes, a waiting lander."""
import math
import os
import sys

import cairo
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib2 import C, args, grid, mask, comp, add, spline, noise, blur, smoothstep, ramp, grain, stars, save

a = args("visor")
W, H = a.width, a.height
s = W / 3840
x, y = grid(W, H)

# backdrop: night falling over a far plain, kept soft so the helmet reads as near
img = ramp(y / H, [(0, C("bg", 0.8)), (0.55, C("#15161c")), (0.74, C("#1f2433")), (0.76, C("#16131a")), (1, C("#0e0d0f"))])
add(img, C("blue", 0.5), np.exp(-((x - 3300 * s) / (900 * s)) ** 2) * np.exp(-np.abs(y - 1630 * s) / (180 * s)) * 0.5)
add(img, C("purple", 0.35), np.exp(-((y - 1450 * s) / (160 * s)) ** 2) * 0.35)
add(img, C("red", 0.3), np.exp(-((y - 1560 * s) / (90 * s)) ** 2) * 0.35)
st = stars(W, H, 0.00022, a.seed, 1.0 * s) * smoothstep(80 * s, 260 * s, y) * smoothstep(1550 * s, 1000 * s, y)
add(img, C("fg"), np.clip(st, 0, 1) * 0.55)
ridge = 1640 * s + (noise(W, 1, 500 * s, 4, a.seed + 1)[0] - 0.5) * 120 * s
far = smoothstep(-1, 1, y - ridge[None, :])
comp(img, far, C("#100e10"))

CX, CY, R = 1300 * s, 1180 * s, 780 * s
LX, LY, LZ = 0.75, -0.25, -0.55
nx = (x - CX) / R
ny = (y - CY) / R
rho = nx * nx + ny * ny
nz = np.sqrt(np.clip(1 - rho, 0, 1))

# suit: shoulders and neck ring
def suit(ctx):
    ctx.move_to(150 * s, H + 10)
    ctx.curve_to(250 * s, 1780 * s, 700 * s, 1690 * s, 1250 * s, 1700 * s)
    ctx.curve_to(1850 * s, 1710 * s, 2350 * s, 1800 * s, 2500 * s, H + 10)
    ctx.close_path()
    ctx.fill()


sm = mask(W, H, suit)
suit_n = noise(W, H, 60 * s, 4, a.seed + 2)
suit_col = ramp(np.clip((y - 1700 * s) / (500 * s), 0, 1), [(0, C("#2a2a2c")), (1, C("#151516"))]) * (0.9 + 0.2 * suit_n[..., None])
comp(img, sm, suit_col)
edge = np.clip(sm - np.roll(sm, int(-8 * s), axis=1), 0, 1)
add(img, C("blue"), edge * 0.45 * smoothstep(1500 * s, 2400 * s, x))


def ring(ctx):
    ctx.save()
    ctx.translate(CX + 40 * s, CY + 700 * s)
    ctx.scale(1, 0.30)
    ctx.arc(0, 0, 640 * s, 0, 2 * math.pi)
    ctx.restore()
    ctx.fill()


rm = mask(W, H, ring)
rmn = np.clip((x - CX - 40 * s) / (640 * s), -1, 1)
ring_col = ramp((rmn + 1) / 2, [(0, C("#1a1a1c")), (0.6, C("#3a3a40")), (0.9, C("#7d8aa8")), (1, C("#2a2a2c"))])
comp(img, rm, ring_col)
add(img, C("orange"), rm * smoothstep(CY + 600 * s, CY + 520 * s, y) * 0.0)

# helmet shell
shell = np.clip((1 - np.sqrt(rho)) * R + 0.5, 0, 1)
lam = np.clip(nx * LX + ny * LY + nz * LZ, 0, 1)
rim = (1 - nz) ** 3
key = np.clip(nx * 0.95 - ny * 0.1, 0, 1) * rim
bounce = np.clip(ny, 0, 1) * 0.5 * nz
top = np.clip(-ny * 0.6 - nx * 0.4 + nz * 0.3, 0, 1) ** 2
base_c = C("#d8d8d4")
col = base_c[None, None] * (0.08 + 0.20 * top)[..., None]
col += C("blue")[None, None] * (key * 1.2 + lam * 0.25)[..., None]
col += C("orange")[None, None] * (bounce * 0.18)[..., None]
# mission stripe over the crown
stripe = smoothstep(0.06, 0.05, np.abs(nx * 0.85 + ny * 0.53 + 0.05 - 0.0 * nz)) * (ny < 0.2)
stripe = np.clip(stripe, 0, 1)
col = col * (1 - stripe[..., None]) + (C("orange")[None, None] * (0.35 + 0.65 * (0.4 * top + key * 1.5 + lam * 0.4))[..., None]) * stripe[..., None]
comp(img, shell, col)

# visor: a second, wider sphere set forward and right
VX, VY, VR = CX + 220 * s, CY + 50 * s, 640 * s
VRX, VRY = 560 * s, 520 * s


def visor_shape(ctx, grow=0.0):
    ctx.save()
    ctx.translate(VX, VY)
    ctx.rotate(-0.08)
    ctx.scale((VRX + grow) / (VRY + grow), 1)
    ctx.arc(0, 0, VRY + grow, 0, 2 * math.pi)
    ctx.restore()
    ctx.fill()


frame = mask(W, H, lambda c: visor_shape(c, 46 * s))
vm = mask(W, H, visor_shape)
fu = np.clip((x - VX) / (VRX + 46 * s), -1, 1)
fv = np.clip((y - VY) / (VRY + 46 * s), -1, 1)
frame_col = ramp(np.clip(0.5 + 0.5 * (fu * 0.9 - fv * 0.3), 0, 1), [(0, C("#141416")), (0.7, C("#2c2c30")), (0.95, C("#8fa6d6")), (1, C("#3a3a40"))])
comp(img, frame * shell, frame_col)

vx = (x - VX) / VR
vy = (y - VY) / VR
vrho = vx * vx + vy * vy
vz = np.sqrt(np.clip(1 - vrho, 0.0, 1))
# reflect a ray from the viewer (0,0,-1) about the visor normal
rx = 2 * vz * vx
ry = 2 * vz * vy
rz = 2 * vz * vz - 1
PITCH = 0.32
ry, rz = ry * math.cos(PITCH) - rz * math.sin(PITCH), ry * math.sin(PITCH) + rz * math.cos(PITCH)
az = np.arctan2(rx, rz)
el = np.arcsin(np.clip(-ry, -1, 1))
SUN_AZ, SUN_EL = -0.25, 0.06
dsun = np.sqrt(((az - SUN_AZ) * 1.0) ** 2 + ((el - SUN_EL) * 1.4) ** 2)
sky = ramp(np.clip(el / 0.9, 0, 1), [(0, C("#4a72b8")), (0.12, C("#26386a")), (0.4, C("#121830")), (1, C("#07070b"))])
sky += C("blue")[None, None] * (np.exp(-dsun / 0.3) * 0.9 + np.exp(-dsun / 0.9) * 0.35)[..., None]
sky += C("teal")[None, None] * (np.exp(-dsun / 0.12) * 0.25)[..., None]
sky += C("#e8f0ff")[None, None] * (np.exp(-(dsun / 0.035) ** 2) * 1.0)[..., None]
sky += C("warm")[None, None] * (np.exp(-np.abs(el) / 0.06) * 0.20 * np.exp(-np.abs(az - SUN_AZ) / 1.2))[..., None]
hz = 0.025 * np.sin(az * 5 + 1) + 0.012 * np.sin(az * 13 + 2) + 0.006 * np.sin(az * 31) + 0.06 * np.exp(-((az - 0.9) / 0.10) ** 2)
ground_m = smoothstep(0.004, -0.004, el - hz)
gshade = np.clip(-(el - hz) / 0.6, 0, 1)
dl = 0.5 + 0.5 * np.sin(az * 9 + 1.3 * np.sin(az * 3)) * np.sin(az * 4.1 + 2)
gcol = ramp(gshade, [(0, C("#5a301c")), (0.25, C("#2e1810")), (1, C("#0e0a09"))])
gcol *= (0.85 + 0.25 * dl)[..., None]
gcol += C("blue")[None, None] * (np.exp(-dsun / 0.25) * 0.25 * smoothstep(0.12, 0, -el + hz))[..., None]
env = sky * (1 - ground_m[..., None]) + gcol * ground_m[..., None]
# a lander far off on the plain, its window lit
LAZ, LEL = 0.42, 0.0
lu = (az - LAZ) / 0.05
lv = (el - hz - 0.0) / 0.05
lander = ((np.abs(lu) < 0.9) & (lv > 0) & (lv < 0.6 - 0.3 * np.abs(lu))) | ((np.abs(lu) < 0.35) & (lv > 0.5) & (lv < 1.0))
legs = (np.abs(np.abs(lu) - 0.8 + lv * 0.4) < 0.07) & (lv > -0.25) & (lv < 0.1)
lm = (lander | legs).astype(np.float32)
lm = blur(lm, 1.0 * s)
env = env * (1 - lm[..., None]) + C("#0a0a0c")[None, None] * lm[..., None]
env += C("warm")[None, None] * (np.exp(-((lu - 0.1) ** 2 + (lv - 0.75) ** 2) / 0.02) * 1.2)[..., None]
stv = stars(W, H, 0.0006, a.seed + 3, 0.7 * s) * smoothstep(0.15, 0.4, el)
env += C("fg")[None, None] * np.clip(stv, 0, 1)[..., None] * 0.6
fres = 0.55 + 0.45 * (1 - vz) ** 2
tint = np.array([1.0, 0.93, 0.80], np.float32)
vis_col = env * tint * fres[..., None] * 1.3
# interior shadow, the faint face behind the glass is left out on purpose: the visor is a mirror
spec = np.exp(-(((vx + 0.42) / 0.10) ** 2 + ((vy + 0.48) / 0.28) ** 2))
spec_band = np.exp(-((np.sqrt((vx + 0.15) ** 2 + (vy + 0.15) ** 2) - 0.82) / 0.035) ** 2) * smoothstep(0.1, -0.6, vx + vy)
vis_col += C("#dfe8ff")[None, None] * (spec * 0.55 + spec_band * 0.18)[..., None]
comp(img, vm * shell, vis_col)

# side lamp module and its glow
EX, EY = CX - 640 * s, CY - 40 * s
er = np.hypot((x - EX) / 0.55, y - EY)
ear = np.clip(150 * s - er + 0.5, 0, 1) * shell
comp(img, ear, C("#1a1a1c"))
earr = np.clip(1 - np.abs(er - 135 * s) / (6 * s), 0, 1) * shell
add(img, C("fg"), earr * 0.18 * smoothstep(EY + 100 * s, EY - 150 * s, y))
lr = np.hypot(x - EX, y - (EY - 60 * s))
add(img, C("orange"), np.clip(13 * s - lr, 0, 1) + np.exp(-(lr / (70 * s)) ** 2) * 0.45)

# shoulder patch
PX, PY = 2200 * s, 2010 * s
pr = np.hypot((x - PX) / 1.0, (y - PY) / 0.8)
comp(img, np.clip(90 * s - pr + 0.5, 0, 1) * sm, C("orange", 0.75))
comp(img, np.clip(62 * s - pr + 0.5, 0, 1) * sm, C("#1a1a1c"))
dr = np.hypot(x - PX - 20 * s, (y - PY) / 0.8 + 10 * s)
comp(img, np.clip(26 * s - dr + 0.5, 0, 1) * sm, C("orange", 0.75))

img *= (1 - 0.3 * smoothstep(0.5, 1.3, np.hypot((x - W * 0.45) / W, (y - H / 2) / H) * 1.6))[..., None]
grain(img, 0.014, a.seed)
save(img, a.out, a.seed)
