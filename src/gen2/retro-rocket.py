"""Risograph poster in the 1950s manner, no text: a finned rocket swoops in on a looming halftone Mars, its trail curling behind it."""
import math
import os
import sys

import cairo
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib2 import C, args, grid, mask, comp, add, spline, noise, blur, smoothstep, halftone, grain, save

a = args("retro-rocket")
W, H = a.width, a.height
s = W / 3840
x, y = grid(W, H)
rng = np.random.default_rng(a.seed)

stock = C("#131213")
img = np.ones((H, W, 3), np.float32) * stock
fib = noise(W, H, 50 * s, 4, a.seed + 1)
img *= (0.95 + 0.1 * fib)[..., None]
ink_tex = noise(W, H, 7 * s, 3, a.seed + 2)


def ink(layer, color, off=(0, 0), strength=0.92):
    """Lay a riso ink: slightly misregistered, a little patchy, light-on-dark."""
    if off != (0, 0):
        layer = np.roll(np.roll(layer, int(off[0] * s), axis=1), int(off[1] * s), axis=0)
    cov = np.clip(layer, 0, 1) * (0.82 + 0.18 * ink_tex) * strength
    comp(img, cov, color)


# sunburst rays from behind Mars, very faint, a period touch
MX, MY, MR = 2950 * s, 1950 * s, 1150 * s
ang = np.arctan2(y - MY, x - MX)
rays = smoothstep(0.55, 0.62, 0.5 + 0.5 * np.cos(ang * 36)) * smoothstep(MR, MR + 300 * s, np.hypot(x - MX, y - MY)) * np.exp(-np.hypot(x - MX, y - MY) / (1500 * s))
ink(rays * 0.09, C("purple", 0.7))

# stars: four-point sparkles
def sparkle(ctx):
    for _ in range(46):
        sx, sy = rng.uniform(0, W), rng.uniform(170 * s, H)
        if math.hypot(sx - MX, sy - MY) < MR + 80 * s:
            continue
        r = rng.choice([6, 9, 14, 24], p=[0.5, 0.3, 0.15, 0.05]) * s
        ctx.move_to(sx, sy - r)
        ctx.curve_to(sx + r * 0.12, sy - r * 0.12, sx + r * 0.12, sy - r * 0.12, sx + r, sy)
        ctx.curve_to(sx + r * 0.12, sy + r * 0.12, sx + r * 0.12, sy + r * 0.12, sx, sy + r)
        ctx.curve_to(sx - r * 0.12, sy + r * 0.12, sx - r * 0.12, sy + r * 0.12, sx - r, sy)
        ctx.curve_to(sx - r * 0.12, sy - r * 0.12, sx - r * 0.12, sy - r * 0.12, sx, sy - r)
        ctx.close_path()
        ctx.fill()


ink(mask(W, H, sparkle), C("warm"), strength=0.85)

# orbit diagram lines around the planet
def orbits(ctx):
    ctx.set_line_width(3 * s)
    ctx.set_dash([18 * s, 14 * s])
    for k, (rx, ry, rot) in enumerate(((1500, 420, -0.32), (1820, 560, -0.32))):
        ctx.save()
        ctx.translate(MX, MY)
        ctx.rotate(rot)
        ctx.scale(rx * s, ry * s)
        ctx.arc(0, 0, 1, 0, 2 * math.pi)
        ctx.restore()
        ctx.stroke()


orb = mask(W, H, orbits)
ink(orb, C("blue"), strength=0.5)

# Mars: orange ink in halftone, red ink for the dark terrain, blue limb
dx, dy = (x - MX) / MR, (y - MY) / MR
rr = np.sqrt(dx * dx + dy * dy)
disk = np.clip((1 - rr) * MR + 0.5, 0, 1)
nz = np.sqrt(np.clip(1 - rr * rr, 0, 1))
lam = np.clip(-dx * 0.72 - dy * 0.62 + nz * 0.32, 0, 1)
lon = np.arctan2(dx, nz + 1e-6)
lat = np.arcsin(np.clip(dy, -1, 1))
terr = noise(W, H, 260 * s, 5, a.seed + 3)
dark = smoothstep(0.52, 0.62, terr) * (0.6 + 0.4 * np.sin(lat * 3 + 0.5))
cap = smoothstep(-0.78, -0.86, lat) * 0
o_tone = lam ** 0.9
ink(disk * halftone(o_tone * 0.72, 13 * s, 15, x, y), C("orange"), (0, 0), strength=0.8)
ink(disk * halftone(dark * lam * 0.55, 13 * s, 75, x, y), C("red"), (5, -3), strength=0.85)
band = np.clip(1 - np.abs(rr - 1.0) * MR / (14 * s), 0, 1)
ink(band * smoothstep(-0.2, 0.6, -dx - dy), C("blue"), (-4, 4))

# the trail: a fat ribbon that loops in from the left
TIPX, TIPY = 1500 * s - math.cos(math.radians(22)) * 780 * s, 860 * s - math.sin(math.radians(22)) * 780 * s
trail_pts = [(-200 * s, 1600 * s), (250 * s, 1300 * s), (380 * s, 850 * s), (TIPX - 190 * s, TIPY - 75 * s), (TIPX, TIPY)]


def trail(ctx, width):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(width)
    ctx.move_to(-200 * s, 1750 * s)
    ctx.curve_to(250 * s, 1000 * s, TIPX - 700 * s, TIPY - 290 * s, TIPX, TIPY)
    ctx.stroke()


RXc, RYc = 1500 * s, 860 * s
t_out = mask(W, H, lambda c: trail(c, 120 * s))
t_mid = mask(W, H, lambda c: trail(c, 64 * s))
t_core = mask(W, H, lambda c: trail(c, 22 * s))
fade = smoothstep(-200 * s, TIPX, x)
ink(t_out * halftone(np.clip(fade * 0.9, 0, 1) * 0.8 + 0.1, 11 * s, 45, x, y), C("red"), (3, 2))
ink(t_mid * smoothstep(0, 700 * s, x), C("orange"), (0, 0))
ink(t_core * smoothstep(200 * s, TIPX, x), C("yellow"), (-2, 1))

# the rocket, pointing down-right at Mars
ROT = math.radians(22)
LEN = 1000 * s
RAD = 96 * s


def body(ctx):
    ctx.save()
    ctx.translate(RXc, RYc)
    ctx.rotate(ROT)
    ctx.move_to(LEN * 0.55, 0)
    ctx.curve_to(LEN * 0.35, -RAD * 1.05, LEN * 0.0, -RAD * 1.05, -LEN * 0.35, -RAD * 0.82)
    ctx.curve_to(-LEN * 0.45, -RAD * 0.75, -LEN * 0.45, RAD * 0.75, -LEN * 0.35, RAD * 0.82)
    ctx.curve_to(LEN * 0.0, RAD * 1.05, LEN * 0.35, RAD * 1.05, LEN * 0.55, 0)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def fins(ctx):
    ctx.save()
    ctx.translate(RXc, RYc)
    ctx.rotate(ROT)
    for sg in (-1, 1):
        ctx.move_to(-LEN * 0.02, sg * RAD * 0.9)
        ctx.curve_to(-LEN * 0.20, sg * RAD * 1.1, -LEN * 0.42, sg * RAD * 1.6, -LEN * 0.60, sg * RAD * 2.05)
        ctx.curve_to(-LEN * 0.58, sg * RAD * 1.4, -LEN * 0.52, sg * RAD * 0.9, -LEN * 0.42, sg * RAD * 0.55)
        ctx.close_path()
        ctx.fill()
    ctx.restore()


def nozzle(ctx):
    ctx.save()
    ctx.translate(RXc, RYc)
    ctx.rotate(ROT)
    ctx.move_to(-LEN * 0.40, -RAD * 0.45)
    ctx.line_to(-LEN * 0.49, -RAD * 0.62)
    ctx.line_to(-LEN * 0.49, RAD * 0.62)
    ctx.line_to(-LEN * 0.40, RAD * 0.45)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def stripe(ctx):
    ctx.save()
    ctx.translate(RXc, RYc)
    ctx.rotate(ROT)
    ctx.rectangle(LEN * 0.27, -RAD * 1.2, LEN * 0.05, RAD * 2.4)
    ctx.fill()
    ctx.restore()


def ports(ctx):
    ctx.save()
    ctx.translate(RXc, RYc)
    ctx.rotate(ROT)
    for u in (0.12, -0.02, -0.16):
        ctx.arc(LEN * u, -RAD * 0.12, RAD * 0.26, 0, 2 * math.pi)
        ctx.new_sub_path()
    ctx.fill()
    ctx.restore()


bm = mask(W, H, body)
fm = mask(W, H, fins)
nm = mask(W, H, nozzle)
sm = mask(W, H, stripe) * bm
pm = mask(W, H, ports)
# local coords for shading the hull
cu = (x - RXc) * math.cos(ROT) + (y - RYc) * math.sin(ROT)
cv = -(x - RXc) * math.sin(ROT) + (y - RYc) * math.cos(ROT)
hull_light = np.clip(0.5 - cv / (RAD * 2.0), 0, 1)

comp(img, np.clip(bm + fm + nm, 0, 1), C("#0f0e0f"))
ink(nm, C("s2"), strength=1.0)
ink(fm, C("red"), (3, -2))
ink(fm * halftone(np.clip(cv / (RAD * 2.6), 0, 1) * 0.7, 10 * s, 45, x, y), C("#7a2a52"), (3, -2), strength=1.0)
ink(bm, C("fg"), strength=0.95)
ink(bm * halftone(np.clip((cv / RAD) * 0.6 + 0.15, 0, 1) * 0.85, 10 * s, 75, x, y), C("blue", 0.7), (-3, 3), strength=1.0)
ink(sm, C("red"), (3, -2))
ink(pm, C("#0f0e0f"), strength=1.0)
pr = mask(W, H, lambda c: (c.save(), c.translate(RXc, RYc), c.rotate(ROT), [(c.arc(LEN * u, -RAD * 0.12, RAD * 0.17, 0, 2 * math.pi), c.new_sub_path()) for u in (0.12, -0.02, -0.16)], c.fill(), c.restore()))
ink(pr, C("warm"), strength=1.0)
ink(np.clip(bm - np.roll(np.roll(bm, int(6 * s), 1), int(6 * s), 0), 0, 1), C("#FFF6E8"), strength=0.7)

# exhaust flame out of the nozzle
def flame(ctx, k=1.0):
    ctx.save()
    ctx.translate(RXc, RYc)
    ctx.rotate(ROT)
    ctx.translate(-LEN * 0.49, 0)
    ctx.scale(k, k * 0.8)
    ctx.move_to(0, -RAD * 0.55)
    ctx.curve_to(-LEN * 0.11, -RAD * 0.5, -LEN * 0.23, -RAD * 0.15, -LEN * 0.31, 0)
    ctx.curve_to(-LEN * 0.23, RAD * 0.15, -LEN * 0.11, RAD * 0.5, 0, RAD * 0.55)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


flm = mask(W, H, flame)
ink(flm, C("orange"), (2, 1))
inner = mask(W, H, lambda c: flame(c, 0.55))
ink(inner, C("yellow"), (-1, 0))

# small moons
for (qx, qy, qr) in ((3500 * s, 520 * s, 70 * s), (2350 * s, 330 * s, 38 * s)):
    q = np.hypot(x - qx, y - qy)
    ink(np.clip(qr - q + 0.5, 0, 1) * halftone(np.clip(0.9 - (x - qx + y - qy) / (qr * 2.4), 0, 1), 8 * s, 15, x, y), C("warm"))

grain(img, 0.02, a.seed)
save(img, a.out, a.seed)
