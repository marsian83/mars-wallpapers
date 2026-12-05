"""War of the Worlds poster: a fighting machine straddles a burning town and sweeps the heat ray across the rooftops."""
import math
import os
import sys

import cairo
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib2 import C, args, grid, mask, comp, add, spline, poly, noise, blur, smoothstep, ramp, halftone, grain, stars, save

a = args("heat-ray")
W, H = a.width, a.height
s = W / 3840
x, y = grid(W, H)
rng = np.random.default_rng(a.seed)

HOR = 1720 * s
FIRE_X = 1250 * s


def stretched_noise(scale_x, stretch, octaves, seed):
    n = noise(W, H // stretch + 2, scale_x, octaves, seed)
    return np.asarray(Image.fromarray(n, "F").resize((W, (H // stretch + 2) * stretch), Image.BICUBIC))[:H]


t = y / H
img = ramp(t, [(0.0, C("bg", 0.85)), (0.35, C("#1a1216")), (0.62, C("#3a1626")), (0.80, C("red", 0.55)), (1.0, C("orange", 0.7))])
dx = (x - FIRE_X) / W
glow = np.exp(-(dx / 0.28) ** 2) * np.exp(-np.clip(HOR - y, 0, None) / (380 * s))
add(img, C("orange"), glow * 0.55)
add(img, C("warm"), np.exp(-(dx / 0.10) ** 2) * np.exp(-np.clip(HOR - y, 0, None) / (120 * s)) * 0.5)

tone = np.clip(glow * 0.9, 0, 1) * smoothstep(300 * s, 1200 * s, y)
add(img, C("warm"), halftone(tone * 0.55, 14 * s, 30, x, y) * 0.10)

st = stars(W, H, 0.00010, a.seed, 1.0 * s) * (1 - smoothstep(200 * s, 800 * s, y)) * smoothstep(90 * s, 220 * s, y)
add(img, C("fg"), np.clip(st, 0, 1) * 0.5)

# one big smoke column from the fire, drifting up and left, away from the machine
n1 = noise(W, H, 320 * s, 6, a.seed + 1)
n2 = noise(W, H, 110 * s, 5, a.seed + 2)
up = np.clip((HOR - y) / (1500 * s), 0, None)
cx = FIRE_X - up ** 1.6 * 900 * s + (n1 - 0.5) * 520 * s * (0.3 + up)
width = 170 * s * (1 + 3.2 * up)
plume = np.exp(-((x - cx) / width) ** 2) * smoothstep(1.25, 0.55, up) * smoothstep(HOR + 40 * s, HOR - 100 * s, y)
billow = plume * (0.55 + 0.9 * n2)
smoke = smoothstep(0.42, 0.52, billow)
smoke_in = smoothstep(0.5, 0.9, billow)
lit = np.clip(1 - (HOR - y) / (1400 * s), 0, 1) ** 1.4
smoke_col = ramp(lit, [(0, C("#201a1c")), (0.45, C("#45203a")), (1, C("#a5403f"))])
smoke_col = smoke_col * (1 - 0.25 * smoke_in[..., None]) + C("orange")[None, None] * (0.12 * lit * (1 - smoke_in))[..., None]
comp(img, smoke, smoke_col, 0.95)

rr = np.random.default_rng(a.seed + 9)
windows = []


def town(ctx):
    xx = -20 * s
    base = HOR
    ctx.move_to(xx, H)
    while xx < W + 40 * s:
        kind = rr.random()
        wdt = (120 + rr.random() * 160) * s
        hh = (80 + rr.random() * 120) * s
        if 1660 * s < xx < 1840 * s:
            ctx.line_to(xx, base - 280 * s)
            ctx.line_to(xx + 40 * s, base - 280 * s)
            ctx.line_to(xx + 60 * s, base - 600 * s)
            ctx.line_to(xx + 80 * s, base - 280 * s)
            ctx.line_to(xx + 120 * s, base - 280 * s)
            ctx.line_to(xx + 120 * s, base - 140 * s)
            windows.append((xx + 50 * s, base - 240 * s, 20 * s, 44 * s))
            xx += 120 * s
            continue
        if kind < 0.55:
            ctx.line_to(xx, base - hh)
            ctx.line_to(xx + 0.1 * wdt, base - hh)
            ctx.line_to(xx + 0.1 * wdt, base - hh - 70 * s)
            ctx.line_to(xx + 0.17 * wdt, base - hh - 70 * s)
            ctx.line_to(xx + 0.17 * wdt, base - hh - wdt * 0.17 * 0.9)
            ctx.line_to(xx + wdt / 2, base - hh - wdt * 0.45)
            ctx.line_to(xx + wdt, base - hh)
        elif kind < 0.8:
            ctx.line_to(xx, base - hh)
            ctx.line_to(xx + wdt * 0.2, base - hh)
            ctx.line_to(xx + wdt * 0.2, base - hh - 55 * s)
            ctx.line_to(xx + wdt * 0.28, base - hh - 55 * s)
            ctx.line_to(xx + wdt * 0.28, base - hh)
            ctx.line_to(xx + wdt, base - hh)
        else:
            r = wdt * 0.5
            ctx.line_to(xx, base - hh * 0.5)
            ctx.curve_to(xx, base - hh * 0.5 - r * 1.3, xx + wdt, base - hh * 0.5 - r * 1.3, xx + wdt, base - hh * 0.5)
        for k in range(int(wdt // (60 * s))):
            if rr.random() < 0.55:
                windows.append((xx + 25 * s + k * 60 * s, base - hh * 0.55, 18 * s, 28 * s))
        xx += wdt
    ctx.line_to(W + 40 * s, H)
    ctx.close_path()
    ctx.fill()


tm = mask(W, H, town)
roof = np.argmax(tm > 0.5, axis=0).astype(np.float32)
fz = np.exp(-((x[0] - FIRE_X) / (620 * s)) ** 2)
fn = stretched_noise(26 * s, 5, 4, a.seed + 3)
hm = 0.15 + 1.3 * smoothstep(0.35, 0.75, noise(W, 1, 160 * s, 3, a.seed + 12)[0])
hgt = (roof[None, :] - y) / (300 * s * (0.15 + fz[None, :]) * hm[None, :])
flames = smoothstep(0.0, 0.06, fn * 1.4 - hgt - 0.15) * (fz[None, :] > 0.05) * (hgt > -0.2)
fcol = ramp(np.clip(hgt, 0, 1), [(0, C("yellow")), (0.35, C("warm")), (1, C("orange"))])
add(img, C("orange"), blur(flames, 40 * s) * 0.45)
comp(img, flames, fcol)

town_col = ramp(np.clip((y - HOR + 250 * s) / (700 * s), 0, 1), [(0, C("#1c1015")), (1, C("#0b0a0b"))])
comp(img, tm, town_col)


def wins(ctx):
    for wx, wy, ww, wh in windows:
        ctx.rectangle(wx, wy, ww, wh)
    ctx.fill()


wm = mask(W, H, wins)
wl = np.clip(np.exp(-((x - FIRE_X) / (1500 * s)) ** 2) * 1.3, 0, 1)
comp(img, wm * wl, ramp(wl, [(0, C("orange", 0.5)), (1, C("warm"))]))
rim = np.clip(tm - np.roll(tm, int(5 * s), axis=0), 0, 1) * (0.25 + np.exp(-((x - FIRE_X) / (900 * s)) ** 2))
add(img, C("orange"), rim * 0.7)

# the machine
HX, HY = 2760 * s, 600 * s
cam = (HX - 300 * s, HY + 230 * s)


def seg(ctx, p, q, w1, w2):
    p, q = np.array(p), np.array(q)
    d = q - p
    n = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
    poly(ctx, [p + n * w1, q + n * w2, q - n * w2, p - n * w1])
    ctx.fill()


def leg(ctx, hip, knee, foot, w):
    seg(ctx, hip, knee, w, w * 0.85)
    seg(ctx, knee, foot, w * 0.85, w * 0.5)
    ctx.arc(*knee, w * 1.5, 0, 2 * math.pi)
    ctx.fill()
    ctx.arc(*hip, w * 1.4, 0, 2 * math.pi)
    ctx.fill()
    fx, fy = foot
    ctx.move_to(fx - w * 2.2, fy)
    ctx.line_to(fx, fy - w * 2)
    ctx.line_to(fx + w * 2.2, fy)
    ctx.close_path()
    ctx.fill()


def machine(ctx):
    S = s
    leg(ctx, (HX - 110 * S, HY + 170 * S), (2260 * S, 1040 * S), (2040 * S, 1835 * S), 26 * S)
    leg(ctx, (HX + 130 * S, HY + 170 * S), (3380 * S, 960 * S), (3540 * S, 1865 * S), 26 * S)
    leg(ctx, (HX + 10 * S, HY + 200 * S), (3080 * S, 1250 * S), (2880 * S, 2400 * S), 44 * S)
    ctx.save()
    ctx.translate(HX, HY)
    ctx.rotate(-0.10)
    # carapace: a heavy cowl, flat beneath, with a low dome riding on top
    ctx.move_to(-400 * S, 60 * S)
    ctx.curve_to(-380 * S, -60 * S, -200 * S, -120 * S, 0, -125 * S)
    ctx.curve_to(220 * S, -125 * S, 380 * S, -60 * S, 420 * S, 40 * S)
    ctx.line_to(360 * S, 130 * S)
    ctx.curve_to(200 * S, 200 * S, -180 * S, 200 * S, -330 * S, 140 * S)
    ctx.close_path()
    ctx.fill()
    ctx.save()
    ctx.translate(40 * S, -110 * S)
    ctx.scale(1.0, 0.62)
    ctx.arc(0, 0, 230 * S, math.pi, 2 * math.pi)
    ctx.fill()
    ctx.restore()
    ctx.rectangle(-230 * S, 150 * S, 460 * S, 60 * S)
    ctx.fill()
    ctx.restore()
    # generator arm and the camera box
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(22 * S)
    ctx.move_to(HX - 180 * S, HY + 120 * S)
    ctx.line_to(cam[0] + 80 * S, cam[1] - 60 * S)
    ctx.line_to(cam[0] + 10 * S, cam[1])
    ctx.stroke()
    ctx.save()
    ctx.translate(*cam)
    ctx.rotate(math.atan2(1750 - 830, 1310 - 2460))
    ctx.rectangle(-30 * S, -40 * S, 110 * S, 80 * S)
    ctx.fill()
    ctx.restore()
    ctx.set_line_width(9 * S)
    for i, off in enumerate((-150, -90, -20, 70, 150, 210)):
        x0 = HX + off * S
        y0 = HY + 200 * S
        L = (280 + 150 * ((i * 7) % 3)) * S
        sw = (1 if i % 2 else -1) * 70 * S
        spline(ctx, [(x0, y0), (x0 + sw * 0.3, y0 + L * 0.35), (x0 - sw * 0.5, y0 + L * 0.7), (x0 + sw * 0.4, y0 + L)])
        ctx.stroke()


mm = mask(W, H, machine)
body = ramp(np.clip(y / H, 0, 1), [(0, C("#141113")), (1, C("#0a0909"))])
comp(img, mm, body)
face = np.exp(-np.clip(x - 1500 * s, 0, None) / (2600 * s))
for ddx, ddy, col, amt in ((int(-12 * s), int(10 * s), C("orange"), 0.85), (int(-4 * s), int(3 * s), C("warm"), 0.9)):
    edge = np.clip(mm - np.roll(np.roll(mm, -ddx, axis=1), -ddy, axis=0), 0, 1)
    add(img, col, edge * amt * face)
top_rim = np.clip(mm - np.roll(mm, int(5 * s), axis=0), 0, 1) * smoothstep(1000 * s, 450 * s, y)
add(img, C("blue"), top_rim * 0.5)

# panel seam across the cowl
def seam(ctx):
    ctx.save()
    ctx.translate(HX, HY)
    ctx.rotate(-0.10)
    ctx.set_line_width(4 * s)
    ctx.move_to(-360 * s, 40 * s)
    ctx.curve_to(-150 * s, 0, 150 * s, 0, 400 * s, 30 * s)
    ctx.stroke()
    ctx.restore()


add(img, C("orange"), mask(W, H, seam) * 0.18 * face)

# slit eye at the front of the cowl
ex, ey = HX - 300 * s, HY + 70 * s
ang = -0.10
u = (x - ex) * math.cos(ang) + (y - ey) * math.sin(ang)
v = -(x - ex) * math.sin(ang) + (y - ey) * math.cos(ang)
slit = np.clip((1 - (u / (70 * s)) ** 2 - (v / (11 * s)) ** 2) * 12, 0, 1)
comp(img, slit, C("#FFF1C9"))
add(img, C("orange"), np.exp(-((u / (150 * s)) ** 2 + (v / (50 * s)) ** 2)) * 0.6)

# the heat ray
tx, ty = FIRE_X + 60 * s, HOR - 90 * s
vx, vy = tx - cam[0], ty - cam[1]
L = math.hypot(vx, vy)
ux, uy = vx / L, vy / L
along = (x - cam[0]) * ux + (y - cam[1]) * uy
perp = np.abs(-(x - cam[0]) * uy + (y - cam[1]) * ux)
on = smoothstep(40 * s, 120 * s, along) * smoothstep(L + 40 * s, L - 40 * s, along)
waver = 1 + 0.5 * (noise(W, H, 140 * s, 2, a.seed + 7) - 0.5)
core = np.clip(5 * s * waver - perp + 0.5, 0, 1) * on
add(img, C("orange"), np.exp(-(perp / (40 * s)) ** 2) * on * 0.6)
add(img, C("warm"), np.exp(-(perp / (13 * s)) ** 2) * on * 0.8)
comp(img, core, C("#FFF4D6"))

rb = np.hypot(x - tx, y - ty)
add(img, C("yellow"), np.exp(-(rb / (70 * s)) ** 2))
add(img, C("orange"), np.exp(-(rb / (280 * s)) ** 1.5) * 0.45)
ang = np.arctan2(y - ty, x - tx)
spikes = (0.5 + 0.5 * np.cos(ang * 9 + 0.3)) ** 10 * np.exp(-rb / (260 * s)) * smoothstep(ty + 40 * s, ty - 40 * s, y)
add(img, C("warm"), spikes * 0.6)
cr = np.hypot(x - cam[0], y - cam[1])
add(img, C("warm"), np.exp(-(cr / (36 * s)) ** 2))

# embers
emb = np.zeros((H, W), np.float32)
n = int(700)
ex_ = (FIRE_X + rng.normal(0, 500, n) * s - rng.random(n) * 300 * s).astype(int)
ey_ = (HOR - np.abs(rng.normal(0, 450, n)) * s).astype(int)
ok = (ex_ > 0) & (ex_ < W) & (ey_ > 0) & (ey_ < H)
np.add.at(emb, (ey_[ok], ex_[ok]), rng.random(ok.sum()) * 2 + 0.5)
add(img, C("warm"), np.clip(blur(emb, 1.6 * s) * 9, 0, 1))

img *= (1 - 0.35 * smoothstep(0.55, 1.2, np.hypot((x - W / 2) / W, (y - H / 2) / H) * 1.6))[..., None]
grain(img, 0.016, a.seed)
save(img, a.out, a.seed)
