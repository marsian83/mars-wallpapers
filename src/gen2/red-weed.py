"""The red weed has taken the street: curling fronds in the foreground, choked terraces under the moon, a silent machine at the far end."""
import math
import os
import sys

import cairo
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib2 import C, args, grid, mask, comp, add, poly, noise, blur, smoothstep, ramp, halftone, grain, stars, save

a = args("red-weed")
W, H = a.width, a.height
s = W / 3840
x, y = grid(W, H)
rng = np.random.default_rng(a.seed)

VX, VY = 1980 * s, 1230 * s

# sky with a large moon low over the far end of the street
img = ramp(y / (1300 * s), [(0, C("#0b0c10")), (0.7, C("#121726")), (1, C("#1b2236"))])
MX, MY, MR = 2160 * s, 760 * s, 300 * s
mr = np.hypot(x - MX, y - MY)
add(img, C("blue"), np.exp(-np.clip(mr - MR, 0, None) / (260 * s)) * 0.22)
moon = np.clip(MR - mr + 0.5, 0, 1)
mt = noise(W, H, 150 * s, 4, a.seed + 1)
moon_col = C("#cfd8ea")[None, None] * (0.86 + 0.14 * smoothstep(0.35, 0.75, mt))[..., None] * (1 - 0.18 * smoothstep(0.6, 1.0, mr / MR))[..., None]
comp(img, moon, moon_col)
st = stars(W, H, 0.0002, a.seed, 1.0 * s) * smoothstep(80 * s, 260 * s, y) * smoothstep(MR * 1.2, MR * 2, mr)
add(img, C("fg"), np.clip(st, 0, 1) * 0.5)

# the machine at the end of the street, standing dead
def machine(ctx):
    bx, by = 2080 * s, 860 * s
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for (fx, kx, w) in ((-260, -170, 10), (230, 150, 10), (40, 60, 12)):
        ctx.set_line_width(w * s)
        ctx.move_to(bx, by + 40 * s)
        ctx.line_to(bx + kx * s, by + 200 * s)
        ctx.line_to(bx + fx * s, VY + 10 * s)
        ctx.stroke()
    ctx.save()
    ctx.translate(bx, by)
    ctx.rotate(0.22)
    ctx.move_to(-150 * s, 10 * s)
    ctx.curve_to(-140 * s, -30 * s, -80 * s, -55 * s, 0, -56 * s)
    ctx.curve_to(90 * s, -56 * s, 150 * s, -25 * s, 160 * s, 10 * s)
    ctx.line_to(130 * s, 48 * s)
    ctx.curve_to(70 * s, 72 * s, -70 * s, 72 * s, -125 * s, 50 * s)
    ctx.close_path()
    ctx.fill()
    ctx.scale(1, 0.6)
    ctx.arc(15 * s, -85 * s, 90 * s, math.pi, 2 * math.pi)
    ctx.fill()
    ctx.restore()
    ctx.set_line_width(4 * s)
    for k in range(5):
        ox = (-70 + k * 35) * s
        ctx.move_to(bx + ox, by + 40 * s)
        ctx.curve_to(bx + ox + 20 * s, by + 120 * s, bx + ox - 30 * s, by + 180 * s, bx + ox + (k - 2) * 12 * s, by + 260 * s)
        ctx.stroke()


mm = mask(W, H, machine, ss=2)
comp(img, mm, C("#0e1018"))
add(img, C("blue"), np.clip(mm - np.roll(mm, int(3 * s), axis=0), 0, 1) * 0.4)

# terraces on both sides in one-point perspective
def side(sign, seed):
    r = np.random.default_rng(seed)
    blds = []
    xe = 0.0 if sign < 0 else W
    t = 0.0
    while True:
        depth0 = t
        t += r.uniform(0.18, 0.32)
        depth1 = t
        if depth1 > 2.6:
            break
        blds.append((depth0, depth1, r.uniform(0.85, 1.25), r.random()))
    return blds


def to_screen(sign, depth, h):
    """depth 0 = picture plane at the frame edge; larger = further down the street. h = height in facade units (0 base, 1 eaves)."""
    k = 1 / (1 + depth * 1.6)
    edge_x = VX + sign * (VX + 120 * s) * k
    base_y = VY + 900 * s * k
    eave_y = VY - 1150 * s * k
    return edge_x, base_y + (eave_y - base_y) * h


def facades(ctx, sign, blds):
    for d0, d1, hm, ph in blds:
        p = []
        x0, b0 = to_screen(sign, d0, 0)
        x1, b1 = to_screen(sign, d1, 0)
        _, e0 = to_screen(sign, d0, hm)
        _, e1 = to_screen(sign, d1, hm)
        p = [(x0, b0), (x0, e0)]
        if ph < 0.45:
            xm = (x0 + x1) / 2
            _, em = to_screen(sign, (d0 + d1) / 2, hm + 0.32)
            p.append((xm, em))
        p += [(x1, e1), (x1, b1)]
        poly(ctx, p)
        ctx.fill()
        if ph > 0.3:
            cd = d0 + (d1 - d0) * 0.75
            cx, _ = to_screen(sign, cd, 0)
            cx2, _ = to_screen(sign, cd + 0.03, 0)
            _, ct = to_screen(sign, cd, hm + 0.22)
            _, cb = to_screen(sign, cd, hm - 0.02)
            ctx.rectangle(min(cx, cx2), ct, abs(cx2 - cx) + 1, cb - ct)
            ctx.fill()


def windows(ctx, sign, blds):
    for d0, d1, hm, ph in blds:
        n = 2 if (d1 - d0) > 0.24 else 1
        for i in range(n):
            for row in (0.25, 0.62):
                wd0 = d0 + (d1 - d0) * (0.18 + i * 0.45)
                wd1 = wd0 + (d1 - d0) * 0.2
                xa, ya0 = to_screen(sign, wd0, row * hm)
                xb, yb0 = to_screen(sign, wd1, row * hm)
                _, ya1 = to_screen(sign, wd0, (row + 0.2) * hm)
                _, yb1 = to_screen(sign, wd1, (row + 0.2) * hm)
                poly(ctx, [(xa, ya0), (xa, ya1), (xb, yb1), (xb, yb0)])
                ctx.fill()


L = side(-1, a.seed + 2)
R = side(1, a.seed + 3)
fm = mask(W, H, lambda c: (facades(c, -1, L), facades(c, 1, R)))
depth_shade = np.clip(np.abs(x - VX) / (VX + 120 * s), 0, 1)
fac_col = ramp(depth_shade, [(0, C("#151a26")), (0.5, C("#12151d")), (1, C("#0e0f13"))])
bt = noise(W, H, 30 * s, 3, a.seed + 4)
fac_col *= (0.9 + 0.2 * bt[..., None])
comp(img, fm, fac_col)
add(img, C("blue"), np.clip(fm - np.roll(fm, int(4 * s), axis=0), 0, 1) * 0.45 * smoothstep(1.0, 0.2, depth_shade))
wm = mask(W, H, lambda c: (windows(c, -1, L), windows(c, 1, R)))
comp(img, wm * fm, C("#07080b"))
add(img, C("blue"), np.clip(wm - np.roll(wm, int(-3 * s), axis=1), 0, 1) * fm * 0.06)

# the street itself
street = (y > VY) & (fm < 0.5)
st_col = ramp(np.clip((y - VY) / (930 * s), 0, 1), [(0, C("#1a1f2c")), (0.2, C("#12141b")), (1, C("#0c0c0f"))])
cob = 0.5 + 0.5 * np.sin((x - VX) / np.clip(y - VY, 1, None) * 60) * np.sin(np.log(np.clip(y - VY, 1, None)) * 40)
st_col *= (0.92 + 0.12 * cob * smoothstep(VY + 60 * s, VY + 400 * s, y))[..., None]
comp(img, street * (1 - fm), st_col)
add(img, C("blue"), np.exp(-np.abs(x - VX) / (300 * s)) * smoothstep(VY, VY + 40 * s, y) * np.exp(-(y - VY) / (400 * s)) * 0.12 * (y > VY))


# the weed, its geometry: tapering, curling tendrils with bladder-like pods
def tendril(ctx, x0, y0, ang, length, w0, curl, rr, pods=True):
    pts = []
    px, py, a_ = x0, y0, ang
    n = 60
    step = length / n
    for i in range(n):
        t = i / n
        a_ += curl * (0.2 + 2.4 * t ** 2.5) / n * 6
        px += math.cos(a_) * step
        py += math.sin(a_) * step
        pts.append((px, py, w0 * (1 - t) ** 0.9 + 1.2 * s))
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    prev = (x0, y0)
    for (qx, qy, ww) in pts:
        ctx.set_line_width(ww)
        ctx.move_to(*prev)
        ctx.line_to(qx, qy)
        ctx.stroke()
        prev = (qx, qy)
    if pods:
        for i in range(6, n - 10, 7):
            if rr.random() < 0.7:
                qx, qy, ww = pts[i]
                side_ = 1 if rr.random() < 0.5 else -1
                aa = math.atan2(pts[i + 1][1] - qy, pts[i + 1][0] - qx) + side_ * 1.2
                pl = ww * rr.uniform(1.6, 3.2)
                ex, ey = qx + math.cos(aa) * pl, qy + math.sin(aa) * pl
                ctx.set_line_width(ww * 0.35)
                ctx.move_to(qx, qy)
                ctx.line_to(ex, ey)
                ctx.stroke()
                ctx.arc(ex, ey, ww * rr.uniform(0.5, 0.9), 0, 2 * math.pi)
                ctx.fill()


def weed_layer(specs, seed, pods=True):
    rr = np.random.default_rng(seed)

    def draw(ctx):
        for sp in specs:
            tendril(ctx, *sp, rr, pods)
    return mask(W, H, draw, ss=1)


# the mat: one connected growth over the street and up the walls, lumpy, lit from the moon
wn1 = noise(W, H, 260 * s, 6, a.seed + 11)
wn2 = noise(W, H, 60 * s, 4, a.seed + 12)
on_street = np.clip((y - VY) / (930 * s), 0, 1)
on_wall = fm * smoothstep(1.0, 0.1, (VY + 900 * s / (1 + 0 * 1.0) - y) / (1500 * s)) * 0.55
wall_h = np.clip((y - (VY - 200 * s)) / (1100 * s), 0, 1)
bias = on_street ** 1.5 * 0.55 + fm * wall_h * 0.42 - 0.25 * np.exp(-np.abs(x - VX) / (400 * s))
cov_f = wn1 * 0.7 + wn2 * 0.3 + bias - 0.62
cover = smoothstep(-0.015, 0.015, cov_f) * np.maximum(fm, (y > VY).astype(np.float32))
height = blur(np.clip(cov_f, 0, 0.25), 6 * s)
gy, gx = np.gradient(height)
lit = np.clip(-gy * 220 / s - gx * 60 / s, -1, 1)
bub = np.zeros((H, W), np.float32)
mat_col = ramp(np.clip(cov_f * 4, 0, 1), [(0, C("#2e0c1e")), (0.5, C("#40102a")), (1, C("#561636"))])
mat_col *= (0.75 + 0.35 * wn2[..., None])
mat_col += C("red")[None, None] * (np.clip(lit, 0, 1) * 0.35)[..., None]
mat_col *= (1 - 0.45 * np.clip(-lit, 0, 1))[..., None]
fade_far = smoothstep(VY - 200 * s, VY + 500 * s, y) * 0.5 + 0.5
mat_col *= fade_far[..., None]
comp(img, cover, mat_col)
edge = np.clip(cover - np.roll(cover, int(4 * s), axis=0), 0, 1)
add(img, C("#ff9cc4"), edge * 0.2)


def bladders(ctx):
    pts = rng.random((3500, 2)) * [W, H]
    for px, py in pts:
        if py < VY - 1100 * s:
            continue
        iy, ix = int(py), int(px)
        if cover[iy, ix] < 0.9:
            continue
        k = 0.35 + 0.65 * np.clip((py - VY + 600 * s) / (1500 * s), 0, 1)
        ctx.arc(px, py, rng.uniform(5, 16) * s * k, 0, 2 * math.pi)
        ctx.new_sub_path()
    ctx.fill()


bm = mask(W, H, bladders)
comp(img, bm * cover, C("#6e1e44"))
bh = np.clip(bm - np.roll(np.roll(bm, int(3 * s), axis=0), int(2 * s), axis=1), 0, 1)
add(img, C("#ffc0da"), bh * cover * 0.25)

# tendrils rising off the mat
far_specs = []
tries = 0
while len(far_specs) < 70 and tries < 5000:
    tries += 1
    px, py = rng.uniform(0, W), rng.uniform(VY - 700 * s, H)
    if cover[int(py), int(px)] < 0.9 or cover[max(0, int(py - 30 * s)), int(px)] > 0.5:
        continue
    k = 0.3 + 0.7 * np.clip((py - VY + 600 * s) / (1500 * s), 0, 1)
    far_specs.append((px, py, -math.pi / 2 + rng.uniform(-0.8, 0.8), rng.uniform(140, 420) * s * k, rng.uniform(9, 22) * s * k, rng.uniform(-2.6, 2.6)))
fw = weed_layer(far_specs, a.seed + 5)
comp(img, fw, C("#7a2048"))
add(img, C("red"), np.clip(fw - np.roll(fw, int(3 * s), axis=0), 0, 1) * 0.5)

# the near fronds: big, close, framing the bottom corners
near_specs = [
    (-60 * s, 2200 * s, -1.25, 1500 * s, 95 * s, 2.4),
    (150 * s, 2250 * s, -1.05, 1250 * s, 80 * s, 2.8),
    (-120 * s, 1700 * s, -0.55, 1050 * s, 60 * s, 2.2),
    (480 * s, 2250 * s, -1.45, 900 * s, 60 * s, -2.6),
    (3950 * s, 2200 * s, -1.95, 1450 * s, 95 * s, -2.5),
    (3700 * s, 2260 * s, -2.2, 1100 * s, 75 * s, -2.9),
    (3980 * s, 1600 * s, -2.6, 900 * s, 55 * s, -2.0),
    (3300 * s, 2260 * s, -1.6, 750 * s, 50 * s, 2.6),
]
nw = weed_layer(near_specs, a.seed + 6)
mid_specs = [(rng.uniform(-100, 900) * s if i % 2 == 0 else rng.uniform(2950, 3950) * s, rng.uniform(1950, 2250) * s,
              rng.uniform(-2.2, -0.9), rng.uniform(400, 800) * s, rng.uniform(25, 45) * s, rng.uniform(-3, 3)) for i in range(16)]
mw = weed_layer(mid_specs, a.seed + 7)
comp(img, mw, C("#3a0f22"))
add(img, C("red"), np.clip(mw - np.roll(mw, int(5 * s), axis=0), 0, 1) * 0.35)

wt = noise(W, H, 25 * s, 3, a.seed + 8)
near_col = ramp(np.clip((y - 800 * s) / (1400 * s), 0, 1), [(0, C("red")), (0.5, C("#b23a6c")), (1, C("#5a1630"))])
near_col *= (0.75 + 0.35 * wt[..., None])
comp(img, nw, near_col)
shade = halftone(np.clip((y - 1300 * s) / (900 * s), 0, 1) * 0.8, 10 * s, 45, x, y)
comp(img, nw * shade, C("#3a0d20"), 0.85)
add(img, C("#ffd0e0"), np.clip(nw - np.roll(np.roll(nw, int(5 * s), axis=0), int(-3 * s), axis=1), 0, 1) * 0.45)

img *= (1 - 0.3 * smoothstep(0.55, 1.25, np.hypot((x - W / 2) / W, (y - H / 2) / H) * 1.6))[..., None]
grain(img, 0.016, a.seed)
save(img, a.out, a.seed)
