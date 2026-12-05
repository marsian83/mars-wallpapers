"""A halftone print of the Mars globe: MOLA relief as a rotated dot screen, highlands in orange."""
import numpy as np

from common import args, grid, smoothstep, save, mola, sample_equirect, ortho, blur

a = args("halftone", lambda p: p.add_argument("--cell", type=float, default=15.0))
W, H, P = a.width, a.height, a.pal
s = W / 3840
x, y = grid(W, H)

cx, cy, R = 0.66 * W, 0.54 * H, 0.36 * H
lat0, lon0 = 8.0, 265.0
cell = a.cell * s
ang = np.radians(15)
c, sn = np.cos(ang), np.sin(ang)
u = (x - cx) * c + (y - cy) * sn
v = -(x - cx) * sn + (y - cy) * c
iu = np.round(u / cell)
iv = np.round(v / cell)
cu, cv = iu * cell, iv * cell
ccx = cx + cu * c - cv * sn
ccy = cy + cu * sn + cv * c
dist = np.sqrt((x - ccx) ** 2 + (y - ccy) ** 2)

mask, lat, lon, Z = ortho(ccx, ccy, cx, cy, R, lat0, lon0)
dem = blur(mola(16), 2.0)
e = sample_equirect(dem, lat, lon)
d = 0.3
gx = (sample_equirect(dem, lat, lon + d) - sample_equirect(dem, lat, lon - d)) / 2000.0
gy = (sample_equirect(dem, lat + d, lon) - sample_equirect(dem, lat - d, lon)) / 2000.0
X = (ccx - cx) / R
Y = -(ccy - cy) / R
sun = np.array([-0.70, 0.35, 0.55])
sun /= np.linalg.norm(sun)
ndl = np.clip(X * sun[0] + Y * sun[1] + Z * sun[2], 0, 1)
relief = np.clip(0.5 - 2.5 * gx + 2.0 * gy, 0, 1.2)
tone = np.clip(ndl ** 0.9 * (0.35 + 0.75 * relief) * (0.45 + 0.55 * smoothstep(-6000, 6000, e)), 0, 1)
tone = np.where(mask, tone, 0.0)

rad = cell * 0.5 * np.sqrt(tone * 0.8)
dot = smoothstep(rad + 0.7, rad - 0.7, dist) * (rad > 0.35)
high = smoothstep(9000, 14000, e) * mask

img = np.ones((H, W, 3)) * P.bg * 0.9
dotcol = (P.overlay * 0.85 + P.fg * 0.15) * (1 - high[..., None]) * 0.9 + P.accent * high[..., None] * 0.75
img = img * (1 - dot[..., None]) + dotcol * dot[..., None]

rr = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
ring = np.exp(-((rr - R - 18 * s) / (0.9 * s)) ** 2)
img += P.accent_dim * (ring * 0.35)[..., None]
for k, rk in enumerate((1.45, 1.9)):
    tick = np.exp(-((rr - R * rk) / (0.7 * s)) ** 2)
    angle = np.arctan2(y - cy, x - cx)
    dash = (np.mod(angle * R * rk / (6 * s), 1) < 0.5)
    img += P.overlay * (tick * dash * 0.18 / (k + 1))[..., None]

save(img, a.out, a.seed)
