"""Topographic contours of a real Mars region from MOLA MEGDR elevation; thin grey lines, orange index contours."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from common import args, smoothstep, save, mola, srgb_to_lin, blur

REGIONS = {
    "tharsis": dict(lat=(-22.0, 32.0), lon=(212.0, 300.0), step=400, index=4000, smooth=1.2, hot=8000),
    "olympus": dict(lat=(9.5, 26.0), lon=(216.0, 245.0), step=250, index=2500, smooth=0.8, hot=5000),
    "valles": dict(lat=(-20.0, 2.0), lon=(270.0, 316.0), step=500, index=2500, smooth=1.0, hot=-2500, deep=True),
}


def extra(p):
    p.add_argument("--region", default="tharsis", choices=sorted(REGIONS))
    p.add_argument("--ppd", type=int, default=16)


a = args("contours", extra)
W, H, P = a.width, a.height, a.pal
s = W / 3840
reg = REGIONS[a.region]
if a.out.endswith("contours.png"):
    a.out = a.out.replace("contours.png", f"contours-{a.region}.png")

dem = mola(a.ppd)
ppd = a.ppd
la0, la1 = reg["lat"]
lo0, lo1 = reg["lon"]
r0, r1 = int((90 - la1) * ppd), int((90 - la0) * ppd)
c0, c1 = int(lo0 * ppd), int(lo1 * ppd)
z = dem[r0:r1, c0:c1]
z = blur(z, reg["smooth"])

coslat = np.cos(np.radians((la0 + la1) / 2))
src_w, src_h = z.shape[1] * coslat, z.shape[0]
scale = max(W / src_w, H / src_h)
out_w, out_h = int(z.shape[1] * coslat * scale), int(z.shape[0] * scale)
zz = np.asarray(Image.fromarray(z.astype(np.float32), mode="F").resize((out_w, out_h), Image.BICUBIC))
ox, oy = (out_w - W) // 2, (out_h - H) // 2
zz = zz[oy:oy + H, ox:ox + W]
zz = blur(zz, 2.0 * s)

step, index = reg["step"], reg["index"]
lo = np.floor(zz.min() / step) * step
hi = np.ceil(zz.max() / step) * step
levels = np.arange(lo, hi + step, step)
minor = [l for l in levels if l % index]
is_hot = (lambda l: l <= reg["hot"]) if reg.get("deep") else (lambda l: l >= reg["hot"])
major = [l for l in levels if not l % index and not is_hot(l)]
hot = [l for l in levels if not l % index and is_hot(l)]

def layer(lvls, width):
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.contour(np.arange(W), np.arange(H), zz, levels=lvls, colors="white", linewidths=width, antialiased=True,
               negative_linestyles="solid")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., 3].astype(np.float64) / 255.0
    plt.close(fig)
    return buf

m_minor = layer(minor, 0.75 * s)
m_major = layer(major, 1.1 * s)
m_hot = layer(hot, 1.3 * s)

quiet = smoothstep(30 * s, 160 * s, np.arange(H))[:, None]
hn = (zz - zz.min()) / (zz.max() - zz.min())
img = np.ones((H, W, 3)) * P.bg * (0.85 + 0.25 * hn[..., None])
img = img * (1 - (m_minor * quiet * 0.55)[..., None]) + P.overlay * (m_minor * quiet * 0.55)[..., None]
img = img * (1 - (m_major * quiet * 0.8)[..., None]) + P.overlay * 1.4 * (m_major * quiet * 0.8)[..., None]
glow = blur(m_hot, 3 * s)
img += P.accent * (glow * quiet * 0.12)[..., None]
img = img * (1 - (m_hot * quiet * 0.85)[..., None]) + P.accent_dim * (m_hot * quiet * 0.85)[..., None]

save(img, a.out, a.seed)
