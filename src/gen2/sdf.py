"""A small numpy signed-distance raymarcher for the close-up subjects (cowl, skull, reaper)."""
import numpy as np


def length(x, y, z):
    return np.sqrt(x * x + y * y + z * z)


def sphere(p, c, r):
    return length(p[0] - c[0], p[1] - c[1], p[2] - c[2]) - r


def ellipsoid(p, c, r):
    x, y, z = (p[0] - c[0]) / r[0], (p[1] - c[1]) / r[1], (p[2] - c[2]) / r[2]
    k0 = length(x, y, z)
    k1 = length(x / r[0], y / r[1], z / r[2])
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def capsule(p, a, b, r):
    pa = (p[0] - a[0], p[1] - a[1], p[2] - a[2])
    ba = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    bb = ba[0] ** 2 + ba[1] ** 2 + ba[2] ** 2
    h = np.clip((pa[0] * ba[0] + pa[1] * ba[1] + pa[2] * ba[2]) / bb, 0, 1)
    rr = r[0] + (r[1] - r[0]) * h if isinstance(r, tuple) else r
    return length(pa[0] - ba[0] * h, pa[1] - ba[1] * h, pa[2] - ba[2] * h) - rr


def box(p, c, b, r=0.0):
    qx = np.abs(p[0] - c[0]) - b[0]
    qy = np.abs(p[1] - c[1]) - b[1]
    qz = np.abs(p[2] - c[2]) - b[2]
    out = length(np.maximum(qx, 0), np.maximum(qy, 0), np.maximum(qz, 0))
    return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - r


def torus_z(p, c, R, r):
    """Torus in the xy plane (facing the camera along z)."""
    x, y, z = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    q = np.sqrt(x * x + y * y) - R
    return np.sqrt(q * q + z * z) - r


def torus_y(p, c, R, r):
    x, y, z = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    q = np.sqrt(x * x + z * z) - R
    return np.sqrt(q * q + y * y) - r


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def rot_x(p, ang):
    c, s = np.cos(ang), np.sin(ang)
    return (p[0], c * p[1] - s * p[2], s * p[1] + c * p[2])


def rot_y(p, ang):
    c, s = np.cos(ang), np.sin(ang)
    return (c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2])


def camera(w, h, ro, target, fov=0.9):
    ro = np.asarray(ro, float)
    f = np.asarray(target, float) - ro
    f /= np.linalg.norm(f)
    r = np.cross([0, 1, 0], f)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    px = (xs + 0.5 - w / 2) / h * fov
    py = -(ys + 0.5 - h / 2) / h * fov
    d = f[None, None] + px[..., None] * r[None, None] + py[..., None] * u[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return ro, d.reshape(-1, 3)


def march(sdf, ro, rd, tmax=30.0, steps=140, eps=1e-3):
    n = rd.shape[0]
    t = np.zeros(n)
    hit = np.zeros(n, bool)
    active = np.arange(n)
    for _ in range(steps):
        if active.size == 0:
            break
        p = ro[None] + rd[active] * t[active, None]
        d = sdf((p[:, 0], p[:, 1], p[:, 2]))
        t[active] += d * 0.9
        done = d < eps * (1 + t[active])
        hit[active[done]] = True
        gone = t[active] > tmax
        active = active[~(done | gone)]
    return t, hit


def normals(sdf, pts, e=1e-3):
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    nx = sdf((x + e, y, z)) - sdf((x - e, y, z))
    ny = sdf((x, y + e, z)) - sdf((x, y - e, z))
    nz = sdf((x, y, z + e)) - sdf((x, y, z - e))
    n = np.stack([nx, ny, nz], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def ambient_occlusion(sdf, pts, n, scale=0.06, k=5):
    occ = np.zeros(pts.shape[0])
    w = 1.0
    for i in range(1, k + 1):
        h = scale * i
        q = pts + n * h
        d = sdf((q[:, 0], q[:, 1], q[:, 2]))
        occ += (h - d) * w
        w *= 0.6
    return np.clip(1 - 2.5 * occ, 0, 1)


def soft_shadow(sdf, pts, ldir, tmin=0.02, tmax=6.0, k=10.0, steps=48):
    res = np.ones(pts.shape[0])
    t = np.full(pts.shape[0], tmin)
    for _ in range(steps):
        q = pts + ldir[None] * t[:, None]
        d = sdf((q[:, 0], q[:, 1], q[:, 2]))
        res = np.minimum(res, k * d / t)
        t += np.clip(d, 0.02, 0.3)
        if np.all(t > tmax):
            break
    return np.clip(res, 0, 1)
