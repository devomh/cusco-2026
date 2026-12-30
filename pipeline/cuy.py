"""The guinea pig in poncho and chullo that comes to watch the fireworks (web/src/figure.ts moves it).

Measured in the owner's character sheets (front, side and back at one scale: 1 px = 3.09 mm). It stands 1.7 m tall, looks
along +z and has its left at +x, as glTF likes it. Soft bodies are distance fields turned into meshes; the poncho is cloth
let fall on them. A skeleton of empty nodes, one at each joint, moves it: hard parts hang from their joint, soft ones carry
the numbers of up to four joints and how much each of them counts. The fourth number of the fur's colours says how long the
hair grows there; the colours of the poncho say how far it moves when the left arm is raised.

    uv run python pipeline/cuy.py     data/processed/raw/cuy.glb; then ./pipeline/web.sh cuy
"""
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

OUT = Path(__file__).parent.parent / "data/processed/raw"
REST, RAISED = np.array([0.08, -0.1, 0.25]), np.array([0.12, 0.22, 0.13])  # from the left elbow to the palm; also in figure.ts
LIFT = 0.9  # metres that the whole range of a colour stands for; also in figure.ts

# The skeleton: what each joint hangs from, and where it is. Its numbers are the places of the names in the alphabet.
BONES = {"hips": ("cuy", (0, 0.36, -0.02)), "spine": ("hips", (0, 0.56, 0)), "chest": ("spine", (0, 0.8, 0.03)), "head": ("chest", (0, 1.0, 0)),
         "tip_1": ("head", (0, 1.585, -0.04)), "tip_2": ("tip_1", (0, 1.615, -0.15))}
for s, side, elbow, wrist in ((1, "left", (0.42, 0.79, 0.14), REST * 0.78 + (0.42, 0.79, 0.14)), (-1, "right", (-0.44, 0.8, 0.19), (-0.488, 0.777, 0.4))):
    BONES |= {f"upper_{side}": ("chest", (s * 0.26, 0.93, 0.06)), f"arm_{side}": (f"upper_{side}", elbow), f"hand_{side}": (f"arm_{side}", wrist),
              f"thigh_{side}": ("hips", (s * 0.19, 0.27, -0.03)), f"shin_{side}": (f"thigh_{side}", (s * 0.207, 0.158, 0.0)), f"foot_{side}": (f"shin_{side}", (s * 0.215, 0.055, -0.055)),
              f"ear_{side}": ("head", (s * 0.2, 1.4, 0.035)), f"tassel_{side}": ("head", (s * 0.326, 1.165, 0.0))}
HEM = 8  # joints around the edge of the poncho, from the front to the left; those at the sides hang from the arms
for k in range(HEM):
    a = 2 * np.pi * k / HEM
    BONES[f"hem_{k}"] = ({2: "upper_left", 6: "upper_right"}.get(k, "chest"), (0.27 * np.sin(a), 0.88, 0.03 + 0.24 * np.cos(a)))
JOINTS = {name: np.array(at, float) for name, (_, at) in BONES.items()}


def linear(*rgb):
    return (np.array(rgb) / 255) ** 2.2


GINGER, RUST, WHITE, PINK = linear(202, 118, 50), linear(150, 76, 32), linear(230, 222, 210), linear(226, 158, 146)
DARK, SKIN = linear(38, 26, 24), linear(196, 142, 122)
RAINBOW = [linear(*c) for c in ((168, 30, 44), (204, 158, 54), (40, 98, 72), (42, 70, 132), (160, 44, 92), (192, 88, 42), (44, 114, 128))]


# ---------------------------------------------------------------- distance fields; p is (..., 3)

def ellipsoid(p, centre, radii, turn=None):
    q = p - np.array(centre)
    if turn is not None:
        q = q @ turn  # columns of turn are the ellipsoid's own axes
    k = np.linalg.norm(q / radii, axis=-1)
    return k * (k - 1) / np.maximum(np.linalg.norm(q / np.square(radii), axis=-1), 1e-9)


def capsule(p, a, b, r0, r1=None):
    a, b, r1 = np.array(a, float), np.array(b, float), r0 if r1 is None else r1
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1) - (r0 + (r1 - r0) * t)


def blend(k, *fields):
    out = fields[0]
    for f in fields[1:]:
        h = np.maximum(k - np.abs(out - f), 0) / k
        out = np.minimum(out, f) - h * h * k / 4
    return out


def carve(k, solid, hole):
    return -blend(k, -solid, hole)


def spin(x=0.0, y=0.0, z=0.0):
    return trimesh.transformations.euler_matrix(x, y, z)[:3, :3]


def net(field, low, high, cell):
    """Surface nets: one corner in every cell the surface passes through."""
    axes = [np.arange(a, b + cell, cell) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    v = field(grid)
    inside = v < 0
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    size = tuple(n - 1 for n in v.shape)
    part = lambda a, o: a[o[0] : o[0] + size[0], o[1] : o[1] + size[1], o[2] : o[2] + size[2]]
    count = sum(part(inside, o).astype(int) for o in corners)
    cells = (count > 0) & (count < 8)
    total, hits = np.zeros((*size, 3)), np.zeros(size)
    for a in corners:
        for axis in range(3):
            if a[axis]:
                continue
            b = tuple(1 if k == axis else a[k] for k in range(3))
            va, vb = part(v, a), part(v, b)
            cross = (va < 0) != (vb < 0)
            t = np.where(cross, va / np.where(cross, va - vb, 1), 0)
            for k in range(3):
                total[..., k] += np.where(cross, a[k] + (t if k == axis else 0), 0)
            hits += cross
    index = np.full(size, -1)
    index[cells] = np.arange(cells.sum())
    where = np.argwhere(cells)
    points = np.array([a[0] for a in axes]) + (where + (total[cells] / hits[cells][:, None])) * cell
    faces = []
    for axis in range(3):
        u, w = (axis + 1) % 3, (axis + 2) % 3
        ahead = np.eye(3, dtype=int)[axis]
        here = inside[tuple(slice(0, n - d) for n, d in zip(v.shape, ahead))]
        there = inside[tuple(slice(d, None) for d in ahead)]
        for flip, edges in ((False, here & ~there), (True, ~here & there)):
            e = np.argwhere(edges)
            e = e[(e[:, u] > 0) & (e[:, w] > 0) & (e[:, u] < v.shape[u] - 1) & (e[:, w] < v.shape[w] - 1)]
            step = lambda du, dw: index[tuple((e - du * np.eye(3, dtype=int)[u] - dw * np.eye(3, dtype=int)[w]).T)]
            quad = np.stack([step(0, 0), step(1, 0), step(1, 1), step(0, 1)], 1)
            quad = quad[:, ::-1] if flip else quad
            faces += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    return points, np.concatenate(faces)


def slope(field, p, e=0.002):
    n = np.stack([field(p + e * d) - field(p - e * d) for d in np.eye(3)], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def settle(field, p):
    for _ in range(3):  # onto the surface itself
        p = p - slope(field, p) * field(p)[..., None] * 0.9
    return p


def reach(field, origin, way, far=0.8):
    """How far out along each ray the surface lies, seen from outside."""
    t = np.full(way.shape[:-1], far)
    for _ in range(60):
        t = np.maximum(t - 0.85 * field(origin + way * t[..., None]), 0)
    return t


# ---------------------------------------------------------------- the animal

EARS = [spin(-0.1, s * 0.75, s * -0.45) for s in (1, -1)]


def in_ear(p, s):
    q = (p - np.array([s * 0.258, 1.44, 0.035])) @ EARS[0 if s > 0 else 1]
    q[..., 2] -= 3.4 * q[..., 1] ** 2 + 2.2 * q[..., 0] ** 2  # cupped, the upper edge folding forward
    return q


def ear(p, s):
    q = in_ear(p, s)
    return carve(0.02, ellipsoid(q, (0, 0, 0), (0.083, 0.092, 0.032)), ellipsoid(q, (0, -0.006, 0.034), (0.069, 0.077, 0.034)))


def muzzle(p):
    """One long wedge from the crown to the nose, between full cheeks."""
    x, y, z = np.moveaxis(p, -1, 0)
    q = np.stack([np.abs(x), y, z], -1)
    face = blend(
        0.11,
        ellipsoid(p, (0, 1.31, 0.03), (0.225, 0.24, 0.21)),
        ellipsoid(q, (0.142, 1.118, 0.085), (0.176, 0.19, 0.205)),
        ellipsoid(p, (0, 1.3, 0.275), (0.125, 0.15, 0.3), spin(0.46)),
        ellipsoid(q, (0.1, 1.115, 0.27), (0.135, 0.115, 0.155)),
    )
    face = blend(0.05, face, ellipsoid(p, (0, 1.05, 0.33), (0.11, 0.066, 0.11)))
    pads = ellipsoid(q, (0.044, 1.152, 0.435), (0.084, 0.064, 0.08))
    return blend(0.06, face, pads) + 0.006 * np.exp(-((x / 0.012) ** 2) - ((y - 1.142) / 0.035) ** 4) * (z > 0.3)


def front(x, y):
    origin = np.stack(np.broadcast_arrays(x, y, 0.1), -1)
    return 0.1 + reach(muzzle, origin, np.broadcast_to([0, 0, 1], origin.shape))


def eyes():
    way = np.array([[s * 0.56, 0.02, 0.828] for s in (1, -1)])
    origin = np.array([0, 1.353, 0.11])
    return origin + way * (reach(muzzle, origin, way) - 0.013)[:, None]


EYES = eyes()


def head(p):
    face = muzzle(p)
    for e in EYES:
        face = carve(0.02, face, np.linalg.norm(p - e, axis=-1) - 0.033)
    neck = ellipsoid(p, (0, 1.0, 0.06), (0.22, 0.17, 0.23))
    return blend(0.03, blend(0.12, face, neck), ear(p, 1), ear(p, -1))


def noise(p, scale, seed=0):
    """Smooth random numbers from -1 to 1, for ragged edges between colours."""
    out = 0
    for k, (a, b, c, d) in enumerate(np.random.default_rng(seed).normal(size=(7, 4))):
        out = out + np.sin((p @ np.array([a, b, c])) * scale * (1 + 0.35 * k) + 9 * d) / 7 * 1.8
    return out


def mix(a, b, t):
    return a + (b - a) * np.clip(t, 0, 1)[..., None]


def head_colour(p, n):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    rough = 0.012 * noise(p, 50) + 0.008 * noise(p, 150, 1)
    wide = np.interp(y, [0.95, 1.03, 1.11, 1.18, 1.27, 1.35, 1.45, 1.56], [0.12, 0.19, 0.225, 0.21, 0.14, 0.087, 0.07, 0.065])
    colour = mix(GINGER, RUST, 0.45 + 0.3 * noise(p, 7, 2) - 1.2 * (z + 0.05))
    colour = mix(colour, WHITE, (wide + rough - x) / 0.014 * (z > 0.02))
    grow = np.interp(np.linalg.norm(p - (0, 1.2, 0.5), axis=1), [0.06, 0.2, 0.42], [0.08, 0.34, 0.9])
    for s in (1, -1):
        shell, q = ear(p, s) < 0.012, in_ear(p, s)
        inner = shell & (np.linalg.norm(q[:, :2] / (0.08, 0.09), axis=1) < 1) & (q[:, 2] > -0.004)
        colour[shell] = mix(linear(168, 98, 58), RUST, 0.4 + 0 * x[shell])
        colour[inner] = mix(linear(120, 66, 46), linear(188, 118, 92), 0.75 + 3 * q[inner, 1])
        grow[shell], grow[inner] = 0.1, 0.0
    lip = np.hypot(np.maximum(x - 0.075, 0), np.maximum(np.abs(y - 1.077) - 0.025, 0))
    grow *= np.where(z > 0.26, np.clip(lip / 0.05, 0, 1), 1)
    pink = np.linalg.norm((p - (0, 1.165, 0.52)) / (0.06, 0.05, 0.08), axis=1)
    colour = mix(colour, PINK, (1.25 - pink) * 0.9 * (z > 0.3))
    eye = np.min([np.linalg.norm(p - e, axis=1) for e in EYES], axis=0)
    grow *= np.clip((eye - 0.043) / 0.06, 0, 1)
    under = (brim(np.arctan2(p[:, 0], p[:, 2])) + 0.004 - y) / 0.025  # short under the cap, but not on the ears
    grow = np.where(np.minimum(ear(p, 1), ear(p, -1)) < 0.012, grow, grow * np.clip(under, 0.0, 1))
    return mix(linear(92, 58, 44), colour, (eye - 0.044) / 0.01), grow


def on_face(colour, x, lo, hi, bulge=0.0):
    """A strip between two lines, lying on the face."""
    u = np.linspace(0, 1, 7)[:, None]
    y = lo + u * (hi - lo)
    v, f, _ = sheet(np.stack([x + 0 * y, y, front(x, y) + 0.005 + bulge * (0.4 + np.sin(np.pi * u))], -1), np.zeros((*y.shape, 2)))
    return v, f[:, ::-1], linear(*colour)


def features(m):
    for side, e in zip((1, -1), EYES):
        eye = (*ball(e, 0.0365, 3), linear(20, 13, 12))
        # A little patch on the cornea, flush even in profile.
        a = np.arange(12) * np.pi / 6
        patch = np.vstack([[0, 0, 1], np.c_[0.17 * np.cos(a), 0.17 * np.sin(a), np.full(12, 0.985)]])
        v = e + 0.03675 * patch @ spin(-0.38, side * 0.56 - 0.12).T
        f = [[0, i + 1, (i + 1) % 12 + 1] for i in range(12)]
        m.parts(f"eye_{side}", "head", "gloss", [eye, (v, f, (1, 0.96, 0.9))])
        a = np.linspace(0, 2 * np.pi, 33)
        lid = np.c_[0.0355 * np.cos(a), 0.0355 * np.sin(a), 0.01 + 0 * a] @ spin(0, side * 0.62).T
        m.add(f"lid_{side}", "head", "skin", *tube(e + lid, 0.0035 + 0.002 * np.sin(a)), linear(58, 38, 34))

    z = front(0, 1.196)
    v, f = ball((0, 0, 0), (0.057, 0.033, 0.024), 3)
    v[:, 0] *= 0.86 + 7 * v[:, 1]
    v[:, 1] -= 0.006 * np.exp(-((v[:, 0] / 0.013) ** 2))
    m.add("nose", "head", "skin", v @ spin(-0.25).T + (0, 1.196, z - 0.006), f, linear(216, 148, 138))
    for side in (1, -1):
        v, f = ball((0, 0, 0), (0.016, 0.0065, 0.005), 2)
        m.add(f"nostril_{side}", "head", "skin", v @ spin(0, side * 0.5, side * 0.5).T + (side * 0.026, 1.191, z + 0.0125), f, linear(112, 58, 54))
    y = np.linspace(1.17, 1.122, 9)
    m.add("groove", "head", "skin", *tube(np.c_[0 * y, y, front(0, y) + 0.004], np.full(len(y), 0.002)), linear(170, 104, 94))

    # Three mouths; figure.ts shows one of them.
    dark, tongue, lip, teeth = (34, 11, 12), (182, 92, 94), (206, 134, 126), (246, 238, 220)
    t = np.linspace(-1, 1, 33)
    x = 0.078 * t
    line = 1.1 + 0.026 * np.abs(t) ** 2.2
    top = line - 0.004 * np.exp(-40 * t**2)
    bottom = line - 0.003 - 0.04 * np.clip(1 - np.abs(1.22 * t) ** 2.6, 0, 1) ** 0.55 + 0.003 * t * t
    m.parts("mouth_happy", "head", "skin", [
        on_face(dark, x, bottom, top), on_face(tongue, x * 0.62, np.interp(x * 0.62, x, bottom) + 0.002, np.interp(x * 0.62, x, bottom) + 0.016 * np.sqrt(1 - t * t) + 0.002, 0.003),
        on_face(teeth, 0.011 * t, 0 * t + 1.091, 0 * t + 1.1, 0.002),
        on_face(lip, x * 0.8, np.interp(x * 0.8, x, bottom) - 0.01 * np.sqrt(1 - t * t), np.interp(x * 0.8, x, bottom) + 0.001, 0.004)])
    line = 1.096 + 0.014 * t**2
    m.parts("mouth_curious", "head", "skin", [on_face(dark, 0.055 * t, line - 0.0045 * (1 - t * t), line), on_face(lip, 0.055 * t, line - 0.004 - 0.006 * (1 - t**4), line - 0.004 * (1 - t * t), 0.002)])
    x = 0.042 * t
    round_ = np.sqrt(np.clip(1 - t * t, 0, 1))
    m.parts("mouth_surprised", "head", "skin", [
        on_face(lip, 1.12 * x, 1.066 - 0.044 * round_, 1.066 + 0.036 * round_ ** 2, 0.002), on_face(dark, x, 1.066 - 0.035 * round_, 1.066 + 0.033 * round_ ** 2, 0.004),
        on_face(tongue, 0.7 * x, 1.066 - 0.034 * round_, 1.066 - 0.016 * round_, 0.007)])

    random = np.random.default_rng(9)
    hairs = []
    for s in (1, -1):
        for k in range(7):
            x, y = 0.075 + 0.012 * (k % 3), 1.12 + 0.013 * k
            root = np.array([s * x, y, front(x, y)])
            t = np.linspace(0, 1, 6)[:, None]
            way = np.array([s * (0.16 + 0.03 * random.random()), 0.012 * (k - 3), -0.02 + 0.03 * random.random()])
            hairs.append((*tube(root + way * t - (0, 0.03, 0.05) * t**2, 0.0013 * (1.1 - t[:, 0]), 3), WHITE))
    m.parts("whiskers", "head", "skin", hairs)


def step(v, a, b):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def body_bones(p):
    x, y, _ = p.T
    chest, spine = step(y, 0.66, 0.88), step(y, 0.42, 0.62)
    out = {"chest": chest, "spine": spine * (1 - chest), "hips": 1 - np.maximum(spine, chest)}
    for s, side in ((1, "left"), (-1, "right")):
        a, b = JOINTS[f"upper_{side}"], JOINTS[f"arm_{side}"]
        t = (p - a) @ (b - a) / ((b - a) @ (b - a))
        arm_ = step(t, -0.1, 0.5) * step(capsule(p, a, b, 0), 0.19, 0.1)
        leg = step(y, 0.35, 0.17) * step(s * x, 0.0, 0.11)
        out = {k: v * (1 - arm_) * (1 - leg) for k, v in out.items()}
        shin, foot = step(y, 0.18, 0.13), step(y, 0.09, 0.05)
        out |= {f"upper_{side}": arm_, f"thigh_{side}": leg * (1 - shin), f"shin_{side}": leg * shin * (1 - foot), f"foot_{side}": leg * foot}
    return out


def arm_bones(side):
    a, b = JOINTS[f"arm_{side}"], JOINTS[f"hand_{side}"]
    def bones(p):
        hand = step((p - a) @ (b - a) / ((b - a) @ (b - a)), 0.8, 1.15)
        return {f"arm_{side}": 1 - hand, f"hand_{side}": hand}
    return bones


def head_bones(p):
    out = {"head": np.ones(len(p))}
    for s, side in ((1, "left"), (-1, "right")):
        at = np.array([s * 0.258, 1.44, 0.035]) - JOINTS[f"ear_{side}"]
        out[f"ear_{side}"] = (ear(p, s) < 0.012) * step((p - JOINTS[f"ear_{side}"]) @ at / np.linalg.norm(at), -0.01, 0.05)
        out["head"] = out["head"] - out[f"ear_{side}"]
    return out


def cloth_bones(p):
    """On the shoulders the poncho goes with chest and arms, towards its edge more and more with the joints there."""
    x, y, z = p.T
    loose = 0.9 * step(y, 0.95, 0.5)
    around = (np.arctan2(x, z - 0.03) / (2 * np.pi) * HEM) % HEM
    out = {f"hem_{k}": loose * np.maximum(1 - np.abs((around - k + HEM / 2) % HEM - HEM / 2), 0) for k in range(HEM)}
    arms = {f"upper_{side}": (1 - loose) * step(s * x, 0.17, 0.37) for s, side in ((1, "left"), (-1, "right"))}
    return out | arms | {"chest": 1 - loose - sum(arms.values())}


TOES = [(s, t) for s in (1, -1) for t in (-0.052, 0, 0.052)]
toe = lambda s, t, far: np.array([s * (0.222 + t * (0.55 + 0.85 * far)), 0.032 - 0.012 * far, 0.075 + (0.125 - 0.6 * abs(t)) * far])


def body(p):
    """A pear: narrow shoulders, wide low belly, short legs set far apart."""
    parts = [ellipsoid(p, (0, 0.49, -0.005), (0.352, 0.345, 0.362)), ellipsoid(p, (0, 0.84, 0.05), (0.235, 0.27, 0.285)), ellipsoid(p, (0, 1.02, 0.05), (0.2, 0.15, 0.22))]
    for s in (1, -1):
        parts.append(capsule(p, SHOULDERS[s], ARMS[s][0], 0.085, 0.068))
        parts.append(ellipsoid(p, (s * 0.19, 0.24, -0.02), (0.135, 0.16, 0.17)))
    legs = [capsule(p, (s * 0.2, 0.15, -0.045), (s * 0.215, 0.05, -0.06), 0.072, 0.046) for s in (1, -1)]
    feet = [capsule(p, (s * 0.215, 0.036, -0.09), (s * 0.222, 0.034, 0.08), 0.036, 0.04) for s in (1, -1)]
    return blend(0.012, blend(0.05, blend(0.12, *parts), *legs, *feet), *(capsule(p, toe(s, t, 0), toe(s, t, 1), 0.024, 0.017) for s, t in TOES))


def body_colour(p, n):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    colour = mix(GINGER, RUST, 0.35 + 0.3 * noise(p * (1, 0.4, 1), 9, 3) - 0.8 * z)
    wide = np.interp(y, [0.12, 0.2, 0.45, 0.8, 1.0], [0.05, 0.17, 0.265, 0.18, 0.12])
    colour = mix(colour, WHITE, (wide + 0.02 * noise(p, 50, 4) - x) / 0.015 * (z > 0.05))
    bare = np.clip((0.085 - y) / 0.03, 0, 1)
    return mix(colour, SKIN, bare), np.clip((y - 0.06) / 0.1, 0, 1)


# Elbow, wrist and the middle of the palm. The right hand holds the stick, the left one reaches out below the edge of the poncho.
SHOULDERS = {-1: (-0.26, 0.93, 0.06), 1: (0.26, 0.93, 0.06)}
STICK = np.array([-0.475, 0.0, 0.5])
GRIP = 0.785
ARMS = {-1: np.array([JOINTS["arm_right"], JOINTS["hand_right"], (-0.493, GRIP, 0.468)])}
ARMS[1] = JOINTS["arm_left"] + REST * np.array([[0], [0.78], [1]])


def arm(p, s):
    b, c, d = ARMS[s]
    return blend(0.03, capsule(p, b, c, 0.068, 0.048), ellipsoid(p, d, (0.046, 0.05, 0.042)))


def arm_colour(p, n, s):
    d = np.linalg.norm(p - ARMS[s][2], axis=1)
    colour = mix(GINGER, RUST, 0.4 + 0.5 * noise(p, 14, 5))
    sleeve = np.clip((np.linalg.norm(p - ARMS[s][0], axis=1) - 0.13) / 0.07, 0.05, 1)  # short below the cloth
    return mix(linear(232, 200, 172), colour, (d - 0.06) / 0.05), np.clip((d - 0.04) * 6, 0.08, 0.55) * sleeve


def paw(m, joint, s):
    parts = []
    for k in range(4):
        if s < 0:
            a = np.linspace(-1.5, 1.17 - 0.17 * abs(k - 1.25), 10)
            path = STICK + np.c_[0.034 * np.sin(a), GRIP + 0.042 - 0.028 * k - (0.004 + 0.002 * k) * a, 0.034 * np.cos(a)]
            tip = path[-1] + (0.013, -0.011, -0.03)
        else:
            across, ahead = np.array([0.56, 0.05, -0.2]) * (0.052 * (k - 1.5)), np.array([0.26, -0.5, 0.8])
            bend = np.array([[0.015], [0.036], [0.054], [0.064]])
            path = ARMS[1][2] + (0, 0.006, 0.01) + across + ahead * bend * (1 - 0.1 * abs(k - 1.4)) - (0, 6, 0) * bend**2
            tip = path[-1] + ahead * 0.012 - (0, 0.014, 0)
        parts.append((*tube(path, np.linspace(0.0165, 0.0095, len(path))), linear(222, 172, 146)))
        parts.append((*tube([path[-2] * 0.25 + path[-1] * 0.75, path[-1] * 0.6 + tip * 0.4, tip], [0.0095, 0.007, 0.001]), linear(110, 76, 60)))
    m.parts(f"paw_{s}", joint, "skin", parts)


# ---------------------------------------------------------------- cloth

def flowers(draw, left, wide, high, stitch, colours):
    """A woven band: jagged diamonds in one another, with arms, stitch by stitch."""
    n, period = round(wide / stitch), 18
    for j in range(high // stitch):
        for i in range(n):
            dx, dy = abs(i - (n - 1) / 2), abs((j % period) - period / 2 + 0.5)
            ring = int(dx + dy + (i * 7 + j * 3) % 2) % 9
            arm = abs(dx - (period / 2 - dy) * 0.55) < 0.8
            colour = colours[1] if arm or ring in (3, 4) else colours[2] if ring == 6 else colours[3] if ring == 0 else colours[0]
            draw.rectangle([left + i * stitch, j * stitch, left + (i + 1) * stitch - 1, (j + 1) * stitch - 1], fill=colour)


SPAN = (-0.32, 0.48)  # metres across one panel that the picture shows; it repeats every REPEAT metres along the stripes
REPEAT = 0.4


def poncho_picture(size=1024):
    image = Image.new("RGB", (size, size // 2), (150, 26, 38))
    draw = ImageDraw.Draw(image)
    at = lambda metres: (metres - SPAN[0]) / (SPAN[1] - SPAN[0]) * size
    red, wine, brown = (158, 28, 40), (116, 22, 38), (84, 44, 38)
    orange, yellow, green, cream, rose, teal = (222, 122, 36), (232, 170, 52), (62, 104, 76), (226, 206, 188), (196, 60, 84), (40, 116, 128)
    # Colour and width in millimetres, over and over; the borders come on top.
    x, k = 0.0, 0
    run = ((red, 22), (cream, 2), (wine, 14), (orange, 6), (brown, 5), (red, 18), (yellow, 3.5), (green, 5), (wine, 13), (cream, 2), (rose, 5), (red, 16), (orange, 5), (brown, 7))
    while x < size:
        colour, wide = run[k % len(run)]
        wide *= size / 1000 / (SPAN[1] - SPAN[0])
        draw.rectangle([round(x), 0, round(x + wide), size], fill=colour)
        x, k = x + wide, k + 1
    for a, b in ((-0.105, -0.035), (0.125, 0.185), (0.315, 0.35)):
        for edge, colour in ((0.017, orange), (0.0125, brown), (0.009, green)):
            draw.rectangle([at(a - edge), 0, at(b + edge), size], fill=colour)
        flowers(draw, round(at(a)), at(b) - at(a), size // 2, 5, ((158, 32, 50), (222, 200, 190), (206, 116, 132), (62, 104, 82)))
    for a, colour in ((0.362, yellow), (0.369, teal), (0.376, orange), (0.392, wine)):
        draw.rectangle([at(a), 0, at(a + 0.006), size], fill=colour)
    return woven(image, 1)


def woven(image, seed):
    """Threads over and under, and wool that never has quite one colour."""
    wool = np.asarray(image, float)
    high, wide = wool.shape[:2]
    y, x = np.mgrid[0:high, 0:wide]
    random = np.random.default_rng(seed)
    wool = wool * (0.9 + 0.1 * np.sin(y * np.pi / 2 + (x % 4 < 2) * np.pi) + random.normal(0, 0.05, (high, wide)))[..., None]
    return Image.fromarray(wool.clip(0, 255).astype(np.uint8))


CROWN = 0.62  # metres of cap above and below its lower band that the picture shows, 0.2 of them below


def chullo_picture(wide=1024, high=640):
    image = Image.new("RGB", (wide, high), (176, 30, 54))
    draw = ImageDraw.Draw(image)
    row = lambda metres: high - (metres + 0.2) / CROWN * high
    crimson, blue, purple, lilac, yellow, teal, brown, orange = (178, 28, 56), (44, 62, 150), (112, 52, 140), (226, 196, 220), (238, 202, 60), (28, 140, 138), (120, 48, 40), (214, 92, 44)
    up = 0.0
    bands = ((crimson, 24), (blue, 9), (purple, 30), (blue, 8), (yellow, 7), (teal, 9), (brown, 34), (teal, 8), (yellow, 6), (crimson, 10), (orange, 6), (brown, 10), (purple, 6), (yellow, 5), (crimson, 12), (teal, 6), (orange, 8), (brown, 8), (yellow, 5), (crimson, 14), (blue, 6), (orange, 7), (teal, 8), (yellow, 5), (crimson, 200))
    for colour, wide_ in bands:
        draw.rectangle([0, row(up + wide_ / 720), wide, row(up)], fill=colour)
        up += wide_ / 720
    stitch = 5
    for i in range(wide // stitch):  # lilac spikes on purple, a red zigzag on brown
        spike = (2, 5, 3, 6, 4, 2, 5, 3)[i % 8]
        middle = row(0.067)
        draw.rectangle([i * stitch, middle - spike * 3.2, (i + 1) * stitch - 1, middle + (7 - spike) * 3.2], fill=lilac)
        zig = abs(i % 12 - 6) * stitch * 0.75
        draw.rectangle([i * stitch, row(0.146) - zig, (i + 1) * stitch - 1, row(0.146) - zig + 7], fill=(230, 60, 90))
    # The flaps: a cream diamond with a green heart on crimson, a teal border.
    draw.rectangle([0, row(0), wide, high], fill=crimson)
    for side in (0.25, 0.75):
        for j in range(-26, 27):
            for i in range(-30, 31):
                d = abs(i) * 0.8 + abs(j)
                colour = {0: teal, 1: teal, 2: cream_, 3: cream_, 4: crimson, 5: crimson, 6: cream_, 7: cream_}.get(int(d)) or (cream_ if 8 <= d < 12 and (i + j) % 4 == 0 else blue if d > 22 and j > 0 else purple if d > 20 and j > 0 else None)
                if colour:
                    x, y = side * wide + i * stitch, row(-0.075) + j * stitch
                    if y > row(-0.004):
                        draw.rectangle([x, y, x + stitch - 1, y + stitch - 1], fill=colour)
    return woven(image, 2)


cream_ = (236, 214, 216)

def sheet(points, uv):
    """Rows of points to a mesh, seen from both sides."""
    rows, columns = points.shape[:2]
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij")
    a = (i * columns + j).ravel()
    faces = np.concatenate([np.c_[a, a + columns, a + columns + 1], np.c_[a, a + columns + 1, a + 1]])
    return points.reshape(-1, 3), faces, uv.reshape(-1, 2)


ACROSS, ALONG = 26, 76  # cloth between so many threads
TILT, LONG, WIDE = np.radians(13), 0.76, 0.42  # of the stripes against the seam; hem to shoulder; seam to edge at the hem


def panel():
    """Half the poncho laid flat: metres across and along the stripes, for every thread. The seam runs aslant, so that stripes meet in a V."""
    half = ALONG // 2
    seam = np.array([(0, 0), (0, 0.49), (0.15, 0.775)])  # hem, bottom of the neck opening, shoulder at the neck
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seam, axis=0), axis=1))]
    way = np.linspace(0, length[-1], half + 1)
    x, y = (np.interp(way, length, seam[:, k]) for k in (0, 1))
    inner = np.c_[x * np.cos(TILT) - y * np.sin(TILT), x * np.sin(TILT) + y * np.cos(TILT)]
    outer = np.c_[np.full(half + 1, WIDE), np.linspace(0, LONG, half + 1)]
    t = np.linspace(0, 1, ACROSS + 1)[:, None, None]
    ahead = inner * (1 - t) + outer * t
    fold = 2 * np.maximum(inner[-1, 1], LONG)
    behind = ahead[:, -2::-1] * (1, -1) + (0, fold)
    joined = np.r_[way <= length[1] + 1e-6, (way <= length[1] + 1e-6)[-2::-1]]
    return np.concatenate([ahead, behind], 1), joined


COLLAR = np.array([0.175, 1.09, 0.0])  # where the neck opening rests on the shoulders


def forearm(share):
    """From the left elbow to the palm while the arm is raised, turned as figure.ts turns it."""
    axis = np.cross(REST, RAISED)
    axis /= np.linalg.norm(axis)
    angle = share * np.arccos(REST @ RAISED / np.linalg.norm(REST) / np.linalg.norm(RAISED))
    return REST * np.cos(angle) + np.cross(axis, REST) * np.sin(angle) + axis * (axis @ REST) * (1 - np.cos(angle))


def drape(raised, start=None, steps=220):
    """Lets the two panels fall on the body and hang there. Left half first, then right; threads across, then along."""
    flat, joined = panel()
    elbow = np.array(JOINTS["arm_left"])
    lift = 0.0

    def under(p):
        arms = [capsule(p, ARMS[-1][0], ARMS[-1][1], 0.078, 0.066), capsule(p, elbow, elbow + forearm(lift) * 0.92, 0.08, 0.066)]
        neck = ellipsoid(p, (0, 1.06, 0.06), (0.215, 0.2, 0.245))
        return blend(0.05, body(p), neck, *arms) - 0.018

    half = ALONG // 2
    if start is None:
        a = flat[..., 0] - flat[0, half, 0]
        off = np.abs(np.arange(ALONG + 1) - half) / half * LONG
        side = np.sign(half - np.arange(ALONG + 1))
        one = np.stack([np.maximum(0.17 + a * 0.93 - off * 0.36, 0), 1.13 - a * 0.42 - off * 0.36, 0.04 + side * off * 0.86 + 0 * a], -1)
        start = np.stack([one, one * (-1, 1, 1)])
    p, before = start.copy(), start.copy()
    links = []
    # The long ones only hold back; without them the cloth would give like rubber.
    for di, dj, stiff in ((0, 19, 1), (13, 0, 1), (6, 6, 1), (6, -6, 1), (0, 7, 1), (5, 0, 1), (1, 1, 0.7), (1, -1, 0.7), (0, 4, 0.35), (4, 0, 0.35), (1, 0, 1), (0, 1, 1)):
        i, j = np.meshgrid(np.arange(ACROSS + 1 - di), np.arange(max(0, -dj), ALONG + 1 - max(0, dj)), indexing="ij")
        rest = np.linalg.norm(flat[i + di, j + dj] - flat[i, j], axis=-1)
        for part in range(2 * max(di, abs(dj))):  # no thread is pulled twice at once
            pick = ((i if di else j) % (2 * max(di, abs(dj)))) == part
            links.append((i[pick], j[pick], i[pick] + di, j[pick] + dj, rest[pick][None, :, None], stiff, max(di, abs(dj)) > 4))
    for step in range(steps):
        lift = min(1.0, step / steps / 0.6) if raised else 0.0  # slowly, so that the sleeve slides back over the arm
        speed = (p - before) * 0.97
        before = p.copy()
        p = p + speed - np.array([0, 9.81 / 90**2, 0])
        for _ in range(3):
            for i, j, k, l, rest, stiff, long in links:
                d = p[:, k, l] - p[:, i, j]
                pull = 1 - rest / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
                d *= 0.5 * stiff * (np.maximum(pull, 0) if long else pull)
                p[:, i, j] += d
                p[:, k, l] -= d
            p[:, 0, joined] = p[:, 0, joined].mean(0) * (0, 1, 1)
            p[:, 0, half] = COLLAR, COLLAR * (-1, 1, 1)
        deep = under(p)
        hit = deep < 0
        q = p[hit]
        n = slope(under, q)
        q = q - n * deep[hit][:, None]
        slide = q - before[hit]
        p[hit] = before[hit] + slide * 0.55 + n * (slide * n).sum(-1, keepdims=True) * 0.45  # wool grips wool
        if step > steps * 0.75:
            before = before * 0.5 + p * 0.5
    return p, flat, joined


def strands(places, ways, length, r, colours):
    """Threads hanging from places, thicker towards the end: three-sided, in two pieces."""
    places, ways, n = np.asarray(places, float), np.asarray(ways, float), len(places)
    ways = ways / np.linalg.norm(ways, axis=1, keepdims=True)
    a = np.cross(ways, [0.3, 0.1, 1])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(ways, a)
    rings = []
    for t, wide in ((0, 0.6), (0.5, 0.95), (1, 1.05)):
        middle = places + ways * np.broadcast_to(length, n)[:, None] * t - np.array([0, 0.004, 0]) * t
        rings += [middle + (a * np.cos(k * 2 * np.pi / 3) + b * np.sin(k * 2 * np.pi / 3)) * r * wide for k in range(3)]
    v = np.stack(rings, 1).reshape(-1, 3)
    one = [(6, 7, 8)] + [f for k in (0, 3) for j in range(3) for f in ((k + j, k + (j + 1) % 3, k + 3 + (j + 1) % 3), (k + j, k + 3 + (j + 1) % 3, k + 3 + j))]
    f = (np.array(one)[None] + 9 * np.arange(n)[:, None, None]).reshape(-1, 3)
    return v, f, (np.asarray(colours)[:, None] * np.repeat([0.75, 0.88, 1.0], 3)[None, :, None]).reshape(-1, 3)


def brim(turn):
    return PchipInterpolator(np.radians([0, 28, 56, 70, 82, 90, 100, 114, 140, 180]), [1.512, 1.5, 1.443, 1.31, 1.195, 1.165, 1.19, 1.242, 1.268, 1.27])(np.abs(turn))


def chullo():
    """One knitted piece: flaps below, a band around the head, and a long tip that has fallen over backwards."""
    turn = np.linspace(-np.pi, np.pi, 97)
    way = np.stack([np.sin(turn), 0 * turn, np.cos(turn)], -1)
    skin = lambda p: blend(0.12, muzzle(p), ellipsoid(p, (0, 1.0, 0.06), (0.22, 0.17, 0.23)))
    low, band = brim(turn), 1.393 + 0.122 * np.cos(turn)
    band = np.maximum(band, low + 0.012)
    ring = lambda y, off: np.stack([0 * y, y, 0 * y], -1) + way * (reach(skin, np.stack([0 * y, y, 0 * y], -1), way) + off)[:, None]
    rows = [ring(low + (band - low) * t, 0.03 + 0.006 * np.sin(np.pi * t)) for t in np.linspace(0, 1, 9)]
    # Rings along a line that rises from the head, bends and falls; they stand square to it.
    t = np.linspace(0, 1, 30)
    line = np.c_[0.012 * np.sin(5 * t), PchipInterpolator([0, 0.3, 0.52, 0.7, 0.85, 1], [1.405, 1.53, 1.592, 1.62, 1.588, 1.525])(t), PchipInterpolator([0, 0.3, 0.52, 0.7, 0.85, 1], [0.012, -0.012, -0.045, -0.135, -0.195, -0.235])(t)]
    wide = PchipInterpolator([0, 0.18, 0.36, 0.52, 0.7, 0.85, 1], [0.205, 0.202, 0.176, 0.114, 0.066, 0.044, 0.02])(t)
    ahead = np.gradient(line, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    for k in range(1, len(t)):
        fore = np.cross([1.0, 0, 0], ahead[k])
        ring_ = line[k] + wide[k] * (np.sin(turn)[:, None] * (1, 0, 0) + (np.cos(turn) * np.where(np.cos(turn) > 0, 1 - 0.38 * np.interp(t[k], [0.05, 0.3, 0.55], [0, 1, 0]), 1))[:, None] * fore)
        ring_[:, 1] += 0.122 * np.cos(turn) * np.clip(1 - t[k] / 0.34, 0, 1)  # the first ones lie aslant like the rim
        ring_ += ahead[k] * (0.006 * np.sin(3 * turn + 9 * t[k]) * np.sin(np.pi * t[k]))[:, None]
        ring_ += (ring_ - line[k]) * (0.07 * np.sin(26 * t[k] + np.sin(turn)) * (t[k] > 0.4))[:, None]
        deep = skin(ring_) - 0.02
        ring_ = np.where(deep[:, None] < 0, ring_ - slope(skin, ring_) * deep[:, None], ring_)
        rows.append(ring_)
    rows = np.array(rows)
    for _ in range(14):  # wool bridges the step between brow and crown
        rows[7:22] = 0.25 * rows[6:21] + 0.5 * rows[7:22] + 0.25 * rows[8:23]
        deep = skin(rows[7:22]) - 0.02
        rows[7:22] -= np.where(deep[..., None] < 0, slope(skin, rows[7:22]) * deep[..., None], 0)
    up = np.linalg.norm(np.diff(rows[8:], axis=0), axis=-1).cumsum(0)
    v = np.concatenate([rows[:8, :, 1] - band, np.zeros((1, len(turn))), np.minimum(up, 0.415)])
    return rows, np.stack([np.broadcast_to(turn / (2 * np.pi) + 0.5, v.shape), (v + 0.2) / CROWN], -1)


def tube(path, radii, sides=8):
    path = np.array(path, float)
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    a = np.cross(ahead, [0.2, 0.1, 1.0])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(ahead, a)
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    v = (path[:, None] + (a[:, None] * np.cos(t)[None, :, None] + b[:, None] * np.sin(t)[None, :, None]) * np.asarray(radii)[:, None, None]).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(path) - 1), np.arange(sides), indexing="ij")
    m, n = (i * sides + j).ravel(), (i * sides + (j + 1) % sides).ravel()
    faces = np.concatenate([np.c_[m, n, n + sides], np.c_[m, n + sides, m + sides]])
    ends = [[0, k + 1, k] for k in range(1, sides - 1)] + [[len(v) - sides, len(v) - sides + k, len(v) - sides + k + 1] for k in range(1, sides - 1)]
    return v, np.concatenate([faces, ends])


def ball(centre, radii, detail=2):
    s = trimesh.creation.icosphere(detail)
    return s.vertices * radii + centre, s.faces


# ---------------------------------------------------------------- put together

class Figure:
    def __init__(self):
        self.scene = trimesh.Scene()
        self.materials = {}
        pbr = trimesh.visual.material.PBRMaterial
        for name, rough, more in (("fur", 0.95, {}), ("skin", 0.72, {}), ("gloss", 0.06, {}), ("wool", 0.95, {}), ("stick", 0.8, {}),
                                  ("fringe", 0.95, {"baseColorTexture": Image.fromarray((np.array(RAINBOW) ** (1 / 2.2) * 255).astype(np.uint8)[None].repeat(16, 1).repeat(16, 0))}),
                                  ("poncho", 0.95, {"baseColorTexture": poncho_picture(), "doubleSided": True}), ("chullo", 0.95, {"baseColorTexture": chullo_picture(), "doubleSided": True})):
            self.materials[name] = pbr(name=f"cuy_{name}", metallicFactor=0.0, roughnessFactor=rough, **more)
        self.scene.graph.update(frame_from="world", frame_to="cuy", matrix=np.eye(4))
        for name, (parent, _) in BONES.items():
            self.scene.graph.update(frame_from=parent, frame_to=name, matrix=trimesh.transformations.translation_matrix(JOINTS[name] - JOINTS.get(parent, 0)))

    def add(self, name, joint, material, v, f, colour=None, uv=None, normals=None, bones=None):
        """bones: for soft parts, how much each joint counts at every point; those have no joint of their own."""
        v = np.asarray(v, float) - (JOINTS[joint] if joint else (0, 0, 0))
        mesh = trimesh.Trimesh(v, f, vertex_normals=normals, process=False)
        n = len(v)
        visual = trimesh.visual.TextureVisuals(uv=np.zeros((n, 2)) if uv is None else uv, material=self.materials[material])
        if colour is not None:
            colour = np.broadcast_to(colour, (n, len(np.atleast_2d(colour)[0])))
            colour = np.c_[colour, np.ones(n)] if colour.shape[1] == 3 else colour
            visual.vertex_attributes["color"] = (colour.clip(0, 1) * 65535).round().astype(np.uint16)
        mesh.visual = visual
        if bones is not None:
            share = np.stack([bones.get(name, np.zeros(n)) for name in sorted(BONES)], 1).clip(0)
            most = np.argsort(-share, axis=1, kind="stable")[:, :4]
            share = np.take_along_axis(share, most, 1)
            mesh.vertex_attributes["_JOINTS_0"] = np.where(share > 0, most, 0).astype(np.uint8)
            mesh.vertex_attributes["_WEIGHTS_0"] = (share / share.sum(1, keepdims=True)).astype(np.float32)
        mesh.vertex_normals  # noqa: B018  worked out before the export
        self.scene.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name=joint or "cuy")

    def parts(self, name, joint, material, pieces, bones=None):
        v, f, c, first = [], [], [], 0
        for a, b, colour in pieces:
            v.append(a), f.append(np.asarray(b) + first), c.append(np.broadcast_to(colour, (len(a), 3)))
            first += len(a)
        self.add(name, joint, material, np.concatenate(v), np.concatenate(f), np.concatenate(c), bones=bones and bones(np.concatenate(v)))

    def write(self, path):
        """trimesh only writes attributes of one's own, with a line before the name; these two are meant as glTF knows them."""
        glb = self.scene.export(file_type="glb", include_normals=True)
        size = struct.unpack("<I", glb[12:16])[0]
        tree = json.loads(glb[20 : 20 + size])
        for mesh in tree["meshes"]:
            for part in mesh["primitives"]:
                part["attributes"] = {k.removeprefix("_"): v for k, v in part["attributes"].items()}
        text = json.dumps(tree).encode()
        text += b" " * (-len(text) % 4)
        rest = glb[20 + size :]
        path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(text) + len(rest), len(text), b"JSON") + text + rest)

    def fur(self, name, field, low, high, cell, colours, middle, bones, along=(0, 1, 0)):
        """uv runs once around and along the hair, so that hairs can be told apart; the hair runs from one end of a line to the other."""
        v, f = net(field, low, high, cell)
        v = settle(field, v)
        n = slope(field, v)
        colour, grow = colours(v, n)
        along = np.array(along) / np.linalg.norm(along)
        around = (v - middle) @ np.stack([(1, 0, 0), along, np.cross((1, 0, 0), along)], 1)
        u = np.arctan2(around[:, 0], around[:, 2]) / (2 * np.pi)
        across = np.ptp(u[f], axis=1) > 0.5  # over the seam behind: these corners are doubled
        extra = np.unique(f[across][u[f[across]] < 0])
        moved = np.full(len(v), -1)
        moved[extra] = len(v) + np.arange(len(extra))
        g = f.copy()
        g[across] = np.where(u[f[across]] < 0, moved[f[across]], f[across])
        pick = np.r_[np.arange(len(v)), extra]
        up = np.arctan2(around[:, 1], np.hypot(around[:, 0], around[:, 2])) / np.pi
        uv = np.c_[np.r_[u, u[extra] + 1], up[pick]]
        self.add(name, None, "fur", v[pick], g, np.c_[colour, grow][pick], uv, n[pick], bones(v[pick]))
        print(f"{name}: {len(g)} triangles")


def tassel(end, colours, seed, long=0.082):
    """A wound knot and a bundle of threads."""
    random = np.random.default_rng(seed)
    n = 54
    ways = np.c_[random.normal(0, 0.19, n), -np.ones(n), random.normal(0, 0.19, n)]
    return [(*ball(end, (0.0135, 0.015, 0.0135), 1), linear(188, 92, 48)), strands(np.tile(end - (0, 0.008, 0), (n, 1)), ways, long, 0.0068, [colours[k % len(colours)] for k in range(n)])]


def poncho(m):
    rest, flat, joined = drape(False)
    lifted = drape(True, rest, 180)[0]
    # The stripes fan out from the neck to the hem, between seam and edge.
    half = ALONG // 2
    seam = np.interp(np.abs(np.arange(ALONG + 1) - half), [0, 13, half], [-0.125, -0.15, -0.13])
    stripe = seam + (0.4 - seam) * np.linspace(0, 1, ACROSS + 1)[:, None]
    u = np.stack([(stripe - SPAN[0]) / (SPAN[1] - SPAN[0]), flat[..., 1] / REPEAT], -1)
    moves = lambda a, b: (b - a) / LIFT + 0.5
    edge = np.r_[[(i, 0) for i in range(ACROSS)], [(ACROSS, j) for j in range(ALONG)], [(i, ALONG) for i in range(ACROSS, -1, -1)]]
    cloth, threads = [], []
    for h in (0, 1):
        v, f, uv = sheet(rest[h], u)
        f = f if h else f[:, ::-1]
        cloth.append((v, f, moves(v, lifted[h].reshape(-1, 3)), uv))
        # A fringe all around, in the plane of the cloth but drawn down by its weight.
        for_ = lambda p: (p[edge[:, 0], edge[:, 1]], p[edge[:, 0].clip(0, ACROSS - 1), edge[:, 1].clip(1, ALONG - 1)])
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(for_(rest[h])[0], axis=0), axis=1))]
        at = np.arange(0.003, far[-1], 0.0066)
        random = np.random.default_rng(5 + h)
        loose, long = random.normal(0, 0.1, (len(at), 3)), 0.07 * random.uniform(0.88, 1.1, len(at))
        both = []
        for p in (rest[h], lifted[h]):
            rim, inside = (np.stack([np.interp(at, far, q[:, k]) for k in range(3)], 1) for q in for_(p))
            way = rim - inside
            way /= np.linalg.norm(way, axis=1, keepdims=True)
            both.append(strands(rim, way * 0.55 - (0, 0.8, 0) + rim * (0.25, 0, 0.25) + loose, long, 0.0042, np.array([RAINBOW[int(a / 0.036) % 7] for a in at])))
        threads.append((both[0], both[1][0]))
    first = np.r_[0, np.cumsum([len(c[0]) for c in cloth])]
    m.add("poncho", None, "poncho", np.concatenate([c[0] for c in cloth]), np.concatenate([c[1] + a for c, a in zip(cloth, first)]), np.concatenate([c[2] for c in cloth]), np.concatenate([c[3] for c in cloth]), bones=cloth_bones(rest.reshape(-1, 3)))
    first = np.r_[0, np.cumsum([len(a[0]) for a, _ in threads])]
    v, c = np.concatenate([a[0] for a, _ in threads]), np.concatenate([a[2] for a, _ in threads])
    swatch = np.argmin(np.linalg.norm(c[:, None] / np.linalg.norm(c, axis=1)[:, None, None] - np.array(RAINBOW) / np.linalg.norm(RAINBOW, axis=1)[:, None], axis=-1), axis=1)
    m.add("fringe", None, "fringe", v, np.concatenate([a[1] + b for (a, _), b in zip(threads, first)]), moves(v, np.concatenate([b for _, b in threads])), np.c_[(swatch + 0.5) / 7, np.full(len(v), 0.5)], bones=cloth_bones(v))
    # The neck is bound with a cord.
    open_ = np.flatnonzero(~joined)
    a, b = open_[0] - 1, open_[-1] + 1
    line = np.concatenate([rest[0, 0, a : b + 1], rest[1, 0, b:a:-1], rest[0, 0, a : a + 1]])
    v, f = tube(line, np.full(len(line), 0.006), 6)
    m.add("binding", None, "wool", v, f, linear(150, 40, 44), bones=cloth_bones(v))
    return np.concatenate([rest.reshape(-1, 3), lifted.reshape(-1, 3)])


def main():
    m = Figure()
    cover = cKDTree(poncho(m))

    def under_cloth(colours):
        def short(p, n):
            colour, grow = colours(p, n)
            way = cover.data[cover.query(p + n * 0.025)[1]] - p
            out = (way * n).sum(1)
            aside = np.linalg.norm(way - out[:, None] * n, axis=1)
            low = np.clip((out - 0.012) / 0.05, 0.16, 0.3) * step(p[:, 1], 0.86, 0.74)  # what shows when the poncho swings up; none on the shoulders, for speed
            return colour, np.where((out > -0.004) & (out < 0.2), grow * np.clip((np.where(out < 0.05, aside - 0.025, aside) - 0.02) / 0.02, np.maximum(low, 0.04), 1), grow)
        return short

    m.fur("head_fur", head, (-0.42, 0.84, -0.3), (0.42, 1.62, 0.62), 0.0145, under_cloth(head_colour), np.array([0, 1.27, 0.15]), head_bones, (0, 0.2, -0.75))
    m.fur("body_fur", body, (-0.52, -0.03, -0.42), (0.52, 1.2, 0.42), 0.0205, under_cloth(body_colour), np.array([0, 0.5, 0]), body_bones)
    for s, side in ((-1, "right"), (1, "left")):
        q = ARMS[s]
        m.fur(f"arm_{side}_fur", lambda p: arm(p, s), q.min(0) - 0.12, q.max(0) + 0.12, 0.011, lambda p, n: arm_colour(p, n, s), q[:2].mean(0), arm_bones(side))
        paw(m, f"hand_{side}", s)
    features(m)
    m.parts("claws", None, "skin", [(*tube([toe(s, t, 1.0), toe(s, t, 1.22), toe(s, t, 1.38) - (0, 0.008, 0)], (0.0125, 0.009, 0.002), 6), linear(96, 70, 58)) for s, t in TOES],
            lambda v: {"foot_left": v[:, 0] > 0, "foot_right": v[:, 0] < 0})

    rows, uv = chullo()
    v, f, uv = sheet(rows, uv)
    row = np.arange(len(rows)).repeat(rows.shape[1])
    bend, end = step(row, 18, 26), step(row, 26, 33)
    m.add("chullo", None, "chullo", v, f, uv=uv, bones={"head": 1 - bend, "tip_1": bend * (1 - end), "tip_2": bend * end})
    rim = np.concatenate([rows[0], rows[0][1:2]])
    v, f = tube(rim, 0.0055 + 0.002 * (np.arange(len(rim)) % 2), 6)
    m.add("trim", "head", "wool", v, f, np.repeat(np.array([linear(236, 226, 190), linear(226, 208, 130)])[np.arange(len(rim)) % 2], 6, 0))
    for column, side in ((72, "left"), (24, "right")):
        assert np.linalg.norm(rows[0, column] - JOINTS[f"tassel_{side}"]) < 0.01, (side, rows[0, column])
    wool = []
    for column, colours in ((72, (5, 4, 4, 3, 6)), (24, (5, 2, 2, 5, 0))):
        tip = rows[0, column]
        end = tip + (np.sign(tip[0]) * 0.012, -0.035, 0.008)
        wool.append((*tube([tip, (tip + end) / 2, end], (0.005, 0.005, 0.005), 6), linear(196, 104, 50)))
        wool += tassel(end, [RAINBOW[c] for c in colours], column)
    end = rows[-1].mean(0)
    wool += tassel(end - (0, 0.012, 0.012), [RAINBOW[c] for c in (5, 6, 5, 2, 0, 3)], 3, 0.085)
    m.parts("tassels", None, "wool", wool, lambda v: {"tip_2": v[:, 1] > 1.35, "tassel_left": (v[:, 1] < 1.35) & (v[:, 0] > 0), "tassel_right": (v[:, 1] < 1.35) & (v[:, 0] < 0)})

    # A branch: knotty, a little bent, thicker at its head.
    t = np.linspace(0, 1, 30)
    path = np.stack([STICK[0] + 0.03 * (1 - t) - 0.035 * np.clip(t - 0.78, 0, 1) + 0.008 * np.sin(t * 13), t * 0.955, STICK[2] - 0.02 * (1 - t) + 0.006 * np.sin(t * 9 + 1)], 1)
    crook = np.linspace(0, 1, 8)[1:, None]
    path = np.vstack([path, path[-1] + crook * (-0.025, 0.045, 0.012) + crook**2 * (-0.045, 0, 0.012)])
    radii = 0.0165 + 0.004 * path[:, 1] + 0.0022 * np.sin(np.arange(len(path)) * 1.9) + np.r_[np.zeros(30), 0.012 * crook[:, 0]]
    v, f = tube(path, radii, 10)
    m.add("stick", "hand_right", "stick", v, f, linear(104, 72, 52) * (1 + 0.35 * noise(v * (6, 0.7, 6), 14, 7))[:, None])

    OUT.mkdir(parents=True, exist_ok=True)
    m.write(OUT / "cuy.glb")
    print(sum(len(g.faces) for g in m.scene.geometry.values()), "triangles,", (OUT / "cuy.glb").stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
