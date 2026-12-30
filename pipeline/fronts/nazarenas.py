"""Plazoleta de Nazarenas, Calle Palacio as far as Ladrillos and Pumacurco, and the beginning of Siete Culebras.

Positions come from solving the cameras of the photographs against the mapped walls. Palacio Nazarenas was solved with five
photographs at once (see NAZARENAS and CULEBRAS) and is good to about 0.3 m. Walls seen only at a slant (the long side of the museum,
Calle Palacio) are good to about 1 m; the house on the corner of Ladrillos may stand 2 m off, the doorway across from the palace in Siete Culebras 4 m. Heights of one building count
from one point of the street (`datum`), so its storeys and eaves stay level on the slope.
"""
from contextlib import contextmanager

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from arcade import arch, linear
from ground import Local

from .parts import iron_rail, leaves

WHITE, IVORY = (241, 240, 236), (236, 229, 214)
ANDESITE, PINK = (128, 108, 98), (158, 128, 112)
OLIVE, GREEN, SLATE, INK = (92, 85, 72), (24, 72, 54), (66, 82, 98), (52, 54, 52)
USUAL = {"wood": (170, 165, 160), "smooth": (138, 122, 111), "plaster": (226, 220, 206), "metal": (235, 235, 235), "inca": (114, 100, 92), "rubble": (134, 120, 104), "roof": (158, 112, 90)}


@contextmanager
def paint(m, **colours):
    before = m.tint
    m.tint = {**before, **{k: linear(*c) / linear(*USUAL[k]) for k, c in colours.items()}}
    yield
    m.tint = before


def eaves(boards=(224, 222, 216), beams=(240, 239, 235), reach=1.0, pitch=0.33, **more):
    """The deep eaves of this square, about a metre: boards and rafters painted white."""
    return {"boards": boards, "beams": beams, "reach": reach, "pitch": pitch, **more}


RAISED = eaves(reach=1.35, pitch=0.12)  # a flatter, deeper piece of roof edge, over a gate or a corner window


@contextmanager
def _sized(m, t, u, wide, tall):
    """Draw larger or smaller around the point (t, u)."""
    add = m.add
    m.add = lambda material, v, *more: add(material, (np.asarray(v, float) - [t, u, 0]) * [wide, tall, 1] + [t, u, 0], *more)
    yield
    m.add = add


@contextmanager
def _across(m, t):
    """Turn the drawing square to the wall: t now runs from the wall (0) over the street, d along the street."""
    before = m.frame
    m.frame = Local(*before.at(t, 0.0), np.arctan2(before.along[1], before.along[0]) - np.pi / 2)
    yield
    m.frame = before


def on(line, t0, t1):
    """The stretch of a wall from t0 to t1."""
    a, b = np.array(line, float)
    along = (b - a) / np.hypot(*(b - a))
    return tuple(a + along * t0), tuple(a + along * t1)


def level(line, up=0.0):
    """Count heights from the street before the middle of this wall."""
    (x0, n0), (x1, n1) = line
    long = np.hypot(x1 - x0, n1 - n0)
    return (x0 + x1) / 2 + (n1 - n0) / long * 0.6, (n0 + n1) / 2 - (x1 - x0) / long * 0.6, up


def _ball(m, t, u, d, r=0.12, material="smooth"):
    """A pinnacle with a stone ball."""
    m.turned(material, t, d, [(r * 1.5, u), (r * 0.7, u + r * 2.2), (r * 0.5, u + r * 2.6), (r, u + r * 3.4), (r * 0.8, u + r * 4.1), (0.01, u + r * 4.5)], 10)


def _foot(f, t, half):
    """Where city.py stands a door of this width."""
    return max(f.street(t - half), f.street(t + half))


def _inside(m, f, t, wide, tall, near=0.02):
    """Dark sides, floor and ceiling of an `open` way in, from depth `near` to the dark ground drawn at 0.5."""
    a, b, low = t - wide / 2 + 0.005, t + wide / 2 - 0.005, _foot(f, t, wide / 2) + 0.005
    high = low + tall - 0.01
    with paint(m, wood=(26, 22, 20)):
        for x, side in ((a, 1), (b, -1)):
            m.quad("wood", [[x, low, near], [x, high, near], [x, high, 0.52], [x, low, 0.52]], [side, 0, 0], [[0, 0], [2, 0], [2, 0.5], [0, 0.5]])
        for u, up in ((low, 1), (high, -1)):
            m.quad("wood", [[a, u, near], [b, u, near], [b, u, 0.52], [a, u, 0.52]], [0, up, 0], [[0, 0], [2, 0], [2, 0.5], [0, 0.5]])


def _lining(m, t, half, u0, u1, colour, d=0.09):
    """Sides and head of an opening in the colour of its frame."""
    with paint(m, wood=colour):
        for a, side in ((t - half + 0.004, 1), (t + half - 0.004, -1)):
            m.quad("wood", [[a, u0, -0.04], [a, u1, -0.04], [a, u1, d], [a, u0, d]], [side, 0, 0], [[0, 0], [2, 0], [2, 0.1], [0, 0.1]])
        m.quad("wood", [[t - half, u1 - 0.004, -0.04], [t + half, u1 - 0.004, -0.04], [t + half, u1 - 0.004, d], [t - half, u1 - 0.004, d]], [0, -1, 0], [[0, 0], [1, 0], [1, 0.1], [0, 0.1]])


def _lantern(m, t, u):
    """The lanterns of this square hang from a stepped iron spiral."""
    with paint(m, metal=(30, 30, 32)):
        for t0, t1, u0, u1, d0, d1 in ((0, 0, -0.1, 0.42, -0.02, 0.0), (0, 0, 0.3, 0.42, -0.62, 0.0), (0, 0, 0.12, 0.2, -0.3, 0.0), (0, 0, 0.12, 0.42, -0.34, -0.3), (0, 0, 0.12, 0.36, -0.62, -0.58)):
            m.box("metal", t - 0.015, t + 0.015, u + u0, u + (u1 if u1 - u0 > 0.13 else u0 + 0.04), d0, d1)
        m.turned("lamp", t, -0.5, [(0.08, u - 0.42), (0.15, u - 0.08)], 4)
        m.turned("metal", t, -0.5, [(0.18, u - 0.08), (0.16, u - 0.03), (0.03, u + 0.1)], 4)


def _cage(m, t, half, u0, u1, out=0.26):
    """An iron cage standing out from a window."""
    with paint(m, metal=(30, 30, 32)):
        for x in np.linspace(t - half, t + half, max(4, round(half * 14))):
            m.box("metal", x - 0.01, x + 0.01, u0, u1, -out - 0.01, -out + 0.01, "bu")
        for u in np.linspace(u0 + 0.02, u1 - 0.02, max(3, round((u1 - u0) / 0.45) + 1)):
            m.box("metal", t - half, t + half, u - 0.014, u + 0.014, -out - 0.016, -out + 0.004)
            for x in (t - half, t + half):
                m.box("metal", x - 0.012, x + 0.012, u - 0.014, u + 0.014, -out, 0.0, "fk")
        for x in (t - half, t + half):
            m.box("metal", x - 0.01, x + 0.01, u0, u1, -out / 2 - 0.01, -out / 2 + 0.01, "bu")


def _parapet(m, t, half, u0, u1, colour, d=-0.05):
    """Turned bars before the lower half of a tall window."""
    with paint(m, wood=colour):
        for a, b in ((u0, u0 + 0.07), (u1 - 0.07, u1)):
            m.box("wood", t - half, t + half, a, b, d - 0.03, 0.05, "k")
        for x in np.linspace(t - half + 0.05, t + half - 0.05, max(4, round(half * 13))):
            m.box("wood", x - 0.022, x + 0.022, u0 + 0.07, u1 - 0.07, d - 0.015, d + 0.03, "bu")


def _jambs(m, c, half, low, top, colour, wide=0.3, lintel=0.36, d=-0.09, over=0.12):
    """A plain doorway of cut stones: jambs of uneven blocks under one long lintel."""
    with paint(m, smooth=colour):
        count = max(3, round((top - low) / 0.42))
        tall = (top - low) / count
        for s in (-1, 1):
            m.box("smooth", *sorted((c + s * (half - 0.004), c + s * (half + wide))), low, top, d + 0.02, 0.24, "kbu")  # behind the joints
            for k in range(count):
                m.box("smooth", *sorted((c + s * half, c + s * (half + wide + 0.1 * ((k + (s > 0)) % 2)))), low + k * tall, low + (k + 1) * tall - 0.015, d, 0.12, "k")
        m.box("smooth", c - half - wide - over, c + half + wide + over, top, top + lintel, d - 0.02, 0.12, "k")


def _flag(m, t, u, cloth=(), long=2.7):
    """A white pole leaning out from the wall; cloth: rows of colours, hanging limp from its outer half."""
    k = long / 2.7
    at = lambda s, drop=0.0: [t, u + 0.62 * s - drop, -0.02 - 0.785 * s]  # s metres up the pole
    with paint(m, plaster=(236, 236, 234) if long > 1 else (52, 50, 48)):
        for x, y, n in ((0.03, 0, [0, 0.79, -0.61]), (0.03, 0, [0, -0.79, 0.61]), (0, 0.035, [1, 0, 0]), (0, 0.035, [-1, 0, 0])):
            m.quad("plaster", [np.add(at(0), [-x, -y, 0]), np.add(at(0), [x, y, 0]), np.add(at(long), [x, y, 0]), np.add(at(long), [-x, -y, 0])], n, [[0, 0], [0.06, 0], [0.06, long], [0, long]])
    for j, row in enumerate(cloth):
        for i, colour in enumerate(row):
            a, b, high, low = i / len(row), (i + 1) / len(row), j / len(cloth), (j + 1) / len(cloth)
            put = lambda q, h: np.add(at(k * (2.65 - q * (0.95 - 0.45 * h)), k * h * (1.25 - 0.25 * q)), [0.05 * np.sin(9 * q + 4 * h), 0, 0])
            with paint(m, plaster=colour):
                for n in (1, -1):
                    m.quad("plaster", [put(a, high), put(b, high), put(b, low), put(a, low)], [n, 0, 0], [[a, high], [b, high], [b, low], [a, low]])


def _verge(m, t0, u0, k, peak, reach, back, colours, gap=0.62, half=0.05):
    """The sloping roof edge of a gable, from its foot (t0, u0) to the ridge at t = k; back: how deep the roof goes at both."""
    boards, tiles, blocks = colours
    long, side = np.hypot(peak - u0, k - t0), np.sign(t0 - k)
    n = [side * (peak - u0) / long, abs(k - t0) / long, 0]
    way = np.array([k - t0, peak - u0]) / long
    with paint(m, wood=boards):
        m.quad("wood", [[t0, u0, -reach], [k, peak, -reach], [k, peak, back[1]], [t0, u0, back[0]]], [-n[0], -n[1], 0], [[0, 0], [long, 0], [long, 8], [0, 8]])
        m.quad("wood", [[t0, u0, -reach], [k, peak, -reach], [k, peak + 0.14, -reach], [t0, u0 + 0.14, -reach]], [0, 0, -1], [[0, 0], [long, 0], [long, 0.14], [0, 0.14]])
    m.quad("roof", [[t0, u0 + 0.14, -reach], [k, peak + 0.14, -reach], [k, peak + 0.14, back[1]], [t0, u0 + 0.14, back[0]]], n, [[0, 0], [0, long], [8.5, long], [8.5, 0]], [0.85, 0.78, 0.72])
    with paint(m, roof=tiles, plaster=blocks):
        for s in np.arange(0.1, long, 0.27):  # tiles seen from their ends along the slope
            t, u = np.array([t0, u0 + 0.16]) + way * s
            m.box("roof", t - 0.09, t + 0.09, u - 0.03, u + 0.06, -reach - 0.05, -reach + 0.15, "k")
        for s in np.arange(0.75, long - 0.2, gap):  # ends of the purlins under the boards
            t, u = np.array([t0, u0]) + way * s
            m.box("plaster", t - half, t + half, u - 0.14, u - 0.02, -reach + 0.03, 0.0, "k")


def _serpent(m, t, u, size, up=False, d=-0.05):
    """A snake in low relief, as on the Inca stones of Siete Culebras."""
    bend = [(x * size, 0.045 * np.sin(x * 19)) for x in np.linspace(0, 1, 15)]
    m.slab("smooth", LineString([(t + b, u + a) if up else (t + a, u + b) for a, b in bend]).buffer(0.022, 2), d - 0.035, d, back=False)


# ---------------------------------------------------------------- Museo de Arte Precolombino

ARCH = (10.5, 1.2, 3.25)  # the walled-up brick arch: middle, half width, spring
SLITS = [box(24.86, 3.24, 25.1, 4.42), arch(26.58, 0.13, 4.68, 0.13, 3.8)]


def _hooded(m, c, floor):
    """Small balcony with a carved hood, dark wood and white fretwork between the balusters."""
    w, d = 1.15, -0.62
    with paint(m, wood=OLIVE, plaster=(236, 234, 226)):
        m.box("wood", c - w, c + w, floor - 0.32, floor, d, 0.0)
        m.box("wood", c - w + 0.05, c + w - 0.05, floor - 0.42, floor - 0.32, d + 0.08, 0.0)
        m.box("wood", c - w, c + w, floor + 0.9, floor + 0.98, d - 0.02, d + 0.08)
        for t in (c - w + 0.06, c + w - 0.06):
            m.turned("wood", t, d + 0.05, [(0.08, floor), (0.06, floor + 0.12), (0.1, floor + 0.4), (0.06, floor + 0.7), (0.09, floor + 0.95), (0.09, floor + 1.05), (0.05, floor + 1.12), (0.09, floor + 1.22), (0.07, floor + 1.32), (0.01, floor + 1.4)], 10)
            m.box("wood", t - 0.03, t + 0.03, floor + 0.9, floor + 0.97, d + 0.08, 0.0)
            for e in (-0.42, -0.27, -0.12):
                m.box("wood", t - 0.02, t + 0.02, floor, floor + 0.9, e - 0.02, e + 0.02, "bu")
        for k in range(5):
            t = c + (k - 2) * 0.42
            for u in np.arange(floor + 0.13, floor + 0.85, 0.2):
                ring = Point(t, u).buffer(0.1, 4)
                m.slab("plaster", ring.difference(ring.buffer(-0.035)), d + 0.02, d + 0.05)
            for s in (-0.13, 0.13):
                m.box("wood" if abs(k * 2 + s * 8 - 4) < 5 else "plaster", t + s - 0.03, t + s + 0.03, floor, floor + 0.9, d + 0.02, d + 0.05, "bu")
        m.box("wood", c - 0.98, c + 0.98, floor + 2.52, floor + 2.62, -0.12, 0.02)
        for k, (u0, u1) in enumerate(((2.98, 3.34), (3.34, 3.46), (3.46, 3.54))):  # hood
            m.box("wood", c - w - 0.06 * k, c + w + 0.06 * k, floor + u0, floor + u1, d - 0.06 * k, 0.0)
    with paint(m, wood=(120, 104, 74)):
        for k in range(3):
            m.box("wood", c - 1.0 + k * 0.7, c - 0.4 + k * 0.7, floor + 3.09, floor + 3.23, d - 0.02, d, "k")


def _brick_arch(m):
    c, half, spring = ARCH
    with paint(m, plaster=(176, 140, 130), smooth=(128, 66, 66)):
        for inner, outer, d in ((half, half + 0.24, -0.08), (half + 0.24, half + 0.5, -0.13)):
            m.slab("plaster", arch(c, outer, spring, outer, -0.6).difference(arch(c, inner, spring, inner, -1)), d, 0.0, back=False)
            for u in np.arange(-0.25, spring - 0.05, 0.1):
                for s in (-1, 1):
                    a, b = sorted((c + s * inner, c + s * outer))
                    m.box("smooth", a - 0.005, b + 0.005, u, u + 0.068, d - 0.015, d, "k")
            for a in np.linspace(0, np.pi, 44):
                out = np.array([np.cos(a), np.sin(a)])
                side = np.array([-out[1], out[0]]) * 0.031
                p, q = out * (inner - 0.005), out * (outer + 0.005)
                m.slab("smooth", Polygon([(c + x, spring + y) for x, y in (p - side, q - side * 1.25, q + side * 1.25, p + side)]), d - 0.015, d, back=False)
        for s in (-1, 1):
            m.box("smooth", *sorted((c + s * (half - 0.04), c + s * (half + 0.56))), spring, spring + 0.09, -0.17, 0.0, "k")


def _museum(m, f):
    _lining(m, 5.72, 0.75, 4.6, 7.08, OLIVE)
    with paint(m, plaster=IVORY):  # the plaster comes down to the pavement around the brick arch
        m.box("plaster", 8.0, 13.1, -0.75, 1.62, -0.065, 0.0, "k")
        for k, u in enumerate(np.arange(1.7, 5.2, 0.16)):  # bricks showing through the whitewash
            for a, b in ((8.0, ARCH[0] - 1.75), (ARCH[0] + 1.75, 13.1)):
                m.box("plaster", a + 0.12 * (k % 2), b - 0.12 * (k % 3), u, u + 0.09, -0.03, 0.0, "lrk")
    with paint(m, plaster=(58, 54, 50)):
        for hole in SLITS:
            m.slab("plaster", hole.buffer(0.02), 0.3, 0.32, back=False)
    _brick_arch(m)
    with paint(m, smooth=(104, 88, 80)):
        m.slab("smooth", arch(10.33, 0.36, 5.75, 0.28, 5.45), -0.03, 0.02, back=False)
    # Portal: ashlar jambs of uneven length, a single great lintel, a coat of arms with a bird.
    c = 21.5
    way = box(c - 1.07, -1, c + 1.07, 3.42)
    with paint(m, smooth=(122, 102, 96)):
        m.slab("smooth", box(c - 1.62, -0.5, c + 1.62, 3.6).difference(way), -0.12, 0.3, back=False)
        for s, reach in ((-1, (2.4, 2.5, 2.3, 2.42, 2.5, 2.35, 2.45, 2.5)), (1, (2.55, 2.6, 2.45, 2.5, 2.3, 2.2, 1.95, 1.7))):
            for k, w in enumerate(reach):
                for a, b in ((1.62, 2.02), (2.03, w)):
                    if b - a > 0.05:
                        m.box("smooth", *sorted((c + s * a, c + s * b)), -0.25 + k * 0.48, 0.21 + k * 0.48, -0.1 + 0.012 * (k % 2), 0.0, "k")
                m.box("smooth", *sorted((c + s * 1.1, c + s * 1.62)), 0.215 + k * 0.48, 0.235 + k * 0.48, -0.125, -0.12, "k")
        for s in (-1, 1):
            m.box("smooth", *sorted((c + s * 1.06, c + s * 1.7)), 3.42, 3.6, -0.17, 0.0, "k")
        m.box("smooth", c - 1.66, c + 1.66, 3.6, 4.36, -0.13, 0.3)
        m.box("smooth", c - 1.76, c + 1.76, 4.36, 4.48, -0.22, 0.0, "k")
        m.box("smooth", c - 1.88, c + 1.88, 4.48, 4.6, -0.32, 0.0, "k")
    with paint(m, smooth=(92, 82, 80)):
        t = 21.45
        shield = Polygon([(t - 0.5, 6.12), (t + 0.5, 6.12), (t + 0.46, 5.8), (t + 0.52, 5.4), (t + 0.47, 4.82), (t - 0.45, 4.8), (t - 0.52, 5.3), (t - 0.46, 5.7)])
        m.slab("smooth", shield, -0.08, 0.0)
        for u0, u1, a, b in ((5.85, 6.02, 0.1, 0.4), (5.45, 5.75, 0.05, 0.42), (5.0, 5.35, 0.08, 0.4)):
            for s in (-1, 1):
                m.box("smooth", *sorted((t + s * a, t + s * b)), u0, u1, -0.11, -0.08, "k")
        bird = Polygon([(t - 0.1, 6.12), (t + 0.14, 6.12), (t + 0.12, 6.36), (t + 0.26, 6.4), (t + 0.28, 6.68), (t + 0.05, 6.72), (t - 0.2, 6.7), (t - 0.24, 6.58), (t - 0.08, 6.6), (t - 0.02, 6.4)])
        m.slab("smooth", bird, -0.12, 0.0)
    _inside(m, f, c, 2.14, 3.45, 0.28)
    leaf = (112, 88, 70)
    with paint(m, wood=leaf):  # one carved leaf stands open inside
        m.box("wood", c + 1.0, c + 1.06, -0.3, 3.55, 0.3, 1.35)
        for u in (0.55, 1.55, 2.6):
            m.box("wood", c + 0.96, c + 1.0, u - 0.36, u + 0.36, 0.45, 1.2)
    _hooded(m, 5.7, 4.58)
    _lantern(m, 13.75, 5.1)
    _lantern(m, 29.5, 5.3)


def _gable(m, f):
    """The end towards the gate: a gable instead of eaves, over the second hooded balcony."""
    _lining(m, 3.7, 0.75, 5.47, 7.95, OLIVE)
    _hooded(m, 3.7, 5.45)
    a, b, k, back = 0.0, f.length, 3.7, 7.5
    face = Polygon([(a, f.top - 0.05), (b, f.top - 0.05), (b, 10.7), (k, 13.4), (a, 10.95)])
    with paint(m, plaster=IVORY):
        m.slab("plaster", face, 0.0, 0.3, back=False)
        m.slab("plaster", face, back - 0.1, back)
        for t, u, side in ((a, 10.95, -1), (b, 10.7, 1)):
            m.quad("plaster", [[t, f.top, 0.02], [t, f.top, back], [t, u, back], [t, u, 0.02]], [side, 0, 0], [[0, 0], [8, 0], [8, 1.3], [0, 1.3]])
    for t0, u0 in ((a - 0.5, 10.95 - 0.5 * 0.66), (b + 1.0, 10.7 - 0.73)):
        _verge(m, t0, u0, k, 13.4, 0.45, (back, back), ((206, 198, 184), (150, 96, 74), (196, 186, 170)))


CABRERA = ((119.715, 137.335), (152.644, 154.435))
MUSEUM = {
    "name": "Museo de Arte Precolombino",
    "photos": ["Casa Cabrera Cusco.jpg", "Museo de Arte Precolombino, Centro Histórico de Cusco.jpg", "Plazoleta Nazarenas, Centro Histórico de Cusco.jpg"],
    "line": on(CABRERA, 0, 29.7),
    "datum": level(CABRERA),
    "eave": 9.7,
    "eaves": eaves((214, 204, 188), (222, 213, 198)),
    "wall": IVORY,
    "joinery": OLIVE,
    "base": "rubble",
    "high": 1.3,
    "base_tone": (122, 103, 96),
    "openings": [
        ("open", 21.5, 2.2, 0, 3.45, None, {"frame": None}),
        ("shutter", 5.72, 1.5, 4.6, 7.08, OLIVE, {"frame": "wood", "wide": 0.12, "from": "ref"}),
        ("window", 14.05, 1.0, 6.22, 7.7, OLIVE, {"panes": (2, 3)}),
        ("window", 24.48, 0.95, 6.45, 7.93, OLIVE, {"panes": (2, 3)}),
    ],
    "cuts": SLITS,
    "draw": _museum,
    "flat": [
        (8.0, 13.1, -0.5, 1.62, IVORY, 0.09), (8.8, 9.3, -0.3, 3.3, (140, 84, 82)), (11.7, 12.2, -0.3, 3.3, (140, 84, 82)), (9.0, 12.0, 4.3, 4.9, (140, 84, 82)),
        (19.2, 20.4, -0.2, 3.6, (122, 102, 96)), (22.6, 23.7, -0.1, 3.3, (122, 102, 96)), (19.7, 23.3, 3.6, 4.55, (122, 102, 96)), (20.95, 21.97, 4.8, 6.12, (92, 82, 80)),
        *((4.5, 6.9, u, v, OLIVE, 0.6) for u, v in ((4.18, 5.48), (7.56, 8.08))),
    ],
}
GABLE = {
    **{k: MUSEUM[k] for k in ("photos", "datum", "eave", "wall", "joinery", "base", "high", "base_tone")},
    "name": "Museo de Arte Precolombino, gable",
    "line": on(CABRERA, 29.7, 37.104),
    "eaves": None,
    "openings": [("shutter", 3.7, 1.5, 5.47, 7.95, OLIVE, {"frame": "wood", "wide": 0.12, "from": "ref"})],
    "draw": _gable,
    "flat": [*((2.5, 4.9, u, v, OLIVE, 0.6) for u, v in ((5.05, 6.35), (8.43, 8.95))), (0, 7.4, 9.6, 10.8, IVORY, 0.02), (1.8, 5.6, 10.8, 12.1, IVORY, 0.02), (2.9, 4.5, 12.1, 13.1, IVORY, 0.02)],
}


def _long_side(m, f):
    """Small caged windows low in a tall white wall."""
    for t, half, u0, u1 in CAGES[f.length > 22]:
        _cage(m, t, half, u0, u1)


CAGES = [((6.4, 0.45, 1.6, 3.0), (15.0, 0.42, 1.9, 2.8)), ((5.2, 0.42, 1.95, 2.95),)]
BESIDE = ((152.644, 154.435), (142.592, 173.43))
SIDE = {
    "photos": ["Centro histórico de Cusco - La simetría de Pumacurco.jpg", "Strato Palacio (Kusko) nokte.jpg", "Calles del Centro Histórico, Cusco 2026 11.jpg"], "datum": level(BESIDE), "eaves": eaves(), "wall": WHITE, "joinery": (74, 56, 46),
    "base": "stone", "high": 0.85, "base_tone": (134, 116, 104), "draw": _long_side,
}
SIDES = [
    {**SIDE, "name": "Museo de Arte Precolombino, Calle Palacio", "line": BESIDE, "openings": [
        *(("window", t, 1.15, 4.85, 6.9, (74, 56, 46), {"panes": (2, 4)}) for t in (9.6, 15.0)), *(("window", t, 0.8, u, v, INK, {"panes": (2, 2)}) for t, _, u, v in CAGES[0])]},
    {**SIDE, "name": "Museo de Arte Precolombino, Calle Palacio, upper part", "line": ((142.592, 173.43), (132.072, 193.309)), "eave": 8.0, "openings": [
        ("window", 5.2, 1.15, 4.85, 6.9, (74, 56, 46), {"panes": (2, 4)}), *(("window", t, 0.8, u, v, INK, {"panes": (2, 2)}) for t, _, u, v in CAGES[1])]},
]

# ---------------------------------------------------------------- Palacio Nazarenas
# One wall of 41 m from Calle Palacio to Siete Culebras. All heights count from the street before the carved gate.

GATE = (3.25, 1.33, 3.75)  # middle, half width, spring, as first drawn; _sized then brings it to the size solved later
SHRUNK = (0.87, 0.81)
CHAPEL = 2.25
CORNER = (1.25, 5.6, 6.9)  # the corner window: how far it reaches from the corner on both sides, bottom, top


def _curl(points, wide=0.05):
    return LineString(points).buffer(wide, 3)


def _gate(m, f):
    """The carved gate: rolls lean from the shoulders of its cornice towards an arched window above."""
    c, half, spring = GATE
    foot, crown = 0.42, spring + half
    hole, light = arch(c, half, spring, half, foot), arch(c, 0.53, 7.2, 0.53, 6.25)
    ring = lambda r, s, u, extra, low: arch(c, r + extra, s, r + extra, low).difference(arch(c, r, s, r, low - 1))
    with paint(m, smooth=(122, 96, 84)):  # the sunk ground is darker, so that the carving stands out from across the street
        m.slab("smooth", box(c - 1.95, -0.5, c + 1.95, 5.5).difference(hole), -0.16, 0.25, back=False)
        m.slab("smooth", box(c - 1.2, 5.66, c + 1.2, 8.0).difference(light), -0.18, 0.2, back=False)
        for u in np.arange(0.9, 5.4, 0.47):  # joints of the ashlar
            for s in (-1, 1):
                m.box("smooth", *sorted((c + s * 1.61, c + s * 2.01)), u, u + 0.02, -0.325, -0.32, "k")
    with paint(m, smooth=(172, 140, 122)):
        m.slab("smooth", ring(half, spring, 0, 0.13, foot), -0.24, -0.16, back=False)
        m.slab("smooth", ring(half + 0.13, spring, 0, 0.14, spring), -0.28, -0.16, back=False)
        for s in (-1, 1):
            side = lambda a, b: sorted((c + s * a, c + s * b))
            m.box("smooth", *side(half, half + 0.27), 0.1, spring - 0.05, -0.24, -0.1, "k")
            m.box("smooth", *side(half - 0.05, half + 0.32), spring - 0.12, spring + 0.06, -0.32, -0.1, "k")
            m.box("smooth", *side(1.62, 2.0), -0.5, 5.5, -0.32, 0.0, "k")
            m.box("smooth", *side(1.56, 2.06), -0.5, 0.5, -0.38, 0.0, "k")
            m.box("smooth", *side(1.5, 2.2), 5.5, 5.72, -0.5, 0.0, "k")
            m.box("smooth", *side(1.62, 2.02), 5.72, 6.12, -0.38, 0.0, "k")
            m.box("smooth", *side(1.56, 2.08), 6.12, 6.2, -0.44, 0.0, "k")
            for t, u, r in ((1.36, 5.2, 0.23), (0.98, 5.36, 0.12), (1.45, 4.72, 0.13)):  # flowers in the spandrels
                petals = Polygon([(c + s * t + np.cos(a) * r * k, u + np.sin(a) * r * k) for a, k in zip(np.linspace(0, 2 * np.pi, 24, False), np.tile([1.0, 0.62], 12))])
                m.slab("smooth", petals, -0.21, -0.16, back=False)
                m.turned("smooth", c + s * t, -0.21, [(r * 0.3, u - r * 0.3), (r * 0.3, u + r * 0.3)], 8)
            roll = Polygon([(c + s * 1.78, 5.72), (c + s * 1.5, 5.72), (c + s * 0.62, 6.78), (c + s * 0.76, 6.96)])
            m.slab("smooth", roll, -0.42, 0.0)
            m.slab("smooth", Polygon([(c + s * 1.1, 5.66), (c + s * 1.7, 5.66), (c + s * 1.1, 6.35)]), -0.18, 0.0, back=False)
            m.box("smooth", *side(1.0, 1.27), 5.72, 8.05, -0.3, 0.0, "k")
            for curl in ([(0.94, 6.9), (0.72, 7.1), (0.9, 7.25), (0.8, 7.38), (0.72, 7.28)], [(0.92, 7.4), (0.76, 7.6), (0.92, 7.72), (0.7, 7.86), (0.62, 7.76)], [(0.6, 7.95), (0.35, 7.88), (0.2, 7.96)]):
                m.slab("smooth", _curl([(c + s * t, u) for t, u in curl]), -0.24, -0.18, back=False)
        m.turned("smooth", c - 1.82, -0.18, [(0.24, 6.2), (0.02, 6.68)], 4)
        _ball(m, c + 1.82, 6.2, -0.18, 0.13)
        m.box("smooth", c - 1.6, c + 1.6, 5.5, 5.66, -0.4, 0.0, "k")
        m.slab("smooth", ring(0.53, 7.2, 0, 0.14, 6.25), -0.26, -0.18, back=False)
        m.box("smooth", c - 0.68, c + 0.68, 6.14, 6.25, -0.32, 0.05, "k")
        m.box("smooth", c - 1.4, c + 1.4, 8.0, 8.16, -0.42, 0.0, "k")
        m.slab("smooth", Polygon([(c - 0.6, 8.16), (c + 0.6, 8.16), (c + 0.45, 8.5), (c - 0.45, 8.5)]), -0.26, 0.0)
    with paint(m, smooth=(104, 92, 86)):  # two worn steps
        m.box("smooth", c - 1.75, c + 1.65, -0.9, 0.12, -0.44, 0.3, "b")
        m.box("smooth", c - 1.45, c + 1.45, 0.12, foot, -0.3, 0.3, "b")
    with paint(m, wood=SLATE):  # glazing: two small casements under a fan
        for t in (-0.27, 0.27):
            m.box("wood", c + t - 0.013, c + t + 0.013, 6.31, 7.18, 0.1, 0.15, "k")
        m.box("wood", c - 0.47, c + 0.47, 6.72, 6.746, 0.1, 0.15, "k")
        for s in (-1, 1):
            m.slab("wood", LineString([(c, 7.2), (c + s * 0.36, 7.56)]).buffer(0.018), 0.1, 0.15, back=False)
    wood = (124, 90, 52)
    leaves(m, hole, c, half, foot, crown, wood, 0.14, studs=False)
    with paint(m, wood=(84, 58, 34), metal=(52, 40, 32)):
        for k, u in enumerate(np.linspace(foot + 0.08, crown - 0.25, 10)):  # studded battens
            reach = half - 0.05 if u < spring else np.sqrt(max(half**2 - (u - spring) ** 2, 0.02)) - 0.06
            m.box("wood", c - reach, c + reach, u, u + 0.09, 0.1, 0.14, "k")
            for t in np.arange(-reach + 0.1, reach, 0.2):
                m.box("metal", c + t - 0.024, c + t + 0.024, u + 0.02, u + 0.068, 0.07, 0.1, "k")
        m.box("wood", c - 0.07, c + 0.07, foot, crown - 0.05, 0.09, 0.14, "k")
        for t in (c - 1.02, c - 0.2):  # the wicket
            m.box("wood", t - 0.04, t + 0.04, foot + 0.05, 2.15, 0.09, 0.14, "k")
        m.box("wood", c - 1.02, c - 0.2, 2.07, 2.15, 0.09, 0.14, "k")
    with paint(m, wood=(84, 62, 42)):
        m.slab("wood", box(c - half, foot, c + half, 2.2), 0.13, 0.14, back=False)  # weathered darker below


def _chapel(m, top):
    """The stone front of the old convent church, with its bell gable, built into the wall."""
    c, w = CHAPEL, 2.2
    door, light = box(c - 1.0, -2.5, c + 1.0, 2.8), arch(c, 0.6, 6.45, 0.6, 5.5)
    with paint(m, smooth=(150, 118, 100), inca=(136, 108, 94)):
        front = box(c - w, -1.4, c + w, top).difference(door).difference(light)
        for u in np.arange(2.75, top - 0.6, 0.72):  # it is keyed into the plaster
            front = front.union(box(c - w - 0.16, u, c - w, u + 0.36))
        m.slab("smooth", front, -0.12, 0.3, back=False)
        for k, u in enumerate(np.arange(1.4, top - 0.5, 0.4)):  # courses
            m.slab("smooth", box(c - w, u, c + w, u + 0.018).difference(door).difference(light.buffer(0.35)), -0.13, -0.12, back=False)
            for t in np.arange(c - w + 0.3 + 0.35 * (k % 2), c + w, 0.75):
                line = box(t, u, t + 0.018, u + 0.4)
                if not line.intersects(door.union(light.buffer(0.35))):
                    m.slab("smooth", line, -0.13, -0.12, back=False)
        m.slab("smooth", box(c - 1.28, -2.0, c + 1.28, 3.05).difference(door), -0.18, -0.12, back=False)
        # Coat of arms and scrolls between door and cornice.
        arms = Polygon([(c - 1.25, 3.25), (c - 0.85, 3.05), (c - 0.45, 3.2), (c, 2.95), (c + 0.45, 3.2), (c + 0.85, 3.05), (c + 1.25, 3.25), (c + 1.1, 3.8), (c + 0.45, 4.1), (c - 0.45, 4.1), (c - 1.1, 3.8)])
        m.slab("smooth", arms, -0.24, -0.12, back=False)
        m.slab("smooth", Polygon([(c - 0.34, 4.05), (c + 0.34, 4.05), (c + 0.34, 3.4), (c, 3.12), (c - 0.34, 3.4)]), -0.31, -0.24, back=False)
        for s in (-1, 1):
            m.slab("smooth", _curl([(c + s * t, u) for t, u in ((0.5, 3.95), (0.8, 3.7), (1.05, 3.55), (0.95, 3.35), (0.78, 3.45))], 0.07), -0.3, -0.24, back=False)
            m.slab("smooth", _curl([(c + s * t, u) for t, u in ((1.3, 3.2), (1.55, 3.0), (1.6, 2.7), (1.45, 2.65))], 0.06), -0.2, -0.12, back=False)
        m.box("smooth", c - 1.95, c + 1.95, 4.3, 4.42, -0.36, 0.0, "k")
        m.box("smooth", c - 2.1, c + 2.1, 4.42, 4.52, -0.48, 0.0, "k")
        # The arched window above.
        m.slab("smooth", arch(c, 0.9, 6.45, 0.9, 5.4).difference(arch(c, 0.72, 6.45, 0.72, 5.3)), -0.22, -0.12, back=False)
        m.slab("smooth", arch(c, 0.74, 6.45, 0.74, 5.5).difference(light), -0.17, -0.12, back=False)
        m.box("smooth", c - 1.15, c + 1.15, 5.27, 5.42, -0.34, 0.0, "k")
        m.box("smooth", c - 1.0, c + 1.0, 5.14, 5.27, -0.24, 0.0, "k")
        with paint(m, wood=(34, 38, 40)):
            m.slab("wood", light, 0.28, 0.3, back=False)
        # Cornice, wide enough to receive the tiled eaves, and two storeys of bells.
        m.box("smooth", c - w - 0.1, c + w + 0.1, top - 0.45, top - 0.2, -0.68, 0.9)
        m.box("smooth", c - w - 0.22, c + w + 0.22, top - 0.2, top + 0.12, -0.8, 1.0)
        base = top + 0.12
        bells = [arch(c + s, 0.52, base + 2.1, 0.52, base + 0.75) for s in (-1.02, 1.02)]
        stage = box(c - w, base, c + w, base + 3.4)
        for hole in bells:
            stage = stage.difference(hole)
            m.slab("smooth", hole.buffer(0.18).intersection(box(c - w, base + 2.1, c + w, base + 4)).difference(hole), -0.2, -0.12, back=False)
        m.slab("smooth", stage, -0.12, 0.78)
        m.box("smooth", c - w - 0.06, c + w + 0.06, base + 0.55, base + 0.75, -0.2, 0.86)
        for t0, t1 in ((c - w - 0.05, c - 1.54), (c - 0.5, c + 0.5), (c + 1.54, c + w + 0.05)):
            m.box("smooth", t0, t1, base + 2.02, base + 2.14, -0.19, 0.84)
        m.box("smooth", c - w - 0.1, c + w + 0.1, base + 3.4, base + 3.6, -0.28, 0.92)
        m.box("smooth", c - w - 0.24, c + w + 0.24, base + 3.6, base + 3.75, -0.42, 1.05)
        up = base + 3.75
        eye = arch(c, 0.45, up + 1.0, 0.45, up + 0.25)
        m.slab("smooth", arch(c, 0.95, up + 1.0, 0.85, up).difference(eye), -0.02, 0.7)
        for s in (-1, 1):
            m.slab("smooth", Polygon([(c + s * 0.9, up), (c + s * 1.5, up), (c + s * 1.3, up + 0.35), (c + s * 1.1, up + 0.45), (c + s * 0.95, up + 1.0)]), 0.05, 0.6)
            _ball(m, c + s * (w - 0.1), up, 0.3, 0.16)
        m.box("smooth", c - 0.4, c + 0.4, up + 1.82, up + 1.95, -0.08, 0.76)
        _ball(m, c, up + 1.95, 0.34, 0.14)
    with paint(m, metal=(84, 92, 78)):
        for s in (-1.02, 1.02):
            m.turned("metal", c + s, 0.33, [(0.36, base + 1.0), (0.33, base + 1.06), (0.24, base + 1.45), (0.2, base + 1.75), (0.02, base + 1.85)], 12)
            m.box("metal", c + s - 0.52, c + s + 0.52, base + 1.86, base + 1.94, 0.29, 0.37)


def _level_course(m, f, t0, t1, top):
    """The fine Inca masonry ends at one level, while the street falls."""
    with paint(m, inca=(122, 104, 95)):
        m.box("inca", t0, t1, min(f.street(t0), f.street(t1)) - 0.2, top, -0.07, 0.0, "k")


def _cheek(m, f, t):
    """Closes the end of a raised piece of eaves above the lower ones beside it."""
    ends = lambda d: (f.top - 0.02 - 0.33 * -d, f.top + 0.02 + 0.12 * d)
    with paint(m, plaster=(232, 230, 225)):
        for x, side in ((t - 0.02, -1), (t + 0.02, 1)):
            m.quad("plaster", [[x, f.top - 0.02, 0.0], [x, ends(-1.35)[0], -1.35], [x, ends(-1.35)[1], -1.35], [x, f.top + 0.02, 0.0]], [side, 0, 0], [[0, 0], [1.3, 0], [1.3, 0.3], [0, 0.1]])


def _gate_part(m, f):
    c = GATE[0]
    _cheek(m, f, 0.0)
    _cheek(m, f, f.length)
    _level_course(m, f, c + 1.85, f.length, 2.33)
    with paint(m, plaster=WHITE):  # over the hairline between two mapped pieces of the palace
        m.box("plaster", f.length - 0.04, f.length + 0.12, 2.33, f.top - 0.03, -0.004, 0.0, "kbu")
    with _sized(m, c, 0.841, *SHRUNK):
        _gate(m, f)


def _flags(m, f):
    _level_course(m, f, 0.0, f.length, 2.33)
    _lantern(m, 0.95, 4.5)
    for k, cloth in enumerate(([[RED], [PALE], [RED]], [RAINBOW], [[PALE]], [[PALE]], ())):
        _flag(m, 1.6 + 0.47 * k, 3.15, cloth)


def _church(m, f):
    c = CHAPEL
    with paint(m, inca=(122, 104, 95)):
        for a, b in ((0.0, c - 1.28), (c + 1.28, f.length)):
            m.box("inca", a, b, f.street(f.length) - 0.3, 2.4, -0.13, 0.0, "k")
    _chapel(m, f.top + 0.35)
    _inside(m, f, c, 2.0, 2.8 - _foot(f, c, 1.0), 0.28)
    with paint(m, wood=(96, 70, 52)):  # a leaf standing open
        m.box("wood", c + 0.9, c + 0.96, f.street(c) - 0.2, 2.7, 0.3, 1.2)


def _beside(m, f):
    _level_course(m, f, 0.0, f.length, 2.33)


def _corner_stones(m, t, way):
    """Lintel, sill and blocks round the corner window; t is the corner, way points along the wall away from it."""
    side = lambda a, b: sorted((t + way * a, t + way * b))
    wide, u0, u1 = CORNER
    with paint(m, smooth=(136, 114, 104)):
        for a, b, low, high, d in ((-0.13, 1.95, u1, u1 + 0.28, -0.13), (-0.14, 2.25, u0 - 0.3, u0, -0.14), (-0.1, 1.7, u0 - 0.95, u0 - 0.3, -0.1), (wide, 1.6, u0, u0 + 0.62, -0.1), (wide, 1.42, u0 + 0.62, u1, -0.1)):
            m.box("smooth", *side(a, b), low, high, d, 0.25)


def _corner(m, f):
    """Up in the corner a window opens to both sides, with a little column in the angle."""
    _beside(m, f)
    _corner_stones(m, f.length, -1)
    _cheek(m, f, 0.0)
    wide, u0, u1 = CORNER
    t0, t1 = f.length - wide, f.length
    with paint(m, smooth=(136, 114, 104)):
        m.turned("smooth", t1 - 0.12, 0.12, [(0.12, u0), (0.12, u0 + 0.08), (0.07, u0 + 0.15), (0.06, u1 - 0.2), (0.11, u1 - 0.1), (0.12, u1)], 12)
    with paint(m, wood=(60, 48, 40)):  # the dark room behind
        for x, n in ((t0 - 0.6, 1),):
            m.quad("wood", [[x, u0, 0.2], [x, u1, 0.2], [x, u1, 1.8], [x, u0, 1.8]], [n, 0, 0], [[0, 0], [1.2, 0], [1.2, 1.6], [0, 1.6]])
        m.quad("wood", [[t0 - 0.6, u0, 1.8], [t1 - 0.2, u0, 1.8], [t1 - 0.2, u1, 1.8], [t0 - 0.6, u1, 1.8]], [0, 0, -1], [[0, 0], [1.6, 0], [1.6, 1.2], [0, 1.2]])
        for u, up in ((u0 - 0.01, 1), (u1 + 0.01, -1)):
            m.quad("wood", [[t0 - 0.6, u, 0.2], [t1 - 0.2, u, 0.2], [t1 - 0.2, u, 1.8], [t0 - 0.6, u, 1.8]], [0, up, 0], [[0, 0], [1.6, 0], [1.6, 1.6], [0, 1.6]])


def _corner_alley(m, f):
    _level_course(m, f, 0.0, f.length, 2.33)
    _corner_stones(m, 0.0, 1)
    _cheek(m, f, f.length)
    with paint(m, smooth=(128, 106, 96)):
        for t, u, size, up in ((0.22, 1.35, 0.8, True), (1.75, 1.95, 0.62, False)):
            _serpent(m, t, u + f.street(t), size, up, -0.07)


def _alley(m, f):
    """Serpents in low relief on the Inca masonry, and the arch over the alley."""
    _level_course(m, f, 0.0, f.length, 2.33)
    with paint(m, smooth=(128, 106, 96)):
        for t, u, size, up in ((1.3, 2.25, 0.4, False), (1.75, 1.45, 0.45, True), (2.6, 0.75, 0.55, True), (4.2, 1.7, 0.6, False), (4.2, 1.5, 0.6, False)):
            _serpent(m, t, u + f.street(t), size, up, -0.07)
    # The arch is a plastered wall across the alley: it rests on the palace and on a rough pier at the church.
    at, wide, thick = 7.0, 1.76, 0.55
    foot = f.street(at)
    spring, top = foot + 3.05, foot + 5.1
    c, half = 0.66, 0.6
    hole = arch(c, half, spring, half, foot - 0.4)
    with _across(m, at):
        with paint(m, plaster=(236, 228, 206), smooth=(142, 104, 84), rubble=(132, 112, 96)):
            m.slab("plaster", box(0.0, spring - 0.2, wide, top).difference(arch(c, half + 0.1, spring, half + 0.1, foot - 0.4)), 0.0, thick)
            m.slab("rubble", box(c + half, foot - 0.4, wide, spring - 0.2), 0.0, thick)
            ring = arch(c, half + 0.2, spring, half + 0.2, spring - 0.2).difference(hole).intersection(box(0, 0, wide, top))
            m.slab("smooth", ring, -0.05, thick + 0.05)
        with paint(m, wood=(108, 84, 64), roof=(150, 100, 78)):
            for d0, d1, n in ((-0.4, thick / 2, -1), (thick + 0.4, thick / 2, 1)):  # a little tiled roof
                low, high = top - 0.1, top + 0.36
                m.quad("roof", [[0, low, d0], [wide, low, d0], [wide, high, d1], [0, high, d1]], [0, 0.8, 0.6 * n], [[0, 0], [wide, 0], [wide, 0.8], [0, 0.8]])
                m.quad("wood", [[0, low - 0.06, d0], [wide, low - 0.06, d0], [wide, high - 0.06, d1], [0, high - 0.06, d1]], [0, -0.8, -0.6 * n], [[0, 0], [wide, 0], [wide, 0.8], [0, 0.8]])
                for t in np.arange(0.1, wide, 0.24):
                    m.box("roof", t - 0.07, t + 0.07, low - 0.07, low + 0.06, min(d0, d0 + 0.2 * n), max(d0, d0 + 0.2 * n), "k")
        _lantern(m, wide - 0.45, spring + 1.5)


NAZARENAS = {
    "photos": ["Portón en el Centro Histórico, Cusco 2026 06.jpg", "Placo de la Nazarenas (Kusko) 01.jpg", "Calles del Centro Histórico, Cusco 2026 11.jpg", "Paisaje urbano de la Plazoleta Nazarenas hacia las montañas, Centro Histórico de Cusco.jpg", "Plazoleta Nazarenas, Centro Histórico de Cusco.jpg", "Museo de Arte Precolombino, Centro Histórico de Cusco.jpg", "Iglesia de San Antonio Abad del Cusco.jpg"],
    "wall": WHITE, "joinery": SLATE, "eave": 7.78, "eaves": eaves(), "datum": level(((159.715, 152.566), (167.228, 138.833))), "base": "inca", "high": 2.0, "base_tone": (122, 104, 95),
}
CULEBRAS = ["Calle siete culebras, Centro Histórico de Cusco, 2026 05.jpg", "Calle siete culebras, Centro Histórico de Cusco, 2026 02.jpg", "Calles del Centro Histórico, Cusco 2026 13.jpg", "Calles del Centro Histórico, Cusco 2026 11.jpg", "Calles del Centro Histórico, Cusco 2026 12.jpg", "Iglesia de San Antonio Abad del Cusco.jpg"]
SQUARE, ALLEY = ((152.684, 165.421), (172.355, 129.459)), ((172.355, 129.459), (232.806, 162.696))
TALL, WIDE = {"panes": (2, 4)}, {"panes": (2, 1)}
RED, PALE = (190, 32, 40), (238, 238, 236)
RAINBOW = ((196, 40, 40), (226, 120, 36), (236, 206, 60), (60, 140, 70), (90, 170, 214), (40, 70, 150), (110, 60, 130))
BROWNISH, STONE = (122, 104, 95), (150, 118, 100)
_shrink = lambda shape: affinity.scale(shape, *SHRUNK, origin=(GATE[0], 0.841))

PALACE = [
    {**NAZARENAS, "name": "Palacio Nazarenas, north end", "line": on(SQUARE, 0, 9.7), "base": "rubble", "high": 1.2, "openings": [
        ("window", 7.4, 0.76, 4.5, 6.5, SLATE, TALL), *(("shutter", 3.1, 0.2, u, v, INK) for u, v in ((7.15, 7.6), (4.95, 5.3), (2.6, 3.15)))]},
    {**NAZARENAS, "name": "Palacio Nazarenas, before the gate", "line": on(SQUARE, 9.7, 17.1), "openings": [("window", 3.8, 0.7, 4.5, 6.53, SLATE, TALL)]},
    {**NAZARENAS, "name": "Palacio Nazarenas, gate", "line": on(SQUARE, 17.1, 22.423), "eaves": RAISED, "base": "rubble", "high": 1.65, "draw": _gate_part,
     "openings": [("window", GATE[0], 0.92, 5.222, 6.421, SLATE, {"arched": True, "panes": (2, 1)})],
     "cuts": [_shrink(shape) for shape in (arch(*GATE, GATE[1], 0.42).buffer(0.06), arch(GATE[0], 0.53, 7.2, 0.53, 6.25).buffer(0.05))],
     "flat": [(1.5, 2.1, -0.2, 4.7, PINK, 0.3), (4.4, 5.0, -0.2, 4.7, PINK, 0.3), (1.4, 5.1, 4.3, 4.8, PINK, 0.3), (2.1, 4.4, 0.4, 4.32, (130, 94, 54), 0.16), (2.15, 2.8, 4.8, 6.7, PINK, 0.2), (3.7, 4.35, 4.8, 6.7, PINK, 0.2), (2.8, 3.7, 6.4, 6.7, PINK, 0.2), (5.1, 5.32, -0.2, 2.33, BROWNISH, 0.08)]},
    {**NAZARENAS, "name": "Palacio Nazarenas, flags", "line": on(SQUARE, 22.423, 28.45), "draw": _flags, "openings": [("window", 4.88, 1.15, 5.23, 7.1, (72, 92, 98), WIDE)], "flat": [(0, 6.03, -0.4, 2.33, BROWNISH, 0.08)]},
    {**NAZARENAS, "name": "Palacio Nazarenas, church", "line": on(SQUARE, 28.45, 32.95), "eaves": None, "draw": _church,
     "openings": [("open", CHAPEL, 2.0, 0, 3.5, None, {"frame": None})], "cuts": [arch(CHAPEL, 0.7, 6.45, 0.7, 5.4), box(CHAPEL - 1.05, -1.2, CHAPEL + 1.05, 2.85)],
     "flat": [
         (0.05, 1.25, -0.9, 8.0, STONE), (3.25, 4.45, -1.2, 8.0, STONE), (1.25, 3.25, 2.8, 8.0, STONE), (1.65, 2.85, 5.4, 7.05, (40, 42, 44), 0.14),
         (-0.1, 4.6, 7.65, 8.2, STONE, 0.8), (0.05, 4.45, 8.2, 11.9, STONE, 0.1), (0.75, 1.75, 8.95, 10.8, (92, 98, 104), 0.14), (2.75, 3.75, 8.95, 10.8, (92, 98, 104), 0.14), (1.3, 3.2, 11.9, 13.8, STONE, 0.1)]},
    {**NAZARENAS, "name": "Palacio Nazarenas, beside the church", "line": on(SQUARE, 32.95, 38.2), "high": 3.0, "draw": _beside, "openings": [
        ("grille", 3.85, 0.95, 2.4, 3.8, (120, 92, 50), {"panes": (2, 2)}), ("window", 3.45, 1.0, 5.3, 6.9, (72, 92, 98), WIDE)], "flat": [(0, 5.25, -1.3, 2.33, BROWNISH, 0.08)]},
    {**NAZARENAS, "name": "Palacio Nazarenas, corner window", "line": on(SQUARE, 38.2, 40.99), "eaves": RAISED, "high": 3.2, "draw": _corner, "cuts": [box(2.79 - CORNER[0], CORNER[1], 4, CORNER[2])],
     "flat": [(0, 2.79, -1.4, 2.33, BROWNISH, 0.08), (0.55, 2.79, 4.7, 5.75, (136, 114, 104)), (0.85, 2.79, 7.0, 7.3, (136, 114, 104)), (1.69, 2.79, 5.75, 7.0, (50, 42, 38), 0.02)]},
    {**NAZARENAS, "name": "Siete Culebras, corner window", "photos": CULEBRAS, "line": on(ALLEY, 0, 3), "eaves": RAISED, "high": 3.35, "base_tone": (128, 106, 96), "draw": _corner_alley, "cuts": [box(-1, CORNER[1], CORNER[0], CORNER[2])],
     "flat": [(0, 3, -1.5, 2.33, BROWNISH, 0.08), (0, 2.2, 4.7, 5.75, (136, 114, 104)), (0, 1.9, 7.0, 7.3, (136, 114, 104)), (0, 1.1, 5.75, 7.0, (50, 42, 38), 0.02)]},
    {**NAZARENAS, "name": "Siete Culebras, Inca wall and arch", "photos": CULEBRAS, "line": on(ALLEY, 3, 14), "high": 3.35, "base_tone": (128, 106, 96), "draw": _alley, "flat": [(0, 11, -1.6, 2.33, BROWNISH, 0.08)]},
    {**NAZARENAS, "name": "Siete Culebras, rubble wall", "photos": ["Calle 7 culebras - longitudinal.jpg"], "line": on(ALLEY, 14, 68.987), "base": "rubble", "high": 2.85, "base_tone": (126, 106, 90), "openings": [
        *(("window", t, 0.8, u - fall * t, v - fall * t, (120, 140, 160), {"panes": (2, 3)}) for t in np.arange(4.0, 54, 6.8) for u, v, fall in ((2.65, 3.85, 0.012), (5.25, 6.55, 0.0)))]},
]


def _opposite(m, f):
    """A doorway of old stones with a green door, a step above the street."""
    low = _foot(f, 3.0, 0.6) + 0.3
    _jambs(m, 3.0, 0.55, low, low + 2.2, (118, 88, 74), 0.24, 0.3, over=0.05)
    with paint(m, smooth=(118, 104, 92)):
        m.box("smooth", 2.3, 3.7, low - 0.7, low, -0.12, 0.3, "k")
    leaves(m, box(2.45, low, 3.55, low + 2.2), 3.0, 0.55, low, low + 2.2, (24, 62, 50), 0.14, studs=False)
    for t in (9.0, 19.0):
        _lantern(m, t, f.street(t) + 4.6)


CHURCH_SIDE = ((209.1, 148.0), (175.9, 129.3))  # no eave here: chapels.py knows how high the church is
OPPOSITE = {"photos": ["Calle 7 culebras - longitudinal.jpg", "Calle Siete Culebras - Cusco - Peru - at night towards Choquechaka.jpg"], "eaves": eaves((226, 216, 190), (232, 222, 196), 0.55, 0.36), "wall": (236, 226, 200), "joinery": GREEN, "base": "rubble", "base_tone": (126, 106, 90)}
OPPOSITES = [
    {**OPPOSITE, "name": "Siete Culebras, across from the palace", "line": on(CHURCH_SIDE, 0, 31.8), "high": 1.05, "draw": _opposite, "openings": [],
     "cuts": [box(2.45, -1.0, 3.55, 2.6)], "flat": [(2.2, 3.8, -0.3, 2.85, (118, 88, 74)), (2.45, 3.55, 0.3, 2.5, (24, 62, 50), 0.14)]},
    {**OPPOSITE, "name": "Siete Culebras, masonry before the arch", "line": on(CHURCH_SIDE, 31.8, 38.1), "high": 3.6, "openings": []},
]

# ---------------------------------------------------------------- Calle Palacio beyond the palace


def _house(m, f):
    _cage(m, 21.2, 0.48, 1.8, 3.7)
    _cage(m, 17.8, 0.4, 1.6, 2.7)
    _lantern(m, 22.6, 4.6)


def _next(m, f):
    for t in (3.7, 9.6):
        _cage(m, t, 0.5, 3.0, 4.1)
    for t in (20.7, 23.4):
        low = _foot(f, t, 0.5)
        _jambs(m, t, 0.5, low, low + 2.15, (132, 108, 92), 0.18, 0.24)
    for t in (8.0, 21.9):
        _lantern(m, t, f.street(t) + 3.1)


PALACIO = ["Centro histórico de Cusco - La simetría de Pumacurco.jpg", "Strato Palacio (Kusko) nokte.jpg"]
HOUSE = {
    "name": "House north of Palacio Nazarenas",
    "photos": [*PALACIO, "Museo de Arte Precolombino, Centro Histórico de Cusco.jpg", "Plazoleta Nazarenas, Centro Histórico de Cusco.jpg"],
    "line": ((141.533, 185.536), (152.684, 165.421)),
    "eave": 7.25,
    "eaves": eaves(),
    "wall": WHITE,
    "joinery": INK,
    "base": "rubble",
    "high": 1.25,
    "base_tone": (132, 106, 92),
    "draw": _house,
    "openings": [
        *(("window", t, 0.75, 5.2, 6.65, INK, {"panes": (2, 3)}) for t in (3.2, 6.0, 8.7, 12.2, 15.2, 17.55, 19.95)),
        ("window", 21.2, 0.85, 1.8, 3.7, INK), ("window", 17.8, 0.7, 1.6, 2.7, INK),
        ("door", 14.5, 0.95, 0, 2.6, (150, 138, 122), {"tone": (128, 96, 74)}),
    ],
}
NEXT = {
    **{k: HOUSE[k] for k in ("eaves", "wall", "joinery", "base", "base_tone")},
    "name": "Second house north of Palacio Nazarenas",
    "photos": PALACIO,
    "line": ((128.731, 208.64), (141.193, 186.154)),
    "eave": 4.85,
    "high": 1.1,
    "draw": _next,
    "openings": [
        *(("window", t, 0.9, 3.0, 4.1, INK, {"panes": (2, 2)}) for t in (3.7, 9.6)), *(("window", t, 0.8, 2.6, 3.95, INK, {"panes": (2, 3)}) for t in (14.9, 19.4, 23.5)),
        *(("door", t, 1.0, 0, 2.15, (104, 78, 56), {"frame": None}) for t in (20.7, 23.4)),
    ],
}

# ---------------------------------------------------------------- the south and west sides


def _south(m, f):
    """Panelled green parapets in front of the tall windows; rough old jambs beside the shops."""
    with paint(m, wood=GREEN):
        for t, w in FRENCH:
            m.box("wood", t - w / 2 - 0.05, t + w / 2 + 0.05, 3.62, 3.92, -0.14, 0.0)
            m.box("wood", t - w / 2 - 0.05, t + w / 2 + 0.05, 4.5, 4.58, -0.14, -0.06)
            for x in np.linspace(t - w / 2, t + w / 2, 8):
                m.box("wood", x - 0.025, x + 0.025, 3.92, 4.5, -0.13, -0.08, "bu")
            for x in (t - w / 2 - 0.05, t + w / 2):
                m.box("wood", x, x + 0.05, 3.92, 4.58, -0.14, 0.0)
    with paint(m, smooth=(146, 128, 112)):
        for t, w, top in SHOPS:
            for s in (-1, 1):
                for k in range(5):
                    u = f.street(t) + k * 0.47
                    m.box("smooth", *sorted((t + s * w / 2, t + s * (w / 2 + 0.2 + 0.12 * ((k + (s > 0)) % 2)))), u - 0.1, u + 0.36, -0.07, 0.0, "k")
        m.slab("smooth", Polygon([(12.7, 0.9), (14.6, 1.2), (14.6, 2.6), (13.6, 2.65), (13.5, 2.2), (12.7, 1.95)]), -0.05, 0.0, back=False)
    _lining(m, 2.3, 0.3, 1.2, 2.05, (120, 84, 56))
    with paint(m, wood=(196, 122, 58)):
        m.box("wood", 12.62, 13.1, 0.1, 2.15, -0.09, -0.02)
        m.box("wood", 19.45, 19.95, 0.05, 2.1, -0.09, -0.02)
    for t, w, top in SHOPS[4:]:
        _inside(m, f, t, w, top)
    _lantern(m, 7.4, 5.0)


FRENCH = [(4.47, 1.27), (11.05, 1.27), (15.28, 1.27), (19.4, 1.3), (24.4, 1.25), (28.62, 1.15)]
SHOPS = [(4.83, 1.55, 2.0), (11.82, 1.55, 2.2), (18.8, 1.3, 2.3), (24.4, 1.3, 2.35), (28.65, 1.3, 2.4), (30.95, 1.1, 2.45)]
SOUTH = {
    "name": "South side of Nazarenas",
    "photos": ["Plazoleta de Nazarenas, Centro Histórico de Cusco.jpg", "Paisaje urbano de la Plazoleta Nazarenas hacia las montañas, Centro Histórico de Cusco.jpg", "Plazoleta de las Nazarenas 2.jpg"],
    "line": ((185.741, 89.943), (157.983, 74.445)),
    "eave": 6.65,
    "wall": (238, 234, 224),
    "joinery": GREEN,
    "base": "rubble",
    "high": 0.75,
    "base_tone": (150, 130, 112),
    "openings": [
        *(("window", t, w, 3.65, 5.8, GREEN if t > 20 else (38, 62, 52), {"panes": (2, 2)}) for t, w in FRENCH),
        *(("shop", t, w, 0, top, INK, {"frame": None, "inside": k % 4}) for k, (t, w, top) in enumerate(SHOPS[:4])),
        *(("open", t, w, 0, top, None, {"frame": None}) for t, w, top in SHOPS[4:]),
        ("window", 2.3, 0.6, 1.2, 2.05, (120, 84, 56), {"panes": (1, 1), "frame": "wood", "wide": 0.08}),
        ("window", 30.55, 0.38, 4.95, 5.65, GREEN, {"panes": (1, 1)}),
    ],
    "draw": _south,
    "flat": [(t - w / 2 - 0.05, t + w / 2 + 0.05, 3.62, 4.58, GREEN, 0.14) for t, w in FRENCH],
}


def _shutters(m, t, half, u0, u1):
    """Green shutters folded back against the wall."""
    with paint(m, wood=GREEN):
        for a, b in ((t - half * 2 - 0.02, t - half - 0.02), (t + half + 0.02, t + half * 2 + 0.02)):
            m.box("wood", a, b, u0, u1, -0.06, 0.0)
            for v0, v1 in ((u0 + 0.08, (u0 + u1) / 2 - 0.04), ((u0 + u1) / 2 + 0.04, u1 - 0.08)):
                m.box("wood", a + 0.07, b - 0.07, v0, v1, -0.075, -0.06, "k")


def _west_a(m, f):
    _inside(m, f, 3.9, 1.0, 2.65)
    _shutters(m, 7.8, 0.5, 2.05, 3.55)
    with paint(m, wood=GREEN):
        m.box("wood", 3.28, 4.32, 4.22, 4.95, -0.1, 0.0)
    with paint(m, metal=(214, 200, 160)):
        m.box("metal", 7.02, 7.12, 3.8, f.top - 0.3, -0.1, 0.0, "bu")


def _west_b(m, f):
    _inside(m, f, 4.8, 2.2, 2.75)
    with paint(m, wood=(26, 76, 58)):  # the great leaf stands open against the wall
        m.box("wood", 2.0, 3.62, f.street(2.8) + 0.05, 2.0, -0.09, 0.0)
        low = f.street(2.8) + 0.2
        for k in range(5):
            for j in range(3):
                h = (1.9 - low) / 5
                m.box("wood", 2.12 + j * 0.5, 2.5 + j * 0.5, low + k * h, low + (k + 0.75) * h, -0.115, -0.09, "k")
    with paint(m, wood=GREEN):
        m.box("wood", 3.55, 4.75, 2.6, 3.2, -0.1, 0.0)
    _shutters(m, 10.55, 0.5, 0.8, 2.0)


WEST = {"photos": ["Plazoleta de Nazarenas, Centro Histórico de Cusco.jpg", "Paisaje urbano de la Plazoleta Nazarenas hacia las montañas, Centro Histórico de Cusco.jpg"], "wall": (238, 229, 208), "joinery": GREEN, "base": "smooth", "high": 0.0}
WESTS = [
    {**WEST, "name": "West side of Nazarenas, by the corner", "line": ((157.983, 74.445), (153.956, 83.023)), "eave": 6.55, "draw": _west_a, "openings": [
        ("window", 0.9, 0.55, 4.8, 6.0, INK, {"panes": (1, 2)}), ("window", 3.8, 1.0, 4.25, 6.05, GREEN, {"panes": (2, 3)}), ("window", 8.15, 0.8, 4.75, 6.05, INK, {"panes": (2, 1)}),
        ("grille", 0.42, 0.42, 2.1, 3.4, INK), ("open", 3.9, 1.0, 0, 2.65, None, {"frame": None}), ("window", 7.8, 1.0, 2.05, 3.55, INK, {"panes": (2, 2)})],
     "flat": [(6.8, 7.3, 2.05, 3.55, GREEN), (8.3, 8.8, 2.05, 3.55, GREEN)]},
    {**WEST, "name": "West side of Nazarenas, green gate", "line": ((153.956, 83.023), (147.769, 95.478)), "eave": 5.65, "base": "smooth", "high": 0.6, "base_tone": (196, 184, 160), "draw": _west_b, "openings": [
        ("open", 4.8, 2.2, 0, 2.75, None, {"frame": "wood", "tone": GREEN, "wide": 0.08}), ("window", 4.15, 1.1, 2.6, 4.45, GREEN, {"panes": (2, 3)}), ("shutter", 10.5, 0.95, 3.1, 4.7, GREEN), ("window", 10.55, 0.95, 0.8, 2.0, INK, {"panes": (2, 2)})],
     "flat": [(2.0, 3.6, -0.4, 2.0, GREEN)]},
]


def _angel(m, f):
    """A flat stone portal right under a big window; the windows have turned bars before their lower halves."""
    c, low = 10.1, _foot(f, 10.1, 0.7)
    way = box(c - 0.7, low - 0.5, c + 0.7, low + 2.6)
    with paint(m, smooth=(136, 116, 106)):
        m.slab("smooth", box(c - 1.36, low - 0.4, c + 1.36, low + 3.0).difference(way), -0.13, 0.2, back=False)
        for s in (-1, 1):
            m.box("smooth", *sorted((c + s * 0.86, c + s * 1.3)), low - 0.4, low + 2.62, -0.22, 0.0, "k")
            m.box("smooth", *sorted((c + s * 0.82, c + s * 1.34)), low - 0.4, low + 0.35, -0.27, 0.0, "k")
            m.box("smooth", *sorted((c + s * 0.8, c + s * 1.36)), low + 2.35, low + 2.5, -0.28, 0.0, "k")
        m.box("smooth", c - 0.74, c + 0.74, low + 2.6, low + 2.78, -0.17, 0.0, "k")
        m.box("smooth", c - 1.42, c + 1.42, low + 3.0, low + 3.12, -0.3, 0.0, "k")
        m.box("smooth", c - 1.55, c + 1.55, low + 3.12, low + 3.24, -0.4, 0.0, "k")
        m.box("smooth", c - 0.7, c + 0.7, low - 0.4, low + 0.02, -0.03, 0.3, "k")
    wood = (110, 80, 58)
    leaves(m, way.intersection(box(0, low, 30, 9)), c, 0.7, low, low + 2.6, wood, 0.14, studs=False)
    with paint(m, wood=wood):
        for s in (-1, 1):
            for u in (0.15, 0.95, 1.75):
                m.box("wood", *sorted((c + s * 0.12, c + s * 0.6)), low + u, low + u + 0.65, 0.11, 0.14, "k")
    low = _foot(f, 1.03, 0.59)
    _jambs(m, 1.03, 0.59, low, low + 1.95, (136, 116, 106), 0.3, 0.3)
    for t, half, u0, u1 in GLAZED:
        _parapet(m, t, half, u0, u0 + 0.85, (38, 56, 54))
    _lantern(m, 15.4, 4.4)


GLAZED = [(2.6, 0.5, 2.95, 4.55), (7.1, 0.56, 3.2, 4.95), (10.0, 0.56, 3.32, 4.95)]
ANGEL = {
    "name": "West side of Nazarenas, stone portal",
    "photos": ["Entorno de la Plazoleta Nazarenas, Centro Histórico de Cusco.jpg", "Plazoleta Nazarenas, Centro Histórico de Cusco.jpg", "Plazoleta de las Nazarenas.jpg"],
    "line": ((138.261, 110.130), (126.285, 131.896)),
    "datum": level(((138.261, 110.130), (126.285, 131.896))),
    "eave": 5.82,
    "eaves": eaves((214, 208, 198), (222, 216, 206), 0.6, 0.36),
    "wall": (238, 236, 230),
    "joinery": (52, 78, 78),
    "base": "rubble",
    "high": 0.8,
    "openings": [
        *(("window", t, half * 2, u0, u1, (30, 44, 42), {"panes": (2, 4)}) for t, half, u0, u1 in GLAZED), ("shutter", 6.45, 0.55, 2.1, 2.75, INK),
        ("shutter", 17.2, 1.3, 3.3, 5.15, (58, 62, 70)), ("shutter", 22.9, 1.2, 3.4, 5.15, (58, 62, 70)),
        ("door", 1.03, 1.18, 0, 1.95, (72, 60, 54), {"frame": None}),
        ("door", 16.3, 1.4, 0, 2.35, (88, 66, 50), {"wide": 0.26, "tone": ANDESITE}), ("door", 19.6, 1.2, 0, 2.3, (88, 66, 50), {"wide": 0.24, "tone": ANDESITE}), ("door", 23.8, 1.15, 0, 2.25, (72, 60, 54), {"wide": 0.22, "tone": ANDESITE}),
    ],
    "cuts": [box(9.36, -1.0, 10.84, 2.62)],
    "draw": _angel,
    "flat": [(8.74, 9.4, -0.5, 2.7, (136, 116, 106)), (10.8, 11.46, -0.5, 2.7, (136, 116, 106)), (8.6, 11.6, 2.4, 2.95, (136, 116, 106), 0.2), (9.4, 10.8, -0.5, 2.4, (110, 80, 58))],
}


def _cafe(m, f):
    """The house on the corner of Córdoba del Tucumán: stone doorways, stone at its corner and foot."""
    low = _foot(f, 1.65, 0.55)
    _jambs(m, 1.65, 0.55, low, low + 2.3, (140, 120, 106), 0.1, 0.12, over=0.08)
    low = _foot(f, 9.45, 0.7)
    _jambs(m, 9.45, 0.7, low, low + 2.1, (140, 120, 106), 0.22, 0.12, over=0.08)
    _inside(m, f, 9.45, 1.4, 2.1)
    with paint(m, rubble=(142, 122, 106), smooth=(140, 120, 106)):
        m.box("rubble", 10.55, f.length, f.street(10.5) - 0.4, f.street(f.length) + 0.95, -0.06, 0.0, "k")
        for k in range(3):  # cut stones at the foot of the corner only
            u = f.street(f.length) - 0.4 + 0.47 * k
            m.box("smooth", f.length - (0.7 if k % 2 else 0.6), f.length + 0.04, u, u + 0.455, -0.08, 0.0, "k")
    for t, half, u0 in ((1.75, 0.55, 3.2), (9.55, 0.6, 3.46)):
        _parapet(m, t, half, u0, u0 + 0.85, GREEN)
    _lantern(m, 12.1, 5.0)


CAFE = {
    "name": "West side of Nazarenas, corner of Córdoba del Tucumán",
    "photos": ["Entorno de la Plazoleta Nazarenas, Centro Histórico de Cusco.jpg", "Chachacomo en la Plazoleta Nazarenas, Centro Histórico de Cusco.jpg", "Plazoleta de Nazarenas, Centro Histórico de Cusco.jpg"],
    "line": ((147.769, 95.478), (141.582, 107.933)), "eaves": eaves((186, 176, 160), (150, 138, 122), 0.55, 0.36),  # no eave: one roof with the yellow house round the corner, whose module sets it
    "wall": (238, 229, 208),
    "joinery": GREEN,
    "base": "smooth",
    "high": 0.35,
    "base_tone": (196, 184, 160),
    "openings": [
        ("window", 1.75, 1.1, 3.2, 5.05, GREEN, {"panes": (2, 4)}), ("window", 9.55, 1.2, 3.46, 5.18, GREEN, {"panes": (2, 4)}),
        ("door", 1.65, 1.1, 0, 2.3, GREEN, {"frame": None}), ("open", 9.45, 1.4, 0, 2.1, None, {"frame": None}),
    ],
    "draw": _cafe,
    "flat": [(10.5, 13.9, -0.1, 1.2, (142, 122, 106), 0.08)],
}

# ---------------------------------------------------------------- Hotel Monasterio


def _monastery(m, f):
    """The baroque portal of the old seminary: columns on panelled plinths, a niche with a shell between two coats of arms,
    scrolls at the sides, and a cornice that bends over the niche under a row of pinnacles."""
    c, half, spring, low = DOOR
    hole, niche = arch(c, half, spring, half, low), arch(c, 0.48, 6.25, 0.48, 5.28)
    ring = lambda r0, r1, u, base: arch(c, r1, u, r1, base).difference(arch(c, r0, u, r0, base - 1))
    rect = lambda w, u0, u1: box(c - w, u0, c + w, u1)
    with paint(m, plaster=ANDES_DARK):  # the flat ground, darker, so that the carving stands out from across the street
        m.slab("plaster", rect(2.85, low - 0.6, 5.3).difference(hole), -0.12, 0.3, back=False)
        m.slab("plaster", rect(2.2, 5.28, 7.0).difference(niche), -0.2, 0.0, back=False)
        m.slab("plaster", niche.buffer(0.05), -0.03, 0.0, back=False)
        m.slab("plaster", arch(c, 1.0, 6.95, 0.42, 6.8), -0.24, 0.0, back=False)
    with paint(m, plaster=ANDES):
        m.slab("plaster", ring(half, half + 0.1, spring, low), -0.18, -0.12, back=False)
        m.slab("plaster", ring(half + 0.1, half + 0.3, spring, low), -0.25, -0.12, back=False)
        m.slab("plaster", rect(1.6, 4.73, 5.3).union(rect(1.34, 4.53, 5.3)).union(rect(1.04, 4.35, 5.3)), -0.17, -0.12, back=False)
        for w, u0, d in ((1.72, 4.62, -0.2), (1.46, 4.42, -0.25), (1.16, 4.24, -0.3)):  # mouldings that step down round the console
            m.slab("plaster", rect(w, u0, 5.3).difference(rect(w - 0.13, u0 + 0.11, 6)), d, -0.12, back=False)
        for w, u0, u1, d in ((0.52, 4.6, 4.7, -0.34), (0.72, 4.7, 4.84, -0.46), (0.86, 4.84, 4.96, -0.54), (0.62, 5.16, 5.28, -0.4)):
            m.box("plaster", c - w, c + w, u0, u1, d, 0.0, "k")
        for t in np.linspace(-0.62, 0.62, 9):
            m.box("plaster", c + t - 0.05, c + t + 0.05, 4.71, 4.83, -0.49, -0.46, "k")
        m.slab("plaster", ring(0.48, 0.64, 6.25, 5.28), -0.3, -0.2, back=False)
        for a in np.linspace(0.12, np.pi - 0.12, 9):  # the shell in its head
            m.slab("plaster", LineString([(c, 6.25), (c + 0.44 * np.cos(a), 6.25 + 0.44 * np.sin(a))]).buffer(0.025, 2), -0.08, -0.03, back=False)
        m.slab("plaster", arch(c, 1.16, 6.98, 0.5, 6.98).difference(arch(c, 0.94, 6.98, 0.3, 6.9)), -0.5, 0.0, back=False)
        m.slab("plaster", arch(c, 0.94, 6.9, 0.34, 6.8).difference(arch(c, 0.8, 6.9, 0.22, 6.7)), -0.34, 0.0, back=False)
        for s in (-1, 1):
            side = lambda a, b: sorted((c + s * a, c + s * b))
            m.box("plaster", *side(half - 0.05, half + 0.36), spring - 0.13, spring + 0.05, -0.32, 0.1, "k")
            m.box("plaster", *side(half - 0.04, half + 0.33), low - 0.6, low + 0.45, -0.28, 0.1, "k")
            t = c + s * 2.3
            for w, u0, u1, d in ((0.44, low - 0.7, 0.35, -0.45), (0.36, 0.35, 1.3, -0.41), (0.46, 1.3, 1.45, -0.45)):
                m.box("plaster", t - w, t + w, u0, u1, d, 0.0, "k")
            m.slab("plaster", box(t - 0.27, 0.45, t + 0.27, 1.2).difference(box(t - 0.2, 0.52, t + 0.2, 1.13)), -0.44, -0.41, back=False)
            m.slab("plaster", box(t - 0.12, 0.62, t + 0.12, 1.03), -0.44, -0.41, back=False)
            m.box("plaster", t - 0.42, t + 0.42, 1.45, 4.3, -0.17, 0.0, "k")
            m.turned("plaster", t, -0.14, [(0.3, 1.45), (0.25, 1.55), (0.27, 1.62), (0.28, 1.95), (0.27, 2.3), (0.29, 2.36), (0.23, 2.44), (0.2, 3.72), (0.26, 3.78), (0.21, 3.86), (0.27, 4.1), (0.36, 4.28)], 14)
            for a in np.linspace(-2.7, -0.44, 5):  # the carved drum and the leaves of the capital
                x, d = np.cos(a), np.sin(a)
                for u in (1.74, 1.98, 2.22):
                    m.box("plaster", t + 0.28 * x - 0.045, t + 0.28 * x + 0.045, u - 0.07, u + 0.07, -0.165 + 0.28 * d, -0.11 + 0.28 * d, "k")
                m.box("plaster", t + 0.27 * x - 0.05, t + 0.27 * x + 0.05, 3.9, 4.16, -0.18 + 0.27 * d, -0.1 + 0.27 * d, "k")
            for w, u0, u1, d in ((0.5, 4.28, 4.42, -0.54), (0.36, 4.42, 4.98, -0.44), (0.44, 4.98, 5.1, -0.5), (0.54, 5.1, 5.24, -0.58), (0.64, 5.24, 5.36, -0.66), (0.74, 5.36, 5.52, -0.74), (0.46, 5.52, 5.8, -0.5)):
                m.box("plaster", t - w, t + w, u0, u1, d, 0.0, "k")
            m.slab("plaster", Point(t, 4.7).buffer(0.17, 3), -0.48, -0.44, back=False)
            m.box("plaster", *side(0.72, 1.6), 5.36, 5.48, -0.3, 0.0, "k")
            # Coats of arms, and the scrolls that lean on them from outside.
            q = c + s * 1.5
            shield = Polygon([(q - 0.42, 6.42), (q + 0.42, 6.42), (q + 0.45, 6.0), (q + 0.25, 5.72), (q, 5.62), (q - 0.25, 5.72), (q - 0.45, 6.0)])
            m.slab("plaster", shield.buffer(0.07), -0.25, -0.2, back=False)
            m.slab("plaster", shield.difference(shield.buffer(-0.06)), -0.3, -0.25, back=False)
            for x, u in ((-0.17, 6.2), (0.17, 6.2), (-0.17, 5.92), (0.17, 5.92)):
                m.slab("plaster", box(q + x - 0.11, u - 0.1, q + x + 0.11, u + 0.1), -0.3, -0.25, back=False)
            m.slab("plaster", Polygon([(q - 0.3, 6.48), (q + 0.3, 6.48), (q + 0.36, 6.74), (q + 0.14, 6.62), (q, 6.76), (q - 0.14, 6.62), (q - 0.36, 6.74)]), -0.3, -0.2, back=False)
            for curl in ([(0.9, 5.65), (0.75, 5.8), (0.9, 5.95), (0.78, 6.05)], [(0.78, 6.15), (0.92, 6.3), (0.76, 6.45), (0.9, 6.6)]):
                m.slab("plaster", _curl([(c + s * t_, u) for t_, u in curl]), -0.26, -0.2, back=False)
            m.slab("plaster", Polygon([(c + s * a, u) for a, u in ((2.1, 5.8), (2.95, 5.8), (2.98, 6.1), (2.7, 6.45), (2.45, 6.72), (2.1, 6.8))]), -0.12, 0.0, back=False)
            m.slab("plaster", _curl([(c + s * a, u) for a, u in ((2.1, 6.72), (2.45, 6.66), (2.75, 6.38), (2.95, 6.02), (2.8, 5.84), (2.62, 5.98), (2.72, 6.12))], 0.07), -0.24, 0.0, back=False)
            m.slab("plaster", _curl([(c + s * a, u) for a, u in ((2.2, 5.9), (2.42, 6.0), (2.45, 6.25), (2.28, 6.35), (2.22, 6.2))], 0.06), -0.2, 0.0, back=False)
            m.box("plaster", *side(0.98, 2.2), 6.84, 6.96, -0.34, 0.0, "k")
            m.box("plaster", *side(0.96, 2.32), 6.96, 7.1, -0.5, 0.0, "k")
            shell = Point(c + s * 1.55, 7.1)
            m.slab("plaster", shell.buffer(0.26, 6).intersection(box(0, 7.1, 99, 9)), -0.3, -0.1)
            m.slab("plaster", shell.buffer(0.26, 6).difference(shell.buffer(0.19, 6)).intersection(box(0, 7.1, 99, 9)), -0.34, -0.3, back=False)
            _ball(m, c + s * 1.55, 7.34, -0.2, 0.05, "plaster")
            for a in (0.95, 2.12):
                m.box("plaster", c + s * a - 0.14, c + s * a + 0.14, 7.1 if a > 1 else 7.0, 7.2, -0.38, -0.08, "k")
                _ball(m, c + s * a, 7.2, -0.22, 0.125, "plaster")
        m.box("plaster", c - 0.2, c + 0.2, 7.44, 7.54, -0.42, -0.06, "k")
        _ball(m, c, 7.54, -0.24, 0.12, "plaster")
        m.box("plaster", c - half, c + half, low - 0.6, low, -0.1, 0.3, "k")
    leaves(m, hole, c, half, low, spring + half, (84, 60, 46), 0.2, metal=(120, 88, 48))
    with paint(m, wood=(104, 76, 58)):
        for s in (-1, 1):
            for u in (0.25, 1.05, 1.85):
                m.box("wood", *sorted((c + s * 0.1, c + s * 1.12)), low + u, low + u + 0.05, 0.17, 0.2, "k")
    _lantern(m, 6.2, 5.6)
    iron_rail(m, 17.25, 18.65, 0.95, 2.9, -0.02, 0.2)
    _flag(m, 5.3, 4.2, [RAINBOW])
    _flag(m, 6.0, 4.2, [[PALE]])


def _monastery_end(m, f):
    iron_rail(m, 2.35, 3.45, 0.75, 2.7, -0.02, 0.2)


def _wing(m, f):
    _lantern(m, 1.8, 4.2)


ANDES, ANDES_DARK = (143, 126, 113), (114, 99, 89)
DOOR = (10.3, 1.25, 2.65, 0.1)
SEMINARY = {"wall": (238, 232, 212), "joinery": INK, "base": "rubble", "eaves": eaves((226, 218, 198), (236, 230, 212), 0.75, 0.4)}
SEMINARY_WALL = ((192.321, 98.549), (202.703, 78.790))
MONASTERY = [
    {
        **SEMINARY,
        "name": "Hotel Monasterio, beside the church",
        "photos": ["Iglesia de San Antonio Abad del Cusco.jpg", "Plazoleta de las Nazarenas 2.jpg"],
        "line": ((182.406, 117.422), (188.219, 106.356)),
        "eave": 7.0,
        "high": 1.0,
        "base_tone": (150, 126, 106),
        "draw": _wing,
        "bands": [(0, 12.5, 6.38, 6.46, 0.05, "plaster", None), (0, 12.5, 6.62, 6.72, 0.08, "plaster", None)],
        "openings": [("window", 4.2, 1.15, 4.6, 5.6, INK, {"panes": (2, 1)}), ("grille", 7.0, 1.4, 1.55, 2.95, INK, {"panes": (2, 2)}), ("window", 8.6, 1.0, 3.95, 5.65, INK, {"panes": (2, 3)}), ("window", 10.4, 1.0, 1.6, 2.9, INK, {"panes": (2, 2)})],
    },
    {
        **SEMINARY,
        "name": "Hotel Monasterio, portal",
        "photos": ["Belmond Hotel Monasterio, Cusco.jpg", "Portada del antiguo seminario de San Antonio Abad, Cusco.jpg", "Plazoleta de Nazarenas, Centro Histórico de Cusco.jpg"],
        "line": on(SEMINARY_WALL, 0, 21.12),
        "datum": level(SEMINARY_WALL),
        "eave": 8.35,
        "high": 0.8,
        "base_tone": (150, 130, 114),
        "openings": [
            *(("grille", DOOR[0] + s * 3.3, 0.92, 6.35, 7.3, (30, 52, 44), {"panes": (2, 2)}) for s in (-1, 1)),
            ("window", 4.5, 0.9, 1.6, 2.9, INK, {"panes": (2, 2)}), ("window", 17.95, 1.4, 0.95, 3.1, GREEN, {"panes": (2, 4)}), ("window", 17.1, 0.95, 4.7, 6.35, INK, {"panes": (2, 4)}),
        ],
        "cuts": [arch(DOOR[0], DOOR[1], DOOR[2], DOOR[1], DOOR[3]).buffer(0.06)],
        "draw": _monastery,
        "flat": [
            (7.5, 9.05, -0.4, 5.8, ANDES, 0.2), (11.55, 13.1, -0.4, 5.8, ANDES, 0.2), (9.05, 11.55, 3.6, 5.5, ANDES, 0.2), (9.05, 11.55, 0, 3.6, (92, 66, 50), 0.12),
            (8.0, 12.6, 5.5, 7.1, ANDES, 0.24), (7.4, 13.2, 5.5, 6.5, ANDES, 0.1), (9.82, 10.78, 5.3, 6.6, ANDES_DARK, 0.28), (9.4, 11.2, 7.1, 7.45, ANDES, 0.24),
        ],
    },
    {**SEMINARY, "name": "Hotel Monasterio, end on Calle Palacio", "photos": ["Plazoleta de Nazarenas, Centro Histórico de Cusco.jpg"], "line": on(SEMINARY_WALL, 21.12, 25.9), "datum": level(SEMINARY_WALL), "eave": 8.35, "high": 0.8, "base_tone": (150, 130, 114), "draw": _monastery_end,
     "openings": [("window", 1.95, 0.8, 4.6, 6.4, INK, {"panes": (2, 4)}), ("window", 2.9, 1.1, 0.75, 2.85, GREEN, {"panes": (2, 4)})]},
    {**SEMINARY, "name": "Hotel Monasterio, between church and portal", "photos": ["Plazoleta de las Nazarenas 2.jpg"], "line": ((188.219, 106.356), (192.321, 98.549)), "datum": level(SEMINARY_WALL), "eave": 8.35, "high": 0.9, "base_tone": (150, 128, 110), "openings": []},
]

# ---------------------------------------------------------------- Calle Palacio, Ladrillos, Pumacurco: ochre walls on old stones

OCHRE, BUFF, BUTTER = (238, 207, 150), (228, 198, 156), (238, 225, 188)
RED_WOOD, ROCK = (120, 70, 50), (138, 118, 104)


def _spouts(m, places, u, colour):
    """Short water spouts under a tiled edge, painted like the wall."""
    with paint(m, plaster=colour):
        for t in places:
            m.box("plaster", t - 0.06, t + 0.06, u - 0.07, u + 0.06, -0.34, 0.0, "k")


def _cartagena_a(m, f):
    """Rubble, then Inca stones; a wide open gateway."""
    with paint(m, rubble=(122, 98, 86), inca=(126, 108, 98)):
        m.box("rubble", 0.0, 2.87, f.street(0.0) - 0.8, 2.4, -0.08, 0.0, "k")
        for a, b in ((2.87, 5.78), (7.9, f.length)):
            m.box("inca", a, b, f.street(a) - 0.8, 1.8, -0.07, 0.0, "k")
    with paint(m, smooth=(126, 108, 98)):
        for t, u in ((4.3, 1.45), (4.95, 1.0)):
            _serpent(m, t, u, 0.55, False, -0.07)
    _inside(m, f, 6.84, 2.12, 2.4)
    with paint(m, wood=(74, 50, 38)):  # one leaf stands half open inside
        m.box("wood", 7.2, 7.9, _foot(f, 6.84, 1.06), 2.4, 0.1, 0.16, "k")
    for u in (3.95, 4.38):  # two rows of flat balusters
        _parapet(m, 5.9, 0.66, u, u + 0.43, RED_WOOD, 0.03)


def _cartagena_b(m, f):
    """The stone doorway with a coat of arms over it, and a blank sunk panel."""
    at = 8.1
    c = 12.1 - at
    low = _foot(f, c, 0.8)
    with paint(m, inca=(126, 108, 98), smooth=(142, 122, 108)):
        for a, b in ((0.0, 10.9 - at), (14.05 - at, f.length)):
            m.box("inca", a, b, f.street(b) - 0.3, 1.5, -0.07, 0.0, "k")
        way = box(c - 0.8, low - 0.6, c + 0.8, 2.28)
        m.slab("smooth", box(c - 1.42, low - 0.4, c + 1.42, 2.72).difference(way), -0.12, 0.2, back=False)
        for s in (-1, 1):
            m.box("smooth", *sorted((c + s * 0.9, c + s * 1.32)), low - 0.4, 2.3, -0.2, 0.0, "k")
            m.box("smooth", *sorted((c + s * 0.85, c + s * 1.38)), low - 0.4, low + 0.35, -0.24, 0.0, "k")
        m.box("smooth", c - 1.5, c + 1.5, 2.72, 2.95, -0.28, 0.0, "k")
        m.box("smooth", c - 0.8, c + 0.8, low - 0.4, low + 0.15, -0.05, 0.3, "k")
        q = 12.32 - at
        m.slab("smooth", Polygon([(q - 0.4, 4.05), (q + 0.4, 4.05), (q + 0.42, 3.65), (q + 0.25, 3.38), (q, 3.28), (q - 0.25, 3.38), (q - 0.42, 3.65)]), -0.09, 0.0, back=False)
        for x, u in ((-0.18, 3.85), (0.18, 3.85), (0.0, 3.55)):
            m.slab("smooth", Point(q + x, u).buffer(0.11, 3), -0.13, -0.09, back=False)
        _serpent(m, 8.2 - at, 1.2, 0.5, False, -0.07)
    leaves(m, way.intersection(box(0, low + 0.15, 30, 9)), c, 0.8, low + 0.15, 2.28, RED_WOOD, 0.14)
    with paint(m, plaster=(226, 200, 148)):
        ring = box(8.25 - at, 2.2, 10.45 - at, 2.9)
        m.slab("plaster", ring.buffer(0.07, join_style="mitre").difference(ring), -0.035, 0.0, back=False)
    with paint(m, metal=(60, 56, 52)):
        for k, t in enumerate(np.linspace(8.45, 10.3, 4) - at):  # sockets for flag poles; only the third carries a flag
            m.box("metal", t - 0.04, t + 0.04, 3.52, 3.72, -0.03, 0.0, "k")
            _flag(m, t, 3.62, [[(206, 206, 204)]] if k == 2 else (), 1.7 if k == 2 else 0.5)
    _spouts(m, (2.7, 5.7), 5.6, (230, 206, 152))


CASA = ((121.574, 222.219), (128.731, 208.64))
CART = {"photos": ["Centro histórico de Cusco - Muros coloniales sobre bases incas.jpg", "Calles del Centro Histórico, Cusco 2026 15.jpg", "Calles del Centro Histórico, Cusco 2026 14.jpg"], "datum": level(CASA), "eave": 6.2, "wall": OCHRE, "joinery": RED_WOOD, "base": "rubble", "high": 0.8, "base_tone": (126, 108, 98)}
CARTAGENA = [
    {**CART, "name": "Casa Cartagena, gateway", "line": on(CASA, 0, 8.1), "eaves": eaves((150, 104, 66), (112, 76, 48), 0.95, 0.36), "draw": _cartagena_a, "openings": [
        ("window", 5.9, 1.4, 3.9, 5.7, RED_WOOD, {"panes": (1, 1)}), ("open", 6.84, 2.12, 0, 2.4, None, {"frame": None})],
     "flat": [(0, 2.87, 0, 2.4, (122, 98, 86), 0.09), (2.87, 5.78, 0, 1.8, (126, 108, 98), 0.09)]},
    {**CART, "name": "Casa Cartagena, doorway", "line": on(CASA, 8.1, 15.35), "eaves": eaves((224, 200, 148), None, 0.42, 0.4), "draw": _cartagena_b, "openings": [("window", 2.8, 0.62, 4.0, 5.0, RED_WOOD, {"panes": (2, 2)})],
     "cuts": [box(3.2, -1.2, 4.8, 2.28)], "bands": [(0, 7.25, 5.75, 5.98, 0.1, "plaster", (230, 206, 152)), (0, 7.25, 5.98, 6.12, 0.2, "plaster", (230, 206, 152))],
     "flat": [(0, 2.8, -0.6, 1.5, (126, 108, 98), 0.09), (2.58, 3.2, -0.6, 2.95, (142, 122, 108)), (4.8, 5.42, -0.6, 2.95, (142, 122, 108)), (3.2, 4.8, 2.28, 2.95, (142, 122, 108)), (3.2, 4.8, -0.4, 2.28, RED_WOOD), (3.8, 4.64, 3.3, 4.05, (142, 122, 108))]},
]


DARK_RED = (78, 42, 38)


def _bodega(m, f):
    """A low door under a long wooden beam, with a hatch beside it."""
    low = _foot(f, 7.5, 0.6)
    with paint(m, wood=(84, 50, 44), rubble=ROCK, smooth=ROCK):
        for a, b in ((6.66, 6.9), (8.1, 8.28)):
            m.box("smooth", a, b, low - 0.4, low + 1.8, -0.1, 0.12, "k")
        m.box("wood", 6.1, 8.22, low + 1.8, low + 1.96, -0.07, 0.1, "k")
        m.box("rubble", 0.0, 6.9, f.street(6.0) - 0.5, f.street(3.0) + 1.75, -0.08, 0.0, "k")
    _lining(m, 7.5, 0.6, low, low + 1.8, DARK_RED, 0.2)
    _spouts(m, (1.0, 4.0, 7.0, 10.0, 13.0), 4.35, BUTTER)


RIDGE = 5.0 + 5 * 0.42  # the roof rises five metres at the usual pitch; the gable follows it


def _end_gable(m, f):
    """The end of the house towards Ladrillos is a gable, its tiles on cream corbels."""
    w = f.length
    with paint(m, plaster=BUTTER):
        m.slab("plaster", Polygon([(0, f.top - 0.02), (w, f.top - 0.02), (w / 2, RIDGE)]), 0.0, 0.2, back=False)
    for t0, back in ((-0.2, 0.0), (w + 0.42, 0.0)):
        _verge(m, t0, f.top - 0.42 * abs(t0 if t0 < 0 else t0 - w), w / 2, RIDGE, 0.4, (back, 5.2), ((246, 212, 142), (150, 96, 74), (238, 218, 166)), 0.42, 0.08)


SHED, LANE = ((106.558, 250.707), (113.607, 237.333)), ((136.306, 267.48), (106.558, 250.707))
CORBEL = [(0, 15.1, 4.5, 4.72, 0.1, "plaster", (232, 214, 166)), (0, 15.1, 4.72, 4.92, 0.2, "plaster", (232, 214, 166))]
BODEGA = [
    {"name": "Corner of Ladrillos, low door", "photos": ["Portón en el Centro Histórico, Cusco 2026 05.jpg", "Centro histórico de Cusco - Esquinas con sabor antiguo.jpg"], "line": SHED, "datum": level(SHED), "eave": 5.0, "eaves": eaves((246, 212, 142), None, 0.42, 0.42),
     "wall": BUTTER, "joinery": DARK_RED, "base": "smooth", "high": 1.35, "base_tone": ROCK, "bands": CORBEL, "draw": _bodega, "openings": [
         ("door", 7.5, 1.2, 0, 1.8, DARK_RED, {"frame": None}), ("shutter", 8.85, 0.55, 1.5, 1.88, (96, 88, 86), {"from": "street"})]},
    {"name": "Corner of Ladrillos, gable", "photos": ["Centro histórico de Cusco - Esquinas con sabor antiguo.jpg", "Calles del Centro Histórico, Cusco 2026 16.jpg"], "line": on(LANE, 24.152, 34.152), "datum": level(SHED), "eave": 5.0, "eaves": None,
     "wall": BUTTER, "joinery": DARK_RED, "base": "rubble", "high": 1.6, "base_tone": ROCK, "draw": _end_gable, "openings": [],
     "flat": [(a, 10 - a, u, u + 0.42, BUTTER, 0.02) for a, u in ((0.5, 5.0), (1.5, 5.42), (2.5, 5.84), (3.5, 6.26), (4.5, 6.68))]},
]


def _pots(m, places):
    """Clay pots with geraniums, on the ground or hung on the wall: (t, u, d, size)."""
    with paint(m, plaster=(176, 96, 66), wood=(66, 104, 54)):
        for t, u, d, k in places:
            m.turned("plaster", t, d, [(0.07 * k, u), (0.11 * k, u + 0.2 * k), (0.09 * k, u + 0.2 * k)], 7)
            m.turned("wood", t, d, [(0.05 * k, u + 0.2 * k), (0.17 * k, u + 0.28 * k), (0.13 * k, u + 0.42 * k), (0.01, u + 0.5 * k)], 6)


def _peralta(m, f):
    """Two doors and caged windows over a high rubble foot; the great stone doorway stands a step above the street."""
    c, low = 5.95, 0.5
    wood = (112, 76, 50)
    with paint(m, smooth=ROCK):
        m.slab("smooth", box(4.3, f.street(6) - 0.4, 7.6, 3.2).difference(box(c - 0.78, low, c + 0.78, 3.3)), -0.1, 0.25, back=False)
        for s in (-1, 1):
            for k in range(6):
                m.box("smooth", *sorted((c + s * 0.8, c + s * (1.25 + 0.3 * ((k + (s > 0)) % 2)))), 0.45 + k * 0.46, 0.9 + k * 0.46, -0.13, 0.0, "k")
            m.box("smooth", *sorted((c + s * 0.6, c + s * 1.0)), 2.95, 3.2, -0.16, 0.25, "k")  # corbels
        m.box("smooth", c - 1.55, c + 1.55, 3.2, 4.02, -0.14, 0.25, "k")
        m.box("smooth", c - 1.75, c + 1.75, 4.02, 4.2, -0.28, 0.0, "k")
        m.box("smooth", c - 1.0, c + 1.0, f.street(6) - 0.4, 0.28, -0.42, 0.3, "k")
        m.box("smooth", c - 0.8, c + 0.8, 0.28, low, -0.12, 0.3, "k")
    leaves(m, box(c - 0.78, low, c, 3.2), c - 0.39, 0.39, low, 3.2, wood, 0.16)
    with paint(m, wood=(24, 20, 18)):
        m.quad("wood", [[c - 0.7, low, 0.5], [c + 0.78, low, 0.5], [c + 0.78, 3.2, 0.5], [c - 0.7, 3.2, 0.5]], [0, 0, -1], [[0, 0], [1, 0], [1, 3], [0, 3]])
        m.quad("wood", [[c + 0.78, low, 0.2], [c + 0.78, low, 0.5], [c + 0.78, 3.2, 0.5], [c + 0.78, 3.2, 0.2]], [-1, 0, 0], [[0, 0], [1, 0], [1, 3], [0, 3]])
        m.quad("wood", [[c, low + 0.01, 0.1], [c + 0.78, low + 0.01, 0.1], [c + 0.78, low + 0.01, 0.5], [c - 0.7, low + 0.01, 0.5]], [0, 1, 0], [[0, 0], [1, 0], [1, 1], [0, 1]])
        m.quad("wood", [[c, 3.2, 0.2], [c + 0.78, 3.2, 0.2], [c + 0.78, 3.2, 0.5], [c - 0.7, 3.2, 0.5]], [0, -1, 0], [[0, 0], [1, 0], [1, 1], [0, 1]])
    low = _foot(f, 11.4, 0.62)
    _jambs(m, 11.4, 0.62, low, low + 2.75, ROCK, 0.26, 0.32)
    with paint(m, smooth=(128, 92, 78)):
        m.box("smooth", 10.78, 12.02, low - 0.4, low + 0.35, -0.04, 0.2, "k")
    for t, half, u0, u1 in ((2.3, 0.62, 4.2, 5.9), (5.5, 0.55, 4.5, 5.9)):
        _cage(m, t, half, u0, u1, 0.3)
    with paint(m, smooth=ROCK):  # the corner is built of cut stones
        for k in range(6):
            u = f.street(f.length) - 0.2 + 0.44 * k
            m.box("smooth", f.length - (0.9 if k % 2 else 0.55), f.length + 0.05, u, u + 0.425, -0.09, 0.0, "k")
    _planter(m, 4.0, f.street(4.0))
    for t, u in ((10.15, 3.5), (12.9, 3.5), (3.7, 3.6)):
        _lantern(m, t, u)
    _pots(m, [(10.9, 3.35, -0.14, 0.9), (11.9, 3.35, -0.14, 0.9), (12.6, 4.5, -0.14, 0.9), (8.0, 4.35, -0.5, 0.9), (8.9, 4.35, -0.5, 0.9),
              (1.8, 4.2, -0.42, 0.9), (2.3, 4.2, -0.42, 0.9), (2.8, 4.2, -0.42, 0.9), (5.1, 4.5, -0.42, 0.9), (5.9, 4.5, -0.42, 0.9)])


def _planter(m, t, u):
    """A small cypress in a tall grey pot."""
    with paint(m, plaster=(98, 96, 94), wood=(44, 78, 40)):
        m.turned("plaster", t, -0.24, [(0.12, u), (0.18, u + 0.5), (0.15, u + 0.5)], 10)
        m.turned("wood", t, -0.24, [(0.06, u + 0.5), (0.16, u + 0.72), (0.12, u + 1.05), (0.01, u + 1.45)], 8)


def _peralta_left(m, f):
    _cage(m, 6.8, 0.5, 4.2, 5.9, 0.3)
    with paint(m, metal=(30, 30, 32)):
        for t in np.linspace(6.35, 7.25, 8):
            m.box("metal", t - 0.012, t + 0.012, 1.6, 3.7, -0.02, 0.0, "bu")
    _lantern(m, 9.2, 3.7)
    _pots(m, [(t, 4.2, -0.42, 0.9) for t in (6.4, 6.8, 7.2)])


def _peralta_side(m, f):
    _lantern(m, 6.7, 3.4)
    _pots(m, [(0.7, 3.0, -0.14, 0.9), (2.2, 3.0, -0.14, 0.9), (3.1, 3.8, -0.2, 0.9), (3.7, 3.8, -0.2, 0.9), (4.6, 2.75, -0.14, 0.9), (5.6, 2.75, -0.14, 0.9), (7.8, 2.7, -0.14, 0.9)])
    with paint(m, smooth=ROCK, plaster=(228, 204, 158)):
        for k in range(6):
            u = f.street(0.0) - 0.2 + 0.44 * k
            m.box("smooth", -0.05, 0.55 if k % 2 else 0.9, u, u + 0.425, -0.09, 0.0, "k")
        m.box("plaster", 1.0, 1.8, 3.95, 5.2, 0.05, 0.1, "k")  # a walled-up window
    iron_rail(m, 2.85, 3.95, 3.8, 4.7, -0.14, 0.12)
    with paint(m, metal=(30, 32, 34)):
        for t in (2.85, 3.95):
            for u in (3.86, 4.7):
                m.box("metal", t - 0.012, t + 0.012, u - 0.02, u + 0.02, -0.14, 0.0)


HIGH, LEFT, LONG = ((96.536, 270.626), (102.473, 257.866)), ((90.5, 283.5), (96.536, 270.626)), ((102.473, 257.866), (145.609, 277.704))
PERA = {
    "photos": ["Centro histórico de Cusco - Esquinas con sabor antiguo.jpg", "Calles del Centro Histórico, Cusco 2026 01.jpg", "Centro histórico de Cusco - La vida cotidiana en Pumacurco.jpg", "Calles del Centro Histórico, Cusco 2026 16.jpg", "Centro histórico de Cusco - Perspectiva de adoquines y fachadas tradicionales.jpg"],
    "datum": level(HIGH), "eave": 6.8, "eaves": eaves((176, 118, 70), (104, 70, 46), 0.9, 0.36), "wall": BUFF, "joinery": (92, 62, 44), "base": "rubble", "high": 2.1, "base_tone": (122, 109, 99),
}
PERALTA = [
    {**PERA, "name": "Pumacurco, ochre house, left part", "line": on(LEFT, 4.1, 14.22), "high": 1.5, "draw": _peralta_left, "openings": [
        ("window", 6.8, 0.9, 4.25, 5.85, (92, 62, 44), {"panes": (2, 3)}), ("window", 6.8, 0.95, 1.6, 3.7, INK, {"panes": (2, 3)}), ("window", 2.7, 0.8, 1.7, 3.35, INK, {"panes": (2, 3)})]},
    {**PERA, "name": "Pumacurco, ochre house on the corner", "line": HIGH, "draw": _peralta, "cuts": [box(5.12, 0.4, 6.78, 3.25)], "openings": [
        ("grille", 9.1, 0.75, 1.95, 3.45, (92, 62, 44), {"panes": (2, 2)}), ("grille", 2.9, 0.7, 2.15, 3.5, (92, 62, 44), {"panes": (2, 2)}), ("window", 2.3, 1.1, 4.25, 5.85, (92, 62, 44), {"panes": (2, 3)}), ("window", 5.5, 1.0, 4.55, 5.85, (92, 62, 44), {"panes": (2, 3)}),
        ("french", 8.6, 1.0, 4.25, 6.1, (92, 62, 44), {"panes": (2, 4), "reach": 0.4}), ("window", 11.4, 1.24, 0.35, 2.75, (92, 62, 44), {"panes": (1, 1), "from": "street"})],
     "flat": [(4.4, 5.17, -0.2, 4.2, ROCK, 0.14), (6.73, 7.5, -0.2, 4.2, ROCK, 0.14), (5.17, 6.73, 3.2, 4.2, ROCK, 0.14), (5.17, 5.95, 0.4, 3.2, (112, 76, 50)), (5.95, 6.73, 0.4, 3.2, (24, 20, 18))]},
    {**PERA, "name": "Ladrillos, long side of the ochre house", "line": on(LONG, 0, 30), "high": 2.15, "draw": _peralta_side, "cuts": [box(1.0, 3.95, 1.8, 5.2)], "openings": [
        ("window", 3.4, 1.0, 3.8, 5.15, (92, 62, 44), {"panes": (2, 3)}), ("window", 3.8, 0.7, 2.4, 3.0, INK, {"panes": (2, 1)}), ("window", 9.0, 0.9, 3.8, 5.35, (92, 62, 44), {"panes": (2, 3)}), ("window", 16.0, 0.9, 3.8, 5.35, (92, 62, 44), {"panes": (2, 3)}), ("window", 11.1, 0.7, 1.95, 2.5, INK, {"panes": (2, 1)})]},
]

FRONTS = [MUSEUM, GABLE, *SIDES, *PALACE, *OPPOSITES, HOUSE, NEXT, SOUTH, *WESTS, CAFE, ANGEL, *MONASTERY, *CARTAGENA, *BODEGA, *PERALTA]
