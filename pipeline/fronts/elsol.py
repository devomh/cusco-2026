"""Avenida El Sol and Calle Almagro: Palacio de Justicia, the registry opposite, banks, schools and houses down from the plaza.

Positions come from fitting the cameras of several photographs together against the mapped ends of the walls. Heights are
level along each building, counted from one point of the street in front of it ("datum").
"""
from contextlib import contextmanager

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from arcade import arch, linear
from ground import Local

from . import parts

WHITE, TRIM = (212, 213, 209), (248, 247, 242)
IRON, STEEL = (34, 34, 38), (70, 64, 66)
SANDSTONE, FRIEZE, QUOIN = (124, 98, 87), (106, 84, 75), (130, 113, 101)
MAROON = (88, 32, 34)
TERRACE, RUBBLE = (134, 114, 104), (106, 94, 86)
BASES = {"rubble": (134, 120, 104), "plaster": (226, 220, 206), "smooth": (138, 122, 111), "stone": (126, 112, 102), "wood": (170, 165, 160), "metal": (235, 235, 235)}


@contextmanager
def painted(m, **colours):
    before = m.tint
    m.tint = {**before, **{k: linear(*c) / linear(*BASES[k]) for k, c in colours.items()}}
    yield
    m.tint = before


def along(p, q, a, b):
    """The part of the wall from p to q that lies between a and b metres."""
    p, q = np.array(p), np.array(q)
    way = (q - p) / np.hypot(*(q - p))
    return tuple(p + way * a), tuple(p + way * b)


def reveals(m, f, front, colour):
    """Stone sides for the doorways of a masonry ground floor, which would otherwise show plaster."""
    with painted(m, smooth=colour):
        for kind, t, wide, u0, u1, *more in front["openings"]:
            look = more[1] if len(more) > 1 else {}
            if u0 > 1.6 or kind == "grille":
                continue
            foot = 0.0 if look.get("from", "ref" if kind in ("window", "shutter") else "street") == "ref" else max(f.street(t - wide / 2), f.street(t + wide / 2))
            shape = arch(t, wide / 2, foot + u1 - look["arched"], look["arched"], foot + u0) if look.get("arched") else box(t - wide / 2, foot + u0, t + wide / 2, foot + u1)
            m.slab("smooth", shape.buffer(0.015, join_style="mitre").difference(shape.buffer(-0.02, join_style="mitre")), -0.065, 0.235, back=False)


def boards(m, spots, top, tall, colour, reach=0.09):
    """Blank wooden boards where the shops have their signs, all at one level: (middle, width)."""
    with painted(m, wood=colour):
        for t, wide in spots:
            m.box("wood", t - wide / 2, t + wide / 2, top - tall, top, -reach, 0.1, "k")


def wide_eaves(reach, pitch, boards, beams=(58, 42, 34), gap=0.8):
    return {"reach": reach, "pitch": pitch, "boards": boards, "beams": beams, "gap": gap}


def deep_eaves(m, t0, t1, top, soffit, over=1.2, left=True, right=True, rate=0.2, gap=0.95):
    """Eaves above or below the roof that city.py draws. left, right: the edge runs on round a corner there."""
    low = top - rate * over
    t0, t1 = t0 - 0.04 * left, t1 + 0.04 * right  # few corners are quite square
    a, b = t0 - over * left, t1 + over * right
    with painted(m, plaster=soffit, wood=(58, 42, 34)):
        m.quad("plaster", [[a, low - 0.03, -over], [b, low - 0.03, -over], [t1, top - 0.03, 0], [t0, top - 0.03, 0]], [0, -1, -0.4], [[a, 0], [b, 0], [t1, over], [t0, over]])
        for t in np.arange(t0 + 0.3, t1, gap):
            for side in (-0.08, 0.08):
                m.quad("wood", [[t + side, low - 0.16, -over + 0.05], [t + side, top - 0.17, 0], [t + side, top - 0.03, 0], [t + side, low - 0.03, -over + 0.05]], [np.sign(side), 0, 0], [[0, 0], [1, 0], [1, 0.1], [0, 0.1]])
            m.quad("wood", [[t - 0.08, low - 0.16, -over + 0.05], [t + 0.08, low - 0.16, -over + 0.05], [t + 0.08, top - 0.17, 0], [t - 0.08, top - 0.17, 0]], [0, -1, -0.4], [[0, 0], [0, 0.1], [1, 0.1], [1, 0]])
        m.box("wood", a, b, low - 0.07, low + 0.03, -over - 0.03, -over, "lr")
    count = round((b - a) / 0.3)
    x = np.append((np.arange(count)[:, None] + [0.0, 0.3, 0.7]).ravel() / count, 1.0)
    bump = np.append(np.tile([-0.02, 0.07, 0.07], count), -0.02) + 0.02
    n, k = len(x), np.arange(len(x) - 1)
    v = np.concatenate([np.column_stack([a + x * (b - a), low + bump, np.full(n, -over - 0.06)]), np.column_stack([t0 + x * (t1 - t0), top + bump, np.zeros(n)])])
    uv = np.concatenate([np.c_[x * (b - a), np.zeros(n)], np.c_[x * (b - a), np.full(n, 1.2)]])
    m.add("tile", v, np.tile([0, 0.92, -0.39], (2 * n, 1)), uv, np.concatenate([np.c_[k, k + 1, k + 1 + n], np.c_[k, k + 1 + n, k + n]]), np.array([0.33, 0.165, 0.105]))


def moulding(m, t0, t1, layers, material="plaster"):
    """A cornice or sill: layers of (bottom, top, reach)."""
    for u0, u1, reach in layers:
        m.box(material, t0 - reach * 0.5, t1 + reach * 0.5, u0, u1, -reach, 0.0, "k")


def curl(c, u, r, start, end, wide):
    """Part of a ring, in degrees: scrolls and broken pediments."""
    a = np.radians(np.linspace(start, end, max(4, int(abs(end - start) / 22))))
    outer = np.column_stack([c + r * np.cos(a), u + r * np.sin(a)])
    inner = np.column_stack([c + (r - wide) * np.cos(a), u + (r - wide) * np.sin(a)])
    return Polygon([*outer, *inner[::-1]])


def bow(c, half, spring, base, sides=8):
    """A round arch of few corners, for small things that repeat."""
    a = np.linspace(0, np.pi, sides + 1)
    return Polygon([(c + half, base), *np.column_stack([c + half * np.cos(a), spring + half * np.sin(a)]), (c - half, base)])


def fan(m, c, u, r, ribs=7, d=-0.05):
    """A shell of ribs over a window."""
    m.slab("plaster", bow(c, r, u, u).difference(bow(c, r * 0.88, u, u)), d - 0.05, 0.0, back=False)
    for a in np.linspace(0.12, np.pi - 0.12, ribs):
        way, side = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        m.slab("plaster", Polygon([np.array([c, u]) + way * r * p + side * r * q for p, q in ((0.18, 0.02), (0.88, 0.1), (0.88, -0.1), (0.18, -0.02))]), d, 0.0, back=False)


def scalloped(m, t, side, u0, u1, material="plaster", size=0.3):
    """The wavy edge beside carved windows and doors."""
    u = np.linspace(u0, u1, 4 * max(2, round((u1 - u0) / size)) + 1)
    bulge = np.resize([0.02, 0.34, 0.5, 0.34], len(u)) * size
    m.slab(material, Polygon([(t, u0), *np.column_stack([t + side * bulge, u]), (t, u1)]), -0.08, 0.0, back=False)


def quoins(m, t0, t1, u0, u1, side):
    """Corner stones, long and short; side: the one away from the corner."""
    t0, t1 = t0 - 0.085 * (side == "right"), t1 + 0.085 * (side == "left")  # meets the stones of the other wall
    for k, u in enumerate(np.arange(u0, u1 - 0.2, 0.42)):
        more = 0.13 * (k % 2)
        m.box("smooth", t0 - more * (side == "left"), t1 + more * (side == "right"), u + 0.01, min(u + 0.41, u1), -0.085, 0.0, "k")


def cage(m, c, wide, u0, u1, reach=0.3, crest=True):
    """An iron window cage standing out from the wall, with a shield and scrolls on top."""
    h = wide / 2
    with painted(m, metal=IRON, plaster=TRIM):
        m.box("plaster", c - h - 0.12, c + h + 0.12, u0 - 0.14, u0, -reach - 0.06, 0.0, "k")
        for t in np.linspace(c - h, c + h, max(5, round(wide / 0.21))):
            m.box("metal", t - 0.011, t + 0.011, u0, u1, -reach - 0.011, -reach + 0.011, "buk")
        for t in (c - h, c + h):
            for d in (-reach * 0.5, -0.02):
                m.box("metal", t - 0.011, t + 0.011, u0, u1, d - 0.011, d + 0.011, "bu")
        for u in (u0 + 0.05, u0 + (u1 - u0) * 0.36, u0 + (u1 - u0) * 0.68, u1 - 0.2, u1):
            thick = 0.03 if u == u1 else 0.012
            m.box("metal", c - h, c + h, u - thick, u + thick, -reach - 0.014, -reach + 0.014, "lrk")
            for t in (c - h, c + h):
                m.box("metal", t - 0.013, t + 0.013, u - thick, u + thick, -reach, 0.0, "fk")
        if crest:
            w = min(0.33, h * 0.42)
            m.slab("metal", Polygon([(c - w, u1 + 0.5), (c - w * 0.35, u1 + 0.44), (c, u1 + 0.5), (c + w * 0.35, u1 + 0.44), (c + w, u1 + 0.5), (c + w * 0.72, u1 + 0.28), (c + w * 0.8, u1 + 0.1), (c, u1 + 0.02), (c - w * 0.8, u1 + 0.1), (c - w * 0.72, u1 + 0.28)]), -reach - 0.02, -reach + 0.01)
            m.box("metal", c - 0.012, c + 0.012, u1 + 0.45, u1 + 0.75, -reach - 0.012, -reach + 0.012)
            for side in (-1, 1):
                m.slab("metal", curl(c + side * h * 0.68, u1 + 0.13, 0.15, 0, 270, 0.03) if side > 0 else curl(c + side * h * 0.68, u1 + 0.13, 0.15, -90, 180, 0.03), -reach - 0.01, -reach + 0.01)
                m.box("metal", c + side * h - 0.012, c + side * h + 0.012, u1, u1 + 0.24, -reach - 0.012, -reach + 0.012)


def frame(m, c, half, u0, u1, wide=0.2):
    """A plaster frame with ears around a window."""
    hole = box(c - half, u0, c + half, u1)
    m.slab("plaster", box(c - half - wide, u0 - wide, c + half + wide, u1 + wide).difference(hole), -0.07, 0.02, back=False)
    m.box("plaster", c - half - wide - 0.08, c + half + wide + 0.08, u1 + wide, u1 + wide + 0.09, -0.12, 0.0, "k")


# ---------------------------------------------------------------- Palacio de Justicia

PALACE = (107.9, -284.4, 0.5)  # its heights count from half a metre above the street before the middle door
LONG, EAVES = 69.2, 13.2  # length of the main front; height of the pavilions' eaves, where its last storey begins
HIGH, MIDDLE = 15.75, 16.7  # eaves of the wings of the main front, and of its middle
CENTRE = LONG / 2
ORNATE, PAIRS, PLAIN = (5.2, 12.45, 19.75), (8.9, 16.2), (1.72, 23.32, 27.0)
LOGGIA = [4.35 + k * 1.33 for k in range(13)]
CAGED = (*PLAIN[:2], *ORNATE, *PAIRS)
MID = (CENTRE - 6.92, CENTRE + 6.92)  # the middle of the front, between its corner stones
DOORS = (CENTRE - 4.05, CENTRE, CENTRE + 4.05)
SMALL_ONES = (CENTRE - 4.1, CENTRE, CENTRE + 4.1)
both = lambda spots: [*spots, *(LONG - t for t in reversed(spots))]


def _tall(m, c, u=0.0):
    """One of the carved bays: columns, shell and broken pediment around a window, and a smaller window over it."""
    moulding(m, c - 1.22, c + 1.22, [(5.62 + u, 5.78 + u, 0.24), (5.78 + u, 5.95 + u, 0.36)])
    for s in (-1, 1):
        m.box("plaster", c + s * 1.0 - 0.13, c + s * 1.0 + 0.13, 5.2 + u, 5.62 + u, -0.22, 0.0, "k")
        m.turned("plaster", c + s * 0.98, -0.17, [(0.17, 5.95 + u), (0.13, 6.1 + u), (0.115, 7.85 + u), (0.17, 7.95 + u), (0.2, 8.2 + u)], 6)
        m.box("plaster", c + s * 0.98 - 0.25, c + s * 0.98 + 0.25, 8.2 + u, 8.55 + u, -0.36, 0.0, "k")
        m.box("plaster", c + s * 0.98 - 0.32, c + s * 0.98 + 0.32, 8.55 + u, 8.66 + u, -0.42, 0.0, "k")
        scalloped(m, c + s * 1.16, s, 6.0 + u, 8.1 + u)
        m.slab("plaster", curl(c + s * 0.6, 8.6 + u, 0.62, 0 if s > 0 else 180, 100 if s > 0 else 80, 0.17), -0.32, 0.0, back=False)
        m.box("plaster", c + s * 1.0 - 0.13, c + s * 1.0 + 0.13, 8.66 + u, 9.45 + u, -0.16, 0.0, "k")
    fan(m, c, 7.98 + u, 0.58)
    m.slab("plaster", arch(c, 0.24, 8.9 + u, 0.24, 8.75 + u).difference(arch(c, 0.12, 8.9 + u, 0.12, 8.75 + u)), -0.12, 0.0, back=False)
    ring = box(c - 0.74, 5.95 + u, c + 0.74, 7.98 + u).difference(box(c - 0.6, 5.95 + u, c + 0.6, 7.85 + u))
    m.slab("plaster", ring, -0.06, 0.02, back=False)
    _small(m, c, u)


def _small(m, c, u=0.0):
    """The carved little window on top of such a bay."""
    for s in (-1, 1):
        m.box("plaster", c + s * 0.7 - 0.11, c + s * 0.7 + 0.11, 9.6 + u, 11.3 + u, -0.12, 0.0, "k")
        scalloped(m, c + s * 0.83, s, 9.75 + u, 11.2 + u, size=0.24)
        m.slab("plaster", Polygon([(c + s * 1.0, 11.55 + u), (c + s * 0.25, 11.86 + u), (c + s * 0.25, 11.97 + u), (c + s * 1.02, 11.66 + u)]), -0.24, 0.0, back=False)
    m.slab("plaster", box(c - 0.6, 9.6 + u, c + 0.6, 11.35 + u).difference(box(c - 0.46, 9.75 + u, c + 0.46, 11.2 + u)), -0.06, 0.02, back=False)
    moulding(m, c - 0.95, c + 0.95, [(9.42 + u, 9.6 + u, 0.2), (11.32 + u, 11.55 + u, 0.24)])


def _columned(m, centres, half, spring, foot, wide=0.09):
    """Hoods and little columns of a row of arched windows."""
    for c in centres:
        m.slab("plaster", bow(c, half + wide, spring, spring, 6).difference(bow(c, half * 0.96, spring, spring, 6)), -0.09, 0.02, back=False)
    gap = centres[1] - centres[0]
    for t in [centres[0] - gap / 2, *(c + gap / 2 for c in centres)]:
        m.turned("plaster", t, -0.03, [(0.1, foot), (0.065, foot + 0.12), (0.12, spring)], 5)
    m.box("plaster", centres[0] - gap / 2 - 0.2, centres[-1] + gap / 2 + 0.2, foot - 0.13, foot, -0.16, 0.0, "k")


def _entrance(m, f):
    """The stone porch: three doorways between columns, a broken pediment window over them, and the steps."""
    c, floor, beam = CENTRE, 1.3, 4.65
    with painted(m, smooth=SANDSTONE, wood=(38, 34, 34), metal=IRON):
        holes = unary_union([box(t - 1.0, -3, t + 1.0, 4.4) for t in DOORS])
        with painted(m, smooth=(102, 80, 71)):  # the wall behind the columns, always in their shade
            m.slab("smooth", box(c - 7.0, -1.5, c + 7.0, 5.5).difference(holes), -0.08, 1.02, back=False)
        for t in DOORS:
            for n in range(11):  # steps, climbing into the doorway: there is no room for the broad stair before the front
                m.box("smooth", t - 1.0, t + 1.0, -1.5, floor - 0.16 * (10 - n), -0.42 + n * 0.125, 1.0 if n == 10 else -0.28 + n * 0.125, "blrk")
            m.box("wood", t - 1.0, t + 1.0, floor, 4.4, 0.98, 1.0, "k")
            for k in np.linspace(-0.9, 0.9, 9):
                m.box("metal", t + k - 0.015, t + k + 0.015, floor, 3.7, 0.86, 0.89, "bu")
            for u in (floor + 0.1, floor + 1.1, 3.7):
                m.box("metal", t - 1.0, t + 1.0, u - 0.03, u + 0.03, 0.85, 0.9, "lr")
            for s in (-1, 1):  # carved jambs
                for u in np.arange(floor + 0.2, 4.2, 0.42):
                    m.box("smooth", t + s * 1.17 - 0.1, t + s * 1.17 + 0.1, u, u + 0.3, -0.13, 0.0, "k")
            for k in np.arange(t - 0.9, t + 0.95, 0.3):
                m.box("smooth", k - 0.1, k + 0.1, 4.45, 4.62, -0.14, 0.0, "k")
        for step, (u, d) in enumerate(((-0.34, 0.44), (-0.18, 0.3))):
            m.box("smooth", c - 7.2 + step * 0.1, c + 7.2 - step * 0.1, -1.5, u, -d, 0.0, "bk")
        m.tint["smooth"] = linear(141, 114, 101) / linear(*BASES["smooth"])
        for side in (-1, 1):
            for t in (1.62, 2.42, 5.72, 6.55):
                t = c + side * t
                m.box("smooth", t - 0.31, t + 0.31, -1.5, floor + 0.85, -0.4, 0.0, "bk")
                m.box("smooth", t - 0.35, t + 0.35, floor + 0.85, floor + 1.0, -0.44, 0.0, "k")
                m.turned("smooth", t, -0.2, [(0.24, floor + 1.0), (0.19, floor + 1.15), (0.19, floor + 1.7), (0.21, floor + 1.74), (0.165, floor + 1.8), (0.15, 4.2), (0.24, 4.42), (0.27, beam)], 10)
            scalloped(m, c + side * 6.98, side, floor + 0.9, 4.5, "smooth", 0.55)
            for a, b in ((1.25, 2.8), (5.35, 6.95)):  # the entablature steps forward over each pair of columns
                a, b = sorted((c + side * a, c + side * b))
                moulding(m, a, b, [(beam, 4.82, 0.46), (5.2, 5.34, 0.5), (5.34, 5.5, 0.62)], "smooth")
                with painted(m, smooth=FRIEZE):
                    m.box("smooth", a, b, 4.82, 5.2, -0.38, 0.0, "k")
                m.box("smooth", a + 0.1, b - 0.1, 5.5, 6.12, -0.3, 0.0, "k")
            for t in (5.72, 6.55, 1.95):
                t = c + side * t
                m.turned("smooth", t, -0.16, [(0.17, 6.12), (0.19, 6.24), (0.09, 6.32), (0.15, 6.5), (0.05, 6.66), (0.07, 6.74), (0.01, 6.86)], 7)
        moulding(m, c - 7.0, c + 7.0, [(beam, 4.82, 0.18), (5.2, 5.34, 0.26), (5.34, 5.5, 0.4)], "smooth")
        with painted(m, smooth=FRIEZE):
            m.box("smooth", c - 7.0, c + 7.0, 4.82, 5.2, -0.1, 0.0, "k")
        m.box("smooth", c - 6.9, c + 6.9, 5.5, 6.0, -0.14, 0.0, "k")
        for s in (-1, 1):
            m.slab("smooth", Polygon([(c + s * 2.9, 5.5), (c + s * 0.6, 6.0), (c + s * 0.6, 6.14), (c + s * 2.9, 5.66)]), -0.5, 0.0, back=False)
        # the window over the middle door
        m.slab("smooth", box(c - 1.25, 6.0, c + 1.25, 8.15).difference(box(c - 0.62, 6.35, c + 0.62, 7.85)), -0.12, 0.05, back=False)
        for s in (-1, 1):
            m.box("smooth", c + s * 0.95 - 0.16, c + s * 0.95 + 0.16, 6.0, 8.15, -0.28, 0.0, "k")
            scalloped(m, c + s * 1.24, s, 6.2, 7.9, "smooth", 0.42)
            m.slab("smooth", curl(c + s * 0.95, 8.35, 0.62, 0 if s > 0 else 180, 115 if s > 0 else 65, 0.2), -0.42, 0.0, back=False)
            m.turned("smooth", c + s * 0.95, -0.2, [(0.11, 8.95), (0.05, 9.08), (0.1, 9.22), (0.01, 9.45)], 6)
        moulding(m, c - 1.2, c + 1.2, [(8.12, 8.24, 0.34), (8.24, 8.38, 0.42)], "smooth")
        m.slab("smooth", arch(c, 0.32, 8.38, 0.26, 8.38), -0.24, 0.0, back=False)


def _terrace(m, t0, t1, top=1.45, spots=()):
    """The sandstone wall of the forecourt, drawn against the palace because the real one stands out in the street."""
    with painted(m, smooth=TERRACE):
        m.box("smooth", t0, t1, -3.2, top - 0.16, -0.32, 0.0, "bk")
        m.box("smooth", t0, t1, top - 0.16, top, -0.4, 0.0, "k")
        for t in spots:
            m.box("smooth", t - 0.24, t + 0.24, top, top + 0.62, -0.42, 0.0, "bk")
            m.box("smooth", t - 0.29, t + 0.29, top + 0.62, top + 0.7, -0.44, 0.0, "k")
            m.turned("smooth", t, -0.2, [(0.25, top + 0.7), (0.25, top + 0.84), (0.19, top + 0.97), (0.07, top + 1.05), (0.05, top + 1.2), (0.09, top + 1.3), (0.01, top + 1.42)], 8)


def _storey(m, t0, t1):
    """The front of the last storey, over the eaves shared with the pavilions."""
    holes = [arch(t, 0.45, 14.55, 0.45, 13.5) for t in both(LOGGIA)] + [box(t - 0.5, 13.5, t + 0.5, 14.9) for t in both(PLAIN)] + [box(t - 0.5, 14.0, t + 0.5, 14.75) for t in SMALL_ONES]
    with painted(m, plaster=WHITE):
        wall = box(t0, EAVES, t1, HIGH)
        if t0 < CENTRE < t1:
            wall = wall.union(box(MID[0], HIGH - 0.5, MID[1], MIDDLE))
        m.slab("plaster", wall.difference(unary_union(holes)), 0.0, 0.22, back=False)


def _roofs(m):
    """The main block's other walls above the pavilions, its roof, and the higher roof over the middle."""
    deep, rate, over, drop = 15.8, 0.42, 1.2, 0.24
    half, (a, b) = deep / 2, MID
    with painted(m, plaster=WHITE):
        for t, way in ((0, -1), (LONG, 1)):
            m.quad("plaster", [[t, EAVES - 1, 0], [t, EAVES - 1, deep], [t, HIGH, deep], [t, HIGH, 0]], [way, 0, 0], [[0, 0], [deep, 0], [deep, 3], [0, 3]])
        m.quad("plaster", [[0, EAVES - 3, deep], [LONG, EAVES - 3, deep], [LONG, HIGH, deep], [0, HIGH, deep]], [0, 0, 1], [[0, 0], [LONG, 0], [LONG, 5], [0, 5]])
        for t, way in ((a, -1), (b, 1)):
            for d0, d1, u0, u1 in ((0, half, 0, rate * half), (half, deep, rate * half, 0)):
                m.quad("plaster", [[t, HIGH - 0.1 + u0, d0], [t, HIGH - 0.1 + u1, d1], [t, MIDDLE + u1, d1], [t, MIDDLE + u0, d0]], [way, 0, 0], [[d0, 0], [d1, 0], [d1, 1], [d0, 1]])
        for t0, t1, top in ((0, a, HIGH), (b, LONG, HIGH), (a, b, MIDDLE)):
            deep_eaves(m, t0, t1, top, WHITE, over, left=t0 != b, right=t1 != a)
    street = m.frame
    for t, d, way in ((0, deep, -street.back), (LONG, 0, street.back)):  # round the two ends, over the pavilions
        m.frame = Local(*(street.origin + street.along * t + street.back * d), np.arctan2(way[1], way[0]))
        deep_eaves(m, 0, deep, HIGH, WHITE, over)
    m.frame = street
    low, ridge = HIGH - drop, HIGH + rate * half
    p, q, r, s = ([t, low, d] for t, d in ((-over, -over), (LONG + over, -over), (LONG + over, deep + over), (-over, deep + over)))
    e, g = [half, ridge, half], [LONG - half, ridge, half]
    m.quad("roof", [p, q, g, e], [0, 0.92, -0.39], [[-over, 0], [LONG, 0], [LONG - half, 9.2], [half, 9.2]])
    m.quad("roof", [r, s, e, g], [0, 0.92, 0.39], [[LONG, 0], [0, 0], [half, 9.2], [LONG - half, 9.2]])
    m.add("roof", [s, p, e], np.tile([-0.39, 0.92, 0], (3, 1)), [[deep, 0], [0, 0], [half, 9.2]], [[0, 1, 2]])
    m.add("roof", [q, r, g], np.tile([0.39, 0.92, 0], (3, 1)), [[0, 0], [deep, 0], [half, 9.2]], [[0, 1, 2]])
    low, ridge = MIDDLE - drop, MIDDLE + rate * half
    m.quad("roof", [[a - over, low, -over], [b + over, low, -over], [b + over, ridge, half], [a - over, ridge, half]], [0, 0.92, -0.39], [[0, 0], [15, 0], [15, 9.2], [0, 9.2]])
    m.quad("roof", [[b + over, low, deep + over], [a - over, low, deep + over], [a - over, ridge, half], [b + over, ridge, half]], [0, 0.92, 0.39], [[0, 0], [15, 0], [15, 9.2], [0, 9.2]])


def _middle(m, f):
    c = CENTRE
    _storey(m, *MID)
    _roofs(m)
    with painted(m, plaster=TRIM, smooth=QUOIN):
        for t in (c - 4.1, c + 4.1):
            _columned(m, [t - 0.68, t + 0.68], 0.55, 11.0, 9.73)
        for t in (c - 3.95, c + 3.95):
            frame(m, t, 0.7, 6.2, 7.85)
        m.box("plaster", c - 0.85, c + 0.85, 9.6, 9.73, -0.13, 0.0, "k")
        # cornice on brackets, three little carved windows and pinnacles
        moulding(m, c - 6.6, c + 6.6, [(12.42, 12.66, 0.24), (12.66, 12.86, 0.36), (13.0, 13.3, 0.5)])
        for t in (-6.2, -5.4, -2.3, -1.5, 1.5, 2.3, 5.4, 6.2):
            m.box("plaster", c + t - 0.14, c + t + 0.14, 12.05, 12.66, -0.3, 0.0, "k")
        for s in (-1, 1):
            m.slab("plaster", Polygon([(c + s * 2.9, 13.3), (c + s * 0.7, 13.85), (c + s * 0.7, 13.98), (c + s * 2.9, 13.44)]), -0.46, 0.0, back=False)
            for t, u in ((6.1, 14.5), (2.1, 13.9)):
                m.box("plaster", c + s * t - 0.28, c + s * t + 0.28, 13.3, u, -0.3, 0.0, "k")
                m.turned("plaster", c + s * t, -0.15, [(0.2, u), (0.07, u + 0.2), (0.12, u + 0.35), (0.01, u + 0.65)], 6)
        for t in SMALL_ONES:
            for s in (-1, 1):
                m.box("plaster", t + s * 0.72 - 0.16, t + s * 0.72 + 0.16, 13.7, 15.05, -0.16, 0.0, "k")
                m.box("plaster", t + s * 0.72 - 0.24, t + s * 0.72 + 0.24, 15.05, 15.25, -0.26, 0.0, "k")
                m.slab("plaster", curl(t + s * 0.5, 15.25, 0.45, 0 if s > 0 else 180, 100 if s > 0 else 80, 0.15), -0.24, 0.0, back=False)
            m.slab("plaster", box(t - 0.42, 14.95, t + 0.42, 15.6).difference(box(t - 0.25, 15.1, t + 0.25, 15.42)), -0.14, 0.0, back=False)
            m.box("plaster", t - 0.5, t + 0.5, 15.6, 15.72, -0.2, 0.0, "k")
        for t0, t1, side in ((c - 6.6, c - 5.95, "right"), (c + 5.95, c + 6.6, "left")):
            quoins(m, t0, t1, 5.55, 12.05, side)
    _entrance(m, f)


def _wings(m, t0, t1):
    """One of the two long parts beside the middle, drawn in the coordinates of the whole front."""
    m.frame = Local(*(m.frame.origin - m.frame.along * t0), np.arctan2(m.frame.along[1], m.frame.along[0]))
    here = lambda spots: [t for t in both(spots) if t0 < t < t1]
    _storey(m, t0, t1)
    with painted(m, plaster=TRIM):
        for t in here(ORNATE):
            _tall(m, t)
        for t in here(PAIRS):
            _columned(m, [t - 0.63, t + 0.63], 0.5, 10.95, 9.73)
        _columned(m, here(LOGGIA), 0.45, 14.55, 13.5, 0.07)
        for t in here((*PAIRS, *PLAIN[:2])):
            frame(m, t, 0.62, 6.05, 7.85)
        for t in here(PLAIN):
            m.box("plaster", t - 0.75, t + 0.75, 9.6, 9.73, -0.13, 0.0, "k")
        for t in np.arange(t0 + 0.2, t1, 0.55):  # teeth under the great cornice
            m.box("plaster", t - 0.12, t + 0.12, 12.5, 12.64, -0.2, 0.0, "kb")
    for t in here(CAGED):
        cage(m, t, 1.85 if t in both(ORNATE) else 1.72, 2.35, 4.4)
    _terrace(m, t0, t1, 1.45, here((3.45, 7.05, 10.65, 14.35, 18.0, 21.55, 25.2)))


def _north_wing(m, f):
    _wings(m, 0.0, MID[0])


def _south_wing(m, f):
    _wings(m, MID[1], LONG)


def _main(name, t0, t1, draw):
    """The main front in three parts."""
    glass, c, dark = {"panes": (3, 3), "frame": None}, CENTRE, (30, 26, 26)
    small = {"panes": (2, 2)}
    openings = [
        *((t, 1.3, 2.35, 4.35, {"panes": (3, 2)}) for t in both(CAGED)),
        *((t, 1.24, 6.05, 7.85, glass) for t in both((*PAIRS, *ORNATE, *PLAIN))),
        *((t, 1.24, 9.73, 11.5, glass) for t in [*both(PLAIN), c]),
        *((t, 0.92, 9.75, 11.2, {"panes": (2, 3)}) for t in both(ORNATE)),
        *((t + s * 0.63, 1.0, 9.73, 11.45, {**small, "arched": True}) for t in both(PAIRS) for s in (-1, 1)),
        *((t + s * 0.68, 1.1, 9.73, 11.55, {**small, "arched": True}) for t in (c - 4.1, c + 4.1) for s in (-1, 1)),
        *((t, 1.4, 6.2, 7.85, glass) for t in (c - 3.95, c + 3.95)),
        (c, 1.24, 6.35, 7.85, glass),
        *((t, 0.9, 13.5, 15.0, {"panes": (2, 1), "arched": True}) for t in both(LOGGIA)),
        *((t, 1.0, 13.5, 14.9, {"panes": (3, 3)}) for t in both(PLAIN)),
        *((t, 1.0, 14.0, 14.75, {"panes": (3, 2)}) for t in SMALL_ONES),
    ]
    bands = [(0, LONG, 12.3, 12.5, 0.1, "plaster", TRIM), (0, LONG, 12.64, 12.9, 0.24, "plaster", TRIM), (0, LONG, 13.1, 13.32, 0.3, "plaster", TRIM), *((t, t + 0.65, 5.5, 12.1, 0.06, "smooth", QUOIN) for t in (c - 6.6, c + 5.95))]
    flat = [
        (0, LONG, EAVES, HIGH, WHITE, 0.03), (*MID, HIGH, MIDDLE, WHITE, 0.03), (0, LONG, 12.84, 13.3, TRIM, 0.3),
        (0, LONG, HIGH - 0.28, HIGH - 0.02, (92, 66, 48), 0.3), (4, LONG - 4, HIGH, HIGH + 3.3, (158, 112, 90), -4.0), (*MID, MIDDLE, MIDDLE + 3.0, (158, 112, 90), -3.5),
        (0, MID[0], -3, 1.45, TERRACE, 0.4), (MID[1], LONG, -3, 1.45, TERRACE, 0.4),
        (*MID, -1.5, 5.5, SANDSTONE, 0.3), (*MID, 5.5, 6.05, SANDSTONE, 0.14), *((t - 1, t + 1, 1.3, 4.4, dark, 0.34) for t in DOORS),
        (c - 1.25, c - 0.62, 6, 8.5, SANDSTONE), (c + 0.62, c + 1.25, 6, 8.5, SANDSTONE), (c - 1.25, c + 1.25, 7.9, 8.6, SANDSTONE),
        *((t - 0.95, t + 0.95, 2.35, 4.45, (74, 72, 74)) for t in both(CAGED)),
    ]
    share = lambda items: [(max(a, t0) - t0, min(b, t1) - t0, u0, u1, *more) for a, b, u0, u1, *more in items if min(b, t1) - max(a, t0) > 0.01]
    front = {
        "name": f"Palacio de Justicia, {name}",
        "photos": ["Fachada del palacio de justicia de Cusco.jpg", "Fachada del Palacio de Justicia Cusco 02.jpg", "Palacio de justicia cusco 09 de octubre del 2026 17.jpg", "Palaco de Justico (Kusko).jpg"],
        "line": along((86.3, -257.4), (130.4, -310.7), t0, t1), "datum": PALACE, "eave": EAVES, "eaves": None, "wall": WHITE, "joinery": STEEL, "high": 0,
        "openings": [("window", t - t0, w, u0, u1, STEEL, look) for t, w, u0, u1, look in openings if t0 < t < t1] + [("grille", t - t0, 1.1, 3.1, 4.35, STEEL, small) for t in both((26.6,)) if t0 < t < t1],
        "bands": share(bands), "flat": share(flat), "draw": draw,
    }
    if draw is _middle_here:
        front |= {"cuts": [box(t - t0 - 1.06, -4, t - t0 + 1.06, 4.46) for t in DOORS]}
    return front


def _middle_here(m, f):
    m.frame = Local(*(m.frame.origin - m.frame.along * MID[0]), np.arctan2(m.frame.along[1], m.frame.along[0]))
    _middle(m, f)


def _arched(m, c, half=1.62):
    """An arched window with wedge stones in a square frame."""
    u0, u1 = 5.25, 8.75
    hole = arch(c, 0.75, 7.1, 0.75, 5.8)
    m.slab("plaster", box(c - half, u0, c + half, u1).difference(hole), -0.07, 0.03, back=False)
    rim = box(c - half, u0, c + half, u1)
    m.slab("plaster", rim.difference(rim.buffer(-0.16, join_style="mitre")), -0.15, -0.07, back=False)
    m.slab("plaster", arch(c, 0.92, 7.1, 0.92, 5.6).difference(hole), -0.14, -0.07, back=False)
    for a in np.linspace(12, 168, 9):  # wedge stones round the arch
        m.slab("plaster", curl(c, 7.1, 1.42, a - 7, a + 7, 0.42), -0.13, -0.07, back=False)
    for s in (-1, 1):
        for u in np.arange(5.55, 6.95, 0.36):
            m.box("plaster", c + s * 1.18 - 0.2, c + s * 1.18 + 0.2, u, u + 0.28, -0.13, -0.07, "k")
        m.slab("plaster", curl(c + s * 1.15, u1 + 0.1, 0.55, 0 if s > 0 else 180, 125 if s > 0 else 55, 0.15), -0.3, 0.0, back=False)
    moulding(m, c - half, c + half, [(u1 - 0.02, u1 + 0.1, 0.24)])
    moulding(m, c - half, c + half, [(u0 - 0.12, u0 + 0.05, 0.22)])


WING = {"datum": PALACE, "eave": EAVES, "eaves": wide_eaves(1.2, 0.2, WHITE, gap=0.95), "wall": WHITE, "joinery": STEEL}


def _pavilion(m, f):
    """Three arches over a carved window over a caged one, between corner stones."""
    c = f.length / 2
    with painted(m, plaster=TRIM, smooth=QUOIN):
        _columned(m, [c - 1.6, c, c + 1.6], 0.65, 10.75, 9.75, 0.12)
        _arched(m, c)
        for t0, t1, side in ((0, 0.7, "right"), (f.length - 0.7, f.length, "left")):
            quoins(m, t0, t1, -2.4, 12.3, side)
        for t in np.arange(0.2, f.length, 0.3):
            m.box("plaster", t - 0.06, t + 0.06, 12.42, 12.54, -0.18, 0.0, "kb")
    cage(m, c, 2.1, 2.0, 4.2, 0.34)


def _corner(name, p, q):
    length = float(np.hypot(q[0] - p[0], q[1] - p[1]))
    c, arched = length / 2, {"arched": True, "panes": (3, 4)}
    return {
        "name": f"Palacio de Justicia, {name} pavilion",
        "photos": ["Palacio de justicia cusco 09 de octubre del 2026 17.jpg", "Avenida El Sol, Cusco.jpg", "Fachada del palacio de justicia de Cusco.jpg"],
        "line": (p, q), **WING, "base": "smooth", "high": 0.6, "base_tone": TERRACE,
        "openings": [("window", c, 1.5, 2.0, 4.1, STEEL, {"panes": (3, 4)}), ("window", c, 1.5, 5.8, 7.85, STEEL, arched), *(("window", c + s * 1.6, 1.3, 9.75, 11.4, STEEL, arched) for s in (-1, 0, 1))],
        "bands": [(0, length, 12.25, 12.42, 0.12, "plaster", TRIM), (0, length, 12.54, 12.72, 0.24, "plaster", TRIM), *((t, t + 0.7, -2.4, 12.3, 0.06, "smooth", QUOIN) for t in (0, length - 0.7))],
        "draw": _pavilion,
        "flat": [(c - 1.62, c - 0.8, 5.25, 8.85, TRIM), (c + 0.8, c + 1.62, 5.25, 8.85, TRIM), (c - 1.05, c + 1.05, 2.0, 4.2, (74, 72, 74))],
    }


def _side(m, f):
    """The flank of the north pavilion: an arched and a carved window between plain ones."""
    with painted(m, plaster=TRIM, smooth=QUOIN):
        _arched(m, 5.55, 1.45)
        _small(m, 5.55, -0.15)
        for t in (2.2, 8.75):
            frame(m, t, 0.65, 5.9, 7.7)
            m.box("plaster", t - 0.8, t + 0.8, 9.5, 9.63, -0.13, 0.0, "k")
        quoins(m, 0, 0.7, -2.4, 12.3, "right")
        quoins(m, f.length - 0.7, f.length, -2.4, 12.3, "left")
    for t in (2.2, 5.55, 8.75):
        cage(m, t, 1.8, 2.15, 4.3)


def _return(m, f):
    """The short walls where the pavilions stand forward."""
    c, left = _return.at[round(f.length, 1)]
    with painted(m, plaster=TRIM, smooth=QUOIN):
        frame(m, c, 0.5, 5.9, 7.7, 0.16)
        m.box("plaster", c - 0.6, c + 0.6, 9.5, 9.62, -0.12, 0.0, "k")
        quoins(m, *((0, 0.6) if left else (f.length - 0.6, f.length)), -2.4, 12.3, "right" if left else "left")
    cage(m, c, 1.3, 2.1, 4.2)


_return.at = {3.1: (1.9, True), 2.5: (0.98, False)}


def _short(name, p, q):
    length = float(np.hypot(q[0] - p[0], q[1] - p[1]))
    c, left = _return.at[round(length, 1)]
    win = {"panes": (3, 4)}
    return {
        "name": f"Palacio de Justicia, {name} return", "photos": ["Fachada del palacio de justicia de Cusco.jpg", "Palaco de Justico (Kusko).jpg"],
        "line": (p, q), **WING, "base": "smooth", "high": 0.6, "base_tone": TERRACE,
        "openings": [("window", c, 1.0, u0, u1, STEEL, win) for u0, u1 in ((2.1, 4.1), (5.9, 7.7), (9.62, 11.4))],
        "bands": [(0, length, 12.3, 12.7, 0.2, "plaster", TRIM), (0 if left else length - 0.6, 0.6 if left else length, -2.4, 12.3, 0.06, "smooth", QUOIN)],
        "draw": _return,
        "flat": [],
    }


def _flank():
    win = {"panes": (3, 4)}
    return {
        "name": "Palacio de Justicia, north flank", "photos": ["Avenida El Sol, Cusco.jpg", "Qhaswa Raymi 2025, Carnavales Cusco 363.jpg"],
        "line": ((85.8, -244.3), (77.2, -251.3)), **WING, "base": "smooth", "high": 0.6, "base_tone": TERRACE,
        "openings": [*(("window", t, 1.3, 2.15, 4.2, STEEL, win) for t in (2.2, 5.55, 8.75)), *(("window", t, 1.3, 5.9, 7.7, STEEL, win) for t in (2.2, 8.75)), *(("window", t, 1.3, 9.63, 11.4, STEEL, win) for t in (2.2, 8.75)), ("window", 5.55, 1.5, 5.8, 7.85, STEEL, {**win, "arched": True}), ("window", 5.55, 0.92, 9.6, 11.05, STEEL, {"panes": (3, 3)})],
        "bands": [(0, 11.1, 12.25, 12.42, 0.12, "plaster", TRIM), (0, 11.1, 12.54, 12.72, 0.24, "plaster", TRIM), *((t, t + 0.7, -2.4, 12.3, 0.06, "smooth", QUOIN) for t in (0, 10.4))],
        "draw": _side,
        "flat": [(t - 0.9, t + 0.9, 2.15, 4.3, (74, 72, 74)) for t in (2.2, 5.55, 8.75)],
    }


# ---------------------------------------------------------------- the bank on the corner of Mut'uchaka

CREAM, GREY, BROWN = (238, 232, 212), (122, 110, 106), (76, 44, 32)
GATE = 6.94
PIERS = ((0.0, 1.1), (3.0, 4.15), (9.75, 10.95), (13.1, 14.25), (18.4, 19.54))
BALCONIES = (2.05, 12.05, 16.4)
BANK_TOP = 8.8


def _loggia(m, c, half, floor, top, reach=0.72):
    """A small wooden balcony with its own tiled roof."""
    a, b = c - half, c + half
    with painted(m, wood=BROWN):
        for k, inset in enumerate((0.0, 0.1, 0.22)):
            m.box("wood", a - 0.1 + inset, b + 0.1 - inset, floor - 0.12 * (k + 1), floor - 0.12 * k, -reach - 0.1 + inset, 0.0, "k")
        for t in (a + 0.35, b - 0.35):
            m.box("wood", t - 0.07, t + 0.07, floor - 0.55, floor - 0.36, -reach * 0.7, 0.0, "k")
        front = [(t, -reach + 0.05) for t in (a + 0.05, b - 0.05)] + [(t, -0.05) for t in (a + 0.05, b - 0.05)]
        for t, d in front:
            m.box("wood", t - 0.06, t + 0.06, floor, floor + 0.95, d - 0.06, d + 0.06, "b")
            m.turned("wood", t, d, [(0.06, floor + 0.95), (0.045, floor + 1.1), (0.045, top - 0.5), (0.09, top - 0.36)], 6)
        for u0, u1 in ((floor, floor + 0.36), (floor + 0.7, floor + 0.95), (top - 0.36, top)):
            m.box("wood", a, b, u0, u1, -reach, -reach + 0.08)
            for t in (a, b - 0.08):
                m.box("wood", t, t + 0.08, u0, u1, -reach + 0.08, 0.0, "k")
            for t in np.linspace(a, b, 4)[:-1]:  # raised panels
                w = (b - a) / 3
                m.box("wood", t + 0.09, t + w - 0.09, u0 + 0.07, u1 - 0.07, -reach - 0.03, -reach, "k")
        for t in np.linspace(a + 0.2, b - 0.2, 8):
            m.box("wood", t - 0.025, t + 0.025, floor + 0.36, floor + 0.7, -reach + 0.02, -reach + 0.07, "bu")
        m.quad("wood", [[a - 0.25, top - 0.03, -reach - 0.3], [b + 0.25, top - 0.03, -reach - 0.3], [b + 0.25, top + 0.3, 0], [a - 0.25, top + 0.3, 0]], [0, -1, -0.3], [[0, 0], [2, 0], [2, 1], [0, 1]])
        m.quad("roof", [[a - 0.25, top + 0.02, -reach - 0.3], [b + 0.25, top + 0.02, -reach - 0.3], [b + 0.25, top + 0.36, 0], [a - 0.25, top + 0.36, 0]], [0, 0.95, -0.3], [[0, 0], [2.5, 0], [2.5, 1], [0, 1]])
        m.box("wood", a - 0.25, b + 0.25, top - 0.04, top + 0.03, -reach - 0.31, -reach - 0.27)
    m.tint = {**m.tint, "tile": np.array([0.33, 0.165, 0.105])}
    for t in np.arange(a - 0.2, b + 0.25, 0.2):
        m.turned("tile", t, -reach - 0.3, [(0.07, top - 0.02), (0.07, top + 0.06), (0.0, top + 0.07)], 5)


def _pier(m, t0, t1):
    """A plaster pilaster on a base of carved grey stone."""
    m.box("plaster", t0, t1, 2.6, BANK_TOP - 0.5, -0.1, 0.0, "bk")
    moulding(m, t0, t1, [(BANK_TOP - 0.55, BANK_TOP - 0.42, 0.16), (BANK_TOP - 0.42, BANK_TOP - 0.28, 0.24)])
    m.box("smooth", t0 - 0.02, t1 + 0.02, 0.95, 2.5, -0.18, 0.0, "bk")
    m.box("smooth", t0 - 0.07, t1 + 0.07, 2.5, 2.64, -0.25, 0.0, "k")
    m.box("smooth", t0 - 0.05, t1 + 0.05, 0.78, 0.95, -0.24, 0.0, "k")
    m.box("smooth", t0 - 0.1, t1 + 0.1, -1.6, 0.78, -0.3, 0.0, "bk")
    face = box(t0 + 0.1, 1.05, t1 - 0.1, 2.4)
    for k in np.arange(-1.3, 1.6, 0.27):  # slanting carved bands
        line = LineString([(t0 + k, 1.0), (t0 + k + 1.35, 2.45)]).buffer(0.045, cap_style="flat").intersection(face)
        m.slab("smooth", line, -0.215, -0.18, back=False)


CORNICE = ((0.0, 0.16, 0.14), (0.18, 0.12, 0.28), (0.34, 0.1, 0.46), (0.45, 0.07, 0.56))  # height over 9.45, thickness, reach


def _parapet(m, length, gable=None, left=0, right=0):
    """Cornice and parapet; gable: middle and half width of the curved part; left, right: 1 where they turn a corner."""
    level = 9.45
    wall, rise = box(0, BANK_TOP, length, 10.55), []
    if gable:
        c, half = gable
        a = np.linspace(np.pi, 0, 19)
        rise = np.column_stack([c + half * np.cos(a), 1.35 * np.sin(a)])
        wall = wall.union(arch(c, half + 0.15, 10.55, 1.25, BANK_TOP))
    path = lambda u, reach: LineString([(-reach * left, u), *(p + [0, u] for p in rise), (length + reach * right, u)])
    m.slab("plaster", wall, 0.0, 0.35)
    for shift, wide, reach in CORNICE:
        m.slab("plaster", path(level + shift, reach).buffer(wide / 2 + 0.03, cap_style="flat", join_style="mitre", mitre_limit=1.5), -reach, 0.0, back=False)
    m.slab("plaster", path(10.5, 0.16).buffer(0.09, cap_style="flat", join_style="mitre", mitre_limit=1.5), -0.16, 0.42)
    for t0, t1 in PIERS if gable else ((0.0, 1.1), (6.1, 7.2)):  # the cornice steps forward over the pilasters
        for shift, wide, reach in CORNICE:
            m.box("plaster", t0 - 0.08 - (reach if left and t0 == 0 else 0), t1 + 0.08 + (reach if right and t1 > 19 else 0), level + shift - wide / 2 - 0.03, level + shift + wide / 2 + 0.03, -reach - 0.09, 0.0, "k")
    if gable:  # low blocks end the parapet
        for t0, t1, high in ((0.0, 0.95, 10.95), (18.4, 19.54, 11.15)):
            m.box("plaster", t0, t1 + 0.02, 10.5, high, -0.06, 1.1, "b")
            m.box("plaster", t0 - 0.1, t1 + 0.12, high, high + 0.09, -0.16, 1.2)
            m.box("plaster", t0 - 0.18, t1 + 0.2, high + 0.09, high + 0.2, -0.24, 1.28)


def _iron(m, c, half, u0, u1):
    """A flat window grille with curls at the corners."""
    parts.iron_rail(m, c - half, c + half, u0, u1, -0.14, gap=0.16)
    with painted(m, metal=IRON):
        for u in np.linspace(u0, u1, 6)[1:-1]:
            m.box("metal", c - half, c + half, u - 0.01, u + 0.01, -0.15, -0.13, "lr")
        for s in (-1, 1):
            m.box("metal", c + s * half - 0.02, c + s * half + 0.02, u0, u1, -0.16, 0.0, "k")
        for t in np.arange(c - half + 0.2, c + half - 0.1, 0.3):
            m.slab("metal", curl(t, u1 + 0.1, 0.11, 0, 290, 0.025), -0.15, -0.13)


def _bank(m, f):
    c = GATE
    with painted(m, plaster=CREAM, smooth=GREY):
        _parapet(m, f.length, (c, 2.75), right=1)
        for t0, t1 in PIERS:
            _pier(m, t0, t1)
        # doorway
        hole = arch(c, 1.38, 3.85, 0.68, -2)
        body = box(c - 2.3, -1.6, c + 2.3, 4.9).union(arch(c, 2.3, 4.9, 0.4, 4.5))
        m.slab("smooth", body.difference(hole), -0.18, 0.3, back=False)
        m.slab("smooth", arch(c, 1.62, 3.85, 0.92, -1.6).difference(hole), -0.24, -0.18, back=False)
        for s in (-1, 1):
            t = c + s * 2.0
            m.box("smooth", t - 0.33, t + 0.33, 1.0, 4.95, -0.3, 0.0, "bk")
            m.box("smooth", t - 0.4, t + 0.4, -1.6, 1.0, -0.38, 0.0, "bk")
            m.box("smooth", t - 0.4, t + 0.4, 3.75, 3.92, -0.38, 0.0, "k")
            m.box("smooth", t - 0.4, t + 0.4, 4.5, 4.62, -0.36, 0.0, "k")
        for shift, reach in ((4.92, 0.36), (5.08, 0.46), (5.22, 0.58)):
            a = np.linspace(np.pi, 0, 13)
            path = LineString([(c - 2.6, shift), (c - 1.9, shift), *np.column_stack([c + 1.7 * np.cos(a), shift + 0.02 + 0.38 * np.sin(a)]), (c + 1.9, shift), (c + 2.6, shift)])
            m.slab("smooth", path.buffer(0.09, cap_style="flat"), -reach, 0.0, back=False)
        with painted(m, wood=(92, 52, 36)):
            foot = f.street(c)
            m.slab("wood", hole.intersection(box(c - 2, foot - 0.2, c + 2, 5)), 0.2, 0.28, back=False)
            m.box("wood", c - 1.38, c + 1.38, 3.42, 3.56, 0.12, 0.2, "k")
            for s in (-1, 1):
                for k in range(3):
                    for u in np.arange(foot + 0.2, 3.1, 0.62):
                        t = c + s * (0.25 + k * 0.44)
                        m.box("wood", t - 0.18, t + 0.18, u, u + 0.52, 0.16, 0.2, "k")
            m.box("wood", c - 0.03, c + 0.03, foot, 3.42, 0.14, 0.2, "k")
        # plaster scrolls round the window over the door
        fan(m, c, 8.15, 0.5, 9)
        for s in (-1, 1):
            for t, u, r, a0, a1 in ((1.75, 6.35, 0.62, -100, 150), (1.62, 6.35, 0.3, -180, 90), (1.45, 7.5, 0.5, -60, 130), (0.85, 8.0, 0.36, 30, 230), (1.15, 5.75, 0.24, -200, 60), (2.05, 7.15, 0.3, -90, 100)):
                m.slab("plaster", curl(c + s * t, u, r, *((a0, a1) if s > 0 else (180 - a1, 180 - a0)), 0.1), -0.06, 0.0, back=False)
            rim = LineString([(c + s * p, u) for p, u in ((2.35, 5.7), (2.45, 6.8), (2.1, 7.7), (1.5, 8.15), (1.1, 8.55), (0.6, 8.95), (0, 9.1))])
            m.slab("plaster", rim.buffer(0.035), -0.03, 0.0, back=False)
            m.slab("plaster", curl(c + s * 0.45, 5.78, 0.3, 20, 160, 0.09), -0.05, 0.0, back=False)
    for t in BALCONIES:
        _loggia(m, t, 1.0, 5.6, 8.05)
    t, foot = BALCONIES[1], max(f.street(BALCONIES[1] - 0.8), f.street(BALCONIES[1] + 0.8)) + 0.1
    with painted(m, wood=(112, 66, 44)):  # glazed leaf under a wide lintel board
        m.box("glass", t - 0.5, t + 0.5, foot + 0.45, 2.2, 0.16, 0.18, "k")
        for u in np.linspace(foot + 0.45, 2.2, 6):
            m.box("wood", t - 0.52, t + 0.52, u - 0.025, u + 0.025, 0.13, 0.17, "k")
        for k in (-0.5, 0.0, 0.5):
            m.box("wood", t + k - 0.03, t + k + 0.03, foot + 0.42, 2.22, 0.13, 0.17, "k")
        m.box("wood", t - 0.77, t + 0.77, 2.36, 2.5, 0.08, 0.2, "k")
    for t in (BALCONIES[0], BALCONIES[2]):
        _iron(m, t, 1.1, 0.95, 3.65)


def _bank_side(m, f):
    with painted(m, plaster=CREAM, smooth=GREY):
        _parapet(m, f.length, left=1)
        _pier(m, 0.0, 1.1)
        _pier(m, 6.1, 7.2)
    _loggia(m, 3.75, 1.0, 5.6, 8.05)
    _iron(m, 3.75, 1.1, 0.95, 3.65)


GLAZED = {"panes": (4, 5), "frame": "wood", "wide": 0.08}
BANK_LINE = ((48.1, -222.5), (61.2, -237.0))
BANK = {"datum": (54.2, -230.1, 0.0), "eave": BANK_TOP, "eaves": None}
BANK_PHOTOS = ["Avenida El Sol, Cusco.jpg", "Casona de la avenida el Sol, Cusco.jpg"]


def _bank_front():
    c = GATE
    return {
        "name": "Bank on the corner of Mut'uchaka", "photos": BANK_PHOTOS, "line": BANK_LINE,
        **BANK, "wall": CREAM, "joinery": BROWN, "base": "smooth", "high": 0.7, "base_tone": GREY,
        "openings": [
            *(("window", t, 1.6, 1.05, 3.5, BROWN, GLAZED) for t in (BALCONIES[0], BALCONIES[2])),
            *(("window", t, 1.15, 5.65, 7.75, BROWN, GLAZED) for t in BALCONIES),
            ("window", c, 1.5, 6.2, 7.45, BROWN, {"panes": (4, 4), "frame": "wood", "wide": 0.06}),
            ("door", BALCONIES[1], 1.55, 0.1, 3.45, (92, 52, 36), {"frame": None}),
        ],
        "cuts": [arch(c, 1.45, 3.85, 0.75, -2)],
        "draw": _bank,
        "flat": [
            (0, 19.84, BANK_TOP - 0.42, 10.6, CREAM, 0.3), (c - 2.2, c + 2.2, 10.6, 11.4, CREAM, 0.3), (0, 19.88, 9.4, 9.9, (222, 214, 192), 0.34), (18.4, 19.84, 10.6, 11.35, CREAM, 0.3),
            (c - 2.4, c + 2.4, -1, 5.5, GREY, 0.2), (c - 1.38, c + 1.38, -1, 4.3, (100, 52, 34), 0.25),
            *((t0, t1, -1.6, 2.64, GREY, 0.2) for t0, t1 in PIERS), *((t - 1, t + 1, 5.3, 6.55, BROWN, 0.72) for t in BALCONIES), *((t - 1.1, t + 1.1, 7.7, 8.2, BROWN, 0.72) for t in BALCONIES),
        ],
    }


def _bank_flank():
    return {
        "name": "Bank, side on Mut'uchaka", "photos": BANK_PHOTOS[1:], "line": along((61.2, -237.0), (95.7, -206.3), 0, 7.2),
        **BANK, "wall": CREAM, "joinery": BROWN, "base": "smooth", "high": 0.6, "base_tone": GREY,
        "openings": [("window", 3.75, 1.6, 1.05, 3.5, BROWN, GLAZED), ("window", 3.75, 1.15, 5.65, 7.75, BROWN, GLAZED)],
        "draw": _bank_side,
        "flat": [(-0.3, 7.2, BANK_TOP - 0.42, 10.6, CREAM, 0.3), (0, 1.1, -1, 2.64, GREY, 0.2), (2.75, 4.75, 5.3, 6.55, BROWN, 0.72)],
    }


def _strip():
    return {
        "name": "Narrow house beside the bank", "photos": BANK_PHOTOS[1:], "line": ((45.4, -217.5), (47.2, -219.5)),
        "eave": 8.1, "eaves": None, "wall": CREAM, "joinery": BROWN, "high": 0,
        "openings": [("door", 1.15, 0.9, 0, 2.55, (98, 40, 30), {"frame": None}), ("window", 1.45, 0.95, 4.7, 5.95, BROWN, {"panes": (3, 4)})],
        "bands": [(0, 2.7, 7.7, 7.95, 0.12, "plaster", CREAM)],
    }


# ---------------------------------------------------------------- the municipal office and the long white wing

FIELD = (240, 224, 178)


def _office(m, f):
    with painted(m, plaster=FIELD, smooth=(132, 122, 116)):
        with painted(m, plaster=(222, 212, 182)):  # the canopy over the door; its lettering is left out
            m.box("plaster", 3.4, 8.4, 3.2, 4.35, -0.75, 0.0, "k")
        for t in np.arange(1.25, 14.6, 0.92):  # stepped triangles along the plinth
            if not 5.2 < t < 8.4:
                for k in range(3):
                    m.box("smooth", t - 0.36 + k * 0.12, t + 0.36 - k * 0.12, 1.1 + k * 0.08, 1.18 + k * 0.08, -0.06, 0.0, "bk")
    with painted(m, rubble=RUBBLE):
        for t0, t1, u1 in ((0.0, 0.85, 7.2), (7.15, 8.25, 2.65)):
            m.box("rubble", t0, t1, -1.2, u1, -0.3 if t0 else -0.22, 0.0, "bk")


def _municipal():
    pane, dark = {"panes": (1, 1)}, (50, 40, 36)
    return {
        "name": "Municipal office, Avenida El Sol", "photos": BANK_PHOTOS[1:], "line": ((35.3, -206.4), (45.4, -217.5)),
        "eave": 8.1, "eaves": wide_eaves(1.1, 0.28, (92, 70, 54)), "wall": FIELD, "joinery": dark, "high": 0,
        "openings": [
            *(("window", t, w, 5.2, 7.05, dark, {"panes": (n, 1)}) for t, w, n in ((1.55, 1.05, 2), (3.35, 1.25, 2), (6.65, 1.35, 1), (10.4, 1.35, 1), (12.95, 1.4, 1))),
            *(("window", t, w, 1.36, 4.15, (96, 112, 108), {"panes": (1, n)}) for t, w, n in ((1.5, 0.95, 4), (3.1, 0.9, 4))),
            *(("window", t, w, 1.36, 4.15, (96, 112, 108), pane) for t, w in ((10.4, 1.35), (12.95, 1.4))),
            ("window", 14.55, 0.36, 6.75, 7.2, dark, pane), ("door", 6.2, 1.6, 0, 2.75, (98, 52, 38), {"frame": None}),
        ],
        "bands": [(0, 15.0, -1.2, 1.12, 0.05, "smooth", (132, 122, 116))],
        "draw": _office,
        "flat": [(3.4, 8.4, 3.2, 4.35, (222, 212, 182), 0.7), (0, 0.85, -1, 7.2, RUBBLE, 0.2), (7.15, 8.25, -1, 2.65, RUBBLE, 0.25)],
    }


WING_LINE = ((-2.6, -162.9), (32.0, -206.7))
LEVEL = {"eave": 9.35, "eaves": wide_eaves(1.15, 0.3, (96, 78, 64), (74, 54, 42), 0.62), "datum": (14.2, -185.2, 0.0), "wall": (238, 237, 232), "high": 0}


def _long_balcony(m, f):
    """The wooden gallery under the eaves: a boarded parapet and thin posts."""
    a, b, floor = 7.6, 16.5, 6.4
    with painted(m, wood=(64, 42, 32)):
        m.box("wood", a, b, floor - 0.16, floor, -0.85, 0.0)
        m.box("wood", a, b, floor, floor + 0.95, -0.85, -0.79)
        m.box("wood", a, b, floor + 0.95, floor + 1.03, -0.9, -0.74)
        m.box("wood", a, b, 8.85, 9.0, -0.88, -0.76)
        for t in (a, b - 0.06):
            m.box("wood", t, t + 0.06, floor, floor + 1.03, -0.79, 0.0, "k")
        for t in np.linspace(a + 0.05, b - 0.05, 8):
            m.box("wood", t - 0.05, t + 0.05, floor, 8.85, -0.89, -0.79, "bu")
            m.box("wood", t - 0.06, t + 0.06, floor - 0.32, floor - 0.16, -0.7, 0.0, "k")
        for t in np.arange(a + 0.3, b, 0.32):
            m.box("wood", t - 0.012, t + 0.012, floor + 0.05, floor + 0.93, -0.865, -0.85, "bku")


def _wing():
    # Eleven windows a floor are seen, the last nine in both photographs; the two at the upper end follow their rhythm.
    spots, wood = [2.4 + 4.2 * k for k in range(13)], (78, 50, 36)
    return {
        **LEVEL, "name": "Long wing, Avenida El Sol", "photos": ["Casona de la avenida el Sol, Cusco.jpg", "On Av. El Sol, Cuzco - panoramio.jpg", "El Sol Avenue, Cusco.jpg"], "line": WING_LINE, "joinery": wood,
        "openings": [*(("grille", t, 1.35, 3.0, 5.4, wood, {"panes": (3, 5), "frame": None}) for t in spots), *(("window", t, 1.15, 7.27, 8.67, wood, {"panes": (2, 3)}) for t in (*spots[:1], *spots[4:])), *(("window", t, 1.15, 6.45, 8.67, wood, {"panes": (2, 4)}) for t in spots[2:4])],
        "bands": [(0, 55.8, -1.8, 1.85, 0.08, "rubble", RUBBLE)],
        "draw": _long_balcony,
        "flat": [(7.6, 16.5, 6.25, 7.45, (64, 42, 32), 0.88), (7.6, 16.5, 8.85, 9.0, (64, 42, 32), 0.86)],
    }


def _wing_end():
    return {
        **LEVEL, "name": "Long wing, south end", "photos": BANK_PHOTOS[1:], "line": ((32.0, -206.7), (39.4, -201.8)), "joinery": (60, 48, 44),
        "openings": [("window", 1.1, 1.2, 3.6, 5.4, (60, 48, 44), {"panes": (2, 1)}), ("door", 1.1, 1.2, 0, 2.6, (60, 48, 44), {"frame": None})],
    }


# ---------------------------------------------------------------- Colegio La Merced

PURPLE, BUTTER = (142, 116, 106), (240, 226, 182)
SCHOOL = 24.7  # the part on the first mapped wall; the last bay stands on the next one
WAY = SCHOOL / 2  # the gate
GATEWAY = (20.6, -217.5, 0.0)
SCHOOL_PHOTOS = ["Fachada Colegio la Merced, Cusco 02.jpg", "El Sol Avenue, Cusco.jpg", "Peru - Cusco 175 - football fans parade (8149499296).jpg"]


# Read off the first photograph with a fitted camera, which also gives the slope of the street to a few centimetres.
SHOPS = ((4.7, 2.15, 3.7, 0.3, 3), (8.0, 2.25, 3.6, 0.3, 1), (16.82, 2.35, 3.64, 0.3, 2), (20.2, 2.3, 3.45, 0.3, 3), (23.55, 1.8, 3.38, 0.2, 1))  # middle, width, height over a rising street, frame, inside
RED = {"panes": (2, 4), "frame": "wood", "wide": 0.07}
RISE = 0.72  # of the flat arches
SIGNS = (150, 92, 52)


def _school_trim(m, t0, t1, windows, gap):
    """Cornice, sill and window frames. gap: where the gateway interrupts the sill."""
    with painted(m, plaster=(244, 234, 200)):
        for a, b in ((t0 - 0.02, gap[0]), (gap[1], t1 + 0.02)):
            if b - a > 0.1:
                moulding(m, a, b, [(5.38, 5.58, 0.1), (5.58, 5.8, 0.22)])
        for t in np.arange(t0 + 0.2, t1, 0.5):
            m.box("plaster", t - 0.1, t + 0.1, 8.06, 8.2, -0.16, 0.0, "kb")
        moulding(m, t0, t1, [(7.84, 7.94, 0.05), (8.2, 8.3, 0.2)])
        for t in windows:
            for s in (-1, 1):
                m.box("plaster", t + s * 0.68 - 0.12, t + s * 0.68 + 0.12, 5.8, 7.8, -0.08, 0.0, "k")
            moulding(m, t - 0.82, t + 0.82, [(7.78, 7.88, 0.1), (7.88, 8.02, 0.17)])


def _arch_signs(m, f, shops):
    """Blank boards that fill the tops of the arches, as the shops above the gate have them."""
    with painted(m, wood=SIGNS):
        for t, wide, tall, *_ in shops:
            top = max(f.street(t - wide / 2), f.street(t + wide / 2)) + tall
            m.slab("wood", arch(t, wide / 2, top - RISE, RISE, top - RISE - 0.05), 0.05, 0.1, back=False)


def _school(m, f):
    c, half, spring, rise = WAY, 1.24, 2.68, 1.2
    reveals(m, f, _colegio(), PURPLE)
    boards(m, [(t, w) for t, w, *_ in SHOPS[:2]], 2.62, 0.72, (128, 74, 46), 0.02)
    boards(m, [(1.2, 1.5)], 2.44, 0.6, (92, 54, 40))
    _arch_signs(m, f, SHOPS[2:])
    with painted(m, plaster=(244, 234, 200), smooth=PURPLE, wood=(52, 94, 146), metal=IRON):
        hole = arch(c, half, spring, rise, -2)
        m.slab("smooth", box(c - 2.24, -1.2, c + 2.24, 4.2).difference(hole), -0.12, 0.3, back=False)
        m.slab("smooth", arch(c, half + 0.3, spring, rise + 0.3, spring).difference(hole), -0.18, -0.12, back=False)
        for s in (-1, 1):
            m.box("smooth", c + s * 1.93 - 0.34, c + s * 1.93 + 0.34, -1.2, 0.65, -0.26, 0.0, "bk")
            for k, u in enumerate(np.arange(0.65, 4.1, 0.42)):  # rusticated piers
                m.box("smooth", c + s * 1.93 - 0.3, c + s * 1.93 + 0.3, u + 0.02, min(u + 0.4, 4.18), -0.2 - 0.03 * (k % 2), 0.0, "k")
            m.box("smooth", c + s * 1.4 - 0.17, c + s * 1.4 + 0.17, spring - 0.15, spring + 0.02, -0.2, 0.0, "k")
        moulding(m, c - 2.24, c + 2.24, [(4.18, 4.3, 0.22)], "smooth")
        m.box("smooth", c - 2.12, c + 2.12, 4.3, 5.3, -0.1, 0.0, "k")
        m.box("smooth", c - 0.17, c + 0.17, 4.62, 5.1, -0.16, 0.0, "k")
        # blue iron gate below an iron fanlight
        foot = f.street(c) - 0.1
        m.box("wood", c - half, c + half, foot, spring, 0.2, 0.26, "k")
        for t in np.linspace(c - half + 0.05, c + half - 0.05, 15):
            m.box("wood", t - 0.02, t + 0.02, foot, spring, 0.17, 0.2, "kbu")
        for u in (0.95, 1.75):
            for t in np.linspace(c - 1.1, c + 1.1, 8):
                m.slab("wood", curl(t, u, 0.17, 180, 360, 0.04), 0.165, 0.2, back=False)
        m.box("wood", c - half, c + half, spring - 0.08, spring + 0.04, 0.12, 0.2, "k")
        m.slab("glass", arch(c, half, spring, rise, spring), 0.3, 0.31, back=False)
        hub = np.array([c, spring + 0.04])
        for a in np.radians(np.linspace(0, 180, 17)):
            way = np.array([np.cos(a), np.sin(a)])
            m.slab("metal", LineString([hub + way * 0.45, hub + way * 1.17]).buffer(0.014, cap_style="flat"), 0.2, 0.22, back=False)
        m.slab("metal", curl(*hub, 0.47, 0, 180, 0.04), 0.19, 0.22, back=False)
        # the arched balcony door and its iron balcony
        m.slab("smooth", arch(c, 0.86, 7.24, 0.86, 5.45).difference(arch(c, 0.64, 7.24, 0.64, 5.45)), -0.14, 0.05, back=False)
        for s in (-1, 1):
            m.box("smooth", c + s * 0.76 - 0.14, c + s * 0.76 + 0.14, 7.12, 7.26, -0.18, 0.0, "k")
    _school_trim(m, 0, SCHOOL, _school.windows, (c - 2.15, c + 2.15))
    reach, floor, rail = 0.7, 5.45, 6.35
    with painted(m, wood=(82, 30, 32)):
        for k in range(3):
            m.box("wood", c - 2.03 - 0.06 * k, c + 2.03 + 0.06 * k, floor - 0.27 + k * 0.09, floor - 0.18 + k * 0.09, -reach + 0.2 - 0.1 * k, 0.0, "k")
    colour = (90, 34, 36)
    parts.iron_rail(m, c - 2.12, c + 2.12, floor, rail, -reach + 0.04, gap=0.16, colour=colour)
    with painted(m, metal=colour):
        for t in np.arange(c - 1.95, c + 2.05, 0.32):
            for u in (floor + 0.27, floor + 0.62):
                m.slab("metal", curl(t, u, 0.13, 0, 330, 0.025), -reach + 0.03, -reach + 0.05, back=False)
        for t in (c - 2.12, c + 2.12):
            for u in (floor + 0.06, rail):
                m.box("metal", t - 0.02, t + 0.02, u - 0.02, u + 0.02, -reach + 0.04, 0.0, "fk")
            for d in np.arange(-reach + 0.15, 0, 0.15):
                m.box("metal", t - 0.008, t + 0.008, floor, rail, d - 0.008, d + 0.008, "bu")


_school.windows = (4.73, 8.02, 16.87, 20.3, 23.7)


def _colegio():
    return {
        "name": "Colegio La Merced", "photos": SCHOOL_PHOTOS, "line": ((28.0, -227.4), (12.2, -208.4)), "datum": GATEWAY,
        "eave": 8.45, "eaves": wide_eaves(1.3, 0.14, BUTTER, gap=1.1), "wall": BUTTER, "joinery": MAROON, "high": 0,
        "openings": [
            *(("shop", t, w, 0, tall, (60, 42, 36), {"arched": RISE, "wide": ring, "tone": (150, 126, 116), "inside": k}) for t, w, tall, ring, k in SHOPS),
            *(("window", t, 1.12, 5.82, 7.77, MAROON, RED) for t in _school.windows),
            ("window", WAY, 1.28, 5.45, 7.88, MAROON, {"arched": True, "panes": (4, 5)}),
            ("window", 1.28, 0.7, 2.97, 4.02, (60, 52, 50), {"panes": (2, 5), "frame": None}), ("shop", 1.2, 1.3, 0, 2.3, (92, 54, 40), {"frame": None, "inside": 2}),
        ],
        "bands": [(2.55, WAY - 2.2, -1.6, 4.07, 0.05, "smooth", PURPLE), (WAY + 2.2, SCHOOL, -1.6, 4.56, 0.05, "smooth", PURPLE)],
        "cuts": [arch(WAY, 1.31, 2.68, 1.27, -2)],
        "draw": _school,
        "flat": [
            (WAY - 2.24, WAY + 2.24, -1, 5.3, PURPLE), (WAY - 1.24, WAY + 1.24, -1, 2.68, (52, 94, 146), 0.16), (WAY - 1.05, WAY + 1.05, 2.68, 3.7, (50, 50, 54), 0.16),
            (0, SCHOOL, 5.38, 5.8, (244, 234, 200), 0.2), (WAY - 2.1, WAY + 2.1, 5.18, 5.45, (82, 30, 32), 0.7), (WAY - 2.1, WAY + 2.1, 5.45, 6.35, (120, 74, 66), 0.66),
        ],
    }


# ---------------------------------------------------------------- the corner house, Almagro 122

LEMON, BRICK = (240, 230, 190), (86, 36, 34)
SMALL, NINE = {"panes": (2, 2)}, {"panes": (3, 3)}
LEAF = {"panes": (2, 4)}


def _gallery(m, a, b, u0, u1, turn=None, bays=2):
    """A balcony of the house: panels, short rails, a barred frieze. turn: the end (0 left, 1 right) where it goes on round the corner."""
    reach, post = 0.85, 0.06
    brackets = np.linspace(a + 0.45, b - 0.45, bays + 1)  # only where there is a wall behind
    if turn == 1:
        b += reach
    elif turn == 0:
        a -= reach
    with painted(m, wood=MAROON, plaster=LEMON):
        m.box("plaster", a, b, u0 - 0.16, u0, -reach, 0.0)
        m.box("wood", a, b, u0, u0 + 0.72, -reach, -reach + 0.07)
        m.box("wood", a, b, u0 + 1.0, u0 + 1.08, -reach - 0.03, -reach + 0.09)
        m.box("wood", a, b, u1 - 0.1, u1, -reach, -reach + 0.1)
        m.box("wood", a, b, u1 - 0.48, u1 - 0.42, -reach, -reach + 0.08)
        for t in np.arange(a + 0.07, b, 0.14):
            m.box("wood", t - 0.028, t + 0.028, u1 - 0.42, u1 - 0.1, -reach + 0.03, -reach + 0.06, "bu")
        for t in np.arange(a + 0.1, b, 0.2):
            m.box("wood", t - 0.03, t + 0.03, u0 + 0.72, u0 + 1.0, -reach + 0.01, -reach + 0.07, "bu")
        for t in np.arange(a + 0.04, b - 0.5, 0.62):
            m.box("wood", t + 0.05, t + 0.57, u0 + 0.1, u0 + 0.62, -reach - 0.025, -reach, "k")
        posts = np.linspace(a + post, b - post, bays + 1)
        for t in posts:
            m.box("wood", t - post, t + post, u0, u1, -reach - 0.02, -reach + 0.1, "bu")
        for end in [a] * (turn != 0) + [b] * (turn != 1):
            for u, v in ((u0, u0 + 0.72), (u0 + 1.0, u0 + 1.08), (u1 - 0.48, u1 - 0.42), (u1 - 0.1, u1)):
                m.box("wood", end - 0.035, end + 0.035, u, v, -reach, 0.0, "k")
            for d in np.arange(-reach + 0.2, -0.05, 0.2):
                m.box("wood", end - 0.03, end + 0.03, u0 + 0.72, u0 + 1.0, d - 0.03, d + 0.03, "bu")
        for t in brackets:
            m.box("wood", t - 0.09, t + 0.09, u0 - 0.36, u0 - 0.16, -reach * 0.85, 0.0, "k")


def _sol(m, f):
    reveals(m, f, _corner_sol(), PURPLE)
    boards(m, [(1.25, 1.5), (6.55, 1.5), (11.35, 1.6), (13.75, 1.45), (16.05, 1.4), (18.5, 1.6), (20.85, 1.5), (23.0, 1.4)], 2.9, 0.5, (150, 92, 52))
    _gallery(m, 0.0, 3.1, 5.0, f.top - 0.32, 0)
    _gallery(m, 14.6, 19.6, 5.0, f.top - 0.32, bays=3)
    with painted(m, smooth=PURPLE):  # closes the corner of the masonry
        m.box("smooth", -0.06, 0.0, -1.6, 3.3, -0.06, 0.05, "b")
    with painted(m, smooth=(150, 122, 108), plaster=LEMON):
        for t in ARCHES:
            m.slab("smooth", arch(t, 0.46, 6.62, 0.46, 6.62).difference(arch(t, 0.37, 6.62, 0.37, 6.62)), -0.06, 0.02, back=False)
        for t in [ARCHES[0] - 0.49, *(t + 0.49 for t in ARCHES)]:
            m.turned("smooth", t, -0.03, [(0.12, 5.37), (0.09, 5.5), (0.085, 6.42), (0.14, 6.6)], 8)
        m.box("smooth", ARCHES[0] - 0.75, ARCHES[-1] + 0.75, 5.25, 5.37, -0.15, 0.0, "k")
        for t, w in ((4.1, 1.5), (12.3, 4.1), (22.0, 3.0)):
            m.box("plaster", t - w / 2 - 0.1, t + w / 2 + 0.1, 5.55, 5.65, -0.12, 0.0, "k")


GALLERY = lambda a, b: [(a, b, 4.85, 5.0, LEMON, 0.85), (a, b, 5.0, 6.08, MAROON, 0.85), (a, b, 7.1, 7.58, MAROON, 0.82)]  # from far away
ARCHES = (6.05, 7.03, 8.01, 8.99)
STONE = {"high": 0, "wall": LEMON, "joinery": MAROON, "datum": (37.4, -239.5, 0.0), "eave": 7.9, "eaves": wide_eaves(1.1, 0.2, LEMON, (84, 50, 40))}
HOUSE = ["CALLE ALMAGRO 122 \"NUCLEO HISTORICO\" 01.jpg", "Fachada Colegio la Merced, Cusco 01.jpg"]


def _corner_sol():
    roller = lambda t, w, tall, colour: ("shutter", t, w, 0, tall, colour, {"louvres": True, "from": "street"})
    return {
        **STONE, "draw": _sol, "name": "Almagro 122, front on Avenida El Sol", "photos": [HOUSE[0], "Fachada Colegio la Merced, Cusco 02.jpg"], "line": ((45.8, -250.9), (28.0, -227.4)),
        "openings": [
            ("window", 4.1, 1.45, 5.65, 7.0, MAROON, NINE), *(("window", t, 0.74, 5.37, 7.0, MAROON, {"arched": True, "panes": (2, 3)}) for t in ARCHES),
            ("window", 11.3, 1.5, 5.65, 7.0, MAROON, {"panes": (4, 3)}), ("window", 13.45, 1.3, 5.65, 7.0, MAROON, NINE), ("window", 21.0, 1.25, 5.65, 7.0, MAROON, NINE), ("window", 23.0, 1.1, 5.65, 7.0, MAROON, NINE), ("window", 27.0, 1.2, 5.65, 7.0, MAROON, NINE),
            *(("grille", t, w, 3.55, 4.4, MAROON, SMALL) for t, w in ((1.3, 1.2), (4.2, 0.95), (11.4, 0.85), (13.65, 0.85), (15.95, 0.85), (18.35, 0.85), (20.75, 0.9), (22.85, 0.8), (28.2, 0.85))),
            ("window", 1.35, 1.15, 5.02, 7.2, MAROON, {"panes": (4, 4)}), *(("window", t, 1.2, 5.02, 7.1, MAROON, {"panes": (3, 4)}) for t in (15.9, 18.3)),
            ("shop", 1.25, 1.5, 0, 3.5, (150, 84, 44), {"frame": None, "inside": 2}), ("shutter", 4.15, 1.85, 0.1, 2.5, BRICK, {}), ("shop", 6.55, 1.5, 0, 3.2, BRICK, {"frame": None, "inside": 2}), ("shutter", 8.85, 1.5, 0.45, 2.55, BRICK, {}),
            roller(11.35, 1.5, 2.95, (84, 46, 38)), roller(13.75, 1.35, 2.85, (72, 32, 32)), roller(16.05, 1.3, 2.75, (176, 178, 180)), roller(18.5, 1.5, 2.7, (176, 178, 180)), roller(20.85, 1.4, 2.65, (168, 120, 60)), roller(23.0, 1.3, 2.6, (168, 120, 60)), roller(27.0, 1.7, 2.3, (110, 60, 46)),
        ],
        "bands": [(0, 29.5, -2, 3.22, 0.06, "smooth", PURPLE), (0, 29.5, 3.22, 3.34, 0.12, "smooth", (112, 90, 82))],
        "flat": [*GALLERY(0, 3.1), *GALLERY(14.6, 19.6), (-0.07, 0.05, -1.6, 3.3, PURPLE, 0.065)],
    }


def _almagro(m, f):
    """Sills; where the wall reaches the corner, the other arm of its balcony."""
    lower = f.length > 21
    reveals(m, f, _upper_almagro() if lower else _lower_almagro(), PURPLE)
    with painted(m, plaster=LEMON):
        for t, w in ((1.37, 2.06), (4.0, 1.4), (6.9, 1.4), (9.65, 1.4), (16.4, 1.4), (19.5, 1.45)) if lower else ((8.45, 2.7), (14.0, 1.0)):
            u = 5.65
            m.box("plaster", t - w / 2 - 0.12, t + w / 2 + 0.12, u - 0.1, u, -0.13, 0.0, "k")
    if lower:
        _gallery(m, 10.85, 14.5, 5.0, f.top - 0.32)
    else:
        _gallery(m, 0.45, 5.1, 5.0, f.top - 0.32)
        _gallery(m, 16.7, f.length, 5.0, f.top - 0.32, 1)
    with painted(m, wood=(52, 52, 54)):  # awnings of the shoe shop
        for t in (17.0, 20.6) if lower else (1.9, 5.6):
            m.slab("wood", box(t - 1.2, 2.66, t + 1.2, 2.88), -0.9, -0.87)
            m.quad("wood", [[t - 1.2, 2.88, -0.9], [t + 1.2, 2.88, -0.9], [t + 1.2, 3.24, 0], [t - 1.2, 3.24, 0]], [0, 0.86, -0.5], [[0, 0], [2, 0], [2, 1], [0, 1]])


def _upper_almagro():  # between the white building and the second balcony
    small = lambda t, w: ("grille", t, w, 3.5, 4.4, MAROON, SMALL)
    four = {"panes": (4, 4)}
    return {
        **STONE, "draw": _almagro, "name": "Almagro 122, upper half on Calle Almagro", "photos": HOUSE, "line": ((14.8, -279.3), (31.3, -264.2)),
        "openings": [
            ("window", 1.37, 2.06, 5.65, 7.0, MAROON, {"panes": (5, 3)}), *(("window", t, 1.4, 5.65, 7.0, MAROON, {"panes": (4, 3)}) for t in (4.0, 6.9, 9.65)), *(("window", t, 1.35, 5.65, 7.0, MAROON, four) for t in (16.4, 19.5)), ("window", 12.67, 1.4, 5.02, 7.1, MAROON, four),
            small(1.25, 1.15), small(4.0, 1.15), small(7.0, 1.0), small(9.8, 1.05), small(12.15, 0.8), small(13.4, 0.8), small(16.8, 0.95), small(20.0, 0.95),
            ("window", 1.4, 2.4, 1.6, 2.95, (50, 40, 40), {"panes": (2, 1)}), ("shop", 3.95, 1.75, 0, 2.25, (46, 40, 40), {"frame": None, "inside": 1}), ("shop", 6.95, 1.75, 0, 2.25, (46, 40, 40), {"frame": None, "inside": 3}), ("window", 9.75, 1.9, 1.5, 2.95, (50, 40, 40), {"panes": (2, 1)}),
            ("gate", 13.0, 2.7, 0, 2.6, (178, 104, 52), {"frame": None}), ("shop", 17.0, 1.9, 0, 2.55, (46, 46, 48), {"frame": None, "inside": 2}), ("shop", 20.6, 1.7, 0, 2.7, (46, 46, 48), {"frame": None, "inside": 2}),
        ],
        "bands": [(0, 22.4, -1.8, 3.22, 0.06, "smooth", PURPLE), (0, 22.4, 3.22, 3.34, 0.12, "smooth", (112, 90, 82))],
        "flat": [*GALLERY(10.85, 14.5), (15.8, 21.8, 2.66, 3.16, (52, 52, 54), 0.7)],
    }


def _lower_almagro():
    small = lambda t, w: ("grille", t, w, 3.5, 4.4, MAROON, SMALL)
    return {
        **STONE, "draw": _almagro, "name": "Almagro 122, lower half on Calle Almagro", "photos": HOUSE, "line": ((31.3, -264.2), (45.8, -250.9)),
        "openings": [
            *(("window", t, 1.1, 5.65, 7.0, MAROON, LEAF) for t in (7.8, 9.15)), ("window", 14.0, 1.0, 5.65, 7.05, MAROON, LEAF), ("window", 18.0, 1.1, 5.02, 7.15, MAROON, LEAF), *(("window", t, 1.0, 5.02, 7.1, MAROON, LEAF) for t in (1.75, 3.8)),
            small(1.4, 0.95), small(4.1, 0.95), small(7.85, 0.9), small(9.1, 0.9), small(13.8, 1.0), small(17.6, 1.0),
            *(("shop", t, 1.7, 0, tall, (46, 46, 48), {"frame": None, "inside": k}) for k, t, tall in ((1, 1.9, 2.75), (2, 5.6, 2.9))),
            ("shutter", 9.4, 2.6, 0.2, 2.9, BRICK, {}), ("shop", 14.1, 1.6, 0, 3.2, BRICK, {"frame": None, "inside": 3}), ("window", 17.6, 1.1, 0.35, 2.95, (90, 60, 50), {"panes": (1, 1)}),
        ],
        "bands": [(0, 19.7, -1.8, 3.22, 0.06, "smooth", PURPLE), (0, 19.7, 3.22, 3.34, 0.12, "smooth", (112, 90, 82))],
        "flat": [*GALLERY(0.45, 5.1), *GALLERY(16.7, 19.6), (0.7, 6.8, 2.66, 3.16, (52, 52, 54), 0.7)],
    }


# ---------------------------------------------------------------- from the Colegio up to the plaza

UPPER_LINE = ((12.2, -208.4), (-2.9, -190.3))
ROW_PHOTOS = SCHOOL_PHOTOS[1:]
PINK, STREAKED = (176, 136, 112), (134, 114, 102)
HOODED, JOINT = 19.17, 16.2  # length of the hooded house on its wall; where the next one, with balconies, begins on it
HOODED_WALL = (240, 226, 184)
ARCHWAYS = ((3.7, 3.9), (7.3, 3.76), (10.9, 3.62))  # middle and height above the rising street


def _bay(m, f):
    reveals(m, f, _colegio_end(), PURPLE)
    _arch_signs(m, f, [(2.75, 2.0, 3.28)])
    _school_trim(m, 0, f.length, (2.2,), (0, 0))


def _colegio_end():
    return {
        "name": "Colegio La Merced, last bay", "photos": ROW_PHOTOS, "line": along(*UPPER_LINE, 0, 4.4), "datum": GATEWAY, "eave": 8.45, "eaves": wide_eaves(1.3, 0.14, BUTTER, gap=1.1), "wall": BUTTER, "joinery": MAROON, "high": 0,
        "openings": [("shop", 2.75, 2.0, 0, 3.28, (60, 42, 36), {"arched": RISE, "wide": 0.25, "tone": (150, 126, 116), "inside": 2}), ("window", 2.2, 1.12, 5.82, 7.77, MAROON, RED)],
        "bands": [(0, 4.4, -0.5, 4.56, 0.05, "smooth", PURPLE)], "draw": _bay,
        "flat": [(0, 4.4, 5.38, 5.8, (244, 234, 200), 0.2)],
    }


def _framed(m, t, half, u0, u1):
    """A pinkish stone frame with a small raised keystone."""
    m.slab("smooth", box(t - half - 0.2, u0, t + half + 0.2, u1 + 0.2).difference(box(t - half, u0, t + half, u1)), -0.07, 0.02, back=False)
    m.box("smooth", t - half - 0.28, t + half + 0.28, u1 + 0.2, u1 + 0.3, -0.13, 0.0, "k")
    m.slab("smooth", Polygon([(t - 0.13, u1 + 0.05), (t + 0.13, u1 + 0.05), (t + 0.2, u1 + 0.42), (t - 0.2, u1 + 0.42)]), -0.13, 0.0, back=False)


def _low_balcony(m, a, b, floor):
    """A dark balcony without a roof: close turned balusters on a moulded floor."""
    reach = 0.8
    with painted(m, wood=(58, 42, 38)):
        for k, (inset, drop) in enumerate(((0.0, 0.0), (0.06, 0.1), (0.16, 0.2))):
            m.box("wood", a + inset, b - inset, floor - drop - 0.1, floor - drop, -reach + inset, 0.0, "k")
        for u in (floor, floor + 0.92):
            m.box("wood", a, b, u, u + 0.09, -reach - 0.02, -reach + 0.09)
            for t in (a, b - 0.09):
                m.box("wood", t, t + 0.09, u, u + 0.09, -reach + 0.09, 0.0, "fk")
        post = [(0.03, floor + 0.09), (0.05, floor + 0.3), (0.022, floor + 0.55), (0.045, floor + 0.78), (0.03, floor + 0.92)]
        for t in np.linspace(a + 0.06, b - 0.06, round((b - a) / 0.15)):
            m.turned("wood", t, -reach + 0.04, post, 5)
        for d in np.arange(-reach + 0.2, -0.05, 0.16):
            for t in (a + 0.045, b - 0.045):
                m.turned("wood", t, d, post, 5)


def _row(m, t0, t1, u):
    """The moulding between the floors."""
    moulding(m, t0, t1, [(u, u + 0.12, 0.08), (u + 0.12, u + 0.26, 0.18), (u + 0.26, u + 0.36, 0.26)])


def _raised(m, length, low, high, depth):
    """The top of a house that stands above its neighbour under one mapped roof: wall, gables, eaves, roof."""
    over, rate, half = 1.2, 0.25, depth / 2
    m.slab("plaster", box(0, low, length, high), 0.0, 0.2, back=False)
    for t, way in ((0, -1), (length, 1)):
        m.quad("plaster", [[t, low - 1, 0], [t, low - 1, depth], [t, high, depth], [t, high, 0]], [way, 0, 0], [[0, 0], [depth, 0], [depth, 2], [0, 2]])
        m.add("plaster", [[t, high, 0], [t, high, depth], [t, high + 0.36 * half, half]], np.tile([way, 0, 0], (3, 1)), [[0, 0], [depth, 0], [half, 2]], [[0, 1, 2]])
    deep_eaves(m, 0, length, high, (226, 208, 160), over, left=False, right=False, rate=rate, gap=99)
    for d, way in ((0.0, -1), (depth, 1)):
        m.quad("roof", [[-0.25, high, d], [length + 0.25, high, d], [length + 0.25, high + 0.36 * half, half], [-0.25, high + 0.36 * half, half]], [0, 0.94, 0.34 * way], [[0, 0], [length, 0], [length, half], [0, half]])


def _hooded(m, f):
    front = _hooded_house()
    with painted(m, plaster=HOODED_WALL):
        _raised(m, f.length, f.top, 8.35, 9.0)
    with painted(m, plaster=(246, 234, 200), smooth=PINK):
        for t in HOODS:
            m.slab("plaster", box(t - 0.72, 4.85, t + 0.72, 7.25).difference(box(t - 0.5, 4.85, t + 0.5, 7.1)), -0.08, 0.02, back=False)
            moulding(m, t - 0.74, t + 0.74, [(7.25, 7.34, 0.12), (7.34, 7.42, 0.2), (7.42, 7.52, 0.3)])
        _row(m, 0, JOINT, 4.47)
        _row(m, JOINT, f.length, 4.32)
        moulding(m, 0, f.length, [(7.95, 8.1, 0.1), (8.1, 8.25, 0.24)])
        _framed(m, 17.8, 0.55, 4.7, 6.75)
    with painted(m, metal=(150, 44, 40)):  # red iron rails before the long windows
        for t in HOODS:
            for k in np.linspace(-0.46, 0.46, 9):
                m.box("metal", t + k - 0.013, t + k + 0.013, 4.88, 5.65, -0.03, -0.005, "bk")
            for u in (4.9, 5.25, 5.65):
                m.box("metal", t - 0.5, t + 0.5, u - 0.02, u + 0.02, -0.035, 0.0, "lrk")
    reveals(m, f, front, STREAKED)
    with painted(m, smooth=STREAKED, wood=(44, 104, 158)):
        for t, tall in ARCHWAYS:
            top = f.street(t + 1.0) + tall
            m.slab("smooth", arch(t, 1.25, top - 1.0, 1.25, top - 1.0).difference(arch(t, 1.0, top - 1.0, 1.0, top - 1.0)), -0.08, -0.05, back=False)
        for t, tall in ARCHWAYS[1:]:  # blue boards in two of the arches
            top = f.street(t + 1.0) + tall
            m.slab("wood", arch(t, 1.0, top - 1.0, 1.0, top - 1.12), 0.1, 0.16, back=False)
    with painted(m, smooth=(92, 84, 82)):
        for t, w, u in ((14.8, 1.9, 3.35), (17.6, 1.9, 3.3)):
            m.box("smooth", t - w / 2, t + w / 2, u, u + 0.28, -0.1, 0.05, "k")
    _low_balcony(m, 16.45, 19.1, 4.68)


HOODS = (3.7, 7.5, 11.1, 14.6)


def _hooded_house():
    tall = {"panes": (2, 4)}
    arched = {"arched": 1.0, "frame": None}
    return {
        "name": "House with hooded windows, Avenida El Sol", "photos": ROW_PHOTOS, "line": along(*UPPER_LINE, 4.4, 23.57), "eave": 7.41, "eaves": None, "wall": HOODED_WALL, "joinery": BROWN, "high": 0,
        "openings": [
            *(("shop", t, 2.0, 0, tall_, (60, 48, 42), {**arched, "inside": k}) for (t, tall_), k in zip(ARCHWAYS, (1, 0, 3))), ("door", 0.5, 0.7, 0, 2.9, (90, 60, 44), {"arched": True, "frame": None}),
            ("shop", 14.8, 1.6, 0, 3.1, (108, 66, 42), {"frame": None, "inside": 2}), ("shop", 17.6, 1.6, 0, 2.95, (108, 66, 42), {"frame": None, "inside": 0}),
            *(("window", t, 1.0, 4.85, 7.1, BROWN, tall) for t in HOODS), ("window", 17.8, 1.1, 4.7, 6.75, (112, 62, 42), tall),
        ],
        "bands": [(0, 13.5, -0.8, 4.0, 0.05, "stone", STREAKED), (13.5, HOODED, -0.4, 3.55, 0.05, "stone", STREAKED)],
        "draw": _hooded,
        "flat": [(0, HOODED, 7.4, 8.35, HOODED_WALL, 0.03), (0, HOODED, 8.05, 8.35, (92, 66, 48), 0.3), (0, HOODED, 8.35, 9.9, (158, 112, 90), -4.5), (0, HOODED, 4.5, 4.85, (246, 234, 200), 0.2), (16.45, 19.1, 4.4, 5.65, (58, 42, 38), 0.8), *((t - 0.74, t + 0.74, 7.25, 7.5, (246, 234, 200), 0.2) for t in HOODS)],
    }


def _alley_side():
    """Where the map has an alley and the photographs a closed row: a plain wall, without eaves under the raised top."""
    return {"name": "House with hooded windows, side", "photos": ROW_PHOTOS, "line": ((-2.9, -190.3), (-7.0, -193.4)), "eaves": None, "wall": HOODED_WALL, "high": 0}


def _balconied(m, f):
    with painted(m, plaster=(248, 236, 204), smooth=PINK):
        _row(m, 0, f.length, 3.2)
        moulding(m, 0, f.length, [(6.75, 6.87, 0.08), (6.87, 7.0, 0.2)])
        for t, w, _ in TALL:
            _framed(m, t, w / 2, 3.55, 5.75)
    reveals(m, f, _balcony_house(), STREAKED)
    with painted(m, smooth=(92, 84, 82)):
        for t in (2.9, 8.6):
            m.box("smooth", t - 0.95, t + 0.95, 2.4, 2.66, -0.1, 0.05, "k")
    for t, _, railed in TALL:
        if railed:
            _low_balcony(m, t - 1.45, t + 1.45, 3.55)


TALL = ((1.9, 1.0, False), (6.4, 1.1, True), (11.6, 1.3, True))  # middle, width, balcony


def _balcony_house():
    """Only its lower part: the photographs end some fourteen metres before the corner of Calle Mantas."""
    return {
        "name": "House with dark balconies, Avenida El Sol", "photos": ROW_PHOTOS, "line": along((-4.8, -187.8), (-22.3, -165.3), 0, 13.6), "eaves": wide_eaves(1.2, 0.25, (150, 104, 62), (112, 72, 42), 0.55), "wall": (244, 230, 192), "joinery": (112, 62, 42), "high": 0,
        "openings": [
            *(("window", t, w, 3.55, 5.75, (112, 62, 42), {"panes": (2, 4)}) for t, w, _ in TALL),
            ("shop", 2.9, 1.5, 0, 2.5, (108, 66, 42), {"frame": None, "inside": 1}), ("shop", 8.6, 1.6, 0, 2.27, (108, 66, 42), {"frame": None, "inside": 3}),
        ],
        "bands": [(0, 13.6, -0.6, 2.57, 0.05, "stone", STREAKED)],
        "draw": _balconied,
        "flat": [(0, 13.6, 3.2, 3.56, (248, 236, 204), 0.2), *((t - 1.45, t + 1.45, 3.3, 4.55, (58, 42, 38), 0.8) for t, _, railed in TALL if railed)],
    }


# ---------------------------------------------------------------- the registry office opposite the Palacio de Justicia

REGISTRY = (101.4, -320.4, 0.0)
ANDESITE = (128, 106, 96)
CLEAN, PORCH, SQUEEZE = (232, 236, 236), 3.0, 0.8  # the porch is drawn at four fifths of its width: a step in the mapped wall leaves no more
SPOT = lambda t: 3.18 + (t - 8.85) * SQUEEZE  # from the photograph's metres to those of the porch front


def _split_window(m, t, w, u0=1.5):
    """A tall window behind bars, with a white scrolled band across it, and mouldings above."""
    with painted(m, plaster=CLEAN, metal=(24, 24, 26)):
        moulding(m, t - w / 2 - 0.25, t + w / 2 + 0.25, [(5.02, 5.12, 0.08), (5.12, 5.24, 0.16)])
        for k in np.arange(t - w / 2 + 0.12, t + w / 2, 0.17):
            m.box("metal", k - 0.011, k + 0.011, u0, 4.9, -0.02, 0.0, "buk")
        for u in (u0 + 0.6, u0 + 1.4, 4.2):
            m.box("metal", t - w / 2, t + w / 2, u - 0.012, u + 0.012, -0.025, 0.0, "lrk")
        for u in (3.42, 3.72):
            m.box("plaster", t - w / 2, t + w / 2, u - 0.03, u + 0.03, -0.05, 0.0, "k")
        for k in np.arange(t - w / 2 + 0.15, t + w / 2 - 0.05, 0.29):
            m.slab("plaster", curl(k, 3.57, 0.12, 0, 300, 0.035), -0.045, -0.02, back=False)


def _wide_window(m, t, w):
    with painted(m, plaster=CLEAN):
        moulding(m, t - w / 2 - 0.18, t + w / 2 + 0.18, [(8.16, 8.24, 0.07), (8.24, 8.32, 0.14)])
        moulding(m, t - w / 2 - 0.35, t + w / 2 + 0.35, [(6.72, 6.8, 0.12), (6.8, 6.92, 0.2)])
        for s in (-1, 1):
            m.box("plaster", t + s * (w / 2 + 0.05) - 0.12, t + s * (w / 2 + 0.05) + 0.12, 6.52, 6.72, -0.12, 0.0, "k")


def _obelisk(m, t, u, tall):
    m.box("smooth", t - 0.24, t + 0.24, u, u + 0.12, -0.42, 0.06)
    m.turned("smooth", t, -0.18, [(0.26, u + 0.12), (0.12, u + tall - 0.06), (0.01, u + tall)], 4)


def _registry_porch(m, f):
    c, floor = SPOT(8.95), 0.85
    door = (SPOT(7.6), SPOT(10.4))
    piers = [(SPOT(5.15), SPOT(6.95)), (SPOT(10.95), SPOT(12.65))]
    cage_ = (SPOT(8.2), SPOT(9.85))
    with painted(m, plaster=CLEAN):  # stepped and curved white gable
        a = np.linspace(np.pi, 0, 17)
        crown = np.column_stack([c + 1.55 * np.cos(a), 9.95 + 0.45 * np.sin(a)])
        steps = [(0, 9.5), (SPOT(6.0), 9.5), (SPOT(6.0), 9.95), *crown, (SPOT(12.0), 9.95), (SPOT(12.0), 9.5), (f.length, 9.5)]
        m.slab("plaster", Polygon([(0, f.top - 0.05), *steps, (f.length, f.top - 0.05)]), 0.0, 0.3)
    with painted(m, smooth=ANDESITE, wood=(74, 48, 40), metal=(30, 28, 28)):
        for k in range(5):  # steps into the doorway
            m.box("smooth", door[0], door[1], -0.5, floor - 0.17 * (4 - k), -0.4 + k * 0.17, 1.1 if k == 4 else -0.2 + k * 0.17, "blrk")
        for t in (door[0] + 0.01, door[1] - 0.01):
            m.quad("smooth", [[t, -0.5, -0.1], [t, 4.95, -0.1], [t, 4.95, 1.0], [t, -0.5, 1.0]], [1 if t < c else -1, 0, 0], [[0, 0], [0, 4], [1, 4], [1, 0]])
        m.quad("smooth", [[door[0], 4.94, -0.1], [door[1], 4.94, -0.1], [door[1], 4.94, 1.0], [door[0], 4.94, 1.0]], [0, -1, 0], [[0, 0], [2, 0], [2, 1], [0, 1]])
        with painted(m, wood=(26, 24, 25)):
            m.box("wood", *door, floor, 4.95, 1.0, 1.04, "k")
        m.box("glass", *door, 3.5, 4.95, 0.35, 0.37, "k")
        for t in np.linspace(*door, 7):
            m.box("wood", t - 0.03, t + 0.03, 3.5, 4.95, 0.28, 0.35, "k")
        for u in (3.5, 3.95, 4.45, 4.92):
            m.box("wood", *door, u - 0.03, u + 0.03, 0.28, 0.35, "k")
        for t, s in zip(door, (1, -1)):  # one folded leaf on each side
            m.box("wood", *sorted((t, t + s * 0.07)), floor, 3.45, 0.05, 0.75, "k")
        # stone wall round the door and up to the curved top
        wall = box(piers[0][0], -0.5, piers[1][1], 5.7).union(box(SPOT(7.0), 5.7, SPOT(10.95), 9.45)).union(arch(c, SPOT(10.95) - c - 0.02, 9.4, 0.4, 9.3))
        window = box(c - 0.5, 6.9, c + 0.5, 8.6)
        m.slab("smooth", wall.difference(box(door[0], -1, door[1], 4.95)).difference(window), -0.14, 0.05, back=False)
        with painted(m, plaster=CLEAN):
            m.box("plaster", door[0] - 0.15, door[1] + 0.15, 5.12, 5.55, -0.17, 0.0, "k")
        for a, b in piers:
            m.box("smooth", a, b, -0.5, 0.95, -0.36, 0.0, "bk")
            m.box("smooth", a + 0.06, b - 0.06, 0.95, 5.0, -0.28, 0.0, "bk")
            m.box("smooth", *((a + 0.62, b - 0.1) if a < c else (a + 0.1, b - 0.62)), 0.95, 5.0, -0.33, -0.28, "bk")  # the inner strip steps forward
            t = a + 0.36 if a < c else b - 0.36
            for u in (1.15, 2.05, 2.95, 3.85):  # framed panels
                m.slab("smooth", box(t - 0.22, u, t + 0.22, u + 0.72).difference(box(t - 0.15, u + 0.07, t + 0.15, u + 0.65)), -0.32, -0.28, back=False)
                m.box("smooth", t - 0.08, t + 0.08, u + 0.18, u + 0.52, -0.31, -0.28, "k")
            moulding(m, a, b, [(5.0, 5.1, 0.36), (5.1, 5.22, 0.44), (5.72, 5.84, 0.44), (5.84, 6.0, 0.56), (6.28, 6.38, 0.44), (6.38, 6.52, 0.54)], "smooth")
            m.box("smooth", a + 0.05, b - 0.05, 5.22, 5.72, -0.32, 0.0, "bk")
            m.box("smooth", a + 0.08, b - 0.08, 6.0, 6.28, -0.34, 0.0, "bk")
            _obelisk(m, (a + b) / 2, 6.52, 0.8)
        moulding(m, piers[0][1], piers[1][0], [(5.62, 5.74, 0.24), (5.74, 5.88, 0.34)], "smooth")
        # the upper piers, their heavy brackets and the curved cornice between them
        for s, t in ((-1, SPOT(7.2)), (1, SPOT(10.75))):
            m.box("smooth", t - 0.3, t + 0.3, 5.9, 8.4, -0.2, 0.0, "bk")
            m.slab("smooth", Polygon([(t - 0.3, 8.5), (t, 8.1), (t + 0.3, 8.5)]), -0.34, 0.0, back=False)
            moulding(m, t - 0.38, t + 0.38, [(8.5, 8.62, 0.34), (8.62, 8.76, 0.44), (9.36, 9.46, 0.34), (9.46, 9.6, 0.42), (9.6, 9.72, 0.5)], "smooth")
            m.box("smooth", t - 0.36, t + 0.36, 8.76, 9.36, -0.28, 0.0, "bk")
            _obelisk(m, t, 9.72, 0.72)
        a = np.linspace(np.pi, 0, 13)
        path = LineString(np.column_stack([c + (SPOT(10.4) - c) * np.cos(a), 9.45 + 0.4 * np.sin(a) ** 1.3]))
        for shift, wide, reach in ((0.0, 0.14, 0.26), (0.12, 0.12, 0.38), (0.22, 0.08, 0.46)):
            m.slab("smooth", Polygon([*(np.array(path.coords) + [0, shift]), *(np.array(path.coords) + [0, shift + wide])[::-1]]), -reach, 0.0, back=False)
    with painted(m, metal=(26, 24, 26)):
        for k in np.linspace(*cage_, 9):
            m.box("metal", k - 0.013, k + 0.013, 6.45, 8.8, -0.44, -0.414, "buk")
        for u in (6.5, 7.1, 7.7, 8.3, 8.78):
            m.box("metal", *cage_, u - 0.015, u + 0.015, -0.445, -0.415, "k")
            for t in cage_:
                m.box("metal", t - 0.015, t + 0.015, u - 0.015, u + 0.015, -0.43, -0.1, "fk")
    m.box("glass", c - 0.5, c + 0.5, 6.9, 8.6, -0.02, 0.0, "k")
    with painted(m, wood=(60, 46, 42)):
        for t in np.linspace(c - 0.5, c + 0.5, 4):
            m.box("wood", t - 0.025, t + 0.025, 6.9, 8.6, -0.06, -0.02, "k")


def _registry_side(m, f):
    for t, w in SIDES[f.length < 5]:
        _split_window(m, t, w, 1.5)
        _wide_window(m, t, w)


SIDES = {True: ((1.5, 1.95),), False: ((3.2, 2.45), (11.5, 2.4))}


def _registry():
    line, right = ((104.3, -325.7), (99.0, -318.0)), ((100.8, -316.5), (92.1, -306.0))
    common = {"photos": ["Fachada de Reniec, cusco 01.jpg", "Qhaswa Raymi 2025, Carnavales Cusco 25.jpg", "Qhaswa Raymi 2025, Carnavales Cusco 26.jpg"], "datum": REGISTRY, "eave": 8.65, "eaves": wide_eaves(0.9, 0.2, CLEAN, None), "wall": CLEAN, "joinery": (34, 30, 32), "high": 0}
    windows = lambda spots: {"openings": [o for t, w in spots for o in (("window", t, w, 1.5, 4.9, (44, 34, 32), {"panes": (3, 3)}), ("window", t, w, 6.92, 8.12, (34, 30, 32), {"panes": (4, 1)}))]}
    foot = lambda b: {"bands": [(0, b, -0.9, 0.85, 0.05, "smooth", ANDESITE)]}
    length = 9.35 - PORCH
    return [
        {**common, **windows(SIDES[True]), **foot(3.0), "name": "Registry office, left end", "line": along(*line, 0, PORCH), "draw": _registry_side},
        {
            **common, "name": "Registry office, porch", "line": along(*line, PORCH, 9.348), "eaves": None, "draw": _registry_porch,
            "bands": [(0, SPOT(5.15), -0.9, 0.85, 0.05, "smooth", ANDESITE), (SPOT(12.65), length, -0.9, 0.85, 0.05, "smooth", ANDESITE)],
            "cuts": [box(SPOT(7.6), -2, SPOT(10.4), 4.95)],
            "flat": [(0, length, 8.6, 9.5, CLEAN, 0.03), (SPOT(6), SPOT(12), 9.5, 10.1, CLEAN, 0.03), (SPOT(5.15), SPOT(12.65), -0.5, 6.5, ANDESITE, 0.28), (SPOT(7.0), SPOT(10.95), 6.0, 9.75, ANDESITE, 0.2), (SPOT(7.6), SPOT(10.4), 0.4, 4.95, (40, 36, 38), 0.32), (SPOT(8.2), SPOT(9.85), 6.7, 8.7, (62, 56, 56), 0.3)],
        },
        {**common, **foot(2.35), "name": "Registry office, step in the wall", "line": (line[1], right[0])},
        {**common, **windows(SIDES[False]), **foot(13.7), "name": "Registry office, right end", "line": right, "draw": _registry_side},
    ]


# ---------------------------------------------------------------- white modern houses on Calle Almagro

SLIT = (52, 60, 86)


def _fascia(m, f):
    """A broad white board under the tiles, all round the corner."""
    reach = 1.15
    a, b = (0.0, f.length + reach) if f.length < 20 else (-reach, f.length)
    with painted(m, plaster=(234, 237, 238)):
        m.box("plaster", a, b, f.top - 1.55, f.top - 0.32, -reach, -reach + 0.1, "")
        m.quad("plaster", [[a, f.top - 1.5, -reach], [b, f.top - 1.5, -reach], [b, f.top - 1.5, 0], [a, f.top - 1.5, 0]], [0, -1, 0], [[a, 0], [b, 0], [b, 1], [a, 1]])


def _slit_house():
    """The upper corner of Almagro. The avenue side is read off one long view; on Almagro only the rhythm is known."""
    slits = lambda spots, foot: [o for t in spots for o in (("window", t, 0.55, 3.75, 7.9, SLIT, {"panes": (1, 3)}), ("window", t, 0.55, foot, 3.15, SLIT, {"panes": (1, 2)}))]
    common = {"photos": ["El Sol Avenue, Cusco.jpg", "CALLE ALMAGRO 122 \"NUCLEO HISTORICO\" 01.jpg"], "datum": (54.6, -262.2, 0.0), "eave": 8.9, "eaves": wide_eaves(1.2, 0.28, (234, 237, 238), None), "wall": (226, 231, 234), "joinery": SLIT, "high": 0, "draw": _fascia}
    return [
        {**common, "name": "White house with slit windows, Avenida El Sol", "line": along((69.2, -279.7), (53.4, -263.2), 7.1, 22.85), "openings": slits((1.25, 3.8, 9.6, 12.2), 0.9), "flat": [(0, 16.9, 7.35, 8.6, (234, 237, 238), 1.15)]},
        {**common, "name": "White house with slit windows, Calle Almagro", "line": ((53.4, -263.2), (33.9, -281.7)), "openings": slits([t + s for t in (4.8, 13.4, 22.0) for s in (-1.3, 1.3)], 1.6), "flat": [(-1.15, 26.9, 7.35, 8.6, (234, 237, 238), 1.15)]},
    ]


def _tall_house():
    """Three storeys of narrow blue windows, seen aslant above the corner house."""
    slit = (44, 74, 104)
    return {
        "name": "Tall white house, Calle Almagro", "photos": HOUSE, "line": ((5.4, -288.7), (14.8, -279.3)), "eave": 11.1, "eaves": wide_eaves(1.0, 0.3, (150, 150, 148), None), "wall": (238, 240, 240), "joinery": slit, "base": "rubble", "high": 3.2, "base_tone": (150, 130, 106),
        "openings": [*(("window", t, 0.5, u0, u1, slit, {"panes": (1, 2)}) for t in (8.7, 10.4, 12.2) for u0, u1 in ((8.55, 10.1), (5.75, 8.15))), ("window", 6.1, 0.5, 7.9, 9.7, slit, {"panes": (1, 2)}), *(("window", t, 0.35, 3.9, 4.6, slit, {"panes": (1, 1)}) for t in (8.8, 11.0)), ("window", 5.0, 0.6, 4.0, 5.4, slit, {"panes": (1, 1)})],
    }


FRONTS = [
    _main("north wing", 0.0, MID[0], _north_wing), _main("middle", *MID, _middle_here), _main("south wing", MID[1], LONG, _south_wing),
    _corner("north", (77.2, -251.3), (83.9, -259.4)), _corner("south", (128.5, -312.3), (135.7, -321.0)), _flank(),
    _short("north", (83.9, -259.4), (86.3, -257.4)), _short("south", (130.4, -310.7), (128.5, -312.3)),
    _bank_front(), _bank_flank(), _strip(), _municipal(), _wing(), _wing_end(), _colegio(), _colegio_end(), _hooded_house(), _alley_side(), _balcony_house(),
    _corner_sol(), _upper_almagro(), _lower_almagro(), *_registry(), *_slit_house(), _tall_house(),
]
