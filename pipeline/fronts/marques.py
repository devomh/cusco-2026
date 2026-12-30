"""Calle Marqués, San Bernardo, Garcilaso, Santa Teresa, Plateros, Parque de la Madre and Plaza San Francisco.

Most places were measured: the camera of a photograph was found from mapped corners and its pixels cast back onto the
walls. Good to about 0.3 m in the photographed middle, to a metre or two at the far ends of long rows; heights to 5-10 %.
Fronts of one building count their heights from one point (zero), so storeys and eaves stay level on a sloping street.
Where two houses of different height share an outline on the map, the lower one draws its own eave (low_eave).
Lettering only on the Antojitos sign.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from arcade import arch, linear

from .parts import iron_rail, leaves, portal

AVERAGE = {"plaster": (226, 220, 206), "wood": (170, 165, 160), "smooth": (138, 122, 111), "inca": (114, 100, 92), "rubble": (134, 120, 104), "metal": (235, 235, 235)}
WHITE, GREY, BLACK, DARK = (236, 235, 230), (104, 106, 112), (34, 36, 40), (52, 38, 32)
STONE = (142, 114, 101)  # the reddish andesite of the portals
TILES = (132, 94, 75)


# ---------------------------------------------------------------- pieces


def paint(m, **colours):
    m.tint = {**m.tint, **{k: linear(*c) / linear(*AVERAGE[k]) for k, c in colours.items()}}


def zero(line, t=0.0):
    """The street in front of a wall, t metres along it: where all fronts of one building count their heights from."""
    (p, _), q = along(line, t, t), np.subtract(*line[::-1])
    x, n = np.array(p) + 0.6 * np.array([q[1], -q[0]]) / np.hypot(*q)
    return float(x), float(n), 0.0


def low_eave(m, f, t0, t1, u, boards, beams, reach=0.62, pitch=0.42, gap=0.62, closed=(False, True)):
    """An eave at u, below the one that the mapped building has: the wall above it is cut away (see lowered) and a steeper
    roof runs up under the main one. closed: the sides on which the next front stands higher and shows a gable."""
    import city  # it imports this package itself

    deep, up = (f.top - u) / (1 - city.PITCH), lambda d: u + d
    paint(m, wood=boards, plaster=WHITE)
    m.quad("wood", [[t0, u - reach * pitch - 0.03, -reach], [t1, u - reach * pitch - 0.03, -reach], [t1, u - 0.03, 0], [t0, u - 0.03, 0]], [0, -1, -0.4], [[t0, 0], [t1, 0], [t1, reach], [t0, reach]])
    if beams:
        for t in np.arange(t0 + 0.2, t1, gap):
            m.stamp(("rafter", beams, reach, pitch), lambda model: city.rafter(model, beams, reach, pitch), t, u)
    row = SimpleNamespace(add=lambda material, v, *more: m.add(material, np.asarray(v) + [t0, 0, 0], *more))
    city.Near.eave(row, 0, t1 - t0, t1 - t0, u, reach, pitch)
    m.quad("roof", [[t0, up(0), 0], [t1, up(0), 0], [t1, up(deep), deep], [t0, up(deep), deep]], [0, 0.7, -0.7], [[t0, 0], [t1, 0], [t1, deep * 1.4], [t0, deep * 1.4]], (0.95, 0.88, 0.84))
    for t, side, wanted in ((t0, 1, closed[0]), (t1, -1, closed[1])):
        if wanted:
            m.add("plaster", [[t, u, 0], [t, f.top, 0], [t, up(deep), deep]], np.tile([side, 0, 0], (3, 1)), [[0, u], [0, f.top], [deep, up(deep)]], [[0, 1, 2]])


def lowered(t0, t1, u, top, boards, reach=0.62, pitch=0.42):
    """What a low eave needs in its front: the cut in the wall, and its look from far away."""
    edge = u - reach * pitch
    return {"eaves": None, "cuts": [box(t0 - 0.5, u, t1 + 0.5, top + 1)]}, [(t0, t1, u, top, TILES, 0.05), (t0, t1, edge, u, boards, 0.04), (t0, t1, edge - 0.06, edge + 0.06, TILES, reach)]


def strut(m, t, low, top, reach=0.56, half=0.05):
    """A curved bracket carrying the eave: its outline lies across the wall."""
    p = np.array([(0, low), (-0.11, low), (-0.11, low + (top - low) * 0.42), (-reach * 0.55, top - 0.42), (-reach, top - 0.4), (0, top - 0.12)])  # d, u
    for side in (-1, 1):
        m.add("wood", np.column_stack([np.full(6, t + side * half), p[:, 1], p[:, 0]]), np.tile([side, 0, 0], (6, 1)), p[:, ::-1], [[0, 1, 2], [0, 2, 5], [2, 3, 5], [3, 4, 5]])
    for a, b in zip(p[:4], p[1:5]):
        way = b - a
        n = np.array([0, way[0], -way[1]]) / np.hypot(*way)
        m.quad("wood", [[t - half, a[1], a[0]], [t + half, a[1], a[0]], [t + half, b[1], b[0]], [t - half, b[1], b[0]]], n, [[0, 0], [0, 0.1], [0.4, 0.1], [0.4, 0]])


def gallery(m, t0, t1, floor, rail, colour, reach=0.6, board=0.0, bars="wood", posts=1, roof=None, glass=False, fringe=False, gap=None):
    """A balcony. board: height of its closed lower part; bars: wood, turned, iron or lattice; roof: its posts go up to here."""
    paint(m, wood=colour)
    low = floor + board
    m.box("wood", t0, t1, floor - 0.12, floor, -reach, 0.05)
    m.box("wood", t0 - 0.03, t1 + 0.03, floor - 0.2, floor - 0.12, -reach + 0.05, 0.0, "k")
    m.box("wood", t0 - 0.03, t1 + 0.03, rail - 0.07, rail, -reach - 0.03, -reach + 0.08)
    if board:
        m.box("wood", t0, t1, floor, low, -reach + 0.02, -reach + 0.05)
        m.box("wood", t0, t1, low - 0.05, low + 0.02, -reach - 0.01, -reach + 0.07)
        count = max(2, round((t1 - t0) / 0.7))
        for k in range(count):
            a, b = (t0 + (t1 - t0) * (k + x) / count for x in (0.1, 0.9))
            m.box("wood", a, b, floor + 0.08, low - 0.1, -reach, -reach + 0.02, "k")
    for t in np.linspace(t0 + 0.05, t1 - 0.05, posts + 1):
        m.box("wood", t - 0.05, t + 0.05, floor, roof or rail + 0.08, -reach, -reach + 0.1, "b")
    gap = gap or {"wood": 0.13, "turned": 0.17, "iron": 0.12, "lattice": 0.2}[bars]
    for t in np.arange(t0 + 0.16, t1 - 0.08, gap):
        if bars == "turned":
            h = rail - 0.07 - low
            m.turned("wood", t, -reach + 0.05, [(r, low + h * k) for r, k in ((0.025, 0), (0.05, 0.2), (0.022, 0.45), (0.045, 0.7), (0.025, 1))], 5)
        elif bars == "wood":
            m.box("wood", t - 0.022, t + 0.022, low, rail - 0.07, -reach + 0.02, -reach + 0.064, "bu")
        else:
            m.box("metal", t - 0.01, t + 0.01, low, rail - 0.07, -reach + 0.03, -reach + 0.05, "bu")
            if bars == "lattice":  # scrolled ironwork, seen from the street as knots between the bars
                for u in (low + (rail - low) * k for k in (0.2, 0.5, 0.78)):
                    m.slab("metal", Polygon([(t - 0.09, u), (t, u - 0.07), (t + 0.09, u), (t, u + 0.07)]).difference(box(t - 0.03, u - 0.025, t + 0.03, u + 0.025)), -reach + 0.03, -reach + 0.045, back=False)
    for t in (t0, t1 - 0.05):  # the ends
        m.box("wood", t, t + 0.05, rail - 0.06, rail, -reach + 0.08, 0.02, "fk")
        if board:
            m.box("wood", t + 0.01, t + 0.04, floor, low, -reach + 0.05, 0.0, "fk")
        for d in np.arange(-reach + 0.2, -0.05, 0.15):
            m.box("wood", t + 0.012, t + 0.038, low, rail - 0.06, d - 0.013, d + 0.013, "bu")
    if roof:
        m.box("wood", t0 - 0.05, t1 + 0.05, roof - 0.12, roof, -reach - 0.05, 0.0, "k")
        for t in (t0, t1 - 0.08):
            m.box("wood", t, t + 0.08, floor, roof, -0.08, 0.0, "k")
    if glass:
        for a, b in zip(*(np.linspace(t0 + 0.05, t1 - 0.05, posts + 1)[k:][:posts] for k in (0, 1))):
            m.box("glass", a + 0.05, b - 0.05, rail, roof - 0.12, -reach + 0.04, -reach + 0.05, "lrbu")
        for t in (t0 + 0.02, t1 - 0.04):
            m.box("glass", t, t + 0.02, rail, roof - 0.12, -reach + 0.1, -0.08, "fkbu")
    if fringe:  # a row of points under the floor
        n = round((t1 - t0) / 0.24)
        teeth = [(t0, floor - 0.1)] + [(t0 + (t1 - t0) * (k + 0.5 * h) / n, floor - (0.24 if h else 0.12)) for k in range(n) for h in (0, 1)] + [(t1, floor - 0.12), (t1, floor - 0.1)]
        m.slab("wood", Polygon(teeth), -reach - 0.03, -reach)


def seen(spec, **more):
    """What a gallery looks like from far away."""
    t0, t1, floor, rail, colour = spec[:5]
    more = {**(spec[5] if len(spec) > 5 else {}), **more}
    dim = tuple(int(c * 0.8) for c in colour)
    out = [(t0, t1, floor - 0.15, rail, dim, more.get("reach", 0.6))]
    if more.get("roof"):
        out += [(t0, t1, more["roof"] - 0.12, more["roof"], dim, more.get("reach", 0.6)), (t0, t0 + 0.12, rail, more["roof"], dim, more.get("reach", 0.6)), (t1 - 0.12, t1, rail, more["roof"], dim, more.get("reach", 0.6))]
        if more.get("glass"):
            out.append((t0 + 0.12, t1 - 0.12, rail, more["roof"] - 0.12, (70, 76, 82), more.get("reach", 0.6) - 0.03))
    return out


def galleries(m, specs):
    for t0, t1, floor, rail, colour, *more in specs:
        gallery(m, t0, t1, floor, rail, colour, **(more[0] if more else {}))


def box_balcony(m, t0, t1, floor, sill, head, top, colour, reach=0.9, bays=6, arched=False):
    """A closed wooden balcony: coffered below the sill, glazed up to head, then a frieze of small arches."""
    paint(m, wood=colour)
    dark = {**m.tint, "wood": np.asarray(m.tint["wood"]) * 0.4}
    plain = m.tint
    for t in np.arange(t0 + 0.35, t1, 1.25):
        m.box("wood", t - 0.09, t + 0.09, floor - 0.38, floor - 0.12, -reach + 0.12, 0.0, "k")
    for u0, u1, out in ((floor - 0.12, floor + 0.06, 0.08), (sill - 0.07, sill + 0.05, 0.05), (head, head + 0.1, 0.04), (top - 0.14, top, 0.08)):
        m.box("wood", t0 - out, t1 + out, u0, u1, -reach - out, 0.0, "k")
    m.tint = dark
    m.box("wood", t0, t1, floor + 0.06, sill - 0.07, -reach + 0.03, 0.0, "k")
    m.box("wood", t0, t1, head + 0.1, top - 0.14, -reach + 0.03, 0.0, "k")
    m.tint = plain
    m.box("glass", t0 + 0.05, t1 - 0.05, sill, head, -reach + 0.06, 0.0, "kbu")
    posts, w, tall = np.linspace(t0, t1, bays + 1), (t1 - t0) / bays, (sill - floor - 0.13) / 2
    for t in posts:
        m.box("wood", max(t - 0.06, t0), min(t + 0.06, t1), floor, top - 0.1, -reach - 0.01, -reach + 0.1, "bu")
    for a in posts[:-1]:
        for x0, x1 in ((0.08, w / 2 - 0.03), (w / 2 + 0.03, w - 0.08)):  # coffers
            for k in (0, 1):
                u = floor + 0.08 + k * tall
                m.box("wood", a + x0, a + x1, u + 0.03, u + tall - 0.04, -reach, -reach + 0.03, "k")
        if arched:
            light = box(a + 0.06, sill, a + w - 0.06, head)
            m.slab("wood", light.difference(arch(a + w / 2, w / 2 - 0.1, head - w / 2, w / 2 - 0.14, sill)), -reach + 0.01, -reach + 0.05, back=False)
        m.box("wood", a + w / 2 - 0.03, a + w / 2 + 0.03, sill, head, -reach + 0.02, -reach + 0.06, "kbu")
        for k in (1, 2):
            u = sill + (head - sill) * k / 3
            m.box("wood", a + 0.06, a + w - 0.06, u - 0.02, u + 0.02, -reach + 0.025, -reach + 0.06, "klr")
    n, low, high = max(2, round((t1 - t0) / 0.42)), head + 0.1, top - 0.14
    s, rows = (t1 - t0) / n, 2 if high - low > 0.9 else 1
    half, h = s * 0.33, (high - low) / rows
    crown = [(-half, 0.06), (half, 0.06), (half, h - 0.08 - half), (half * 0.6, h - 0.08 - half * 0.25), (0, h - 0.08), (-half * 0.6, h - 0.08 - half * 0.25), (-half, h - 0.08 - half)]
    niches = unary_union([Polygon([(c + x, low + k * h + u) for x, u in crown]) for c in t0 + s * (np.arange(n) + 0.5) for k in range(rows)])
    m.slab("wood", box(t0, low, t1, high).difference(niches), -reach - 0.01, -reach + 0.03, back=False)
    for t in (t0, t1 - 0.06):  # corner posts at the wall
        m.box("wood", t, t + 0.06, floor, top - 0.1, -0.1, 0.0, "k")


def boxed(t0, t1, floor, sill, head, top, colour, reach=0.9, **_):
    dim = tuple(int(c * 0.75) for c in colour)
    return [(t0, t1, floor - 0.1, sill, dim, reach), (t0, t1, sill, head, (62, 66, 72), reach - 0.02), (t0, t1, head, top, dim, reach)]


def quoins(m, t, side, u0, u1, tone, wide=0.5):
    """Blocks of alternating length beside an opening whose edge is at t."""
    paint(m, smooth=tone)
    short = max(wide * 0.68, wide - 0.25)
    m.box("smooth", *sorted((t, t + side * short)), u0, u1, -0.055, 0.0, "k")
    for k, (a, b) in enumerate(zip(*(np.linspace(u0, u1, round((u1 - u0) / 0.42) + 1)[x:] for x in (0, 1)))):
        m.box("smooth", *sorted((t, t + side * (wide if k % 2 else short))), a + 0.008, b - 0.008, -0.07, 0.0, "k")


def awning(m, t0, t1, u, reach=0.75, colour=(176, 164, 142), scallops=False):
    paint(m, plaster=colour)
    m.quad("plaster", [[t0, u - 0.3, -reach], [t1, u - 0.3, -reach], [t1, u, 0], [t0, u, 0]], [0, 1, -0.4], [[t0, 0], [t1, 0], [t1, 0.8], [t0, 0.8]])
    m.quad("plaster", [[t0, u - 0.33, -reach], [t1, u - 0.33, -reach], [t1, u - 0.03, 0], [t0, u - 0.03, 0]], [0, -1, 0.4], [[t0, 0], [t1, 0], [t1, 0.8], [t0, 0.8]])
    n = round((t1 - t0) / 0.22) if scallops else 1
    edge = [(t0, u - 0.3)] + [(t0 + (t1 - t0) * (k + x) / n, u - 0.46 + (0.07 if x in (0, 1) else 0)) for k in range(n) for x in ((0, 0.3, 0.7, 1) if scallops else (0, 1))] + [(t1, u - 0.3)]
    m.slab("plaster", Polygon(edge).buffer(0), -reach - 0.01, -reach + 0.01)


def stains(m, seed, t0, t1, u0, u1, count, colour, spare=()):
    """Small flakes, in clusters, where the whitewash has come off; spare: boxes (openings) to keep clear."""
    random = np.random.default_rng(seed)
    paint(m, plaster=colour)
    a = np.arange(5) * np.pi * 0.4
    nests = np.column_stack([random.uniform(t0, t1, count // 25), (u0 + u1) / 2 + (u1 - u0) * random.normal(0, 0.18, count // 25)])
    for (t, u), size in zip(nests[random.integers(len(nests), size=count)] + random.normal(0, 1, (count, 2)) * [0.45, 0.22], random.gamma(2.2, 0.011, count)):
        if t0 + 0.05 < t < t1 - 0.05 and u0 < u < u1 and not any(a0 - 0.1 < t < a1 + 0.1 and b0 - 0.1 < u < b1 + 0.1 for a0, a1, b0, b1 in spare):
            r = size * random.uniform(0.5, 1.4, 5)
            p = np.column_stack([t + r * 1.3 * np.cos(a), u + r * np.sin(a), np.full(5, -0.006)])
            m.add("plaster", p, np.tile([0, 0, -1], (5, 1)), p[:, :2], [[0, 1, 2], [0, 2, 3], [0, 3, 4]])


class Stretched:
    """A model on which everything is drawn wider and higher around t = c, u = 0."""

    def __init__(self, m, c, x, y):
        self.__dict__.update(m=m, c=c, x=x, y=y)

    def __getattr__(self, name):
        return getattr(self.m, name)

    def __setattr__(self, name, value):
        setattr(self.m, name, value)

    def t(self, t):
        return self.c + (t - self.c) * self.x

    def box(self, material, t0, t1, u0, u1, *more):
        self.m.box(material, self.t(t0), self.t(t1), u0 * self.y, u1 * self.y, *more)

    def slab(self, material, shape, *more, **options):
        self.m.slab(material, scale(shape, self.x, self.y, origin=(self.c, 0)), *more, **options)

    def turned(self, material, t, d, profile, *more):
        self.m.turned(material, self.t(t), d, [(r, u * self.y) for r, u in profile], *more)


def edge(tone):
    """A door set straight into the wall: a hair of trim closes the joint between the plinth and the opening."""
    return {"frame": "plaster", "tone": tone, "wide": 0.02}


def lining(m, f, name):
    """What the openings of a front lack: frames that stand out from the plinth, their colour on the sides of the hole, sills."""
    for kind, t, w, u0, u1, *more in OPENINGS[name]:
        look = more[1] if len(more) > 1 else {}
        entrance = kind in ("door", "gate", "shop", "open")
        frame, tone, wide = look.get("frame", "stone" if entrance and kind != "open" else None), look.get("tone"), look.get("wide", 0.18)
        foot = max(f.street(t - w / 2), f.street(t + w / 2)) if entrance or look.get("from") == "street" else 0
        rise = (w / 2 if look.get("arched") is True else look.get("arched") or 0) if entrance else 0
        shape = lambda x: arch(t, w / 2 + x, foot + u1 - rise, rise + x, foot + u0) if rise else box(t - w / 2 - x, foot + u0, t + w / 2 + x, foot + u1 + x)
        if entrance:
            m.tint = {}
            m.box("smooth", t - w / 2, t + w / 2, foot - 0.3, foot + max(u0, 0.01) + 0.005, -0.11, 0.3, "k")
            material = {"stone": "smooth", "plaster": "plaster", "wood": "wood"}.get(frame)
            if not material or (material == "plaster" and not tone):
                continue
            if tone or material == "wood":
                paint(m, **{material: tone or more[0]})
            for s in (-1, 1) if wide > 0.1 else ():  # on a slope the frame goes on down to the street
                m.box(material, *sorted((t + s * w / 2, t + s * (w / 2 + wide))), foot - 0.35, foot, -0.06, 0.0, "k")
            if wide > 0.03:
                m.slab(material, shape(wide).difference(shape(0)), -0.06, -0.045, back=False)
            m.slab(material, shape(0).difference(shape(-0.012)), -0.055, 0.2, back=False)
        elif kind in ("window", "shutter") and frame == "wood":
            paint(m, wood=tone or more[0])
            hole = shape(0)
            m.slab("wood", hole.difference(hole.buffer(-0.015, join_style="mitre")), -0.03, 0.17 if foot else 0.1, back=False)


def jambs(m, f, tone, *doors):
    """Stone at the sides of doorways (t, width, height), where the plaster would show, and a dark passage behind."""
    paint(m, smooth=tone, wood=(20, 17, 15))
    for t, w, high in doors:
        foot = max(f.street(t - w / 2), f.street(t + w / 2))
        hole = box(t - w / 2, foot - 0.4, t + w / 2, foot + high)
        rim = hole.difference(hole.buffer(-0.012, join_style="mitre"))
        m.slab("smooth", rim, -0.04, 0.23, back=False)
        m.slab("wood", rim, 0.23, 0.52, back=False)
        m.slab("wood", hole, 0.49, 0.52, back=False)


def step(t0, t1, tops, material, tone=None, foot=-0.7, depth=0.05, ground=(0.0, 0.0)):
    """Masonry with a broken upper edge, as bands. ground: the street at both ends, if the tops are counted from it."""
    w, rise = (t1 - t0) / len(tops), (ground[1] - ground[0]) / len(tops)
    return [(t0 + k * w, t0 + (k + 1) * w, foot + min(ground), round(top + ground[0] + (k + 0.5) * rise, 3), depth, material, tone) for k, top in enumerate(tops)]


def along(line, a, b):
    """Part of a wall, from a to b metres along it."""
    p, q = np.array(line, float)
    way = (q - p) / np.hypot(*(q - p))
    return tuple(p + way * a), tuple(p + way * b)


# ---------------------------------------------------------------- San Bernardo 215, the corner of Marqués

CORNER_EDGE = ((-110.99, -236.43), (-120.40, -234.51))
MARQUES_SOUTH = ((-120.40, -234.51), (-143.21, -249.90))
YELLOWED = (222, 208, 174)
OLD_EAVE = {"reach": 0.9, "pitch": 0.35, "boards": (112, 88, 68), "beams": (74, 54, 42), "gap": 0.5}
BARE_EAVE = {**OLD_EAVE, "boards": (168, 140, 106), "beams": (132, 104, 76)}
OLD_WOOD = (58, 42, 36)
BLOCK = zero(MARQUES_SOUTH)  # number 215 and the dressed-stone house share one eave, 9 m above this corner
CORNER = [(3.4, 6.25, 4.3, 5.42, OLD_WOOD, {"board": 0.46, "posts": 1, "reach": 0.6, "bars": "turned"})]
HOUSE_215 = [(3.6, 6.2, 4.85, 6.0, OLD_WOOD, {"board": 0.5, "reach": 0.62, "bars": "turned"}), (2.2, 5.0, 4.85, 6.0, OLD_WOOD, {"board": 0.5, "reach": 0.62, "bars": "turned"})]


def _corner(m, f):
    galleries(m, CORNER)
    paint(m, wood=(66, 48, 38), plaster=(206, 188, 148))
    m.box("wood", 3.2, 6.45, 2.5, 2.8, -0.13, 0.05, "k")  # the beam over the door
    for a, b in ((0, 3.4), (6.25, f.length)):
        m.box("plaster", a, b, 4.06, 4.16, -0.07, 0.0, "k")
    clear = [(3.3, 6.4, 0, 9), (7.5, 9.2, -1, 2.5)]
    stains(m, 1, 0, 9.6, 4.2, 7.6, 1500, (196, 170, 136), clear)
    stains(m, 2, 0, 9.6, 0.9, 4.0, 900, (204, 178, 128), clear)
    lining(m, f, "San Bernardo 215, corner")


def _house_215(m, f):
    galleries(m, HOUSE_215[:1])
    for a, b in ((3.3, 6.2), (7.6, 10.4)):
        awning(m, a, b, f.street((a + b) / 2) + 2.95, 0.7)
    stains(m, 3, 0, 8, 4.3, 6.9, 1300, (204, 180, 142), [(3.5, 6.3, 4, 8)])
    stains(m, 4, 0, f.length, 4.6, 8.4, 450, (206, 180, 128), [(3.5, 6.3, 4, 8)])
    lining(m, f, "San Bernardo 215, on Marqués")


def _gate_215(m, f):
    galleries(m, HOUSE_215[1:])
    _arm(m, 3.55, 8.08, 0.81)
    jambs(m, f, (112, 88, 76), (3.7, 1.95, 3.0))
    stains(m, 5, 0, f.length, 4.7, 8.4, 250, (206, 180, 128), [(2.1, 5.1, 4, 8)])
    lining(m, f, "San Bernardo 215, stone gate on Marqués")


def _corner_houses():
    glazed = {"frame": "wood", "wide": 0.08, "panes": (4, 4)}
    plain = {"frame": "plaster", "wide": 0.14, "tone": (222, 204, 160)}
    sides = {"frame": "plaster", "wide": 0.22, "tone": (222, 208, 170)}
    marques = {
        "photos": ['CALLE MARQUEZ - SAN BERNARDO 215 "NUCLEO HISTORICO" 02.jpg', 'CALLE MARQUEZ - SAN BERNARDO 215 "NUCLEO HISTORICO" 01.jpg'],
        "datum": BLOCK,
        "eave": 9.0,
        "eaves": BARE_EAVE,
        "wall": (234, 220, 176),
        "joinery": DARK,
        "high": 0,
    }
    return [
        {
            "name": "San Bernardo 215, side wall",  # only its last metres show; the low house beyond them does not
            "photos": ['CALLE MARQUEZ - SAN BERNARDO 215 "NUCLEO HISTORICO" 01.jpg'],
            "line": along(((-98.51, -252.92), CORNER_EDGE[0]), 15.1, 20.68),
            "datum": BLOCK,
            "eave": 9.0,
            "eaves": BARE_EAVE,
            "wall": YELLOWED,
            "high": 0,
            "bands": [(0, 5.6, -1.2, 0.45, 0.03, "plaster", (92, 92, 98)), (0, 5.6, 4.06, 4.16, 0.06, "plaster", (206, 188, 148))],
        },
        {
            "name": "San Bernardo 215, corner",
            "photos": ['CALLE MARQUEZ - SAN BERNARDO 215 "NUCLEO HISTORICO" 01.jpg'],
            "line": CORNER_EDGE,
            "datum": BLOCK,
            "eave": 9.0,
            "eaves": BARE_EAVE,
            "wall": YELLOWED,
            "joinery": DARK,
            "high": 0,
            "openings": [
                ("gate", 4.8, 1.95, 0, 2.65, (58, 44, 42), sides),
                ("door", 8.35, 1.4, 0, 2.35, (58, 40, 36), plain),
                ("window", 4.8, 1.6, 4.32, 7.05, (74, 46, 36), glazed),
            ],
            "bands": [(0, 3.4, -1.1, 0.75, 0.03, "plaster", (92, 92, 98)), (6.2, 7.4, -1.0, 0.85, 0.03, "plaster", GREY), (9.3, 9.6, -0.9, 0.95, 0.03, "plaster", GREY)],
            "draw": _corner,
            "flat": [*seen(CORNER[0]), (3.2, 6.45, 2.5, 2.8, (66, 48, 38))],
        },
        {
            **marques,
            "name": "San Bernardo 215, on Marqués",
            "eaves": {**WHITE_EAVE, "reach": 0.9},
            "line": along(MARQUES_SOUTH, 0, 10.4),
            "openings": [
                ("door", 4.6, 1.3, 0, 2.5, OLD_WOOD, plain),
                ("door", 9.0, 1.4, 0, 2.5, OLD_WOOD, plain),
                ("window", 4.9, 1.35, 4.87, 7.35, (104, 58, 42), {**glazed, "panes": (2, 4)}),
            ],
            "bands": [
                *step(0, 3.2, (0.95, 0.95), "plaster", GREY, depth=0.03, ground=(0, 0.13)),
                *step(3.2, 10.4, (1.0, 1.15, 0.9, 1.1, 1.35, 1.2, 1.25, 1.55, 1.75), "rubble", ground=(0.13, 0.5)),
            ],
            "draw": _house_215,
            "flat": [*seen(HOUSE_215[0]), (3.3, 6.2, 2.6, 3.0, (176, 164, 142), 0.6), (7.6, 10.4, 2.85, 3.25, (176, 164, 142), 0.6)],
        },
        {
            **marques,
            "name": "San Bernardo 215, stone gate on Marqués",
            "eaves": {**WHITE_EAVE, "reach": 0.9},
            "line": along(MARQUES_SOUTH, 10.4, 16.9),  # another piece of the same house on the map
            "openings": [
                ("gate", 3.7, 1.95, 0, 3.0, (74, 46, 42), {"frame": None, "studs": True}),
                ("window", 3.6, 1.6, 4.87, 7.5, (70, 50, 42), glazed),
            ],
            "bands": [
                (0, 0.9, -0.3, 2.0, 0.05, "rubble", None),
                (0.9, 1.5, -0.3, 3.7, 0.05, "inca", (128, 98, 82)),
                (1.5, 5.95, -0.3, 4.55, 0.05, "inca", (128, 98, 82)),
                (5.95, 6.5, -0.3, 3.7, 0.03, "plaster", (214, 196, 140)),
            ],
            "draw": _gate_215,
            "flat": seen(HOUSE_215[1]),
        },
    ]


# ---------------------------------------------------------------- the house with the dressed-stone upper floor

ASHLAR, SEAM, BUFF = (178, 152, 130), (116, 94, 82), (230, 212, 152)
LITTLE, BLUISH = (74, 60, 54), (88, 100, 108)  # the balconies; those of the upper bays are painted
STONE_FLOOR = 5.9


def ashlar_bay(m, f, t0, t1, floor, colour):
    """One bay: joints of the upper wall, pilasters, and two windows with balconies on carved brackets."""
    top, w = f.top - 0.55, t1 - t0
    at = [t0 + w * 0.21, t0 + w * 0.79]
    paint(m, smooth=SEAM)
    rows = np.arange(floor + 0.35, top, 0.5)
    for k, u in enumerate(rows):
        m.quad("smooth", [[t0, u, -0.055], [t1, u, -0.055], [t1, u + 0.025, -0.055], [t0, u + 0.025, -0.055]], [0, 0, -1], [[0, 0], [w, 0], [w, 0.02], [0, 0.02]])
        for t in np.arange(t0 + (0.9 if k % 2 else 0.4), t1, 1.0):
            if min(abs(t - c) for c in at) > 0.75:
                m.quad("smooth", [[t, u, -0.055], [t + 0.02, u, -0.055], [t + 0.02, min(u + 0.5, top), -0.055], [t, min(u + 0.5, top), -0.055]], [0, 0, -1], [[0, 0], [0.02, 0], [0.02, 0.5], [0, 0.5]])
    paint(m, smooth=(160, 134, 116), plaster=BUFF)
    for t in (t0 + 0.3, t1 - 0.3):
        m.box("smooth", t - 0.3, t + 0.3, floor - 0.05, top, -0.14, 0.0, "k")
        m.box("smooth", t - 0.17, t + 0.17, floor + 0.2, top - 0.2, -0.17, -0.14, "k")
        m.box("smooth", t - 0.36, t + 0.36, top - 0.12, top + 0.05, -0.22, 0.0, "k")
        m.box("plaster", t - 0.26, t + 0.26, f.street(t) + 0.95, floor - 0.6, -0.1, 0.0, "k")
        m.box("plaster", t - 0.34, t + 0.34, floor - 0.75, floor - 0.55, -0.2, 0.0, "k")
    m.box("smooth", t0, t1, top + 0.05, top + 0.2, -0.3, 0.0, "k")
    m.box("smooth", t0, t1, top + 0.2, top + 0.34, -0.42, 0.0, "k")
    m.box("plaster", t0, t1, floor - 0.42, floor - 0.28, -0.24, 0.0, "k")
    m.box("plaster", t0, t1, floor - 0.28, floor - 0.12, -0.34, 0.0, "k")
    for c in at:
        paint(m, smooth=(186, 166, 150), plaster=(238, 232, 214))
        for s in (-1, 1):  # frame, hood, brackets
            m.box("smooth", c + s * 0.6 - 0.1, c + s * 0.6 + 0.1, floor, floor + 2.3, -0.12, 0.0, "k")
            m.slab("plaster", Polygon([(c + s * 0.62 - 0.12, floor - 0.12), (c + s * 0.62 + 0.12, floor - 0.12), (c + s * 0.62 + 0.09, floor - 0.8), (c + s * 0.62 - 0.09, floor - 0.8)]), -0.32, 0.0)
            m.box("plaster", c + s * 0.62 - 0.12, c + s * 0.62 + 0.12, floor - 0.44, floor - 0.14, -0.54, 0.0, "k")  # up to the balcony, past the ledge
            m.turned("plaster", c + s * 0.62, -0.3, [(0.02, floor - 0.62), (0.11, floor - 0.5), (0.02, floor - 0.38)], 8)
        m.box("plaster", c - 0.74, c + 0.74, floor + 2.3, floor + 2.4, -0.16, 0.0, "k")
        m.box("plaster", c - 0.84, c + 0.84, floor + 2.4, floor + 2.48, -0.26, 0.0, "k")
        m.box("plaster", c - 0.95, c + 0.95, floor - 0.14, floor, -0.62, 0.0, "k")
        gallery(m, c - 0.85, c + 0.85, floor + 0.08, floor + 0.98, colour, reach=0.55)


def _ashlar_1(m, f):
    lining(m, f, "Marqués, dressed-stone house, first bay")
    ashlar_bay(m, f, 0, f.length, STONE_FLOOR, LITTLE)
    awning(m, 1.2, 9.4, f.street(5.3) + 2.95, 0.5)


def _ashlar_2(m, f):
    lining(m, f, "Marqués, dressed-stone house")
    for k in (0, 1):
        ashlar_bay(m, f, k * f.length / 2, (k + 1) * f.length / 2, STONE_FLOOR, BLUISH)
        awning(m, 2.6 + k * 10.2, 9.5 + k * 10.2, min(f.street(6 + k * 10.2) + 2.95, STONE_FLOOR - 0.45), 0.8, scallops=True)


def _ashlar():
    def house(name, line, bays, colour, more, draw):
        length, floor, eave = float(np.hypot(*np.subtract(*line))), STONE_FLOOR, 9.0
        w = length / bays
        at = [w * (k + x) for k in range(bays) for x in (0.21, 0.79)]
        lights = {"panes": (2, 4), "frame": None}
        return {
            "name": name,
            "photos": ['CALLE MARQUEZ - SAN BERNARDO 215 "NUCLEO HISTORICO" 01.jpg', "Strato Marqués en Kusko.jpg", "Strato Marqués (Kusko) 01.jpg", "Calle Marqués, superposición de épocas históricas.jpg"],
            "line": line,
            "datum": BLOCK,
            "eave": eave,
            "eaves": OLD_EAVE,
            "wall": BUFF,
            "joinery": (62, 92, 78),
            "base": "smooth",
            "high": 0.95 if bays == 2 else 0,
            "base_tone": GREY,
            "openings": [*(("window", c, 1.0, floor + 0.1, floor + 2.3, (62, 92, 78), lights) for c in at), *more],
            "bands": [(0, length, floor - 0.1, eave - 0.2, 0.05, "smooth", ASHLAR), (0, length, floor - 0.42, floor - 0.12, 0.2, "plaster", (236, 222, 172))],
            "draw": draw,
            "flat": [*((c - 0.85, c + 0.85, floor - 0.1, floor + 0.98, colour, 0.55) for c in at), *((k * w + a, k * w + a + 0.6, floor, eave - 0.5, (160, 134, 116), 0.14) for k in range(bays) for a in (0, w - 0.6))],
        }

    shutters = {"frame": "plaster", "tone": (214, 198, 150), "wide": 0.16}
    first = [e for c, w in ((2.2, 2.1), (5.3, 2.0), (8.4, 2.0)) for e in (("shutter", c, w, 0.05, 2.15, (66, 72, 62), {**shutters, "from": "street"}), ("window", c, w, 2.42, 3.1, (206, 190, 146), {"from": "street", "panes": (2, 1)}))]
    rest = [  # the ledge is level while the street climbs: the last doors are lower
        *(("shop", t, w, 0, high, BLACK, {**shutters, "inside": k}) for k, (t, w, high) in enumerate(((4.0, 2.0, 2.4), (7.0, 1.6, 2.4), (14.2, 2.0, 2.4), (17.2, 1.6, 2.35)))),
        *(("door", t, 0.9, 0, high, (70, 48, 38), shutters) for t, high in ((9.0, 2.4), (19.2, 2.2))),
    ]
    return [
        house("Marqués, dressed-stone house, first bay", along(MARQUES_SOUTH, 16.9, 27.51), 1, LITTLE, first, _ashlar_1),
        house("Marqués, dressed-stone house", ((-143.21, -249.90), (-160.87, -260.11)), 2, BLUISH, rest, _ashlar_2),
    ]


# ---------------------------------------------------------------- the pale blue house with green balconies, and the white one with the carved balcony

SCHOOL_LEFT = ((-160.87, -260.11), (-189.42, -277.07))
SCHOOL_ZERO = zero(SCHOOL_LEFT, 33.2)  # number 263 and the white house to its left share one roof
WHITE_EAVE = {"boards": (236, 230, 206), "beams": (232, 224, 198), "gap": 0.5}
GREEN, PALE = (42, 62, 53), (186, 206, 210)
GREENS = [(c - 0.78, c + 0.78, 3.73, 4.95, GREEN, {"bars": "lattice", "reach": 0.42, "gap": 0.16}) for c in (1.4, 5.6, 8.6, 14.0)]
CARVED = [(2.1, 4.6, 2.66, 3.86, (54, 44, 40), {"board": 0.56, "posts": 1, "reach": 0.75, "fringe": True})]
PALE_EAVE = {"boards": (74, 84, 78), "reach": 0.9, "pitch": 0.35}
PALE_CUT, PALE_FLAT = lowered(0, 17.4, 8.63, 10.1, **PALE_EAVE)


def _pale(m, f):
    paint(m, metal=GREEN)
    galleries(m, GREENS)
    _arm(m, 11.6, 7.45, 0.84)
    lining(m, f, "Marqués, pale blue house")
    low_eave(m, f, 0, f.length, 8.63, beams=(44, 54, 50), gap=0.4, **PALE_EAVE)
    paint(m, plaster=(112, 128, 132))
    clear = [(a + 0.13, b - 0.13) for a, b, *_ in GREENS]
    for k, u in enumerate(np.arange(5.02, 7.7, 0.45)):  # joints drawn on the plaster
        ends = [0.0, *(x for a, b in clear for x in ((a, b) if u < 6.6 else ())), f.length]
        for a, b in zip(ends[::2], ends[1::2]):
            m.box("plaster", a, b, u, u + 0.018, -0.026, -0.02, "k")
            for t in np.arange(0.35 + 0.6 * (k % 2), f.length, 1.2):
                if a < t < b:
                    m.box("plaster", t, t + 0.018, u, min(u + 0.45, 7.72), -0.026, -0.02, "k")
    paint(m, plaster=(232, 232, 228))
    m.box("plaster", 0, f.length, 4.96, 5.03, -0.05, 0.0, "k")
    foot = f.street(8.8)
    paint(m, smooth=(126, 110, 102))
    m.box("smooth", 6.75, 10.95, foot + 2.95, foot + 3.12, -0.14, 0.0, "k")  # over the stone frame of the shop
    m.box("smooth", 7.7, 9.3, foot + 0.72, foot + 0.86, -0.14, 0.0, "k")
    paint(m, plaster=(238, 238, 234))
    foot = f.street(14.05)
    m.box("plaster", 12.95, 15.15, foot + 3.1, foot + 3.24, -0.16, 0.0, "k")
    m.box("plaster", 13.05, 15.05, foot + 3.0, foot + 3.1, -0.1, 0.0, "k")


def _carved(m, f):
    jambs(m, f, (118, 92, 78), (3.1, 1.9, 2.55))
    galleries(m, CARVED)
    for k, u in enumerate((2.78, 2.91, 3.04)):  # carved foliage in the panels, as an even relief
        for t in np.arange(2.24 + 0.06 * (k % 2), 4.5, 0.12):
            leaf = Polygon([(t - 0.055, u), (t, u - 0.055), (t + 0.055, u), (t, u + 0.06)])
            m.slab("wood", leaf.difference(leaf.buffer(-0.018, join_style="mitre")), -0.78, -0.75, back=False)
    lining(m, f, "Marqués, carved balcony")


def _green_houses():
    green = {"frame": "wood", "wide": 0.07, "panes": (2, 4)}
    stone = {"tone": (126, 110, 102), "wide": 0.2}
    plaster = {"frame": "plaster", "tone": (238, 238, 234), "wide": 0.24}
    grey = (112, 114, 118)
    return [
        {
            "name": "Marqués, pale blue house",
            "photos": ["Calle Marqués, superposición de épocas históricas.jpg", "Inmueble de Luis E. Valcárcel, patrimonio y memoria intelectual.jpg", 'CALLE MARQUEZ 263 "NUCLEO HISTORICO" 01.jpg', "Strato Marqués (Kusko) 01.jpg"],
            "line": along(SCHOOL_LEFT, 0, 17.4),
            "datum": zero(SCHOOL_LEFT),
            **PALE_CUT,
            "wall": (238, 238, 234),
            "joinery": GREEN,
            "high": 0,
            "openings": [
                ("door", 5.5, 1.0, 0, 2.55, GREEN, stone),
                ("shop", 8.5, 1.0, 0.85, 2.75, GREEN, {**edge((126, 110, 102)), "inside": 1}),
                ("door", 10.25, 0.7, 0, 2.65, (44, 40, 38), edge((126, 110, 102))),
                ("gate", 14.05, 1.5, 0, 2.85, (36, 62, 46), plaster),
                *(("window", (a + b) / 2, 1.1, floor, 6.53, GREEN, green) for a, b, floor, *_ in GREENS),
            ],
            "bands": [
                (0, 17.4, 5.0, 8.63, 0.02, "plaster", PALE),
                (0, 17.4, 7.84, 8.35, 0.03, "plaster", (172, 158, 144)),
                *step(0, 4.4, (0.9,) * 3, "plaster", grey, depth=0.03, ground=(0, 0.13)),
                *step(4.4, 4.9, (1.0,), "rubble", ground=(0.13, 0.15)),
                (6.9, 10.8, -0.3, 3.25, 0.05, "smooth", (126, 110, 102)),
                *step(10.8, 12.3, (0.9, 1.05, 0.8), "rubble", ground=(0.36, 0.42)),
                *step(12.3, 13.05, (0.9,), "plaster", grey, depth=0.03, ground=(0.42, 0.46)),
                *step(15.05, 17.4, (0.9,) * 2, "plaster", grey, depth=0.03, ground=(0.56, 0.68)),
            ],
            "draw": _pale,
            "flat": [p for g in GREENS for p in seen(g)] + PALE_FLAT,
        },
        {
            "name": "Marqués, carved balcony",
            "photos": ['CALLE MARQUEZ 263 "NUCLEO HISTORICO" 01.jpg', "Strato Marqués (Kusko) 01.jpg", 'CALLE MARQUEZ 263 "NUCLEO HISTORICO" 03.jpg'],
            "line": along(SCHOOL_LEFT, 17.4, 25.0),
            "datum": SCHOOL_ZERO,
            "eave": 8.7,
            "eaves": WHITE_EAVE,
            "wall": (244, 242, 234),
            "joinery": OLD_WOOD,
            "high": 0,
            "openings": [("open", 3.1, 1.9, 0, 2.55, DARK, {"frame": "stone", "wide": 0.28, "tone": (118, 92, 78)}), ("window", 3.5, 1.2, 2.7, 5.0, OLD_WOOD, {"frame": "wood", "panes": (2, 4), "wide": 0.08})],
            "bands": [
                *step(0, 1.87, (2.64, 2.6, 2.05, 1.95), "rubble", (138, 108, 88), ground=(-0.74, -0.65)),
                *step(4.33, 6.1, (2.4, 2.45, 2.35), "inca", (134, 106, 90), ground=(-0.55, -0.46)),
                *step(6.1, 7.6, (1.8, 1.65, 1.7), "rubble", (138, 108, 88), ground=(-0.46, -0.39)),
            ],
            "draw": _carved,
            "flat": seen(CARVED[0]),
        },
    ]


# ---------------------------------------------------------------- Marqués 263, the art school (Bellas Artes)

SCHOOL = ((-189.42, -277.07), (-217.02, -293.47))
SCHOOL_BALCONIES = [(a, b, 4.25, 5.55, (46, 40, 36), {"board": 0.66}) for a, b in ((7.6, 10.0), (18.0, 20.6))]
SCHOOL_DOORS = ((1.7, 1.15, 2.6), (8.25, 1.25, 2.65), (13.45, 1.3, 2.5), (19.7, 1.4, 2.45), (28.3, 1.9, 2.45))  # middle, width, height
PORTAL_263 = 4.05  # its middle, from the end of the white house
WIDER, HIGHER = 1.21, 1.17
BROWN, HOLLOW = (156, 128, 110), (106, 86, 77)


def _school(m, f):
    galleries(m, SCHOOL_BALCONIES)
    jambs(m, f, (118, 98, 86), *SCHOOL_DOORS)
    lining(m, f, "Marqués 263")
    _arm(m, 0.75, 6.1, 1.1)
    corner_window(m, f.length)


def _portal_263(m, f):
    m = Stretched(m, PORTAL_263, WIDER, HIGHER)
    c = PORTAL_263
    door, light = box(c - 1.02, -0.5, c + 1.02, 3.05), box(c - 0.62, 4.25, c + 0.62, 5.9)
    paint(m, smooth=HOLLOW)
    m.slab("smooth", box(c - 3.05, -0.5, c + 3.05, 6.75).difference(door.union(light).buffer(-0.012, join_style="mitre")), -0.1, 0.25, back=False)
    paint(m, smooth=(142, 114, 96))
    m.box("smooth", c - 1.02, c + 1.02, -0.5, 0.06, -0.12, 0.3, "k")  # the threshold
    for s in (-1, 1):  # great blocks beside the door
        for u0, u1, w in ((-0.4, 0.62, 0.62), (0.66, 1.3, 0.5), (1.34, 2.05, 0.6), (2.09, 3.05, 0.5)):
            paint(m, smooth=(112, 98, 92) if u1 < 1.4 else (142, 114, 96))
            m.box("smooth", *sorted((c + s * 1.02, c + s * (1.02 + w))), u0, u1, -0.14, 0.0, "k")
    m.box("smooth", c - 1.5, c + 1.5, 3.05, 3.85, -0.14, 0.0, "k")
    paint(m, smooth=BROWN)
    for s in (-1, 1):
        for x, half, out in ((2.68, 0.35, 0.38), (1.98, 0.3, 0.25)):  # two pilasters on each side, one behind the other
            t = c + s * x
            for u0, u1, w, d in ((-0.4, 0.2, half + 0.06, out + 0.07), (0.2, 1.1, half + 0.02, out + 0.03), (1.1, 1.26, half + 0.07, out + 0.08), (1.26, 3.0, half - 0.03, out - 0.02), (3.0, 3.1, half + 0.03, out + 0.05), (3.1, 3.22, half + 0.09, out + 0.12), (3.22, 3.75, half - 0.02, out), (3.75, 3.9, half + 0.05, out + 0.1), (3.9, 4.08, half + 0.14, out + 0.24),
                                 (4.08, 5.95, half - 0.05, out - 0.06), (5.95, 6.1, half + 0.03, out + 0.04), (6.1, 6.35, half - 0.04, out - 0.04), (6.35, 6.6, half + 0.1, out + 0.16)):
                m.box("smooth", t - w, t + w, u0, u1, -d, 0.0, "k")
            for u0, u1, d in ((0.32, 0.98, out + 0.03), (1.4, 2.88, out - 0.02), (4.25, 5.8, out - 0.06)):  # sunk panels
                m.slab("smooth", box(t - half * 0.62, u0, t + half * 0.62, u1).difference(box(t - half * 0.45, u0 + 0.06, t + half * 0.45, u1 - 0.06)), -d - 0.025, -d, back=False)
        m.box("smooth", c + s * 1.3 - 0.24, c + s * 1.3 + 0.24, 4.08, 5.72, -0.16, 0.0, "k")
        m.box("smooth", c + s * 1.3 - 0.3, c + s * 1.3 + 0.3, 5.72, 5.9, -0.24, 0.0, "k")
        for w, u0, u1, d in ((0.34, 6.6, 6.78, 0.34), (0.42, 6.78, 6.86, 0.42), (0.5, 6.86, 6.98, 0.5), (0.24, 6.98, 7.12, 0.28)):  # blocks over the outer pilasters
            m.box("smooth", c + s * 2.68 - w, c + s * 2.68 + w, u0, u1, -d, 0.0, "k")
        slope = Polygon([(c + s * 2.35, 6.6), (c + s * 0.5, 7.12), (c + s * 0.5, 7.3), (c + s * 2.35, 6.82)])
        m.slab("smooth", slope, -0.36, 0.0)
    m.slab("smooth", Polygon([(c - 2.3, 6.55), (c + 2.3, 6.55), (c + 0.4, 7.1), (c - 0.4, 7.1)]), -0.16, 0.0)
    m.box("smooth", c - 1.7, c + 1.7, 3.85, 4.08, -0.3, 0.0, "k")
    m.box("smooth", c - 1.75, c + 1.75, 6.35, 6.55, -0.28, 0.0, "k")
    for t in (-0.55, 0, 0.55):
        m.box("smooth", c + t - 0.22, c + t + 0.22, 5.98, 6.24, -0.15, 0.0, "k")
    paint(m, smooth=(166, 138, 118))  # the coat of arms
    m.slab("smooth", Polygon([(c - 0.42, 6.62), (c + 0.42, 6.62), (c + 0.52, 6.95), (c + 0.4, 7.36), (c - 0.4, 7.36), (c - 0.52, 6.95)]), -0.32, 0.0)
    for x in (-0.2, 0, 0.2):
        for u in (6.78, 6.98, 7.18):
            m.box("smooth", c + x - 0.07, c + x + 0.07, u - 0.07, u + 0.07, -0.35, -0.32, "k")
    leaves(m, door, c, 1.02, 0.05, 3.05, (112, 62, 38), 0.16, studs=False)
    paint(m, wood=(128, 72, 42), metal=(40, 40, 42))
    for s in (-1, 1):
        for x in (0.27, 0.74):
            for u0, u1 in ((1.2, 1.95), (2.05, 2.8)):
                m.box("wood", c + s * x - 0.17, c + s * x + 0.17, u0, u1, 0.13, 0.16, "k")
        m.box("metal", c + s * 0.51 - 0.49, c + s * 0.51 + 0.49, 0.08, 1.05, 0.06, 0.08)  # iron gate in front
        for r in (0.24, 0.15, 0.07):
            for x in (0.27, 0.75):
                ring = arch(c + s * x, r, 1.45, r, 1.45).union(box(c + s * x - r, 1.45 - r * 0.6, c + s * x + r, 1.45))
                m.slab("metal", ring.difference(ring.buffer(-0.02)), 0.05, 0.07, back=False)
    iron_rail(m, c - 1.0, c + 1.0, 1.0, 2.98, 0.07)
    paint(m, wood=(44, 38, 36))
    m.slab("wood", light.difference(light.buffer(-0.07, join_style="mitre")).union(box(c - 0.04, 4.25, c + 0.04, 5.9)), 0.08, 0.14, back=False)
    m.slab("glass", light, 0.14, 0.15, back=False)
    gallery(m, c - 0.8, c + 0.8, 4.22, 5.05, (50, 42, 38), reach=0.4)


def corner_window(m, t):
    """A stone frame that runs round the corner, under two ledges; t is the corner."""
    low, high = 4.88, 6.56
    paint(m, smooth=(112, 96, 86), metal=BLACK)
    for a, b, u0, u1, d in ((2.36, 0, low - 0.28, low, 0.1), (2.36, 0, high, high + 0.25, 0.1), (2.36, 2.01, low, high, 0.1), (0.31, 0, low, high, 0.1), (2.47, -0.05, 7.16, 7.23, 0.08), (2.53, -0.05, 7.34, 7.58, 0.2)):
        m.box("smooth", t - a, t - b, u0, u1, -d, 0.0, "k")
    hole = box(t - 2.01, low, t - 0.31, high)
    m.slab("smooth", hole.difference(hole.buffer(-0.012, join_style="mitre")), -0.02, 0.16, back=False)
    lights, tall = box(t - 2.01, low, t - 0.31, high), high - low
    for k in np.arange(-1.7, 1.7, 0.18):  # lattice
        for x0, x1 in ((t - 2.01 + k, t - 2.01 + k + tall), (t - 2.01 + k + tall, t - 2.01 + k)):
            m.slab("metal", Polygon([(x0, low), (x0 + 0.022, low), (x1 + 0.022, high), (x1, high)]).intersection(lights), -0.03, -0.015, back=False)
    paint(m, smooth=(152, 82, 54))
    for x in (1.72, 1.26, 0.71):
        m.turned("smooth", t - x, -0.04, [(0.09, low), (0.13, low + 0.2), (0.1, low + 0.2)], 8)
        m.turned("leaves", t - x, -0.04, [(0.05, low + 0.2), (0.15, low + 0.32), (0.02, low + 0.5)], 7)


def _art_school():
    c, length = PORTAL_263, 32.1
    stone = {"tone": (118, 98, 86), "wide": 0.26}
    black = (40, 36, 34)
    glazed = {"panes": (2, 1), "frame": "wood", "wide": 0.07}
    house = {
        "photos": [f'CALLE MARQUEZ 263 "NUCLEO HISTORICO" 0{k}.jpg' for k in (1, 2, 3, 4)],
        "datum": SCHOOL_ZERO,
        "eave": 8.7,
        "eaves": WHITE_EAVE,
        "wall": (244, 238, 220),
        "joinery": black,
        "high": 0,
    }
    climb = lambda t: round(0.063 * t, 2)  # the street in front of the school, as mapped
    size = lambda *shape: tuple(c + (v - c) * WIDER if k < 2 else v * HIGHER for k, v in enumerate(shape))
    return [
        {
            **house,
            "name": "Marqués 263, the portal",
            "line": along(SCHOOL_LEFT, 25.0, 33.2),
            "eaves": {**WHITE_EAVE, "reach": 1.15, "pitch": 0.35},  # it reaches out further over the portal
            "bands": [*step(0, 0.45, (1.7,), "rubble", (138, 108, 88), ground=(-0.39, -0.37)), *step(7.7, 8.2, (1.75,), "rubble", (138, 108, 88), ground=(-0.02, 0))],
            "cuts": [scale(shape, WIDER, HIGHER, origin=(c, 0)) for shape in (box(c - 1.02, -0.5, c + 1.02, 3.05), box(c - 0.62, 4.25, c + 0.62, 5.9))],
            "draw": _portal_263,
            "flat": [(*size(*p[:4]), *p[4:]) for p in (
                (c - 3.05, c + 3.05, -0.4, 6.7, BROWN, 0.14), (c - 3.2, c + 3.2, 3.85, 4.08, (120, 92, 76), 0.35), (c - 3.2, c + 3.2, 6.35, 6.6, (120, 92, 76), 0.35), (c - 1.2, c + 1.2, 6.6, 7.2, BROWN, 0.2),
                *((c + s * x - 0.3, c + s * x + 0.3, -0.4, 6.4, (176, 144, 120), d) for s in (-1, 1) for x, d in ((2.68, 0.36), (1.98, 0.24))),
                (c - 1.02, c + 1.02, 0, 3.05, (104, 58, 36), 0.18), (c - 0.62, c + 0.62, 4.25, 5.9, (50, 52, 56), 0.18),
            )],
        },
        {
            **house,
            "name": "Marqués 263",
            "line": SCHOOL,
            "openings": [
                *(("gate" if k == 4 else "door", t, w, 0, high, black, stone) for k, (t, w, high) in enumerate(SCHOOL_DOORS)),
                ("window", 9.25, 1.3, 4.3, 6.56, black, glazed),
                ("window", 19.6, 1.35, 4.3, 6.56, black, glazed),
                ("window", length - 1.16, 1.7, 4.88, 6.56, black, {"panes": (2, 1)}),
            ],
            "bands": [
                *(band for t0, t1, material, tops in (
                    (0, 0.86, "rubble", (1.75, 1.6)), (2.54, 7.36, "rubble", (1.45, 1.35, 1.4, 1.7, 1.75, 1.95)), (9.14, 12.54, "rubble", (2.0, 2.15, 2.3, 2.2)),
                    (14.36, 18.74, "rubble", (2.1, 2.2, 2.3, 2.4, 2.5)), (20.66, 27.09, "inca", (1.9, 1.85, 1.85, 1.75, 1.7)), (29.51, length, "inca", (1.0, 0.9, 0.85)),
                ) for band in step(t0, t1, tops, material, (138, 108, 88), depth=0.035, ground=(climb(t0), climb(t1)))),
            ],
            "draw": _school,
            "flat": [*(p for g in SCHOOL_BALCONIES for p in seen(g)), (length - 2.36, length, 4.6, 6.81, (112, 96, 86), 0.05), (length - 2.01, length - 0.31, 4.88, 6.56, BLACK, 0.12), (length - 2.5, length, 7.34, 7.58, (112, 96, 86), 0.15)],
        },
    ]


# ---------------------------------------------------------------- the north side of Marqués, coming down

BLUE = (52, 57, 108)
NORTH = ((-191.25, -267.49), (-174.40, -257.11))  # the wall bends a little where the cream house begins
BLUES = [(0.4, 7.9, 4.6, 5.7, BLUE, {"posts": 3, "reach": 0.75}), (8.4, 10.5, 4.55, 5.7, BLUE, {"posts": 1, "reach": 0.95, "board": 0.12})]
BRACKETS = [(10.1, 12.3, 3.88, 4.8, (62, 52, 44), {"reach": 0.6})]
BLUES_2 = [(3.3, 6.6, 4.6, 5.7, BLUE, {"posts": 1, "reach": 0.75, "board": 0.35})]


def _blue(m, f):
    lining(m, f, "Marqués, blue balcony")
    c, foot, tone = 10.75, f.street(10.75), (128, 104, 88)
    jambs(m, f, tone, (c, 1.7, 3.0))
    galleries(m, BLUES)
    for t in (1.17, 4.85, 8.36):
        m.stamp("lantern", m.lantern, t, 6.24)
    portal(m, c, 0.85, foot + 3.0, foot=foot, arched=False, pediment="flat", reach=0.3, tone=tone, width=0.55)
    paint(m, smooth=tone)
    m.box("smooth", c - 1.25, c + 1.25, foot + 3.7, foot + 4.1, -0.16, 0.0, "k")
    for t in np.arange(c - 1.1, c + 1.11, 0.22):  # the fluted frieze
        m.box("smooth", t - 0.07, t + 0.07, foot + 3.73, foot + 4.07, -0.19, -0.16, "k")
    m.box("smooth", c - 1.45, c + 1.4, foot + 4.1, foot + 4.24, -0.32, 0.0, "k")


def _blue_2(m, f):
    lining(m, f, "Marqués, blue balcony, upper part")
    galleries(m, BLUES_2)


def _cream(m, f):
    lining(m, f, "Marqués, cream house")
    galleries(m, BRACKETS)
    _arm(m, 13.2, 5.57, 0.76)
    paint(m, plaster=(244, 239, 218))
    for t, top in ((2.7, 2.65), (6.7, 2.9)):  # ledges over the doors, sills
        m.box("plaster", t - 0.95, t + 0.95, f.street(t) + top + 0.22, f.street(t) + top + 0.35, -0.16, 0.0, "k")
        m.box("plaster", t - 0.78, t + 0.78, 4.55, 4.7, -0.14, 0.0, "k")
    for t0, t1 in ((0, 2.05), (3.35, 6.05), (7.35, 10.6), (11.9, f.length)):
        m.box("plaster", t0, t1, 6.2, 6.33, -0.08, 0.0, "k")
    for t in (10.35, 12.05):  # scrolls under the balcony
        m.slab("plaster", Polygon([(t - 0.1, 3.7), (t + 0.1, 3.7), (t + 0.07, 3.2), (t - 0.07, 3.2)]), -0.42, 0.0)
        m.turned("plaster", t, -0.4, [(0.02, 3.35), (0.14, 3.5), (0.02, 3.65)], 8)
    paint(m, smooth=(112, 100, 92))
    foot = f.street(11.2)
    for s in (-1, 1):  # capitals and entablature of the third door
        m.box("smooth", 11.2 + s * 0.79 - 0.2, 11.2 + s * 0.79 + 0.2, foot + 2.35, foot + 2.55, -0.14, 0.0, "k")
    m.box("smooth", 10.2, 12.2, foot + 2.85, foot + 3.15, -0.1, 0.0, "k")


# The flags lie between the string course of the cream house and the lower roof uphill
# of the caged windows. The two outer stacks line up through all three storeys.
CHAMBI = (66, 45, 37)
INN = (7.28, 9.12, 3.68, 4.7, CHAMBI, {"board": 0.23, "bars": "turned", "reach": 0.55})
RAINBOW = [(206, 32, 41), (240, 130, 30), (250, 214, 30), (30, 140, 60), (90, 170, 220), (30, 60, 150), (110, 50, 130)]
PERU = [(200, 20, 36), WHITE, (200, 20, 36)]


def _flags(m, c, u):
    for t, side, colours in ((c - 0.75, -1, RAINBOW), (c + 0.75, 1, PERU)):
        paint(m, metal=(106, 91, 70))
        m.turned("metal", t, -0.57, [(0.017, u), (0.017, u + 1.37)], 5)
        # Short hanging flags, seen almost edge-on from across the street.
        for k, colour in enumerate(colours):
            paint(m, metal=colour)
            a, b = k / len(colours), (k + 1) / len(colours)
            for x, y in ((0, 0.5), (0.5, 1)):
                points = []
                for i, j in ((x, a), (y, a), (y, b), (x, b)):
                    v, w = (i, j) if side < 0 else (j, i)
                    points.append([t + side * (0.21 * v + 0.07 * w + 0.09 * np.sin(np.pi * v)),
                                   u + 1.24 - v * 0.24 - (0.84 + 0.16 * v) * w, -0.58 - 0.61 * v])
                for s in (-1, 1):
                    m.quad("metal", points, [s * 0.94, 0, s * side * 0.34], [[0, 0], [1, 0], [1, 1], [0, 1]])


def _golden(m, f):
    lining(m, f, "Marqués, Imperial Golden House Inn")
    jambs(m, f, (112, 100, 89), (2.18, 2.06, 2.74))
    for t, s in ((1.15, -1), (3.21, 1)):
        quoins(m, t, s, 0, f.street(1.15) + 2.74, (112, 100, 89), 0.24)
    galleries(m, [INN])
    _flags(m, 8.2, 4.6)
    paint(m, wood=CHAMBI, metal=(231, 231, 224))
    for t, w, u in ((2.18, 1.56, 3.68), (11.76, 1.88, 3.68), (2.18, 1.14, 6.85), (11.76, 1.24, 6.85)):
        m.box("wood", t - w / 2, t + w / 2, u + 0.87, u + 0.94, 0, 0.1)
        for x in np.linspace(t - w / 2 + 0.09, t + w / 2 - 0.09, round(w / 0.22)):
            m.turned("wood", x, 0.05, [(0.05, u), (0.035, u + 0.32), (0.054, u + 0.46), (0.022, u + 0.72), (0.05, u + 0.87)], 5)
    for t, w, u, high in ((2.18, 1.56, 3.68, 5.97), (8.2, 1.4, 3.68, 5.97), (11.76, 1.24, 6.85, 8.71)):
        for x in (t - w / 4, t + w / 4):
            for y in np.linspace(u + 0.97, high - 0.08, 4)[:-1]:
                m.box("wood", x - w / 4 + 0.06, x + w / 4 - 0.06, y, y + (high - u - 1.05) / 3 - 0.045, 0.048, 0.08, "k")
    paint(m, plaster=(126, 139, 151))
    u = f.street(11.01)
    m.box("plaster", 10.88, 13.38, u - 0.21, u + 0.58, -0.12, 0, "k")
    for a, b, low, high in ((4.05, 6.98, 3.36, 4.27), (7.86, 9.86, 2.92, 3.47)):
        m.box("metal", a, b, low, high, -0.09, 0, "k")


BOTTLE = (30, 62, 52)
CAGES = [(1.65, 4.21), (6.75, 4.43), (10.02, 4.57)]
# Share Heladeros' midpoint and floor levels exactly, including its 85 cm overhang.
LOWER = ((-149.77, -242.17), (-123.3, -225.2))
LOW_ZERO = zero((LOWER[1], (-132.0, -210.1)), np.hypot(8.7, 15.1) / 2)


def _cage(m, t, u):
    paint(m, wood=BOTTLE, metal=(38, 73, 62))
    m.box("wood", t - 0.7, t + 0.7, u - 0.19, u, -0.45, 0, "k")
    iron_rail(m, t - 0.67, t + 0.67, u, u + 2.12, -0.42, 0.13, BOTTLE)
    for y in np.linspace(u + 0.17, u + 2.12, 13):
        m.box("metal", t - 0.67, t + 0.67, y - 0.009, y + 0.009, -0.436, -0.416, "lr")
        for x in (t - 0.67, t + 0.67):
            m.box("metal", x - 0.009, x + 0.009, y - 0.009, y + 0.009, -0.43, 0, "k")
    for x in (t - 0.67, t + 0.67):
        for d in (-0.42, -0.28, -0.14):
            m.box("metal", x - 0.014, x + 0.014, u, u + 2.13, d - 0.014, d + 0.014, "bu")


def _crosses(m, a, b, u, top, d, n):
    stops = np.linspace(a, b, n + 1)
    for x, y in zip(stops, stops[1:]):
        for low, high in ((u, top), (top, u)):
            m.quad("metal", [[x, low, d], [x + 0.024, low, d], [y, high, d], [y - 0.024, high, d]],
                   [0, 0, -1], [[0, 0], [0.024, 0], [0.024, 1], [0, 1]])


def _grille(m, a, b, u, high, d):
    paint(m, metal=BOTTLE)
    iron_rail(m, a, b, u, u + high, d, 0.12, BOTTLE)
    m.box("metal", a, b, u, u + 0.4, d - 0.015, d + 0.015)
    for t in (a, b):
        m.box("metal", t - 0.027, t + 0.027, u, u + high, d - 0.025, d + 0.025)
    _crosses(m, a, b, u + 1.49, u + high - 0.26, d - 0.022, 3)
    for h in (0.94, 1.49, high - 0.26):
        m.box("metal", a, b, u + h, u + h + 0.028, d - 0.018, d + 0.018)


def _white_corner(m, f):
    lining(m, f, "Marqués, white corner house")
    for t, u in CAGES:
        _cage(m, t, u)
    end = f.length
    paint(m, wood=BOTTLE, metal=BOTTLE)
    m.box("wood", 11.25, end, 3.25, 3.55, -0.85, 0, "k")
    iron_rail(m, 11.25, end + 0.8, 3.55, 4.5, -0.82, 0.39, (34, 62, 54))
    _crosses(m, 11.25, end + 0.8, 3.61, 4.5, -0.83, 28)
    m.box("metal", end + 0.75, end + 0.83, 3.55, 4.53, -0.88, -0.8)
    m.box("metal", 11.23, 11.27, 4.46, 4.5, -0.82, 0)
    for d in np.arange(-0.8, 0, 0.13):
        m.box("metal", 11.24, 11.26, 3.55, 4.5, d - 0.01, d + 0.01, "bu")
    for t, w, h in ((1.65, 0.84, 2.12), (5.85, 1.26, 2.52), (11.62, 1.24, 2.53)):
        _grille(m, t - w / 2, t + w / 2, f.street(t - w / 2) + 0.03, h - 0.06, -0.025)
    u = f.street(8.32)
    jambs(m, f, (114, 105, 99), (9, 1.36, 2.69))
    portal(m, 9, 0.68, u + 2.69, foot=u, arched=False, reach=0.2, width=0.32, tone=(112, 103, 95), pediment=None)
    u = f.street(17.05)
    for a in (16.28, 18.5):
        _grille(m, a, a + 0.72, u + 0.12, 2.46, -0.15)
    for x in (17, 18.5):
        for y in (u + 0.48, u + 2.22):
            m.box("metal", x - 0.04, x + 0.04, y, y + 0.07, -0.16, 0.02)
    paint(m, plaster=(224, 214, 187))
    m.box("plaster", 17, 18.5, u + 2.66, u + 3.21, -0.069, 0, "k")
    m.box("plaster", 19.76, 20.63, u + 1.35, u + 2.68, -0.06, 0, "k")
    _arm(m, 5.2, 6.25, 1.08)


def _lower():
    photos = ["2017-05-26 Street in Cusco.jpg", "Calle Marqués - Cusco.jpg", "Calle Marquez.jpg"]
    plain = {"frame": None}
    cut, flat = lowered(0, 10, 6.78, 7.2, WHITE)
    return [
        {  # Only glimpsed beyond Chambi's house. The short ochre stretch has its own eave.
            "name": "Marqués, below Golden House", "line": along(LOWER, 0, 10), "photos": photos, "datum": LOW_ZERO,
            "wall": (233, 217, 175), "joinery": DARK, "base": "smooth", "base_tone": GREY, "high": 1.03,
            "openings": [
                *(("door", t, 1.25, 0, 2.48, DARK, edge(CREAM)) for t in (1.42, 5, 8.35)),
                *(("window", t, 1.12, 4.61, 6.34) for t in (1.42, 5, 8.35)),
            ],
            **cut, "flat": flat, "draw": _ochre,
        },
        {
            "name": "Marqués, white corner house", "line": along(LOWER, 10, 31.4), "photos": photos, "datum": LOW_ZERO,
            "wall": WHITE, "joinery": BOTTLE, "high": 0, "eaves": {**WHITE_EAVE, "reach": 0.93},
            "openings": [
                ("window", 1.65, 0.84, 0, 2.12, BOTTLE, {"from": "street"}),
                ("door", 5.85, 1.26, 0, 2.52, DARK, plain), ("open", 9, 1.36, 0, 2.69, DARK, plain),
                ("door", 11.62, 1.24, 0, 2.53, DARK, plain), ("shop", 17.77, 1.44, 0.09, 2.63, DARK, {"frame": None, "inside": 3}),
                *(("window", t, 1.24, u, u + 2.02) for t, u in CAGES),
                *(("window", t, 1.35, 3.6, 5.75, DARK, {"panes": (2, 4)}) for t in (13.4, 18.85)),
            ],
            "bands": step(0, 21.4, (1.24, 1.1, 1.24, 1.45, 1.28, 1.22, 1.42, 1.35, 1.18, 1.32, 1.43, 1.28, 1.25, 1.38, 1.27, 1.21, 1.3, 1.17, 1.26, 1.35, 1.21, 1.28), "inca", (121, 110, 98), ground=(1.1, -0.16)),
            "draw": _white_corner,
            "flat": [(11.25, 21.4, 3.25, 4.5, BOTTLE, 0.85), *((t - 0.7, t + 0.7, u - 0.19, u + 2.12, BOTTLE, 0.42) for t, u in CAGES)],
        },
    ]


def _ochre(m, f):
    low_eave(m, f, 0, f.length, 6.78, WHITE, WHITE)
    lining(m, f, "Marqués, below Golden House")


# The pin projects to 12.4 m from the plaza. The two views down the wall put the hotel just
# beyond the map seam, with a much longer gap to the last balcony than to the first shop.
UPPER = ((-222.63, -283.97), (-207.39, -275.96))
ANT_ZERO = zero(UPPER, 12.4)
PINE = (44, 62, 58)
CREAM = (242, 232, 202)
SLATE = (134, 150, 171)
FRINGED = [
    [(4.05, 6.65, 4.6, 5.7, PINE), (11.05, 13.75, 4.6, 5.7, PINE)],
    [(4.7, 6.82, 4.6, 5.7, PINE), (12.88, 14.68, 4.6, 5.7, PINE)],
]


def _fringed(m, f, row):
    for a, b, u, rail, colour in row:
        gallery(m, a, b, u, rail, colour, reach=0.74, board=0.46, bars="turned", gap=0.21)
        # Pierced pendants around the three exposed edges.
        for t in np.linspace(a + 0.1, b - 0.1, round((b - a) / 0.21)):
            m.stamp(("Marqués pendant", colour), lambda part: _pendant(part, colour), t, u)
        for t in (a + 0.04, b - 0.04):
            for d in (-0.49, -0.26, -0.06):
                m.turned("wood", t, d, [(0.02, u - 0.38), (0.09, u - 0.3), (0.036, u - 0.24), (0.08, u - 0.19)], 4)
    top = f.top
    paint(m, plaster=CREAM)
    for low, high, reach in ((0.31, 0.23, 0.09), (0.23, 0.17, 0.14), (0.17, 0.07, 0.21), (0.55, 0.51, 0.06)):
        m.box("plaster", 0, f.length, top - low, top - high, -reach, 0, "k")
    for t in np.arange(0.18, f.length - 0.1, 0.36):
        m.stamp("Marqués scroll", _scroll, t, top - 0.4)


def _pendant(m, colour):
    paint(m, wood=colour)
    shape = Polygon([(-0.11, -0.14), (0.11, -0.14), (0.04, -0.24), (0.09, -0.3), (0, -0.39), (-0.09, -0.3), (-0.04, -0.24)])
    m.slab("wood", shape.difference(box(-0.025, -0.325, 0.025, -0.275)), -0.735, -0.68)


def _scroll(m):
    paint(m, wood=(132, 95, 72))
    m.slab("wood", Polygon([(-0.17, 0.1), (0.1, 0.1), (0.16, 0), (0.09, -0.1), (-0.02, -0.1), (-0.06, -0.02),
                            (0, 0.025), (0.05, -0.04), (0.08, 0.04), (-0.06, 0.04), (-0.14, -0.11)]), -0.075, 0, back=False)


def _shutter(m, a, b, low, high):
    paint(m, metal=PINE)
    m.box("metal", a, b, low, high, 0.05, 0.11, "k")
    for u in np.arange(low + 0.04, high, 0.085):
        m.box("metal", a, b, u - 0.014, u, 0.035, 0.05, "klr")


def _sign(m, c, u):
    paint(m, metal=WHITE)
    m.box("metal", c - 0.79, c + 0.68, u + 0.03, u + 0.56, -0.105, 0, "k")
    words = json.loads((Path(__file__).resolve().parents[2] / "data/lettering.json").read_text())
    paint(m, metal=(34, 39, 47))
    colours = m.parts["metal"]["c"]
    for polygons in words["antojitos"].values():
        for rings in polygons:
            outer, *holes = [np.array(ring) + [c, u] for ring in rings]
            face = len(colours)  # slab puts the front first, then the dark returns
            m.slab("metal", Polygon(outer, holes), -0.135, -0.105, back=False)
            colours[face] = np.broadcast_to(linear(72, 82, 96) / linear(*AVERAGE["metal"]), colours[face].shape)


def _rosette(m, leaf=False):
    # Four pointed diagonal leaves, shorter round lobes between. Light catches the midribs.
    w, h = (0.061, 0.108) if leaf else (0.156, 0.116)
    depth = 0.19 if leaf else 0.18
    paint(m, plaster=(133, 117, 111))
    if leaf:
        m.box("plaster", -0.066, 0.066, -0.114, 0.114, -depth, -0.18, "k")
    for i in range(8):
        a = i * np.pi / 4
        if i % 2:
            outline = [(0, 0), (0.82, -0.32), (1.18, -0.17), (1.414, 0), (1.18, 0.17), (0.82, 0.32)]
        else:
            outline = [(0, 0), (0.72, -0.35), (0.94, -0.23), (1, 0), (0.94, 0.23), (0.72, 0.35)]
        xy = np.array(outline + [(0.79, 0)]) @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]] * [w, h]
        v = np.c_[xy, [-0.21, -depth, -depth, -depth, -depth, -depth, -0.215]]
        for k in range(6):
            face = v[[k, (k + 1) % 6, 6]]
            n = np.cross(face[2] - face[0], face[1] - face[0])
            n /= np.linalg.norm(n)
            shade = 1 + 0.47 * n[1] - 0.17 * n[0]
            colours = linear(160, 144, 138) / linear(*AVERAGE["plaster"]) * shade
            m.add("plaster", face, [n] * 3, face[:, :2], [[0, 1, 2]], colours * np.array([[0.64], [0.64], [1.32]]))
    r = 0.023 if leaf else 0.043
    angles = np.arange(10) * np.pi / 5
    paint(m, plaster=(170, 153, 146))
    m.slab("plaster", Polygon(np.c_[np.cos(angles), np.sin(angles)] * r), -0.22, -0.18, back=False)


def _cafe(m, a, c, b):
    # The crowd hides the floor and most of the counter. Depth guessed from the row of lights.
    paint(m, smooth=(78, 69, 67), plaster=(20, 17, 16), metal=(30, 23, 20))
    m.box("smooth", a, b, -0.2, 0.26, -0.19, 0.08, "k")
    m.box("metal", a, b, 0.23, 0.255, 0.08, 4.2, "lrkbf")
    for j in range(10):
        d = 0.08 + j * 0.31
        paint(m, smooth=(168 - 14 * j, 107 - 9 * j, 71 - 6 * j))
        for i in range(6):
            t = a + i * 0.305
            m.box("smooth", t, t + 0.3, 0.25, 0.26, d, d + 0.305, "lrkbf")
    paint(m, metal=(56, 47, 43))
    m.box("metal", c - 0.53, c + 0.3, 0.26, 0.273, 0.17, 0.78)
    for x, y, d in ((a, a + 0.02, 0.22), (b - 0.02, b, 0.22), (a, b, 4.15)):
        m.box("plaster", x, y, 0.25, 3.16, d, 4.2)
    m.box("plaster", b - 0.012, b, 0.26, 3.16, -0.002, 0.24)
    m.box("plaster", a, b, 2.78, 3.16, 0.23, 4.15)
    for d in (1.45, 2.6, 3.75):
        t = c + 0.115 * d - 0.26
        m.turned("lamp", t, d, [(0.01, 2.28), (0.047, 2.32), (0.036, 2.36)], 8)
        m.turned("metal", t, d, [(0.014, 2.36), (0.014, 2.78)], 6)
    for i, tone in enumerate(((132, 154, 92), (202, 191, 74), (157, 176, 80), (194, 180, 92))):
        t = a + 0.09 + 0.41 * i
        paint(m, metal=tone)
        m.box("metal", t, t + 0.405, 1.61, 2.18, 4.11, 4.15, "k")

    paint(m, metal=(191, 188, 175))
    m.box("metal", a + 0.02, a + 0.14, 0.26, 2.59, 0.26, 0.89)
    m.box("metal", c - 0.5, c + 0.5, 2.28, 2.61, 0.25, 0.27)
    banner = [(c - 0.49, 2.29), (c + 0.49, 2.29), (c + 0.49, 2.6), (c - 0.49, 2.6)]
    tones = [(216, 197, 153), (239, 199, 106), (221, 193, 132), (215, 137, 135)]
    m.quad("metal", [(t, u, 0.244) for t, u in banner], [0, 0, -1], banner,
           [linear(*tone) / linear(*AVERAGE["metal"]) for tone in tones])
    paint(m, metal=(113, 124, 123))
    m.box("metal", b - 0.49, b - 0.03, 0.26, 0.51, 0.22, 1.47)
    m.box("glass", b - 0.48, b - 0.04, 0.51, 1.94, 0.23, 1.46)
    for u in (0.51, 0.91, 1.27, 1.61, 1.94):
        m.box("metal", b - 0.49, b - 0.03, u, u + 0.022, 0.22, 1.47)
    for t in (b - 0.48, b - 0.04):
        m.box("metal", t - 0.012, t + 0.012, 0.51, 1.94, 0.21, 0.25)


def _antojitos(m, f):
    lining(m, f, "Marqués, Antojitos")
    _fringed(m, f, FRINGED[0])
    jambs(m, f, CREAM, (9.45, 1.02, 2.43))
    _arm(m, 5.35, 3.91, 1.12)
    _shutter(m, 4.36, 6.34, f.street(4.35) + 0.03, f.street(4.35) + 2.64)
    c, tone = 12.4, (138, 122, 116)
    a, b = c - 0.915, c + 0.915

    def field(t, u, kind):
        if kind == "flower":
            m.stamp("Antojitos flower", _rosette, t, u)
        else:
            for x in (-0.086, 0.086) if kind == "pair" else (0,):
                m.stamp("Antojitos leaf", lambda part: _rosette(part, True), t + x, u)

    for t in (a - 0.19, b + 0.19):
        paint(m, smooth=(86, 76, 74))
        m.box("smooth", t - 0.25, t + 0.25, -0.3, 0.22, -0.25, 0, "k")
        paint(m, smooth=(108, 94, 90))
        for low, high, r, d in ((0.22, 0.34, 0.225, 0.23), (0.34, 0.41, 0.235, 0.245),
                                (0.41, 0.47, 0.214, 0.22), (0.47, 0.52, 0.2, 0.2)):
            m.box("smooth", t - r, t + r, low, high, -d, 0, "k")
        paint(m, plaster=tone)
        m.box("plaster", t - 0.19, t + 0.19, 0.52, 2.96, -0.18, 0, "k")
        for k in range(9):
            field(t, 2.96 - (k + 0.5) * 2.44 / 9, "flower" if k % 2 else "pair")
        for low, high, r, d in ((2.96, 2.99, 0.217, 0.21), (2.99, 3.05, 0.205, 0.2),
                                (3.05, 3.09, 0.23, 0.235), (3.09, 3.16, 0.25, 0.27)):
            paint(m, plaster=(111, 96, 90) if low == 2.99 else tone)
            m.box("plaster", t - r, t + r, low, high, -d, 0, "k")

    # Recess the two sloping joints of the central stone.
    paint(m, plaster=(65, 56, 53))
    m.box("plaster", c - 0.5, c + 0.5, 3.17, 3.48, -0.15, 0, "klru")
    paint(m, plaster=tone)
    for left, right in (((-1.4, -1.4), (-0.36, -0.46)), ((-0.35, -0.45), (0.35, 0.45)), ((0.36, 0.46), (1.4, 1.4))):
        block = Polygon([(c + left[0], 3.16), (c + right[0], 3.16), (c + right[1], 3.48), (c + left[1], 3.48)])
        m.slab("plaster", block, -0.18, 0, back=False)
    for x, kind in ((-1.105, "pair"), (-0.73, "flower"), (-0.26, "leaf"), (0, "flower"),
                    (0.26, "leaf"), (0.73, "flower"), (1.105, "pair")):
        field(c + x, 3.32, kind)
    for low, high, r, d in ((3.48, 3.51, 1.42, 0.22), (3.51, 3.56, 1.435, 0.245),
                            (3.56, 3.59, 1.47, 0.265), (3.59, 3.65, 1.515, 0.295), (3.65, 3.67, 1.495, 0.28)):
        paint(m, plaster=(109, 94, 88) if low in (3.48, 3.56) else tone)
        m.box("plaster", c - r, c + r, low, high, -d, 0, "k")
    for t in (c - 0.87, c + 1.06):
        paint(m, metal=(123, 98, 56))
        m.turned("metal", t, -0.252, [(0.018, 3.65), (0.018, 3.7), (0.039, 3.71), (0.039, 3.735)], 8)
        paint(m, metal=(202, 172, 106))
        m.turned("metal", t, -0.252, [(0.043, 3.735), (0.043, 3.77), (0.032, 3.77)], 8)
    _sign(m, c, 3.67)

    paint(m, metal=(35, 55, 51))
    m.box("metal", a, b, 2.61, 3.16, 0.055, 0.11, "k")
    m.box("metal", a, b, 3.125, 3.16, -0.018, 0.06, "k")
    paint(m, metal=(60, 98, 88))
    for u in np.arange(2.71, 3.15, 0.05):
        m.box("metal", a, b, u, u + 0.042, 0.04, 0.055, "klr")
    paint(m, metal=(70, 109, 99))
    m.box("metal", a, b, 2.61, 2.7, 0.016, 0.07, "k")
    for t in (a + 0.19, b - 0.19):
        paint(m, metal=(52, 84, 75))
        m.box("metal", t - 0.11, t + 0.11, 2.65, 2.79, -0.008, 0.045, "k")
        paint(m, metal=(40, 67, 62))
        m.box("metal", t - 0.024, t + 0.024, 2.73, 2.81, -0.023, 0, "k")
    paint(m, metal=(202, 183, 129))
    m.box("metal", c - 0.07, c + 0.07, 2.89, 2.98, 0.02, 0.05, "k")
    paint(m, metal=BLACK)
    m.box("metal", c - 0.063, c + 0.063, 2.897, 2.973, 0.014, 0.02, "k")
    _cafe(m, a, c, b)

    paint(m, metal=(152, 135, 115))
    m.box("metal", c + 1.37, c + 1.69, 3.89, 4.24, -0.08, 0, "k")
    paint(m, metal=(229, 222, 199))
    m.slab("metal", Polygon([(c + 1.37, 3.89), (c + 1.69, 4.05), (c + 1.69, 4.4), (c + 1.37, 4.24)]), -0.11, -0.08)
    # The menu swings out from the jamb. The small hanging sign faces up the street.
    paint(m, metal=BLACK)
    for u in (1.16, 2.24):
        m.box("metal", a - 0.13, a - 0.11, u, u + 0.02, -0.4, -0.18)
    frame = m.frame
    turn = np.arctan2(*frame.along[::-1])
    m.frame = type(frame)(*frame.at(a - 0.03, -0.32), turn + 0.65)
    paint(m, wood=(133, 90, 61), metal=WHITE)
    m.box("wood", -0.2, 0.2, 1.07, 2.32, -0.02, 0.02)
    m.box("metal", -0.175, 0.175, 1.11, 2.28, -0.023, -0.02, "k")
    paint(m, metal=(74, 76, 73))
    for u, width in ((2.19, 0.14), (2.05, 0.28), (2, 0.24), (1.95, 0.27), (1.9, 0.22),
                     (1.8, 0.27), (1.75, 0.25), (1.7, 0.28), (1.65, 0.24), (1.6, 0.27), (1.47, 0.2), (1.42, 0.15)):
        m.box("metal", -width / 2, width / 2, u, u + (0.025 if u == 2.19 else 0.009), -0.028, -0.023, "lrubk")
    m.frame = type(frame)(*frame.at(c + 1.71, 0), turn - np.pi / 2)
    paint(m, metal=BLACK)
    m.box("metal", 0, 0.045, 2.78, 3.04, -0.02, 0.02)
    m.box("metal", 0, 0.53, 2.96, 2.982, -0.014, 0.014)
    angle = np.arange(16) * np.pi / 8
    for t in (0.12, 0.29):
        hoop = Polygon(np.c_[t + 0.07 * np.cos(angle), 3.045 + 0.07 * np.sin(angle)])
        m.slab("metal", hoop.difference(hoop.buffer(-0.012)), -0.009, 0.009)
    for t in (0.23, 0.42):
        m.box("metal", t, t + 0.015, 2.81, 2.96, -0.008, 0.008)
    paint(m, metal=(194, 114, 58))
    m.slab("metal", Polygon(np.c_[0.33 + 0.19 * np.cos(angle), 2.72 + 0.145 * np.sin(angle)]), -0.02, 0.02)
    m.frame = frame


def _arm(m, t, u, reach):
    paint(m, metal=BLACK)
    m.box("metal", t - 0.019, t + 0.019, u, u + 0.035, -reach, 0)
    m.box("metal", t - 0.02, t + 0.02, u - 0.29, u + 0.07, -0.04, 0)
    m.turned("metal", t, -reach, [(0.15, u - 0.1), (0.1, u - 0.03), (0.025, u)], 8)
    m.turned("lamp", t, -reach, [(0.035, u - 0.17), (0.13, u - 0.1)], 8)


def _catarina(m, f):
    lining(m, f, "Marqués, Catarina")
    _fringed(m, f, FRINGED[1])
    u = f.street(0.94)
    for t, s in ((0.94, -1), (2.46, 1)):
        quoins(m, t, s, u - 0.3, u + 2.72, (125, 115, 103), 0.32)
        m.stamp("lantern", m.lantern, t + s * 0.21, u + 2.28)
    paint(m, plaster=(222, 204, 165), metal=(92, 63, 49))
    m.box("plaster", 0.61, 2.79, u + 2.72, u + 2.99, -0.1, 0.03)
    m.turned("metal", f.length - 0.11, -0.085, [(0.075, f.street(f.length)), (0.075, f.top)], 8)
    _arm(m, 5.8, f.street(5.8) + 3.48, 1.14)
    # The same panel, black posts and grey reveal appear together in the foundation close-up.
    paint(m, plaster=(221, 217, 199), metal=BLACK, inca=(104, 93, 84))
    m.box("plaster", 3.37, 4.15, u + 0.99, u + 2.12, -0.08, 0)
    for t in np.arange(2.94, 4.97, 0.29):
        m.box("inca", t - 0.14, t + 0.14, u - 0.37, f.street(t) + 0.19, -0.31, 0)
    for t in (3.1, 3.82, 4.54):
        m.turned("metal", t, -0.45, [(0.028, f.street(t)), (0.028, f.street(t) + 0.82)], 6)


def _upper():
    house = {
        "photos": ["Calle Marqués.jpg", "Calle Marques.jpg", "CALLE MARQUEZ 263 \"NUCLEO HISTORICO\" 01.jpg", "Calle Marques 2.jpg"],
        "datum": ANT_ZERO, "eave": 7.42, "wall": (243, 237, 218), "joinery": PINE,
        "eaves": {"boards": PINE, "beams": PINE, "gap": 0.43, "reach": 0.88},
        "base": "smooth", "high": 1.15, "base_tone": (120, 131, 144),
    }

    def upstairs(row):
        return [("window", (a + b) / 2, 1.16, u, u + 2.14, colour, {"panes": (2, 3)}) for a, b, u, _, colour in row]

    blue = {"frame": "plaster", "tone": SLATE, "wide": 0.21}
    return [
        {  # The first bay and the plaza return are conjectural.
            **house, "name": "Marqués, Antojitos", "line": UPPER,
            "photos": [*house["photos"], "a friend's photograph of the front"],
            "openings": [
                ("door", 1.63, 1.24, 0, 2.4, DARK, edge(CREAM)), ("window", 1.63, 1.0, 4.68, 6.44),
                ("open", 5.35, 2, 0, 2.65, PINE, blue), ("open", 9.45, 1.02, 0, 2.43, DARK, edge(CREAM)),
                *upstairs(FRINGED[0]),
            ],
            "cuts": [box(11.485, -0.15, 13.315, 3.16)],
            "draw": _antojitos,
            "flat": [*(p for g in FRINGED[0] for p in seen(g)), (11.1, 13.7, 0, 3.67, (138, 122, 116)),
                     (11.485, 13.315, 0, 3.16, DARK, 0.2), (11.61, 13.08, 3.7, 4.23, WHITE)],
        },
        {
            **house, "name": "Marqués, Catarina", "line": (UPPER[1], NORTH[0]),
            "openings": [
                ("door", 1.7, 1.52, 0, 2.72, (106, 62, 39), {"frame": None}),
                *(("shop", t, w, 0, 2.58, PINE, {**blue, "inside": k}) for k, (t, w) in enumerate(((5.8, 1.34), (10.1, 1.38), (14.65, 1.26)))),
                *upstairs(FRINGED[1]),
            ],
            "draw": _catarina,
            "flat": [p for g in FRINGED[1] for p in seen(g)],
        },
        {
            **house, "name": "Antojitos, Plaza San Francisco", "line": ((-233.83, -264.83), UPPER[0]),
            "openings": [
                *(("window", t, 1.12, 4.62, 6.57, PINE, {"frame": "wood", "wide": 0.06}) for t in (2.3, 6.5, 11, 15.5, 19.9)),
                *(("door", t, 1.34, 0, 2.4, DARK, edge(CREAM)) for t in (2.3, 6.5, 15.5, 19.9)),
                ("gate", 11, 2.2, 0, 2.78, DARK, {"tone": (130, 114, 98), "wide": 0.29}),
            ],
        },
    ]


def _north():
    deep = {"frame": None, "panes": (2, 4)}
    frame = {"tone": (150, 134, 112), "wide": 0.22}
    both = ["Strato Marqués (Kusko) 01.jpg", "Strato Marqués en Kusko.jpg"]
    return [
        *_upper(),
        {
            "name": "Marqués, blue balcony",
            "photos": both,
            "line": along(NORTH, 7.6, 19.84),
            "datum": zero(NORTH, 13.7),
            "eave": 7.45,
            "eaves": {"boards": (70, 76, 96), "beams": (44, 50, 72), "gap": 0.4},
            "wall": (232, 232, 226),
            "joinery": BLUE,
            "base": "smooth",
            "high": 0.85,
            "base_tone": GREY,
            "openings": [
                ("door", 2.3, 1.6, 0, 2.95, BLUE, edge(BLUE)),
                ("door", 6.0, 1.6, 0, 2.95, BLUE, edge(BLUE)),
                ("open", 10.75, 1.7, 0, 3.0, DARK, {"frame": None}),
                *(("window", t, 1.15, 4.62, 6.95, BLUE, deep) for t in (2.1, 5.85, 9.6)),
            ],
            "draw": _blue,
            "flat": [*seen(BLUES[0]), *seen(BLUES[1]), (9.4, 12.1, 3.0, 4.2, (128, 104, 88)), (9.4, 9.9, -0.3, 3.0, (128, 104, 88)), (11.6, 12.1, -0.3, 3.0, (128, 104, 88))],
        },
        {  # its eave, a second balcony and a door with a barred light over it show in the photograph, good to 1 m
            "name": "Marqués, blue balcony, upper part",
            "photos": ['CALLE MARQUEZ 263 "NUCLEO HISTORICO" 01.jpg'],
            "line": along(NORTH, 0, 7.6),
            "datum": zero(NORTH, 13.7),
            "eave": 7.45,
            "eaves": {"boards": (70, 76, 96), "beams": (44, 50, 72), "gap": 0.4},
            "wall": (232, 232, 226),
            "joinery": BLUE,
            "base": "smooth",
            "high": 0.85,
            "base_tone": GREY,
            "openings": [
                ("window", 4.95, 1.15, 4.62, 6.95, BLUE, deep),
                ("door", 6.2, 1.5, 0, 2.7, (52, 46, 44), edge((226, 218, 196))),
                ("grille", 6.2, 1.4, 3.5, 4.3, DARK, {"frame": None}),
            ],
            "draw": _blue_2,
            "flat": seen(BLUES_2[0]),
        },
        {
            "name": "Marqués, cream house",
            "photos": both,
            "line": ((-174.40, -257.11), (-162.87, -250.01)),
            "eave": 8.1,
            "eaves": {"boards": (232, 220, 180), "beams": (226, 212, 170)},
            "wall": (232, 230, 215),
            "joinery": (58, 84, 66),
            "base": "smooth",
            "high": 1.15,
            "base_tone": GREY,
            "openings": [
                ("door", 2.7, 1.35, 0, 2.65, (52, 74, 60), frame),
                ("door", 6.7, 1.35, 0, 2.9, (44, 84, 62), frame),
                ("door", 11.2, 1.25, 0, 2.85, (44, 74, 58), {**frame, "tone": (112, 100, 92), "wide": 0.3}),
                *(("window", t, 1.1, 4.7, 7.05, (62, 74, 62), deep) for t in (2.7, 6.7)),
                ("window", 11.25, 1.1, 3.9, 7.1, (62, 50, 42), deep),
            ],
            "draw": _cream,
            "flat": [*seen(BRACKETS[0]), (0, 13.5, 6.2, 6.33, (222, 208, 160), 0.05)],
        },
        {
            "name": "Marqués, Imperial Golden House Inn",
            "photos": ["Casa de Martín Chambi.jpg", "Casa Martín Chambi.jpg", "Strato Marqués (Kusko) 01.jpg"],
            "line": ((-162.87, -250.01), LOWER[0]),
            "eave": 9.25,
            "eaves": {"boards": (106, 98, 89), "beams": (92, 84, 74), "reach": 0.94},
            "wall": (237, 216, 181), "joinery": CHAMBI,
            "base": "smooth", "high": 1.26, "base_tone": (126, 139, 151),
            "openings": [
                ("open", 2.18, 2.06, 0, 2.74), ("shop", 6.68, 1.88, 0.06, 2.93, CHAMBI, {"frame": None, "inside": 0}),
                ("shop", 12.13, 2.24, 0.58, 2.84, CHAMBI, {"frame": None, "inside": 2}),
                ("shutter", 2.18, 1.56, 3.68, 5.97), ("shutter", 8.2, 1.4, 3.68, 5.97),
                ("window", 11.76, 1.88, 3.68, 5.97, CHAMBI, {"panes": (4, 5)}),
                ("window", 2.18, 1.14, 6.85, 8.71), ("shutter", 11.76, 1.24, 6.85, 8.71),
            ],
            "draw": _golden,
            "flat": seen(INN),
        },
        *_lower(),
    ]


# ---------------------------------------------------------------- San Bernardo: the church door and the Casa de la Cultura

CHURCH, HOUSE = 4.7, 16.0  # the middle of the two portals


def church_door(m, c, sill):
    half, spring = 1.28, sill + 3.1
    hole = arch(c, half, spring, half, sill - 0.5)
    paint(m, smooth=STONE)
    m.slab("smooth", box(c - 2.35, sill - 0.5, c + 2.35, sill + 5.9).difference(hole), -0.12, 0.25, back=False)
    ring = arch(c, half + 0.34, spring, half + 0.34, sill)
    m.slab("smooth", ring.difference(hole), -0.2, -0.12, back=False)
    m.slab("smooth", ring.difference(ring.buffer(-0.1)).difference(box(c - 3, sill - 1, c + 3, spring)), -0.25, -0.2, back=False)
    for s in (-1, 1):
        t = c + s * 2.05
        m.box("smooth", c + s * 1.45 - 0.22, c + s * 1.45 + 0.22, spring - 0.12, spring + 0.08, -0.27, 0.0, "k")
        for w, u0, u1, d in ((0.42, -0.5, 0.28, 0.44), (0.34, 0.28, 1.5, 0.36), (0.42, 1.5, 1.72, 0.44)):  # pedestal
            m.box("smooth", t - w, t + w, sill + u0, sill + u1, -d, 0.0, "k")
        for k in range(9):  # rusticated shaft: blocks with one upright groove, set apart by shadow lines
            u = sill + 1.72 + k * 0.375
            m.box("smooth", t - 0.25, t + 0.25, u, u + 0.375, -0.25, 0.0, "k")
            for x in (-0.16, 0.16) if k % 2 else (0,):
                m.box("smooth", t + x - (0.13 if k % 2 else 0.29), t + x + (0.13 if k % 2 else 0.29), u + 0.03, u + 0.34, -0.33, -0.25, "k")
        for w, u0, u1, d in ((0.33, 5.1, 5.22, 0.38), (0.4, 5.22, 5.34, 0.46), (0.28, 5.34, 5.78, 0.34), (0.38, 5.78, 5.88, 0.45), (0.46, 5.88, 6.02, 0.54)):
            m.box("smooth", t - w, t + w, sill + u0, sill + u1, -d, 0.0, "k")
        # A scroll, all that stands of a broken pediment.
        a = np.linspace(0.1, 1.25, 9)
        curve = lambda r: np.column_stack([c + s * (0.75 + r * np.cos(a)), sill + 6.0 + r * np.sin(a) * 1.05])
        m.slab("smooth", Polygon(np.concatenate([curve(1.5), curve(1.16)[::-1]])).buffer(0), -0.34, 0.0)
        m.turned("smooth", c + s * 1.16, -0.2, [(0.03, sill + 7.2), (0.13, sill + 7.32), (0.03, sill + 7.44)], 10)
    for w, u0, u1, d in ((1.75, 5.2, 5.32, 0.2), (1.75, 5.76, 5.9, 0.26)):
        m.box("smooth", c - w, c + w, sill + u0, sill + u1, -d, 0.0, "k")
    for k in range(7):
        m.box("smooth", c - 1.62 + k * 0.47, c - 1.2 + k * 0.47, sill + 5.4, sill + 5.7, -0.17, 0.0, "k")
    paint(m, inca=(132, 106, 92))
    m.slab("inca", box(c - 1.95, sill + 5.9, c + 1.95, sill + 6.75), -0.1, 0.0)
    m.slab("inca", box(c - 1.55, sill + 6.75, c + 1.5, sill + 7.15), -0.1, 0.0)
    paint(m, smooth=STONE)
    m.slab("smooth", hole.difference(hole.buffer(-0.012, join_style="mitre")), -0.1, 0.24, back=False)
    m.box("smooth", c - half, c + half, sill - 0.6, sill + 0.01, -0.12, 0.3, "k")
    leaves(m, hole, c, half, sill, spring + half, (30, 42, 46), 0.14, studs=False)
    paint(m, wood=(36, 50, 54), metal=(206, 158, 82))
    for s in (-1, 1):
        for u in (0.55, 1.0, 1.55, 2.35, 3.05, 3.62):
            reach = half - 0.08 if u < 3.2 else half - 0.3
            m.box("wood", *sorted((c + s * 0.06, c + s * reach)), sill + u - 0.03, sill + u + 0.03, 0.11, 0.14, "k")
            for x in np.linspace(0.16, reach - 0.1, 5 if u < 3.2 else 4):
                m.turned("metal", c + s * x, 0.1, [(0.005, sill + u - 0.06), (0.06, sill + u), (0.005, sill + u + 0.06)], 7)
        for u in np.arange(0.25, 4.1, 0.31):
            m.turned("metal", c + s * 0.09, 0.09, [(0.005, sill + u - 0.06), (0.06, sill + u), (0.005, sill + u + 0.06)], 7)
        m.box("metal", c + s * 0.72 - 0.07, c + s * 0.72 + 0.07, sill + 3.18, sill + 3.5, 0.07, 0.14, "k")  # knockers


def house_door(m, c, sill):
    hole, top = portal(m, c, 1.0, sill + 2.45, foot=sill, pediment="broken", reach=0.36, tone=STONE, width=0.8)
    paint(m, smooth=STONE)
    for s in (-1, 1):
        t = c + s * 1.45
        for w, u0, u1, d in ((0.42, -0.4, 0.3, 0.44), (0.34, 0.3, 1.15, 0.39), (0.42, 1.15, 1.35, 0.44)):
            m.box("smooth", t - w, t + w, sill + u0, sill + u1, -d, 0.0, "k")
        m.box("smooth", c + s * 1.1 - 0.2, c + s * 1.1 + 0.2, sill + 2.32, sill + 2.5, -0.3, 0.0, "k")
        foot = sill + 4.17  # steep shoulders that carry the arch, with worn carving on their backs
        m.slab("smooth", Polygon([(c + s * 1.9, foot), (c + s * 0.8, foot), (c + s * 0.8, foot + 1.22), (c + s * 0.92, foot + 1.22)]), -0.26, 0.0)
        m.slab("smooth", Polygon([(c + s * 1.98, foot), (c + s * 1.68, foot), (c + s * 0.8, foot + 1.0), (c + s * 0.8, foot + 1.26), (c + s * 0.94, foot + 1.26)]), -0.4, -0.26)
        for x in np.linspace(1.8, 1.02, 5):
            u = foot + (1.98 - x) * 1.21
            m.turned("smooth", c + s * x, -0.33, [(0.02, u - 0.08), (0.12, u + 0.03), (0.03, u + 0.16)], 7)
        p, u = c + s * 1.32, foot + 0.78  # obelisks
        m.turned("smooth", p, -0.16, [(0.2, u), (0.2, u + 0.22), (0.16, u + 0.24), (0.09, u + 0.92), (0.13, u + 0.96), (0.03, u + 1.0), (0.11, u + 1.1), (0.02, u + 1.21)], 4)
    base, r = sill + 4.17, 0.98
    field = arch(c, r, base + 0.95, r, base)
    m.slab("smooth", field, -0.12, 0.0)
    m.slab("smooth", field.difference(arch(c, r - 0.22, base + 0.95, r - 0.22, base)), -0.36, -0.12)
    m.slab("smooth", field.difference(arch(c, r - 0.08, base + 0.95, r - 0.08, base)), -0.41, -0.36)
    inner = arch(c, r - 0.28, base + 0.95, r - 0.28, base + 0.06)
    paint(m, smooth=(150, 116, 98))
    for x in np.arange(-0.6, 0.61, 0.2):  # coats of arms, too fine to copy: an even relief
        for k, u in enumerate(np.arange(base + 0.14, base + 1.6, 0.2)):
            knot = Polygon([(c + x - 0.08, u), (c + x, u - 0.08), (c + x + 0.08, u), (c + x, u + 0.08)]) if k % 2 else box(c + x - 0.075, u - 0.06, c + x + 0.075, u + 0.06)
            if inner.covers(knot):
                m.slab("smooth", knot.difference(knot.buffer(-0.035)), -0.165, -0.12, back=False)
    paint(m, smooth=STONE)
    m.slab("smooth", hole.difference(hole.buffer(-0.012, join_style="mitre")), -0.1, 0.24, back=False)
    m.box("smooth", c - 1.0, c + 1.0, sill - 0.6, sill + 0.01, -0.12, 0.3, "k")
    leaves(m, hole, c, 1.0, sill, sill + 3.45, (28, 36, 42), 0.14, studs=False)
    paint(m, metal=(190, 142, 76))
    for u in (0.12, 0.75, 1.35, 1.75, 2.35, 2.95):
        reach = 0.92 if u < 2.5 else 0.72
        for x in np.linspace(-reach, reach, 9):
            m.turned("metal", c + x, 0.12, [(0.005, sill + u - 0.035), (0.032, sill + u), (0.005, sill + u + 0.035)], 6)


def _san_bernardo(m, f):
    for a, b, beams in ((0, 13.2, (226, 226, 222)), (13.2, 18.4, (64, 42, 30)), (18.4, f.length, (226, 226, 222))):  # bare wood over the portal
        low_eave(m, f, a, b, 8.1, (232, 232, 228), beams, closed=(a == 0, b > 20))
    lining(m, f, "San Bernardo, church and Casa de la Cultura")
    church_door(m, CHURCH, f.street(CHURCH) + 0.25)
    house_door(m, HOUSE, f.street(HOUSE) + 0.3)
    paint(m, wood=(30, 38, 46))
    for t in (20.4, 24.3):  # balustrade in front of the shutters
        m.box("wood", t - 0.7, t + 0.7, 6.2, 6.28, -0.09, 0.0, "k")
        for x in np.linspace(-0.55, 0.55, 6):
            m.turned("wood", t + x, -0.03, [(0.02, 5.32), (0.05, 5.6), (0.02, 5.75), (0.05, 5.95), (0.02, 6.2)], 6)
    m.box("wood", 9.35, 9.62, 6.35, 7.25, -0.95, -0.1)  # the clock, hung across the pavement
    paint(m, plaster=(240, 240, 234))
    for t, side in ((9.35, -1), (9.62, 1)):
        a = np.linspace(0, 2 * np.pi, 21)[:-1]
        rim = np.column_stack([np.full(20, t + side * 0.012), 6.8 + 0.38 * np.sin(a), -0.525 + 0.38 * np.cos(a)])
        m.add("plaster", np.vstack([[t + side * 0.012, 6.8, -0.525], rim]), np.tile([side, 0, 0], (21, 1)), np.zeros((21, 2)), [[0, k + 1, (k + 1) % 20 + 1] for k in range(20)])
        for a in np.arange(12) * np.pi / 6:  # hours
            u, d = 6.8 + 0.31 * np.sin(a), -0.525 + 0.31 * np.cos(a)
            m.box("wood", t - 0.015, t + 0.015, u - 0.03, u + 0.03, d - 0.012, d + 0.012)
        for u0, u1, d0, d1 in ((6.8, 7.06, -0.54, -0.51), (6.6, 6.8, -0.545, -0.505)):
            m.box("wood", t - 0.02, t + 0.02, u0, u1, d0, d1)


def _bernardo():
    black = (30, 36, 42)
    bars, thin = {"frame": None}, {"frame": "wood", "wide": 0.05}
    c, h = CHURCH, HOUSE
    red, dun = (136, 112, 101), (122, 112, 105)
    cut, roof = lowered(0, 29.4, 8.1, 10.5, (232, 232, 228))
    return [{
        "name": "San Bernardo, church and Casa de la Cultura",
        "photos": ["Ingreso al templo de San Bernardo, Cusco.jpg", "Casa de la cultura de Cusco.jpg", "Casa de la cultura de Cusco 01.jpg"],
        "line": ((-80.79, -276.35), (-98.51, -252.92)),
        **cut,  # the corner house on the same mapped outline is higher
        "wall": WHITE,
        "joinery": black,
        "high": 0,
        "openings": [
            ("window", c - 3.35, 0.75, 4.15, 5.55, black, {**thin, "panes": (1, 1)}),
            ("window", 11.9, 2.4, 5.65, 7.25, black, {**thin, "panes": (1, 1)}),
            ("grille", 12.45, 1.9, 1.3, 2.6, black, bars),
            ("grille", 12.9, 0.7, 2.85, 3.1, black, bars),
            ("window", h - 0.05, 1.1, 6.3, 7.8, black, {**thin, "panes": (1, 2)}),
            ("shutter", 20.4, 1.25, 5.3, 7.65, black, thin),
            ("shutter", 24.3, 1.25, 5.3, 7.65, black, thin),
            ("grille", 21.6, 0.8, 2.2, 3.35, black, bars),
        ],
        "bands": [
            (0, c - 2.35, -0.9, 3.45, 0.05, "inca", dun),
            *step(c + 2.35, 8.9, (3.5, 3.45, 3.45, 3.0, 2.6), "inca", dun),
            *step(8.9, 10.6, (2.3, 2.1, 1.4, 0.6), "rubble", red),
            (10.6, h - 2.4, -0.6, 0.45, 0.05, "rubble", red),
            (h - 2.4, h - 1.8, -0.6, 2.5, 0.04, "smooth", (112, 94, 86)),
            *((a, b, -0.6, 1.75, 0.05, "rubble", red) for a, b in ((h + 1.8, 21.15), (22.1, 29.4))),
            *step(h + 1.8, 21.15, (3.35, 3.3, 3.3, 3.4), "inca", red, foot=1.75),
            *step(22.1, 24.6, (3.45, 3.4, 3.35), "inca", red, foot=1.75),
            (21.15, 22.1, -0.6, 1.2, 0.05, "rubble", red),
            *step(24.6, 29.4, (4.3, 4.7, 4.75, 4.7, 4.75), "inca", red, foot=1.75),
        ],
        "cuts": [*cut["cuts"], arch(c, 1.28, 3.08, 1.28, -0.6), arch(h, 1.0, 2.79, 1.0, -0.4)],
        "draw": _san_bernardo,
        "flat": [
            (c - 2.35, c + 2.35, -0.4, 5.9, STONE), (c - 1.75, c + 1.75, 5.9, 7.0, (132, 106, 92)), (c - 1.28, c + 1.28, 0, 3.9, black, 0.16), (c - 0.9, c + 0.9, 3.9, 4.3, black, 0.16),
            (h - 1.8, h + 1.8, -0.2, 4.6, STONE), (h - 0.98, h + 0.98, 4.6, 6.0, (150, 116, 98)), (h - 1.0, h + 1.0, 0.3, 3.2, black, 0.16), (h - 0.65, h + 0.65, 3.2, 3.65, black, 0.16),
            (9.35, 9.6, 6.35, 7.25, black, 0.9), *roof,
        ],
    }]


# ---------------------------------------------------------------- Santa Teresa: the tax office (Sunat)

NAVY, INK = (30, 62, 108), (20, 32, 58)
SUNAT_EAVE = {"boards": (24, 44, 78), "beams": None}  # curved brackets carry it


def _sunat(m, f):
    lining(m, f, "Sunat, Santa Teresa 370")
    paint(m, wood=INK)
    for t in np.arange(0.25, f.length, 0.5):
        strut(m, t, 5.3 if t < 7.2 or 14.6 < t < 17.1 else 5.5, f.top)
    paint(m, wood=(24, 44, 78))
    m.box("wood", 14.6, 17.05, 3.75, 5.3, -0.42, 0.0, "k")  # the window over the door
    m.box("wood", 15.2, 16.5, 3.1, 3.75, -0.3, 0.0, "k")
    m.box("wood", 14.55, 17.1, 3.68, 3.78, -0.46, 0.0, "k")
    m.box("wood", 14.55, 17.1, 5.2, 5.32, -0.46, 0.0, "k")
    paint(m, wood=NAVY)
    for t in np.linspace(14.68, 16.97, 6):
        m.box("wood", t - 0.05, t + 0.05, 3.78, 5.2, -0.46, -0.42, "k")
    for a, b in zip(np.linspace(14.68, 16.97, 6), np.linspace(14.68, 16.97, 6)[1:]):
        m.box("glass", a + 0.06, b - 0.06, 3.9, 5.1, -0.435, -0.42, "k")
    jambs(m, f, (112, 98, 90), (15.85, 1.7, 2.3))
    m.tint = {}
    foot = f.street(15.85)
    for s, t0 in ((-1, 15.0), (1, 16.7)):  # large squared blocks beside the door, on a bed of the same stone
        m.box("inca", *sorted((t0, t0 + s * 1.36)), foot - 0.5, foot + 2.35, -0.08, 0.0, "k")
        for k, w in enumerate((1.5, 1.42, 1.5, 1.38, 1.48, 1.4)):
            m.box("inca", *sorted((t0, t0 + s * w)), foot + k * 0.42 - (0.5 if k == 0 else 0.15), foot + 0.255 + k * 0.42, -0.12, 0.0, "k")
    m.box("inca", 14.6, 17.1, foot + 2.3, foot + 3.1, -0.14, 0.0, "k")


def _sunat_low(m, f):
    lining(m, f, "Sunat, Santa Teresa 366")
    paint(m, wood=INK)
    for t in np.arange(0.12, f.length, 0.52):
        strut(m, t, 5.0 if t < 3.1 else 4.75, f.top)


def _tax_office():
    blue = {"frame": "wood", "tone": NAVY, "wide": 0.13}
    wall = (226, 230, 238)
    shade = lambda length, low, top: [(t, t + 0.12, low, top - 0.25, INK, 0.2) for t in np.arange(0.25, length, 0.5).round(2).tolist()]
    return [
        {
            "name": "Sunat, Santa Teresa 370",
            "photos": ["Fachada Sunat Cusco 01.jpg", "Fachada Sunat Cusco 02.jpg"],
            "line": ((-267.48, 51.96), (-257.45, 31.92)),
            "eave": 7.0,
            "eaves": SUNAT_EAVE,
            "wall": wall,
            "joinery": NAVY,
            "high": 0,
            "openings": [
                ("window", 0.52, 0.55, 4.5, 5.15, NAVY, {**blue, "panes": (1, 1)}),
                ("window", 2.55, 3.05, 3.72, 5.15, NAVY, {**blue, "panes": (6, 1)}),
                ("window", 5.72, 2.95, 4.5, 5.15, NAVY, {**blue, "panes": (6, 1)}),
                ("open", 15.85, 1.7, 0, 2.3, INK, {"frame": None}),
            ],
            "draw": _sunat,
            "flat": [*shade(22.4, 5.45, 7.0), (14.6, 17.05, 3.75, 5.3, INK, 0.4), (15.2, 16.5, 3.1, 3.75, INK, 0.3), (13.5, 14.98, -0.7, 2.1, (124, 108, 98), 0.09), (16.72, 18.2, -0.7, 2.1, (124, 108, 98), 0.09), (14.6, 17.1, 2.1, 2.85, (124, 108, 98), 0.12)],
        },
        {
            "name": "Sunat, Santa Teresa 366",
            "photos": ["Fachada Sunat Cusco 02.jpg"],
            "line": along(((-257.45, 31.92), (-245.37, 14.19)), 0, 8.6),
            "eave": 6.2,
            "eaves": SUNAT_EAVE,
            "wall": wall,
            "joinery": NAVY,
            "high": 0,
            "openings": [
                ("window", 1.65, 2.7, 3.95, 4.95, NAVY, {**blue, "panes": (5, 1)}),
                ("door", 2.45, 0.8, 0, 2.25, NAVY, {**blue, "wide": 0.08}),
                ("window", 6.15, 2.05, 0.05, 2.0, BLACK, {**blue, "wide": 0.3, "panes": (2, 1), "from": "street"}),
            ],
            "draw": _sunat_low,
            "flat": shade(8.6, 4.75, 6.2),
        },
    ]


# ---------------------------------------------------------------- Plateros 344: cream, with red carved balconies

RED, RED_DARK = (142, 62, 48), (104, 36, 32)
REDS = [(c - 1.6, c + 1.6, 4.1, 5.65, RED, {"board": 0.72, "bars": "iron", "reach": 0.7, "posts": 2}) for c in (4.0, 10.6, 17.7)]
ARCHES = ((4.05, 1.3, 3.55), (10.55, 1.08, 3.75), (17.65, 1.05, 3.3))  # middle, half width, crown


def _plateros_344(m, f):
    lining(m, f, "Plateros 344")
    paint(m, metal=(122, 52, 42))
    galleries(m, REDS)
    paint(m, wood=(122, 48, 38), metal=(122, 52, 42))
    for c in (4.0, 10.6, 17.7):
        for a, b in ((c - 1.48, c - 0.06), (c + 0.06, c + 1.48)):
            panel = box(a, 4.24, b, 4.68)
            for t in np.arange(a - 0.9, b, 0.3):
                for x0, x1 in ((t, t + 0.9), (t + 0.9, t)):
                    m.slab("wood", Polygon([(x0 - 0.02, 4.2), (x0 + 0.02, 4.2), (x1 + 0.02, 4.72), (x1 - 0.02, 4.72)]).intersection(panel), -0.73, -0.7, back=False)
        for t in np.arange(c - 1.35, c + 1.4, 0.2):
            ring = Polygon([(t + 0.085 * np.cos(x), 5.08 + 0.085 * np.sin(x)) for x in np.arange(8) * np.pi / 4])
            m.slab("metal", ring.difference(ring.buffer(-0.02)), -0.68, -0.665, back=False)
    paint(m, plaster=(236, 232, 218))
    m.box("plaster", 0, f.length, f.top - 0.55, f.top - 0.38, -0.12, 0.0, "k")
    m.box("plaster", 0, f.length, f.top - 0.38, f.top - 0.2, -0.24, 0.0, "k")
    paint(m, wood=RED_DARK)
    m.box("wood", 0, f.length, 4.02, 4.1, -0.03, 0.0, "k")
    for c in (4.0, 10.6, 17.7):
        for s in (-1, 1):
            t = c + s * 1.65
            paint(m, plaster=(238, 226, 184), wood=RED_DARK)
            m.box("plaster", t - 0.17, t + 0.17, 4.1, 7.1, -0.07, 0.0, "k")
            m.box("wood", t - s * 0.2 - 0.04, t - s * 0.2 + 0.04, 4.1, 7.1, -0.05, 0.0, "k")
            m.box("wood", t - 0.26, t + 0.26, 4.02, 4.2, -0.11, 0.0, "k")
            for k, w in enumerate((0.18, 0.24, 0.2, 0.27, 0.31)):  # leafy capital
                m.box("wood", t - w, t + w, 6.62 + k * 0.12, 6.74 + k * 0.12, -0.1 - k * 0.025, 0.0, "k")
            paint(m, wood=(138, 96, 62))
            m.turned("wood", c + s * 1.08, -0.08, [(0.13, 5.55), (0.15, 5.85), (0.13, 6.12)], 8)  # lamps of pierced wood
        paint(m, wood=RED_DARK)
        crest = [(c + x, 7.0 + u) for x, u in ((-1.05, 0.12), (-0.98, 0.0), (-0.72, 0.1), (-0.4, 0.02), (-0.2, 0.2), (0, 0.27), (0.2, 0.2), (0.4, 0.02), (0.72, 0.1), (0.98, 0), (1.05, 0.12), (0.72, 0.2), (0.42, 0.13), (0.22, 0.32), (0, 0.4), (-0.22, 0.32), (-0.42, 0.13), (-0.72, 0.2))]
        m.slab("wood", Polygon(crest), -0.12, 0.0)
    paint(m, wood=(72, 60, 46))
    for c in (7.2, 14.1):  # armour on the wall
        m.slab("wood", Polygon([(c - 0.4, 6.85), (c + 0.4, 6.85), (c + 0.34, 6.05), (c, 5.75), (c - 0.34, 6.05)]), -0.08, 0.0)
        m.slab("wood", Polygon([(c - 0.22, 6.6), (c + 0.22, 6.6), (c + 0.26, 6.15), (c - 0.26, 6.15)]), -0.18, -0.08)
        m.turned("wood", c, -0.12, [(0.12, 6.62), (0.15, 6.78), (0.03, 6.95)], 8)
    paint(m, smooth=(148, 128, 112))
    for c, half, crown in ARCHES:  # carved imposts and bases
        foot = f.street(c)
        hole = arch(c, half, crown - half * 0.92, half * 0.92, foot - 0.3)
        rim = hole.difference(hole.buffer(-0.012, join_style="mitre"))
        m.slab("smooth", rim, -0.04, 0.23, back=False)
        if half == 1.05:  # the open door: a dark passage
            paint(m, wood=(20, 17, 15))
            m.slab("wood", rim, 0.23, 0.52, back=False)
            m.slab("wood", hole, 0.49, 0.52, back=False)
        for s in (-1, 1):
            t = c + s * (half + 0.17)
            m.box("smooth", t - 0.24, t + 0.24, crown - half * 0.92 - 0.14, crown - half * 0.92, -0.16, 0.0, "k")
            m.box("smooth", t - 0.23, t + 0.23, foot - 0.3, foot + 0.45, -0.14, 0.0, "k")


def _red_balconies():
    ring = {"frame": "stone", "tone": (148, 128, 112), "wide": 0.34}
    foot = lambda t: 0.4 - 0.8 * t / 21.6
    door = [("shop", (150, 60, 42), {"inside": 0, "arched": 1.05}), ("gate", (138, 48, 34), {"arched": 0.98}), ("open", DARK, {"arched": 0.95})]
    return [{
        "name": "Plateros 344",
        "photos": ["Strato Plateros (Kusko) 06.jpg"],
        "line": ((-163.24, 42.07), (-147.66, 27.01)),
        "eave": 7.85,
        "eaves": {"boards": (228, 222, 206), "beams": (226, 220, 204), "gap": 2.6},
        "wall": (240, 226, 176),
        "joinery": RED,
        "base": "rubble",
        "high": 0.8,
        "base_tone": (118, 98, 86),
        "openings": [
            *((kind, c, half * 2, 0, crown - foot(c), colour, {**ring, **look}) for (c, half, crown), (kind, colour, look) in zip(ARCHES, door)),
            *(("window", c, 1.5, 4.12, 6.85, RED, {"frame": "wood", "wide": 0.13, "panes": (4, 4)}) for c in (4.0, 10.6, 17.7)),
        ],
        "draw": _plateros_344,
        "flat": [p for g in REDS for p in seen(g)] + [(0, 21.6, 4.02, 4.1, RED_DARK, 0.05)] + [(c + s * 1.65 - 0.17, c + s * 1.65 + 0.17, 6.6, 7.2, RED_DARK) for c in (4.0, 10.6, 17.7) for s in (-1, 1)],
    }]


# ---------------------------------------------------------------- its white neighbour, five windows wide

FIVE = (2.9, 7.4, 12.1, 16.8, 21.3)


def _white_house(m, f):
    lining(m, f, "Plateros, white house with five windows")
    gallery(m, 10.95, 13.25, 5.05, 6.2, (50, 40, 36), reach=0.65, board=0.3, posts=2)
    paint(m, plaster=(240, 240, 238))
    length = f.length
    for u0, u1, d in ((4.55, 4.7, 0.1), (4.7, 4.86, 0.2), (8.3, 8.38, 0.08), (8.38, 8.7, 0.03), (8.7, 8.82, 0.16), (8.82, 8.95, 0.28)):
        m.box("plaster", 0, length, u0, u1, -d, 0.0, "k")
    for t in np.arange(0.35, length - 0.2, 0.5):
        m.box("plaster", t - 0.09, t + 0.09, 8.42, 8.66, -0.07, -0.03, "k")
    for c in FIVE:
        for s in (-1, 1):
            m.box("plaster", c + s * 0.82 - 0.1, c + s * 0.82 + 0.1, 4.95, 8.0, -0.1, 0.0, "k")
            m.box("plaster", c + s * 0.82 - 0.1, c + s * 0.82 + 0.1, 1.15, 3.55, -0.09, 0.0, "k")
        m.box("plaster", c - 1.0, c + 1.0, 8.0, 8.14, -0.2, 0.0, "k")
        m.box("plaster", c - 1.0, c + 1.0, 3.55, 3.68, -0.18, 0.0, "k")
        if c != FIVE[2]:
            m.box("plaster", c - 0.9, c + 0.9, 5.82, 5.95, -0.16, 0.0, "k")
            m.box("plaster", c - 0.55, c + 0.55, 5.1, 5.65, -0.05, 0.0, "k")
    for a, b in zip((0.0, *(c + 1.05 for c in FIVE)), (*(c - 1.05 for c in FIVE), length)):  # courses drawn in the plaster of the piers
        for u in (*np.arange(1.55, 4.4, 0.36), *np.arange(5.25, 8.2, 0.36)):
            m.box("plaster", a + 0.1, b - 0.1, u, u + 0.3, -0.035, 0.0, "k")
    paint(m, plaster=(158, 172, 90))
    for t in np.arange(0.4, length, 1.1):
        if all(abs(t - c) > 1.1 for c in (7.4, 12.1, 16.8)):
            m.box("plaster", t - 0.14, t + 0.14, f.street(t) - 0.2, 0.95, -0.12, 0.0, "k")


def _five_windows():
    sash, frame = (58, 48, 44), {"frame": None}
    return [{
        "name": "Plateros, white house with five windows",
        "photos": ["Strato Plateros (Kusko) 06.jpg"],
        "line": ((-147.38, 26.75), (-130.02, 9.84)),
        "eave": 9.15,
        "wall": (236, 236, 234),
        "joinery": sash,
        "high": 0,
        "openings": [
            *(("window", c, 1.3, 5.95, 7.95, sash, {"panes": (2, 3)}) for c in FIVE if c != FIVE[2]),
            ("window", FIVE[2], 1.2, 5.06, 7.95, sash, {"panes": (2, 4)}),
            ("window", FIVE[0], 1.3, 1.6, 3.5, (128, 84, 48), {"panes": (2, 2)}),
            ("door", FIVE[1], 1.25, 0, 3.05, (120, 78, 46), frame),
            ("shop", FIVE[2], 1.4, 0, 3.2, BLACK, {**frame, "inside": 1}),
            ("shop", FIVE[3], 1.4, 0, 3.4, BLACK, {**frame, "inside": 3}),
            ("window", FIVE[4], 1.3, 1.2, 3.4, (128, 84, 48), {"panes": (2, 2)}),
        ],
        "bands": [(0, 24.2, -0.8, 1.05, 0.06, "plaster", (160, 174, 92)), (0, 24.2, 1.05, 1.2, 0.14, "plaster", (166, 180, 98))],
        "draw": _white_house,
        "flat": [(10.95, 13.25, 4.9, 6.2, (42, 34, 30), 0.65), (0, 24.2, 4.55, 4.86, (222, 222, 220), 0.15), (0, 24.2, 8.7, 8.95, (222, 222, 220), 0.2)],
    }]


# ---------------------------------------------------------------- Plateros, the long white row opposite

ROW = ((-163.56, 28.49), (-197.06, 62.73))
LONG = 47.9
UMBER = (66, 50, 44)


def level(t, above):
    """Height of an upper-floor line: it climbs 2 cm a metre, like the street."""
    return round(above + 0.02 * (t - 8), 2)


# From the open end by the little square, in metres: middle, width, what it is.
UPSTAIRS = [(2.6, 2.1, "low"), (7.8, 2.9, "tall"), (12.9, 2.1, "low"), (18.3, 2.9, "tall"), (22.9, 1.9, "low"), (30.4, 7.8, "glass"), (36.7, 1.8, "low"), (41.3, 2.9, "tall")]
DOWNSTAIRS = [(2.7, 1.6, "shop"), (8.1, 1.8, "shop"), (13.1, 1.4, "shop"), (17.8, 1.4, "shop"), (23.1, 1.6, "gate"), (28.1, 1.5, "shop"), (31.6, 1.1, "door"), (36.4, 1.1, "door"), (40.3, 1.1, "door"), (44.6, 1.4, "shop")]
BALCONIES = []
for _c, _w, _kind in UPSTAIRS:
    _t = LONG - _c
    _style = {"reach": 0.6, "bars": "lattice", "fringe": True} | ({} if _kind == "low" else {"roof": level(_t, 5.25), "reach": 0.8}) | ({"glass": True, "posts": 4, "bars": "wood", "board": 0.35} if _kind == "glass" else {})
    BALCONIES.append((_t - _w / 2, _t + _w / 2, level(_t, 2.85), level(_t, 3.95), UMBER, _style))


def _row(m, f):
    lining(m, f, "Plateros, white row")
    paint(m, metal=(56, 44, 40))
    galleries(m, BALCONIES)
    c = LONG - 23.1
    foot = f.street(c)
    paint(m, smooth=(112, 92, 82))
    for s in (-1, 1):
        t = c + s * 0.98
        m.box("smooth", t - 0.2, t + 0.2, foot - 0.3, foot + 0.35, -0.24, 0.0, "k")
        m.box("smooth", t - 0.14, t + 0.14, foot + 0.35, foot + 2.2, -0.18, 0.0, "k")
        m.box("smooth", t - 0.22, t + 0.22, foot + 2.2, foot + 2.36, -0.26, 0.0, "k")
    m.box("smooth", c - 1.12, c + 1.12, foot + 2.36, foot + 2.66, -0.16, 0.0, "k")
    m.box("smooth", c - 1.3, c + 1.3, foot + 2.66, foot + 2.8, -0.32, 0.0, "k")


def _long_row():
    sash = {"frame": "wood", "wide": 0.08, "panes": (2, 4)}
    bare = edge(UMBER)
    ups = [(LONG - c + x, w) for c, wide, kind in UPSTAIRS for x, w in (((-2.2, 1.1), (1.8, 1.1)) if kind == "glass" else ((0.45 if kind == "tall" else 0, 1.0),))]
    return [
        {
            "name": "Plateros, white row",
            "photos": ["Strato Plateros (Kusko) 05.jpg", "Strato Plateros en Kusko 01.jpg", "Strato Plateros en Kusko 02.jpg"],
            "line": ROW,
            "eave": 6.75,
            "eaves": {"boards": (228, 226, 218), "beams": None},
            "wall": (238, 237, 230),
            "joinery": UMBER,
            "base": "smooth",
            "high": 0.8,
            "base_tone": (82, 68, 62),
            "openings": [
                *((kind, LONG - c, w, 0, 2.2 if kind != "gate" else 2.3, UMBER, {**bare, "inside": k % 4} if kind == "shop" else bare) for k, (c, w, kind) in enumerate(DOWNSTAIRS)),
                *(("window", t, w, level(t, 2.87), level(t, 4.95), UMBER, sash) for t, w in ups),
            ],
            "draw": _row,
            "flat": [p for g in BALCONIES for p in seen(g)],
        },
        {
            "name": "Plateros, end of the white row",
            "photos": ["Strato Plateros en Kusko 01.jpg", "Strato Plateros en Kusko 02.jpg"],
            "line": along(((-197.06, 62.73), (-205.03, 55.04)), 0, 6.65),
            "eave": 5.9,
            "wall": (242, 241, 236),
            "joinery": UMBER,
            "high": 0,
            "openings": [("grille", 5.0, 1.65, 3.85, 5.0, (120, 96, 72)), ("grille", 5.5, 1.0, 1.55, 2.6, (196, 190, 180))],
            "bands": [(0, 6.65, -0.9, 0.62, 0.04, "plaster", (96, 82, 74))],
        },
        {
            "name": "Plateros, wooden gates on the little square",
            "photos": ["Strato Plateros en Kusko 01.jpg"],
            "line": along(((-201.89, 58.08), (-211.51, 65.11)), 0, 4.3),
            "eave": 5.6,
            "wall": (242, 241, 236),
            "joinery": UMBER,
            "high": 0,
            "openings": [
                ("door", 0.8, 0.95, 0, 2.5, (190, 112, 48), edge((214, 208, 196))),
                ("gate", 3.0, 2.2, 0, 2.5, (182, 104, 46), edge((214, 208, 196))),
                ("grille", 2.05, 1.05, 3.55, 5.0, (110, 60, 56)),
            ],
            "draw": _gates,
        },
    ]


# ---------------------------------------------------------------- further down, the house with two rows of arches



def _gates(m, f):
    lining(m, f, "Plateros, wooden gates on the little square")


# ---------------------------------------------------------------- Calle Garcilaso, going down: the blue portal, the brown balconies

ULTRA, UMBRA, WALNUT = (40, 62, 160), (70, 50, 40), (80, 56, 42)
HIGH_ROW, LOW_ROW = ((-270.79, -185.45), (-247.76, -171.35)), ((-247.76, -171.35), (-224.73, -157.25))
BLUE_DOOR = Polygon([(1.5, -0.6), (3.6, -0.6), (3.6, 3.12), (3.5, 3.38), (3.25, 3.55), (1.85, 3.55), (1.6, 3.38), (1.5, 3.12)])
BLUE_RAILS = [(a, b, 5.45, 6.82, ULTRA, {"bars": "turned", "board": 0.22, "reach": r, "posts": p}) for a, b, r, p in ((0.7, 4.4, 0.8, 2), (7.2, 9.1, 0.65, 1), (11.8, 13.7, 0.65, 1))]
COFFERED = [(3.0, 9.4, 4.9, 6.5, WALNUT, 1.0), (11.2, 15.2, 4.9, 6.5, WALNUT, 1.0)]  # counted from the start of the brown house
BROWN_EAVE = {"boards": (74, 56, 44), "beams": (50, 38, 32), "reach": 0.95}
BROWN_CUT, BROWN_FLAT = lowered(0, 6.2, 9.1, 10.5, BROWN_EAVE["boards"], 0.95)


def _blue_portal(m, f):
    tone = (150, 126, 108)
    lining(m, f, "Garcilaso, blue portal")
    for a, b, *_ in BLUE_RAILS:  # white undersides
        paint(m, plaster=(232, 230, 224))
        m.box("plaster", a, b, 5.2, 5.32, -0.6, 0.0, "k")
    galleries(m, BLUE_RAILS)
    for t, w, high in ((7.4, 1.4, 3.35), (12.5, 1.5, 3.35)):
        foot = max(f.street(t - w / 2), f.street(t + w / 2))
        for s in (-1, 1):
            quoins(m, t + s * w / 2, s, foot - 0.3, foot + high, (128, 100, 90), 0.42)
    paint(m, smooth=(142, 118, 102))
    m.slab("smooth", box(0.4, -0.7, 4.7, 4.3).difference(BLUE_DOOR), -0.12, 0.3, back=False)
    paint(m, smooth=tone)
    for s, t in ((-1, 1.05), (1, 4.05)):
        for w, u0, u1, d in ((0.5, -0.7, 0.62, 0.34), (0.45, 0.62, 0.74, 0.3), (0.36, 0.74, 3.26, 0.24), (0.42, 3.26, 3.36, 0.3), (0.5, 3.36, 3.52, 0.36)):
            m.box("smooth", t - w, t + w, u0, u1, -d, 0.0, "k")
        m.box("smooth", t - 0.22, t + 0.22, 0.95, 3.1, -0.27, -0.24, "k")
    m.box("smooth", 0.3, 4.8, 4.3, 4.42, -0.24, 0.0, "k")
    m.box("smooth", 0.2, 4.9, 4.42, 4.57, -0.34, 0.0, "k")
    m.box("smooth", 1.3, 3.8, -0.7, 0.4, -0.4, 0.35, "k")  # the step
    m.slab("smooth", BLUE_DOOR.difference(BLUE_DOOR.buffer(-0.012, join_style="mitre")), -0.1, 0.28, back=False)
    leaves(m, BLUE_DOOR, 2.55, 1.05, 0.4, 3.55, ULTRA, 0.2, studs=False)
    for s in (-1, 1):
        c = 2.55 + s * 0.53
        paint(m, wood=(48, 72, 176), metal=(146, 112, 58))
        for r, d in ((0.4, 0.17), (0.29, 0.14)):  # octagonal panels with a lion's head
            m.slab("wood", Polygon([(c + r * x, 2.78 + r * 1.15 * y) for x, y in ((-1, -0.5), (-0.55, -1), (0.55, -1), (1, -0.5), (1, 0.5), (0.55, 1), (-0.55, 1), (-1, 0.5))]), d, d + 0.03, back=False)
        m.turned("metal", c, 0.13, [(0.02, 2.58), (0.1, 2.66), (0.13, 2.78), (0.1, 2.9), (0.02, 2.96)], 8)
        m.slab("wood", box(c - 0.42, 0.62, c + 0.42, 2.1).difference(box(c - 0.35, 0.69, c + 0.35, 2.03)), 0.16, 0.2, back=False)
        for x0, u0, x1, u1 in ((-0.3, 0.8, 0.3, 1.95), (0.3, 0.8, -0.3, 1.95)):  # crossed garlands
            for k in np.linspace(0, 1, 7):
                m.turned("wood", c + x0 + (x1 - x0) * k, 0.19, [(0.02, u0 + (u1 - u0) * k - 0.07), (0.07, u0 + (u1 - u0) * k), (0.02, u0 + (u1 - u0) * k + 0.07)], 5)


def coffered(m, t0, t1, floor, rail, colour, reach):
    """A balcony boarded up to its rail with rows of small square panels."""
    gallery(m, t0, t1, floor, rail, colour, reach=reach, board=rail - floor - 0.08, posts=max(1, round((t1 - t0) / 3)))
    n, h = round((t1 - t0) / 0.5), (rail - floor - 0.2) / 3
    paint(m, wood=tuple(int(c * 1.35) for c in colour))
    for i in range(n):
        for k in range(3):
            t, u, w = t0 + (t1 - t0) * (i + 0.5) / n, floor + 0.08 + h * (k + 0.5), (t1 - t0) / n
            m.box("wood", t - w * 0.38, t + w * 0.38, u - h * 0.36, u + h * 0.36, -reach - 0.02, -reach, "k")
            m.box("wood", t - w * 0.18, t + w * 0.18, u - h * 0.17, u + h * 0.17, -reach - 0.04, -reach - 0.02, "k")
    for d in (-reach * 0.75, -reach * 0.28):  # the ends are what one sees along the street
        for k in range(3):
            u = floor + 0.08 + h * (k + 0.5)
            for q, x in ((0.38, 0.01), (0.18, 0.03)):
                m.box("wood", t0 - x, t1 + x, u - h * q, u + h * q, d - 0.5 * q, d + 0.5 * q, "bufk")


def hood(m, t, half, u, tone):
    paint(m, wood=tone)
    m.box("wood", t - half - 0.1, t + half + 0.1, u, u + 0.1, -0.12, 0.0, "k")
    m.box("wood", t - half - 0.18, t + half + 0.18, u + 0.1, u + 0.18, -0.2, 0.0, "k")


def _brown_house(m, f):
    lining(m, f, "Garcilaso, brown balconies")
    low_eave(m, f, 0, f.length, 9.1, closed=(True, False), **BROWN_EAVE)
    coffered(m, *COFFERED[0])  # it runs on over the next piece of the mapped wall
    hood(m, 5.1, 0.7, 8.05, UMBRA)
    paint(m, smooth=(120, 104, 94))
    foot = f.street(3.2)
    m.box("smooth", 2.1, 4.3, foot - 0.6, foot + 0.2, -0.42, 0.0, "k")


def _brown_house_2(m, f):
    lining(m, f, "Garcilaso, brown balconies, lower part")
    t0, t1, *rest = COFFERED[1]
    coffered(m, t0 - 6.2, t1 - 6.2, *rest)
    hood(m, 7.0, 0.7, 8.05, UMBRA)


def _garcilaso():
    glazed = {"frame": "wood", "wide": 0.09, "panes": (2, 4)}
    stone, bare = {"tone": (128, 104, 94), "wide": 0.2}, {"tone": (128, 104, 94), "wide": 0.12}
    masonry = (132, 110, 96)
    photos = ["Cusco DSCF1122.jpg"]
    fall = lambda t: round(-0.0645 * (t - 2.55), 2)  # the street, as mapped
    return [
        {
            "name": "Garcilaso, blue portal",
            "photos": photos,
            "line": along(HIGH_ROW, 4.6, 20.8),
            "datum": zero(HIGH_ROW, 7.15),
            "eave": 9.2,
            "eaves": {"boards": (226, 224, 216), "beams": (218, 216, 208), "reach": 0.95, "gap": 0.8},
            "wall": (238, 236, 230),
            "joinery": ULTRA,
            "base": "rubble",
            "high": 1.1,
            "base_tone": masonry,
            "openings": [
                ("shop", 7.4, 1.4, 0, 3.35, BLACK, {**bare, "inside": 2}),
                ("shop", 12.5, 1.5, 0, 3.35, BLACK, {**bare, "inside": 3}),
                *(("window", t, w, 5.5, 8.3, ULTRA, glazed) for t, w in ((2.55, 1.5), (8.15, 1.2), (12.75, 1.2))),
            ],
            "bands": step(4.7, 6.45, (3.5, 3.5, 3.45), "rubble", masonry, foot=-0.9, ground=(fall(4.7), fall(6.45))),
            "cuts": [BLUE_DOOR],
            "draw": _blue_portal,
            "flat": [p for g in BLUE_RAILS for p in seen(g)] + [(0.4, 1.5, -0.4, 4.4, (142, 118, 102), 0.14), (3.6, 4.7, -0.4, 4.4, (142, 118, 102), 0.14), (1.5, 3.6, 3.5, 4.4, (142, 118, 102), 0.14), (0.2, 4.9, 4.35, 4.57, (150, 126, 108), 0.3), (1.5, 3.6, 0.3, 3.5, ULTRA, 0.12)],
        },
        {
            "name": "Garcilaso, brown balconies",
            "photos": photos,
            "line": along(HIGH_ROW, 20.8, 27.0),
            "datum": zero(LOW_ROW),
            **BROWN_CUT,
            "wall": (236, 234, 228),
            "joinery": UMBRA,
            "base": "rubble",
            "high": 1.0,
            "base_tone": masonry,
            "openings": [("shop", 3.2, 1.35, 0.2, 3.5, BLACK, {**bare, "inside": 0}), ("window", 5.1, 1.4, 5.0, 8.05, UMBRA, glazed)],
            "draw": _brown_house,
            "flat": [(3.0, 6.2, 4.75, 6.5, WALNUT, 1.0), *BROWN_FLAT],
        },
        {
            "name": "Garcilaso, brown balconies, lower part",
            "photos": photos,
            "line": along(LOW_ROW, 0, 23.4),
            "datum": zero(LOW_ROW),
            "eave": 9.1,
            "eaves": BROWN_EAVE,
            "wall": (236, 234, 228),
            "joinery": UMBRA,
            "base": "rubble",
            "high": 1.0,
            "base_tone": masonry,
            "openings": [
                *(("door", t, w, 0.1, 3.35, (58, 42, 36), stone) for t, w in ((2.8, 1.2), (6.0, 1.2), (8.7, 1.2), (12.2, 1.3))),
                ("window", 7.0, 1.4, 5.0, 8.05, UMBRA, glazed),
                *(("window", t, 0.8, 5.6, 7.9, UMBRA, glazed) for t in (18.3, 20.5)),
            ],
            "draw": _brown_house_2,
            "flat": [(0.0, 3.2, 4.75, 6.5, WALNUT, 1.0), (5.0, 9.0, 4.75, 6.5, WALNUT, 1.0)],
        },
    ]


# ---------------------------------------------------------------- Calle Garcilaso, the other side: the hotel with the stone doorway, the black boxed balcony

HOTEL, HOTEL_UP, BOXED = ((-242.40, -174.13), (-257.91, -183.73)), ((-257.91, -183.73), (-273.51, -193.38)), ((-223.84, -164.70), (-240.88, -174.52))
ANDESITE, INKY = (112, 94, 88), (52, 60, 62)
BLACK_BOX = {"t0": 5.5, "t1": 13.1, "floor": 5.1, "sill": 6.6, "head": 8.1, "top": 9.1, "colour": INKY, "reach": 1.0, "bays": 7}
BLACK_RAIL = [(13.15, 19.3, 4.9, 6.1, INKY, {"board": 1.0, "reach": 0.7, "posts": 3})]


def _hotel(m, f):
    lining(m, f, "Garcilaso, hotel")
    jambs(m, f, ANDESITE, (13.2, 1.3, 3.8))
    paint(m, smooth=ANDESITE)
    light = box(7.75, f.street(8.85) + 0.95, 8.85, f.street(8.85) + 2.95)
    m.slab("smooth", light.difference(light.buffer(-0.012, join_style="mitre")), -0.04, 0.16, back=False)
    foot = f.street(12.6)
    quoins(m, 12.55, -1, foot - 0.4, foot + 3.8, ANDESITE, 2.1)
    quoins(m, 13.85, 1, foot - 0.4, foot + 3.8, ANDESITE, 1.2)
    m.box("smooth", 10.5, 15.0, foot + 3.8, foot + 4.55, -0.08, 0.0, "k")
    m.box("smooth", 12.2, 14.2, foot - 0.4, foot + 0.4, -0.4, 0.3, "k")
    paint(m, metal=(28, 30, 32))
    for t in np.linspace(10.9, 14.5, 5):  # iron hooks
        for s in (-1, 1):
            m.slab("metal", Polygon([(t, 4.85), (t + 0.03, 4.85), (t + s * 0.12 + 0.03, 5.15), (t + s * 0.12, 5.15)]), -0.16, -0.12)
    iron_rail(m, 12.32, 13.48, 6.3, 7.3, -0.02)


def _hotel_gate(m, f):
    lining(m, f, "Garcilaso, hotel garage")
    foot = f.street(5.5)
    quoins(m, 2.9, -1, foot - 0.5, foot + 2.95, ANDESITE, 0.55)


def _boxed(m, f):
    lining(m, f, "Garcilaso, black balconies")
    box_balcony(m, **BLACK_BOX)
    galleries(m, BLACK_RAIL)


def _garcilaso_right():
    photos, white = ["Cusco DSCF1122.jpg"], (238, 236, 230)
    bare, stone = {"frame": None}, {"tone": ANDESITE, "wide": 0.24}
    climb = lambda t: round(0.0635 * (t - 13.2), 2)
    walling = lambda t0, t1, tops: step(t0, t1, tops, "rubble", (112, 92, 82), foot=-0.6, ground=(climb(t0), climb(t1)))
    hotel = {"photos": photos, "datum": zero(HOTEL, 13.2), "eave": 9.9, "eaves": {"boards": (222, 220, 210), "beams": (206, 204, 194), "reach": 0.95, "gap": 0.7}, "wall": white, "high": 0}
    return [
        {
            **hotel,
            "name": "Garcilaso, hotel",
            "line": HOTEL,
            "openings": [
                ("window", 2.7, 0.9, 6.05, 8.35, (42, 54, 54), {"panes": (2, 3)}),
                ("door", 3.1, 1.25, 0.1, 3.3, (34, 44, 42), stone),
                ("window", 8.3, 1.1, 0.95, 2.95, (34, 44, 42), {**stone, "frame": "stone", "from": "street", "panes": (2, 2)}),
                ("open", 13.2, 1.3, 0.4, 3.8, DARK, bare),
                ("window", 12.9, 1.2, 6.25, 8.65, (104, 134, 134), {"frame": "wood", "wide": 0.07, "panes": (2, 3)}),
            ],
            "bands": [*walling(0, 2.23, (1.35, 1.3)), *walling(3.97, 7.5, (1.35, 1.4, 1.45)), *walling(7.5, 9.1, (0.7, 0.7)), *walling(9.1, 10.75, (1.75, 1.8)), *walling(14.65, 18.23, (2.05, 1.95, 1.9))],
            "draw": _hotel,
            "flat": [(10.45, 12.55, -0.6, 4.5, ANDESITE, 0.07), (13.85, 15.05, -0.4, 4.5, ANDESITE, 0.07), (12.55, 13.85, 3.8, 4.5, ANDESITE, 0.07)],
        },
        {
            **hotel,
            "name": "Garcilaso, hotel garage",
            "line": along(HOTEL_UP, 0, 6.2),
            "openings": [("gate", 4.2, 2.6, 0.2, 2.95, (30, 58, 46), {"frame": "stone", "tone": ANDESITE, "wide": 0.12})],
            "bands": [(t0 - 18.23, t1 - 18.23, *rest) for t0, t1, *rest in walling(18.23, 20.75, (1.85, 1.75))],
            "draw": _hotel_gate,
            "flat": [(2.4, 2.9, 0.1, 3.4, ANDESITE, 0.07)],
        },
        {
            "name": "Garcilaso, black balconies",
            "photos": photos,
            "line": BOXED,
            "datum": zero(BOXED, 9.85),
            "eave": 9.2,
            "eaves": {"boards": (196, 184, 164), "beams": (92, 74, 60), "reach": 1.1, "pitch": 0.3},
            "wall": white,
            "joinery": INKY,
            "base": "rubble",
            "high": 1.1,
            "base_tone": (112, 92, 82),
            "openings": [
                *(("window", t, 1.05, 4.95, 7.95, INKY, {"frame": "wood", "wide": 0.07, "panes": (2, 4)}) for t in (15.4, 18.6)),
                ("door", 17.2, 1.1, 0, 2.8, (52, 42, 38), stone),
                ("door", 5.0, 1.2, 0, 2.9, (52, 42, 38), stone),
            ],
            "draw": _boxed,
            "flat": [*boxed(**{k: v for k, v in BLACK_BOX.items() if k != "bays"}), *seen(BLACK_RAIL[0])],
        },
    ]


# ---------------------------------------------------------------- Parque de la Madre at the end of Siete Cuartones: two wings with long galleries

WEST_WING, NORTH_WING = ((-320.27, 55.32), (-339.07, 85.13)), ((-339.07, 85.13), (-313.50, 101.05))
PARK = zero(NORTH_WING, 15.0)
MOSS, BOTTLE = (82, 92, 56), (32, 62, 56)
MOSSY = [(2.3, 17.35, 5.68, 6.85, MOSS, {"posts": 3, "reach": 0.95, "roof": 8.38, "bars": "iron"})]
MOSSY_2 = [(0.55, 14.6, 5.45, 6.4, MOSS, {"posts": 7, "reach": 0.95, "roof": 8.38, "bars": "iron"})]
SLIM = [(0.1, 29.3, 5.7, 6.65, BOTTLE, {"posts": 13, "reach": 0.95, "roof": 8.38, "bars": "iron"})]


def skirted(m, specs):
    """Galleries with a deep beam along the edge of the floor."""
    galleries(m, specs)
    for t0, t1, floor, _, _, more in specs:
        m.box("wood", t0, t1, floor - 0.42, floor - 0.1, -more["reach"], -more["reach"] + 0.07)


def _west_wing(m, f):
    lining(m, f, "Parque de la Madre, big arched windows")
    paint(m, metal=(150, 156, 140))
    skirted(m, MOSSY)


def _blue_wash(m, f):
    lining(m, f, "Parque de la Madre, blue-washed wall")
    jambs(m, f, (142, 118, 106), (5.65, 1.5, 3.15), (13.35, 1.3, 2.85))
    paint(m, metal=(122, 128, 122))
    skirted(m, MOSSY_2)
    foot = f.street(5.6)
    paint(m, smooth=(136, 116, 104))
    m.box("smooth", 4.6, 6.6, foot - 0.4, foot + 0.55, -0.12, 0.0, "k")


def _north_wing(m, f):
    lining(m, f, "Parque de la Madre, spiral columns")
    paint(m, metal=(168, 176, 172))
    skirted(m, SLIM)
    m.box("wood", 29.3, f.length, 5.5, 8.38, -0.95, 0.0, "k")  # a boarded closet at the end
    foot, tone = f.street(16.9), (112, 90, 82)
    paint(m, smooth=tone)
    m.slab("smooth", box(14.1, -0.4, 19.8, 3.95).difference(box(15.7, -0.5, 18.2, 3.75)), -0.1, 0.0, back=False)
    m.slab("smooth", box(15.7, -0.3, 18.2, 3.8).difference(box(15.715, -0.3, 18.185, 3.735)), -0.09, 0.24, back=False)
    for t in (14.75, 19.15):
        for w, u0, u1 in ((0.34, -0.4, 0.55), (0.28, 0.55, 0.7), (0.26, 3.5, 3.62), (0.36, 3.62, 3.86)):
            m.box("smooth", t - w, t + w, foot + u0, foot + u1, -0.08 - w, 0.0, "k")
        turns = np.arange(0.7, 3.51, 0.1)
        for k, (a, b) in enumerate(zip(turns, turns[1:])):  # the twist of the shaft: short drums, each one shifted
            x, d = 0.045 * np.cos(k * 1.05), 0.045 * np.sin(k * 1.05)
            m.turned("smooth", t + x, -0.2 + d, [(0.17, foot + a), (0.19, foot + (a + b) / 2), (0.17, foot + b)], 7)
    m.box("smooth", 14.0, 19.9, foot + 3.9, foot + 4.2, -0.2, 0.0, "k")
    m.box("smooth", 13.85, 20.05, foot + 4.2, foot + 4.42, -0.34, 0.0, "k")
    m.stamp("lantern", m.lantern, 10.9, 3.7)
    m.stamp("lantern", m.lantern, 21.9, 3.7)


def _park():
    photos = ["Parque de la Madre, Cusco 01.jpg", "Parque de la Madre, Cusco 02.jpg", "Parque de la Madre, Cusco 04.jpg"]
    green, glazed = (62, 88, 54), {"frame": "wood", "wide": 0.07, "panes": (2, 3)}
    stone, dark = {"tone": (142, 118, 106), "wide": 0.25}, (100, 80, 74)
    roof = {"reach": 1.2, "pitch": 0.35, "boards": (206, 202, 188)}
    wing = {"photos": photos, "datum": PARK, "eave": 8.75, "wall": (238, 238, 234)}
    return [
        {
            **wing,
            "name": "Parque de la Madre, big arched windows",
            "line": along(WEST_WING, 0, 20.2),
            "eaves": {**roof, "beams": (196, 192, 178), "gap": 0.75},
            "base": "rubble",
            "high": 1.5,
            "base_tone": (142, 112, 96),
            "openings": [
                *(("shutter", t, 2.15, 0.3, 2.75, green, {"arched": 0.4, "frame": "stone", "tone": (156, 128, 114), "wide": 0.36, "from": "street"}) for t in (6.3, 14.2)),
                *(("window", t, 1.4, 5.7, 7.95, (58, 78, 48), glazed) for t in (9.2, 14.9)),
            ],
            "draw": _west_wing,
            "flat": seen(MOSSY[0]),
        },
        {
            **wing,
            "name": "Parque de la Madre, blue-washed wall",
            "line": along(WEST_WING, 20.2, 35.24),
            "eaves": {**roof, "boards": (128, 116, 100), "beams": (70, 62, 50), "gap": 0.75},
            "base": "rubble",
            "high": 1.3,
            "base_tone": (156, 132, 114),
            "openings": [
                *(("window", t, w, 5.5, top, (46, 58, 48), glazed) for t, w, top in ((3.05, 1.05, 8.05), (5.7, 1.1, 7.6), (10.8, 1.15, 7.45))),
                ("open", 5.65, 1.5, 0.55, 3.15, DARK, {**stone, "frame": "stone"}),
                ("window", 8.75, 0.7, 2.1, 3.1, (52, 52, 54), {"frame": None, "from": "street", "panes": (2, 1)}),
                ("open", 13.35, 1.3, 0.1, 2.85, DARK, {**stone, "frame": "stone"}),
            ],
            "bands": [(0.75, 15.04, -0.3, 5.3, 0.01, "plaster", (196, 206, 230)), (0, 0.75, 4.6, 8.7, 0.01, "plaster", (182, 158, 142))],
            "draw": _blue_wash,
            "flat": seen(MOSSY_2[0]),
        },
        {
            **wing,
            "name": "Parque de la Madre, spiral columns",
            "line": NORTH_WING,
            "eaves": {**roof, "boards": (226, 224, 216), "beams": (52, 50, 48), "gap": 0.8},
            "high": 0,
            "openings": [
                ("gate", 1.5, 2.3, 0, 3.2, (62, 70, 86), {"frame": "wood", "tone": (60, 54, 52), "wide": 0.2}),
                ("gate", 16.95, 2.5, 0.1, 3.75, (24, 56, 48), {"frame": None}),
                *(("window", t, 1.35, 5.75, 8.0, BOTTLE, glazed) for t in (8.3, 16.55, 24.85)),
                ("window", 23.0, 0.65, 3.4, 4.25, (52, 52, 54), {"panes": (1, 1)}),
                ("window", 28.7, 0.9, 3.85, 4.85, (52, 52, 54), {"panes": (1, 1)}),
            ],
            "bands": [
                *((a, b, -0.4, u, 0.05, "inca", dark) for a, b, u in ((2.9, 11.8, 2.35), (11.8, 14.1, 4.6), (14.1, 19.8, 4.5), (19.8, 20.9, 4.6), (20.9, 21.5, 3.9), (21.5, 28.3, 2.4), (28.3, 30.12, 2.9))),
            ],
            "draw": _north_wing,
            "flat": seen(SLIM[0]) + [(14.4, 15.1, -0.3, 4.2, (112, 90, 82), 0.2), (18.8, 19.5, -0.3, 4.2, (112, 90, 82), 0.2), (13.85, 20.05, 3.95, 4.42, (112, 90, 82), 0.25)],
        },
    ]


# ---------------------------------------------------------------- Plaza San Francisco, the water company: black boxed balconies on white walls

WATER = ((-356.46, -196.74), (-298.91, -167.27))
JET, BROWNISH = (42, 42, 50), (84, 62, 52)
LINTEL = (132, 108, 98)
GREAT_BOX = {"t0": 1.1, "t1": 13.5, "floor": 5.65, "sill": 7.2, "head": 9.0, "top": 10.6, "colour": JET, "reach": 1.1, "bays": 7}
SMALL_BOX = {"t0": 1.6, "t1": 5.0, "floor": 5.05, "sill": 6.6, "head": 8.15, "top": 9.7, "colour": JET, "reach": 1.2, "bays": 2}
HOSTEL_BOX = {"t0": 6.1, "t1": 16.9, "floor": 5.4, "sill": 7.1, "head": 9.05, "top": 9.75, "colour": BROWNISH, "reach": 1.3, "bays": 5}


def black_brackets(m, f, *stops):
    """A black strip under the eave with heavy carved brackets on it."""
    paint(m, wood=JET)
    for t0, t1 in stops:
        m.box("wood", t0, t1, f.top - 0.62, f.top - 0.5, -0.06, 0.0, "k")
        p = np.array([(0, -0.05), (0, -0.62), (-0.3, -0.6), (-0.9, -0.72), (-0.92, -0.43)]) + [0, f.top]  # d, u
        for t in np.arange(t0 + 0.7, t1 - 0.2, 1.7):
            for side in (-1, 1):
                m.add("wood", np.column_stack([np.full(5, t + side * 0.13), p[:, 1], p[:, 0]]), np.tile([side, 0, 0], (5, 1)), p[:, ::-1], [[0, 1, 2], [0, 2, 3], [0, 3, 4]])
            for a, b in zip(p[1:4], p[2:5]):
                n = np.array([0, b[0] - a[0], a[1] - b[1]]) / np.hypot(*(b - a))
                m.quad("wood", [[t - 0.13, a[1], a[0]], [t + 0.13, a[1], a[0]], [t + 0.13, b[1], b[0]], [t - 0.13, b[1], b[0]]], n, [[0, 0], [0, 0.26], [0.5, 0.26], [0.5, 0]])


def sills(m, *spans):
    paint(m, plaster=WHITE)
    for a, b, u in spans:
        m.box("plaster", a, b, u - 0.16, u - 0.06, -0.13, 0.0, "k")
        m.box("plaster", a - 0.06, b + 0.06, u - 0.06, u, -0.18, 0.0, "k")


def roller(m, t0, t1, u0, u1):
    """A roller shutter's stone frame."""
    quoins(m, t0, -1, u0, u1, LINTEL, 0.6)
    quoins(m, t1, 1, u0, u1, LINTEL, 0.6)
    hole = box(t0, u0, t1, u1)
    m.slab("smooth", hole.difference(hole.buffer(-0.012, join_style="mitre")), -0.07, 0.24, back=False)
    m.box("smooth", t0 - 0.6, t1 + 0.6, u1, u1 + 0.32, -0.08, 0.0, "k")


def _hostel(m, f):
    lining(m, f, "San Francisco, hostel with the brown balcony")
    jambs(m, f, LINTEL, (15.0, 1.6, 3.6))
    box_balcony(m, **HOSTEL_BOX, arched=True)
    b = HOSTEL_BOX
    u, w = (b["floor"] + b["sill"]) / 2, (b["t1"] - b["t0"]) / b["bays"]
    for c in b["t0"] + w * (np.arange(b["bays"]) + 0.5):  # carved roundels on the lower panels
        for q, d in ((0.62, 0.05), (0.42, 0.08), (0.2, 0.11)):
            disc = Polygon([(c + q * np.cos(a), u + q * np.sin(a)) for a in np.arange(16) * np.pi / 8])
            m.slab("wood", disc.difference(disc.buffer(-0.1)) if q > 0.3 else disc, -b["reach"] - d, -b["reach"], back=False)


def _water_gate(m, f):
    c, half, spring, foot = 7.6, 1.95, 1.75, f.street(7.6)
    hole = arch(c, half, spring, half, foot - 0.3)
    paint(m, smooth=LINTEL)
    for k, a in enumerate(np.linspace(0, np.pi, 18)[:-1]):  # wedge stones, long and short
        b, r = a + np.pi / 17, half + (0.78 if k % 2 == 0 else 0.55)
        m.slab("smooth", Polygon([(c + q * np.cos(x), spring + q * np.sin(x)) for q, x in ((half, a + 0.004), (r, a + 0.004), (r, b - 0.004), (half, b - 0.004))]), -0.08, 0.0)
    m.slab("smooth", hole.difference(hole.buffer(-0.012, join_style="mitre")), -0.06, 0.24, back=False)
    for s in (-1, 1):
        quoins(m, c + s * half, s, foot - 0.3, spring, LINTEL, 0.78)
    leaves(m, hole, c, half, foot, spring + half, JET, 0.16, studs=False)
    box_balcony(m, **GREAT_BOX)
    # Over the balcony the eave is a metre higher and reaches out further.
    import city

    high, deep = f.top + 1.0, 1.0 / city.PITCH
    paint(m, plaster=WHITE, wood=(232, 232, 228))
    kind = {"reach": 1.7, "slope": 0.3}
    m.quad("plaster", [[0, f.top, 0], [f.length, f.top, 0], [f.length, high, 0], [0, high, 0]], [0, 0, -1], [[0, 0], [f.length, 0], [f.length, 1], [0, 1]])
    for t, side in ((0, -1), (f.length, 1)):
        m.add("plaster", [[t, f.top, 0], [t, high, 0], [t, high, deep]], np.tile([side, 0, 0], (3, 1)), [[0, 0], [0, 1], [deep, 1]], [[0, 1, 2]])
    m.quad("roof", [[0, high, 0], [f.length, high, 0], [f.length, high, deep], [0, high, deep]], [0, 1, 0], [[0, 0], [f.length, 0], [f.length, deep], [0, deep]])
    m.quad("wood", [[0, high - 0.54, -1.7], [f.length, high - 0.54, -1.7], [f.length, high - 0.03, 0], [0, high - 0.03, 0]], [0, -1, -0.3], [[0, 0], [f.length, 0], [f.length, 1.7], [0, 1.7]])
    m.eave(0, f.length, f.length, high, **kind)
    for t in np.arange(0.4, f.length, 1.3):
        m.stamp(("rafter", JET, 1.7, 0.3), lambda model: city.rafter(model, JET, 1.7, 0.3), t, high)


def _water_left(m, f):
    lining(m, f, "San Francisco, water company, left")
    box_balcony(m, **SMALL_BOX)
    roller(m, 8.5, 12.15, 0.75, 3.95)
    roller(m, 1.55, 5.45, f.street(3.5) - 0.3, 3.9)
    black_brackets(m, f, (5.1, 13.1))
    sills(m, (9.55, 12.45, 6.3))


def _water_right(m, f):
    lining(m, f, "San Francisco, water company, right")
    roller(m, 1.75, 5.45, 0.8, 4.2)
    black_brackets(m, f, (0, f.length))
    sills(m, (1.5, 4.95, 6.4))


def _water_company():
    house = {"photos": ["Fiestas patrias Cusco 2023 013.jpg"], "datum": zero(WATER, 41.0), "eave": 10.2, "eaves": {"boards": (232, 232, 228), "beams": None, "reach": 0.95}, "wall": (242, 242, 240), "joinery": JET, "high": 0}
    pair = {"arched": True, "panes": (2, 2)}
    base = (124, 104, 96)
    rollers = {"frame": None, "louvres": True}
    return [
        {
            **house,
            "name": "San Francisco, hostel with the brown balcony",  # seen from far along the wall: places good to 2 m only
            "line": along(WATER, 2.0, 20.2),
            "openings": [("door", 3.2, 1.2, 0, 2.9, (52, 44, 42), edge((214, 208, 200))), ("open", 15.0, 1.6, 0, 3.6, DARK, {"tone": LINTEL, "wide": 0.25, "frame": "stone"})],
            "bands": [(8.2, 11.2, -0.3, 3.0, 0.03, "rubble", base), (12.0, 13.95, -0.3, 3.6, 0.05, "smooth", LINTEL)],
            "draw": _hostel,
            "flat": boxed(**HOSTEL_BOX),
        },
        {
            **house,
            "name": "San Francisco, water company, left",
            "line": along(WATER, 20.2, 33.4),
            "openings": [
                ("gate", 3.5, 3.9, 0, 3.9, (48, 42, 42), {"frame": None}),
                ("shutter", 10.32, 3.65, 0.75, 3.95, (58, 52, 56), rollers),
                *(("window", t, 1.05, 6.3, 8.6, JET, pair) for t in (10.2, 11.75)),
            ],
            "bands": [(6.05, 13.2, -0.4, 0.75, 0.05, "inca", base)],
            "draw": _water_left,
            "flat": [*boxed(**SMALL_BOX), (0.95, 1.55, -0.2, 4.2, LINTEL, 0.08), (5.45, 6.05, -0.2, 4.2, LINTEL, 0.08), (1.55, 5.45, 3.9, 4.2, LINTEL, 0.08), (7.9, 8.5, 0.7, 4.25, LINTEL, 0.08), (12.15, 12.75, 0.7, 4.25, LINTEL, 0.08), (8.5, 12.15, 3.95, 4.25, LINTEL, 0.08)],
        },
        {
            **house,
            "name": "San Francisco, water company, gate",
            "line": along(WATER, 33.4, 47.6),
            "eaves": None,
            "bands": [(0, 5.2, -0.4, 0.75, 0.05, "inca", base), (10.0, 14.2, -0.4, 0.95, 0.05, "inca", base)],
            "cuts": [arch(7.6, 1.95, 1.75, 1.95, -0.3)],
            "draw": _water_gate,
            "flat": [*boxed(**{k: v for k, v in GREAT_BOX.items() if k != "bays"}), (5.0, 10.2, -0.2, 3.6, LINTEL, 0.08), (5.65, 9.55, 0, 2.9, JET, 0.1), (6.4, 8.8, 2.9, 3.6, JET, 0.1), (0, 14.2, 10.2, 11.2, WHITE, 0.05), (0, 14.2, 10.62, 10.75, TILES, 1.7)],
        },
        {
            **house,
            "name": "San Francisco, water company, right",
            "line": along(WATER, 47.6, 54.4),
            "openings": [
                ("shutter", 3.6, 3.7, 0.8, 4.2, (58, 52, 56), rollers),
                *(("window", t, w, 6.4, 8.65, JET, pair) for t, w in ((2.35, 1.2), (4.1, 1.3))),
            ],
            "bands": [(0, 6.8, -0.4, 0.9, 0.05, "inca", base)],
            "draw": _water_right,
            "flat": [(1.15, 1.75, 0.8, 4.52, LINTEL, 0.08), (5.45, 6.05, 0.8, 4.52, LINTEL, 0.08), (1.75, 5.45, 4.2, 4.52, LINTEL, 0.08)],
        },
    ]


FRONTS = [*_corner_houses(), *_ashlar(), *_green_houses(), *_art_school(), *_north(), *_bernardo(), *_tax_office(), *_red_balconies(), *_five_windows(), *_long_row(), *_garcilaso(), *_garcilaso_right(), *_park(), *_water_company()]
OPENINGS = {front["name"]: front.get("openings", ()) for front in FRONTS}

FRONTS.append({
    # Only the first metres show in the photograph, past the railings.
    "name": "Santa Teresa, house beside the church",
    "photos": ["Igreja de Santa Teresa, Cidade de Cusco, Peru - panoramio.jpg"],
    "line": ((-286.3, 86.1), (-282.0, 80.9)),
    "eave": 9.0,
    "wall": (226, 210, 168),
    "joinery": (62, 44, 38),
    "base": "smooth",
    "high": 1.3,
    "base_tone": (122, 122, 124),
    "openings": [("grille", 1.7, 0.75, 6.0, 6.95), ("door", 2.6, 1.05, 0, 2.2, (62, 44, 38), {"frame": None})],
})
