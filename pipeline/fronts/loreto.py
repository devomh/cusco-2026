"""Calle Loreto, Santa Catalina Angosta and Ancha, Plazoleta Santa Catalina and Calle Arequipa.

Positions come from cameras fitted to the photographs (known corners, level lines, eye height) and thrown onto the
mapped walls: mostly good to about half a metre along a front and a quarter in height. Less certain: Casa Concha along
its wall (2 m), the church (portals 3 m, height 1.5 m), the doorways of Calle Loreto (5 to 15 m), the white house on
Calle Arequipa (2 m, and set back on the map) and the box balcony up Santa Catalina Ancha (2 m).
Several fronts can share a mapped building, which has one roof: they then count heights from the same `datum`.
"""
from contextlib import contextmanager

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from arcade import arch, balcony, balusters, fret, linear, sunk

from .parts import iron_rail, leaves, portal

STONE = {"wood": (170, 165, 160), "smooth": (138, 122, 111), "rubble": (134, 120, 104), "inca": (114, 100, 92), "stone": (126, 112, 102), "plaster": (226, 220, 206), "metal": (235, 235, 235), "roof": (158, 112, 90)}
WHITE = (238, 236, 232)
CONCHA, HONEY, BROWN, GREEN, BLUE = (46, 60, 62), (142, 100, 70), (72, 44, 32), (26, 66, 50), (28, 92, 186)
ANDESITE, DARKWOOD, IRON = (124, 104, 96), (54, 38, 32), (30, 32, 36)


@contextmanager
def paint(m, **colours):
    """Colours as in the photographs, by material."""
    before, m.tint = m.tint, {**m.tint, **{k: linear(*c) / linear(*STONE[k]) for k, c in colours.items()}}
    yield
    m.tint = before


def place(line, t):
    """The point t metres along a wall."""
    p, q = np.array(line, float)
    return tuple((p + (q - p) * t / np.hypot(*(q - p))).round(2))


def before(line, t, up=0.0):
    """The street in front of a wall, as a datum."""
    (x, n), way = place(line, t), np.subtract(line[1], line[0]) / np.hypot(*np.subtract(line[1], line[0]))
    return round(x + 0.6 * way[1], 2), round(n - 0.6 * way[0], 2), up


def part(line, t0, t1):
    return place(line, t0), place(line, t1)


# ------------------------------------------------------------------------------------------------ shared pieces


def rail_window(m, c, half, u0, colour, high=0.95, panel=0.0):
    """Turned balusters across the foot of a tall window, flush with the wall."""
    with paint(m, wood=colour):
        for u in (u0 + panel, u0 + high):
            m.box("wood", c - half - 0.04, c + half + 0.04, u - 0.04, u + 0.04, -0.06, 0.06)
        balusters(m, c - half, c + half, u0 + panel + 0.04, u0 + high - 0.04, 0.0, 0.15, 0.035)
        if panel:
            m.box("wood", c - half - 0.04, c + half + 0.04, u0, u0 + panel, -0.04, 0.06)
            m.slab("wood", Polygon([(c - half * 0.7, u0 + panel / 2), (c, u0 + panel * 0.25), (c + half * 0.7, u0 + panel / 2), (c, u0 + panel * 0.75)]), -0.065, -0.04, back=False)


def balconet(m, t0, t1, u0, high, colour, reach=0.75, bays=1, panels=2, base=0.3):
    """A small wooden balcony without a roof: moulded foot, carved panels, turned balusters under the rail."""
    rail, mid = u0 + high, u0 + high * 0.52
    with paint(m, wood=colour):
        m.box("wood", t0, t1, u0, u0 + 0.1, -reach, 0.0)
        m.slab("wood", Polygon([(t0 + 0.02, u0), (t0 + 0.14, u0 - base), (t1 - 0.14, u0 - base), (t1 - 0.02, u0)]), -reach * 0.8, 0.0)
        m.box("wood", t0 - 0.05, t1 + 0.05, u0 - 0.05, u0 + 0.02, -reach - 0.05, 0.0)
        for u in (mid, rail):
            m.box("wood", t0 - 0.03, t1 + 0.03, u - 0.04, u + 0.04, -reach - 0.03, -reach + 0.1)
            for t in (t0, t1 - 0.07):
                m.box("wood", t, t + 0.07, u - 0.04, u + 0.04, -reach + 0.1, 0.0)
        for t in np.linspace(t0, t1, bays + 1):
            m.box("wood", t - 0.055, t + 0.055, u0, rail, -reach - 0.01, -reach + 0.1)
        for p, q in zip(np.linspace(t0, t1, bays + 1), np.linspace(t0, t1, bays + 1)[1:]):
            p, q = p + 0.055, q - 0.055
            sunk(m, p, q, u0 + 0.1, mid - 0.04, -reach + 0.04, -reach + 0.07)
            for k in range(panels):
                w = (q - p) / panels
                fret(m, p + (k + 0.5) * w, (u0 + mid) / 2 + 0.03, w * 0.4, (mid - u0) * 0.32, -reach + 0.04)
            balusters(m, p, q, mid + 0.04, rail - 0.04, -reach + 0.04, 0.16, 0.035)
        for t in (t0, t1 - 0.05):
            m.box("wood", t, t + 0.05, u0 + 0.1, mid, -reach + 0.1, 0.0)
            for d in np.arange(-reach + 0.24, -0.04, 0.17):
                m.box("wood", t + 0.005, t + 0.045, mid, rail, d - 0.02, d + 0.02, "bu")


def tile_row(m, t0, t1, a, b, top, reach, drop):
    """Barrel tiles from the edge t0..t1 at depth -reach up to a..b on the wall, `drop` higher."""
    count = max(1, round((t1 - t0) / 0.27))
    x = np.append((np.arange(count)[:, None] + [0.0, 0.3, 0.7]).ravel() / count, 1.0)
    bump, c, k = np.append(np.tile([-0.02, 0.07, 0.07], count), -0.02), len(x), np.arange(len(x) - 1)
    shade = np.random.default_rng(count).uniform(0.66, 1.06, count + 1)[np.minimum(np.arange(c) // 3, count)]
    outer = np.column_stack([t0 + x * (t1 - t0), top - drop + bump, np.full(c, -reach - 0.05)])
    inner = np.column_stack([a + x * (b - a), top + 0.02 + bump, np.full(c, 0.05)])
    n = np.column_stack([-np.gradient(bump, outer[:, 0]), np.ones(c), np.full(c, -drop / reach)])
    faces = np.concatenate([np.c_[k, k + 1, k + 1 + c], np.c_[k, k + 1 + c, k + c]])
    uv = np.concatenate([np.c_[outer[:, 0], np.zeros(c)], np.c_[outer[:, 0], np.full(c, reach)]])
    m.add("tile", np.concatenate([outer, inner]), np.tile(n / np.linalg.norm(n, axis=1, keepdims=True), (2, 1)), uv, faces, np.tile(np.outer(shade, [0.40, 0.205, 0.13]), (2, 1)))


def eaves(boards=WHITE, beams=None, reach=0.95, gap=0.75, pitch=0.42):
    """The usual eave of these streets: pale boards on dark beams, or without beams a smooth white cove."""
    return {"reach": reach, "pitch": pitch, "boards": boards, "beams": beams, "gap": gap}


def courses(m, f, t0, t1, rows, wide, tones, start=0.0, holes=(), relief=0.0, swell=0.3, joint=(66, 56, 52), seed=1):
    """Inca masonry stone by stone, in rows that follow the street from `start` metres above it.

    A stone is one rectangle whose normals lean outwards at the corners, so that its face seems to swell; with relief it
    stands out for real. tones(random, u) gives the colours of stones at heights u. holes are shapes left open.
    """
    random, stones, bottom = np.random.default_rng(seed), [], start
    for high in rows:
        spans = [(t0, t1)]
        for hole in holes:
            a, _, b, _ = hole.bounds
            line = hole.intersection(box(a - 1, f.street((a + b) / 2) + bottom + high / 2 - 0.01, b + 1, f.street((a + b) / 2) + bottom + high / 2 + 0.01))
            if not line.is_empty:
                a, _, b, _ = line.bounds
                spans = [q for l, r in spans for q in ((l, min(r, a)), (max(l, b), r)) if q[1] - q[0] > 0.03]
        for a, b in spans:
            ends = np.cumsum(random.uniform(0.65, 1.4, max(1, round((b - a) / wide))))
            ends = np.concatenate([[a], a + (b - a) * ends / ends[-1]])
            stones += [(l, r, bottom, bottom + high) for l, r in zip(ends, ends[1:])]
        bottom += high
    l, r, low, top = np.array(stones).T
    at = np.unique(np.concatenate([[t0, t1], np.arange(t0, t1, 1.0)]))
    street = np.array([f.street(t) for t in at])
    with paint(m, smooth=joint):
        m.slab("smooth", Polygon([*zip(at, street + start), *zip(at[::-1], street[::-1] + bottom)]).difference(unary_union(list(holes))), -0.06, 0.0, back=False)
    colour = np.repeat(linear(*tones(random, (low + top) / 2).T).T / linear(*STONE["smooth"]), 8 if relief else 4, 0)
    shift, count = random.random((len(l), 2)) * 3, len(l)

    def corners(inset, d, lean):
        g = 0.006 + inset
        t, u = np.stack([l + g, r - g, r - g, l + g], 1), np.stack([low + g, low + g, top - g, top - g], 1)
        v = np.stack([t, u + np.interp(t, at, street), np.full(t.shape, d)], 2)
        n = np.broadcast_to(np.array([[-lean, -lean, -1], [lean, -lean, -1], [lean, lean, -1], [-lean, lean, -1]]) / np.sqrt(1 + 2 * lean**2), v.shape)
        return v, n, np.stack([t, u], 2) + shift[:, None]

    rings = [corners(0, -0.072, swell)] if not relief else [corners(0, -0.065, 1.0), corners(np.minimum(0.07, np.minimum(top - low, r - l) * 0.22), -0.065 - relief, swell)]
    v, n, uv = (np.concatenate([ring[k] for ring in rings], 1) for k in range(3))
    faces = [[0, 1, 2], [0, 2, 3]] if not relief else [[4, 5, 6], [4, 6, 7], *(q for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)) for q in ((a, b, b + 4), (a, b + 4, a + 4)))]
    faces = (np.arange(count)[:, None, None] * v.shape[1] + np.array(faces)).reshape(-1, 3)
    m.add("smooth", v.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), faces, colour)


def calm(tones, share=0.5):
    """Colours drawn towards their mean: side by side, stones of one wall differ much less than single ones suggest."""
    tones = np.array(tones, float)
    return tones.mean(0) + share * (tones - tones.mean(0))


def mixed(*tones, spread=0.05):
    """Stones of these colours, at random."""
    return lambda random, u: calm(tones)[random.integers(0, len(tones), len(u))] * random.normal(1, spread, (len(u), 1))


def recess(m, hole, depth=0.52, back=(20, 18, 16), jamb=(110, 95, 88)):
    """An open doorway: floor, sides and head running in to a dark back."""
    with paint(m, wood=back, smooth=jamb):
        m.slab("smooth", hole.difference(hole.buffer(-0.02, join_style="mitre")), 0.0, depth, back=False)
        m.slab("wood", hole, depth - 0.02, depth, back=False)


def cage(m, t0, t1, u0, u1, reach=0.35, colour=IRON):
    """An iron cage in front of a window, on a moulded sill."""
    iron_rail(m, t0, t1, u0, u1, -reach, 0.14, colour)
    with paint(m, metal=colour):
        for u in np.arange(u0 + 0.35, u1, 0.35):
            m.box("metal", t0, t1, u - 0.008, u + 0.008, -reach - 0.012, -reach + 0.004)
        for t in (t0, t1):
            for u in np.arange(u0 + 0.06, u1 + 0.05, 0.35):
                m.box("metal", t - 0.008, t + 0.008, u - 0.008, u + 0.008, -reach, 0.0)
            m.box("metal", t - 0.008, t + 0.008, u0, u1, -reach / 2 - 0.008, -reach / 2 + 0.008)
    with paint(m, plaster=(206, 176, 124)):
        m.box("plaster", t0 - 0.06, t1 + 0.06, u0 - 0.1, u0, -reach - 0.04, 0.0)
        m.box("plaster", t0 + 0.08, t1 - 0.08, u0 - 0.24, u0 - 0.1, -reach * 0.6, 0.0)


# ------------------------------------------------------------------------------------------------ Casa Concha

ANCHA_SOUTH = ((211.2, -95.1), (175.7, -119.6))


def _concha(m, f):
    t0, t1, reach, floor, rail, beam, top = 5.1, 14.1, 0.95, 4.3, 5.45, 6.68, f.top - 0.6
    posts = np.linspace(t0, t1, 8)
    with paint(m, wood=CONCHA):
        m.box("wood", t0, t1, floor - 0.12, floor, -reach, 0.0)
        for t in np.arange(t0 + 0.3, t1, 0.75):
            m.box("wood", t - 0.07, t + 0.07, floor - 0.3, floor - 0.12, -reach + 0.08, 0.0, "u")
        teeth = box(t0 - 0.04, floor - 0.12, t1 + 0.04, floor + 0.08)  # the scalloped hem
        for t in np.arange(t0 + 0.02, t1, 0.18):
            teeth = teeth.union(Polygon([(t + 0.015, floor - 0.06), (t + 0.165, floor - 0.06), (t + 0.165, floor - 0.13), (t + 0.13, floor - 0.2), (t + 0.05, floor - 0.2), (t + 0.015, floor - 0.13)]))
        m.slab("wood", teeth, -reach - 0.07, -reach)
        for u, h, out in ((rail, 0.07, 0.09), (rail - 0.13, 0.05, 0.04), (beam, 0.05, 0.03), (beam + 0.36, 0.04, 0.02), (top - 0.16, 0.05, 0.05), (top - 0.03, 0.05, 0.1)):
            m.box("wood", t0 - 0.05, t1 + 0.05, u - h, u + h, -reach - out, -reach + 0.1)
            for t in (t0 - 0.03, t1 - 0.05):
                m.box("wood", t, t + 0.08, u - h, u + h, -reach + 0.1, 0.0)
        sunk(m, t0, t1, beam + 0.4, top - 0.2, -reach + 0.03, -reach + 0.06)
        for t in posts:
            m.turned("wood", t, -reach - 0.02, [(0.085, floor + 0.06), (0.085, floor + 0.16), *((0.05 + 0.022 * (k % 2), floor + 0.22 + k * 0.075) for k in range(11)), (0.085, rail - 0.14)], 8)
            m.turned("wood", t, -reach + 0.04, [(0.08, rail + 0.07), (0.05, rail + 0.16), (0.06, rail + 0.55), (0.045, beam - 0.12), (0.08, beam - 0.04)], 8)
            m.box("wood", t - 0.06, t + 0.06, beam, top, -reach - 0.05, -reach + 0.08, "bu")
        for p, q in zip(posts, posts[1:]):
            p, q = p + 0.07, q - 0.07
            sunk(m, p - 0.07, q + 0.07, floor, rail - 0.1, -reach + 0.03, -reach + 0.06)
            w, h = (q - p) / 3, (rail - floor - 0.28) / 3
            for i in range(3):
                for j in range(3):
                    c, u = p + (i + 0.5) * w, floor + 0.1 + (j + 0.5) * h
                    ring = box(c - w * 0.46, u - h * 0.45, c + w * 0.46, u + h * 0.45)
                    m.slab("wood", ring.difference(ring.buffer(-0.045)), -reach - 0.01, -reach + 0.03, back=False)
                    with paint(m, wood=(66, 84, 84)):  # the carving catches the light
                        flower = Polygon([(c + r * w * np.cos(v), u + r * h * np.sin(v)) for v, r in zip(np.arange(12) * np.pi / 6, [0.37, 0.19] * 6)])
                        m.slab("wood", flower, -reach - 0.005, -reach + 0.03, back=False)
            balusters(m, p, q, beam + 0.05, beam + 0.24, -reach + 0.03, 0.24, 0.045)
            n = 5
            frieze = box(p, beam + 0.2, q, beam + 0.34)
            for k in range(n):
                frieze = frieze.difference(arch(p + (k + 0.5) * (q - p) / n, (q - p) / n * 0.4, beam + 0.2, 0.09, beam + 0.1))
            m.slab("wood", frieze, -reach + 0.01, -reach + 0.06)
            for k in range(4):
                m.box("wood", p + (k + 0.28) * (q - p) / 4, p + (k + 0.72) * (q - p) / 4, beam + 0.46, top - 0.26, -reach, -reach + 0.03, "k")
        for t in (t0, t1 - 0.05):  # closed ends below the rail, turned above
            m.box("wood", t, t + 0.05, floor, rail, -reach + 0.06, 0.0)
            m.box("wood", t, t + 0.05, beam, top, -reach + 0.06, 0.0)
            for i in range(6):
                d, u = -reach + 0.12 + 0.42 * (i % 2), floor + 0.1 + (rail - floor - 0.28) / 3 * (i // 2)
                m.box("wood", t - 0.02, t + 0.07, u + 0.03, u + 0.24, d, d + 0.34)
        for t, wide in ((3.55, 0.88), (15.5, 0.8), (21.6, 0.8)):  # box windows: carved panels above, turned grille below
            for u0, u1 in ((3.7, 4.55), (4.62, 5.45), (5.52, 6.3)):
                m.box("wood", t - wide, t + wide, u0, u1, -0.14, 0.0, "k")
                for a in (-0.5, 0.5):
                    if u0 < 4:
                        balusters(m, t + (a - 0.45) * wide, t + (a + 0.45) * wide, u0 + 0.05, u1 - 0.05, -0.17, 0.15, 0.03)
                    else:
                        fret(m, t + a * wide, (u0 + u1) / 2, wide * 0.42, 0.33, -0.14)
            for u in (3.65, 4.58, 5.48, 6.36):
                m.box("wood", t - wide - 0.08, t + wide + 0.08, u - 0.05, u + 0.05, -0.24, 0.0, "k")
    # The portal: moulded frame, carved lintel with two circles, a volute hanging on either side.
    c, half, head, tone = 9.85, 1.15, 3.12, (176, 154, 142)
    with paint(m, smooth=tone):
        low = f.street(c) - 0.3
        hole = box(c - half, low, c + half, head)
        m.slab("smooth", box(c - 1.62, low, c + 1.62, 4.2).difference(hole), -0.16, 0.2, back=False)
        for sign in (-1, 1):
            m.box("smooth", c + sign * 1.38 - 0.24, c + sign * 1.38 + 0.24, low, 4.2, -0.24, -0.1, "k")
            m.slab("smooth", Polygon([(c + sign * half, head), (c + sign * (half - 0.22), head), (c + sign * (half - 0.16), head - 0.12), (c + sign * half, head - 0.22)]), -0.2, 0.15)
            t = c + sign * 1.83
            m.box("smooth", t - 0.16, t + 0.16, 2.05, 4.2, -0.1, 0.0, "k")
            for u, r in ((2.4, 0.13), (2.85, 0.1), (3.25, 0.1), (3.65, 0.12), (4.02, 0.13)):
                m.slab("smooth", arch(t, r, u, r, u).union(arch(t, r, u, -r, u).buffer(0)), -0.18, -0.1, back=False)
            m.slab("smooth", Polygon([(t - 0.2, 2.1), (t - 0.08, 1.88), (t + 0.08, 1.88), (t + 0.2, 2.1)]), -0.2, 0.0)
            ring = Polygon([(c + sign * 0.62 + 0.36 * np.cos(a), 3.66 + 0.36 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 25)[:-1]])
            m.slab("smooth", ring.difference(ring.buffer(-0.05)), -0.2, -0.16, back=False)
        m.box("smooth", c - 0.05, c + 0.05, 3.35, 4.0, -0.2, -0.16, "k")
        m.box("smooth", c - 1.75, c + 1.75, 4.05, 4.2, -0.27, 0.0, "k")
    leaves(m, hole, c, half, low + 0.18, head, (24, 36, 44), 0.16)


CASA_CONCHA = {
    "name": "Casa Concha",
    "eaves": eaves((226, 210, 172), (40, 52, 50), 1.25),
    "photos": ["Fachada del museo de la casa concha, Cusco.jpg", "Calle Santa Catalina Ancha, tradición arquitectónica.jpg"],
    "line": part(ANCHA_SOUTH, 12, 36),
    "eave": 7.95,
    "wall": (246, 229, 200),
    "joinery": CONCHA,
    "base": "stone",
    "high": 2.45,
    "base_tone": (172, 152, 138),
    "openings": [
        ("door", 5.15, 1.6, 0, 2.2, (24, 36, 44), {"frame": None}),
        ("door", 14.4, 1.7, 0, 2.3, (26, 56, 46), {"frame": None}),
        ("window", 6.5, 1.1, 4.4, 6.1, CONCHA, {"panes": (2, 2)}),
        ("window", 11.2, 1.5, 4.4, 6.1, CONCHA, {"panes": (2, 2)}),
    ],
    "cuts": [box(8.7, -1, 11.0, 3.12)],
    "draw": _concha,
    "flat": [
        (8.2, 11.5, -0.3, 4.2, (160, 140, 129), 0.15), (8.7, 11.0, -0.3, 3.12, (24, 36, 44), 0.2),
        (5.1, 14.1, 4.15, 5.5, CONCHA, 0.95), (5.1, 14.1, 6.65, 7.35, CONCHA, 0.95), *((t - 0.06, t + 0.06, 5.5, 6.65, CONCHA, 0.92) for t in np.linspace(5.1, 14.1, 8)),
        *((t - 0.85, t + 0.85, 3.65, 6.4, CONCHA, 0.2) for t in (3.55, 15.5, 21.6)),
    ],
}

# ------------------------------------------------------------------------------------------------ Santa Catalina Ancha, north side

ANCHA_CORNER, ANCHA_NORTH = ((161.7, -121.7), (183.0, -106.9)), ((183.0, -106.9), (202.0, -93.7))


def _andina(m, f):
    with paint(m, smooth=(236, 220, 180)):  # the little column between the twin arches
        m.turned("smooth", 21.95, 0.0, [(0.12, 3.5), (0.08, 3.62), (0.07, 4.9), (0.12, 5.02), (0.13, 5.1)], 10)
    with paint(m, wood=(28, 44, 38)):
        m.box("wood", 20.85, 23.05, 3.35, 3.5, -0.55, 0.0)
        for t in (21.0, 21.6, 22.3, 22.9):
            m.slab("wood", Polygon([(t - 0.06, 3.35), (t + 0.06, 3.35), (t + 0.06, 3.12), (t - 0.06, 3.2)]), -0.45, 0.0)
    iron_rail(m, 20.87, 23.03, 3.5, 4.42, -0.53, 0.11)
    with paint(m, metal=IRON):
        for t in (20.87, 23.03):
            for d in np.arange(-0.42, 0, 0.12):
                m.box("metal", t - 0.008, t + 0.008, 3.5, 4.42, d - 0.008, d + 0.008, "bu")
            m.box("metal", t - 0.015, t + 0.015, 4.4, 4.44, -0.53, 0.0)


CASA_ANDINA = {
    "name": "Santa Catalina Ancha corner",
    "eaves": eaves((74, 62, 52), (30, 48, 46), 1.0, 0.9),
    "photos": ["Calle Santa Catalina Ancha, tradición arquitectónica.jpg"],
    "line": ANCHA_CORNER,
    "eave": 6.35,
    "wall": (246, 222, 190),
    "joinery": (28, 48, 60),
    "base": "stone",
    "high": 2.6,
    "base_tone": (122, 104, 96),
    "openings": [
        ("shop", 13.05, 2.45, 0.3, 3.0, DARKWOOD, {"frame": "stone", "tone": ANDESITE, "wide": 0.25, "inside": 2}),
        ("shop", 17.05, 2.4, 0.1, 2.85, DARKWOOD, {"frame": "stone", "tone": ANDESITE, "wide": 0.22, "inside": 1}),
        ("gate", 22.3, 1.95, 0.1, 2.8, (22, 26, 28), {"frame": "stone", "tone": ANDESITE, "wide": 0.25}),
        ("door", 25.0, 0.65, 0, 2.85, (28, 62, 48), {"frame": None}),
        *(("grille", t, 1.05, 3.68, 5.72, (28, 48, 60), {"panes": (2, 4)}) for t in (12.95, 16.95)),
        *(("window", t, 0.76, 3.5, 5.62, (36, 74, 84), {"arched": True, "panes": (2, 4)}) for t in (21.5, 22.4)),
        ("grille", 24.9, 0.7, 4.8, 5.62, (28, 48, 60), {"panes": (2, 2)}),
    ],
    "bands": [*((t - 0.62, t + 0.62, 3.5, 3.68, 0.12, "smooth", (92, 84, 78)) for t in (12.95, 16.95)), (0, 26, 0, 3.3, 0.045, "stone", (122, 104, 96)), (0, 26, 3.3, 3.42, 0.1, "smooth", (112, 96, 88))],
    "draw": _andina,
    "flat": [(20.85, 23.05, 3.3, 3.55, (28, 44, 38), 0.5), (20.85, 23.05, 4.38, 4.45, IRON, 0.5)],
}


def _boxed(m, f):
    """The enclosed balcony over the doorway: panels, louvres, panels, and its own little roof."""
    t0, t1, reach, levels = 8.4, 12.0, 0.85, (3.95, 5.1, 6.45, f.top - 0.2)
    with paint(m, wood=(62, 38, 32)):
        m.slab("wood", Polygon([(t0, levels[0]), (t0 + 0.25, levels[0] - 0.35), (t1 - 0.25, levels[0] - 0.35), (t1, levels[0])]), -reach * 0.75, 0.0)
        for u in np.linspace(t0 + 0.5, t1 - 0.5, 4):
            m.box("wood", u - 0.08, u + 0.08, levels[0] - 0.5, levels[0] - 0.3, -reach * 0.7, 0.0)
        for u in levels:
            m.box("wood", t0 - 0.08, t1 + 0.08, u - 0.07, u + 0.07, -reach - 0.08, 0.0)
        m.box("wood", t0, t1, levels[0], levels[3], -reach + 0.05, 0.0, "bu")
        posts = np.linspace(t0, t1, 5)
        for t in posts:
            m.box("wood", t - 0.06, t + 0.06, levels[0], levels[3], -reach - 0.04, -reach + 0.05, "bu")
        for p, q in zip(posts, posts[1:]):
            c = (p + q) / 2
            for a, b in ((levels[0], levels[1]), (levels[2], levels[3] - 0.36)):
                for k in (0.28, 0.74):
                    ring = box(p + 0.12, a + (b - a) * (k - 0.17), q - 0.12, a + (b - a) * (k + 0.17))
                    m.slab("wood", ring.difference(ring.buffer(-0.05)), -reach + 0.01, -reach + 0.05, back=False)
                    m.box("wood", c - 0.16, c + 0.16, a + (b - a) * k - 0.08, a + (b - a) * k + 0.08, -reach + 0.01, -reach + 0.05, "k")
            for u in np.arange(levels[1] + 0.14, levels[2] - 0.1, 0.1):
                m.box("wood", p + 0.1, q - 0.1, u, u + 0.05, -reach + 0.01, -reach + 0.05, "k")
        for side, t in ((-1, t0), (1, t1)):
            for a, b in ((levels[0], levels[1]), (levels[2], levels[3])):
                m.box("wood", *sorted((t, t + side * 0.04)), a + 0.2, b - 0.2, -reach + 0.2, -0.12)
        a, b, top = t0 - 0.3, t1 + 0.3, f.top + 0.12  # its own little roof
        for t in (a, b - 0.04):
            m.quad("wood", [[t, top - 0.03, 0], [t, top - 0.33, -reach - 0.3], [t, top - 0.45, -reach - 0.3], [t, top - 0.45, 0]], [-1 if t == a else 1, 0, 0], [[0, 0.4], [1.1, 0.1], [1.1, 0], [0, 0]])
        m.quad("wood", [[a, top - 0.33, -reach - 0.3], [b, top - 0.33, -reach - 0.3], [b, top - 0.03, 0], [a, top - 0.03, 0]], [0, -1, -0.3], [[a, 0], [b, 0], [b, 1], [a, 1]])
        tile_row(m, a, b, a, b, top, reach + 0.3, 0.3)
    with paint(m, wood=(22, 18, 18)):  # openwork right under it
        m.box("wood", t0 + 0.08, t1 - 0.08, levels[3] - 0.36, levels[3] - 0.08, -reach + 0.03, -reach + 0.045, "k")
    with paint(m, wood=(62, 38, 32)):
        balusters(m, t0 + 0.08, t1 - 0.08, levels[3] - 0.36, levels[3] - 0.08, -reach + 0.01, 0.17, 0.03)
    balconet(m, 0.45, 2.45, 3.7, 0.95, (62, 38, 32), 0.7, panels=2)
    foot = max(f.street(8.85), f.street(10.15))
    recess(m, box(8.85, foot, 10.15, foot + 2.95))
    balconet(m, 21.0, 23.0, 3.7, 0.95, (62, 38, 32), 0.7, panels=2)


WHITE_ANCHA = {
    "name": "Santa Catalina Ancha, white house with the closed balcony",
    "eaves": eaves((232, 226, 214), (72, 50, 40), 0.85, 0.85),
    "photos": ["Calle Santa Catalina Ancha, tradición arquitectónica.jpg"],
    "line": ANCHA_NORTH,
    "eave": 7.2,  # between this house and its lower neighbour, which share one mapped roof
    "wall": (236, 234, 232),
    "joinery": (62, 38, 32),
    "base": "stone",
    "high": 3.25,
    "base_tone": (128, 108, 98),
    "openings": [
        ("shutter", 2.0, 1.6, 1.05, 2.85, (104, 72, 62), {"louvres": True, "frame": "stone", "tone": ANDESITE, "wide": 0.2, "from": "street"}),
        ("door", 4.65, 1.25, 0, 2.85, BROWN, {"tone": ANDESITE, "wide": 0.2}),
        ("open", 9.5, 1.3, 0, 2.95, BROWN, {"frame": "stone", "tone": (136, 116, 106), "wide": 0.45}),
        ("door", 14.5, 1.3, 0, 2.85, BROWN, {"tone": ANDESITE, "wide": 0.2}),
        ("grille", 17.4, 1.2, 1.1, 2.8, BROWN, {"frame": "stone", "tone": ANDESITE, "from": "street"}),
        ("door", 20.3, 1.3, 0, 2.85, BROWN, {"tone": ANDESITE, "wide": 0.2}),
        ("window", 1.65, 0.85, 3.85, 6.5, DARKWOOD, {"panes": (2, 5)}),
        ("shutter", 4.3, 1.5, 4.95, 6.9, DARKWOOD, {}),
        ("shutter", 18.6, 1.4, 4.95, 6.9, DARKWOOD, {}),
        ("window", 22.0, 0.85, 3.85, 6.5, DARKWOOD, {"panes": (2, 5)}),
    ],
    "bands": [(3.45, 5.15, 4.85, 4.95, 0.1, "plaster", WHITE), (17.8, 19.4, 4.85, 4.95, 0.1, "plaster", WHITE)],
    "draw": _boxed,
    "flat": [(8.4, 12.0, 3.6, 7.5, (62, 38, 32), 0.85), (0.45, 2.45, 3.5, 4.65, (62, 38, 32), 0.7), (21.0, 23.0, 3.5, 4.65, (62, 38, 32), 0.7)],
}

# Seen only from far down the street: openings along these two are good to about a metre, the box balcony's end to two.
ANCHA_UP = ((202.0, -93.7), (225.3, -78.7))


def _cream(m, f):
    cage(m, 2.75, 3.95, 4.0, 6.05, 0.35)


def _box(m, f):
    """A long wooden balcony, boarded below and glazed above, up to the eave."""
    with paint(m, wood=(70, 46, 36)):
        balcony(m, 1.2, 6.0, 3.75, f.top - 0.42, 4, "glazed", doors=[])


CREAM_ANCHA = {
    "name": "Santa Catalina Ancha, cream house with stone doorways",
    "photos": ["Calle Santa Catalina Ancha, tradición arquitectónica.jpg"],
    "line": part(ANCHA_UP, 0, 13.1),
    "eave": 6.7,
    "datum": before(ANCHA_UP, 9.0),
    "eaves": eaves((122, 96, 76), (84, 60, 46), 0.9, 0.7),
    "wall": (238, 224, 196),
    "joinery": DARKWOOD,
    "base": "stone",
    "high": 1.0,
    "base_tone": (128, 112, 102),
    "openings": [
        *(("door", t, w, 0, 2.6, (52, 38, 32), {"tone": ANDESITE, "wide": 0.28}) for t, w in ((0.95, 1.0), (4.7, 1.0), (7.4, 1.3), (11.5, 1.3))),
        ("window", 3.35, 0.95, 4.05, 6.0, DARKWOOD, {"panes": (2, 4)}),
        *(("window", t, 0.95, 3.75, 6.0, DARKWOOD, {"panes": (2, 4)}) for t in (7.5, 11.4)),
    ],
    "draw": _cream,
}
BOX_ANCHA = {
    "name": "Santa Catalina Ancha, box balcony",
    "photos": ["Calle Santa Catalina Ancha, tradición arquitectónica.jpg"],
    "line": part(ANCHA_UP, 13.1, 20.3),
    "eave": 6.7,
    "datum": before(ANCHA_UP, 9.0),
    "eaves": eaves((122, 96, 76), (84, 60, 46), 1.0, 0.7),
    "wall": (238, 230, 214),
    "joinery": (70, 46, 36),
    "base": "stone",
    "high": 1.0,
    "base_tone": (128, 112, 102),
    "openings": [("shop", t, 1.5, 0, 2.6, DARKWOOD, {"tone": ANDESITE, "wide": 0.28, "inside": 1}) for t in (1.7, 4.8)],
    "draw": _box,
    "flat": [(1.2, 6.0, 3.7, 6.3, (70, 46, 36), 0.85)],
}

# ------------------------------------------------------------------------------------------------ Santa Catalina Angosta, south side

ANGOSTA = ((151.5, -124.6), (117.6, -80.2))
DOORS = (1.75, 4.65, 8.05, 11.8, 15.85, 20.55)
SLITS = (2.8, 3.5, 5.9, 6.6, 9.45, 10.2, 13.3, 14.2, 18.0, 18.9)


def _angosta(m, f):
    for c in DOORS:
        balconet(m, c - 0.7, c + 0.7, 3.0, 1.2, HONEY, 0.72)


ANGOSTA_WHITE = {
    "name": "Santa Catalina Angosta, white house with six balconies",
    "eaves": eaves(WHITE, (84, 58, 46), gap=0.8),
    "photos": ["Calle Santa Catalina Angosta, identidad del paisaje urbano.jpg"],
    "line": part(ANGOSTA, 21.1, 45.2),
    "eave": 7.1,
    "wall": (244, 242, 240),
    "joinery": HONEY,
    "base": "stone",
    "high": 1.05,
    "base_tone": (104, 84, 82),
    "openings": [
        ("shop", 2.2, 1.0, 0, 2.6, DARKWOOD, {"frame": None, "inside": 0}),
        ("shop", 4.75, 0.85, 0, 2.6, DARKWOOD, {"frame": None, "inside": 2}),
        ("shop", 7.75, 1.7, 0, 2.55, DARKWOOD, {"frame": None, "inside": 1}),
        ("shop", 11.45, 1.65, 1.0, 2.45, DARKWOOD, {"frame": "wood", "wide": 0.08, "inside": 3, "from": "ref"}),
        ("door", 14.65, 0.75, 0, 2.6, (112, 62, 36), {"frame": None}),
        ("gate", 16.5, 2.0, 0, 2.6, (112, 62, 36), {"frame": None}),
        *(("grille", t, w, u0, 2.6, (52, 44, 40), {}) for t, w, u0 in ((18.5, 0.7, 1.0), (20.5, 0.75, 1.0), (22.6, 0.85, 0.95))),
        *(("window", t, 0.8, 3.12, 6.05, HONEY, {"panes": (1, 2)}) for t in DOORS),
        *(("window", t, 0.38, 5.0, 6.05, HONEY, {"panes": (1, 1)}) for t in SLITS),
    ],
    "bands": [(0.1, 17.6, 2.72, 2.86, 0.28, "plaster", (228, 224, 220)), (0, 1.65, 0, 2.72, 0.07, "stone", (116, 98, 92))],
    "draw": _angosta,
    "flat": [(c - 0.7, c + 0.7, 2.75, 4.2, HONEY, 0.72) for c in DOORS],
}


def _clock_house(m, f):
    balconet(m, 12.9, 18.4, 3.25, 1.1, DARKWOOD, 0.8, bays=4, panels=2, base=0.2)
    balconet(m, 4.8, 9.2, 3.25, 1.1, DARKWOOD, 0.8, bays=3, panels=2, base=0.2)


ANGOSTA_ARCHES = {
    "name": "Santa Catalina Angosta, house with arched windows",
    "eaves": eaves(WHITE, (70, 50, 42), gap=0.8),
    "photos": ["Calle Santa Catalina Angosta, identidad del paisaje urbano.jpg"],
    "line": part(ANGOSTA, 0, 21.1),
    "eave": 7.1,  # really about a metre lower; it shares its mapped roof with the house beside it
    "wall": (238, 234, 228),
    "joinery": DARKWOOD,
    "base": "smooth",
    "high": 3.05,
    "base_tone": (120, 102, 94),
    "openings": [
        ("door", 20.1, 1.15, 0, 2.7, BROWN, {"tone": ANDESITE}),
        *(("shop", t, w, 0, 2.75, DARKWOOD, {"tone": ANDESITE, "wide": 0.14, "inside": k % 4}) for k, (t, w) in enumerate(((18.35, 1.1), (16.6, 1.5), (14.3, 1.45), (12.3, 1.3), (10.6, 1.1), (8.5, 1.2)))),
        *(("window", t, 0.6, 4.3, 5.35, DARKWOOD, {"arched": True, "panes": (2, 2)}) for t in (10.05, 11.0, 12.2, 13.35, 14.35)),
        *(("window", t, 0.65, 3.35, 5.35, DARKWOOD, {"panes": (2, 4)}) for t in (5.3, 6.95, 8.7)),
        ("window", 15.9, 1.7, 3.35, 5.35, DARKWOOD, {"panes": (4, 4)}),
        ("window", 17.95, 0.85, 3.35, 5.3, DARKWOOD, {"panes": (2, 4)}),
        ("window", 19.9, 1.15, 4.1, 5.25, DARKWOOD, {"panes": (3, 2)}),
    ],
    "draw": _clock_house,
    "flat": [(12.9, 18.4, 3.1, 4.35, DARKWOOD, 0.8), (4.8, 9.2, 3.1, 4.35, DARKWOOD, 0.8)],
}

# ------------------------------------------------------------------------------------------------ Plazoleta Santa Catalina

MUSEUM = ((169.9, -124.8), (186.8, -150.2))
GREEN_WINDOWS = (1.06, 4.46, 9.1)


def _museum(m, f):
    foot = max(f.street(14.08), f.street(14.82))
    recess(m, box(14.08, foot, 14.82, foot + 2.0))
    for c in GREEN_WINDOWS:
        rail_window(m, c, 0.58, 3.4, GREEN, 1.15, 0.42)
        with paint(m, wood=GREEN):
            m.box("wood", c - 0.7, c + 0.7, 5.5, 5.6, -0.1, 0.05, "k")


def _blue_balcony(m, f):
    t0, t1, reach, floor, rail, top = 6.9, 13.1, 0.8, 3.4, 4.45, f.top - 0.35  # the blue balcony
    with paint(m, wood=BLUE):
        m.box("wood", t0, t1, floor - 0.1, floor, -reach, 0.0)
        for u, h in ((floor + 0.02, 0.05), (floor + 0.38, 0.04), (rail, 0.05), (top - 0.05, 0.08)):
            m.box("wood", t0 - 0.06, t1 + 0.06, u - h, u + h, -reach - 0.05, -reach + 0.08)
            for t in (t0, t1 - 0.06):
                m.box("wood", t, t + 0.06, u - h, u + h, -reach + 0.08, 0.0)
        posts = np.linspace(t0 + 0.09, t1 - 0.09, 3)
        for t in posts:
            m.box("wood", t - 0.09, t + 0.09, floor, top, -reach, -reach + 0.14, "bu")
        for p, q in zip(posts, posts[1:]):
            p, q = p + 0.09, q - 0.09
            m.box("wood", p, q, floor, floor + 0.36, -reach + 0.02, -reach + 0.06)
            for k in range(3):
                c, w = p + (k + 0.5) * (q - p) / 3, (q - p) / 7
                m.slab("wood", Polygon([(c - w, floor + 0.2), (c, floor + 0.1), (c + w, floor + 0.2), (c, floor + 0.3)]), -reach - 0.01, -reach + 0.02, back=False)
            for t in np.arange(p + 0.15, q, 0.3):
                m.turned("wood", t, -reach + 0.05, [(0.04, floor + 0.42), (0.075, floor + 0.58), (0.035, floor + 0.78), (0.05, rail - 0.1), (0.04, rail - 0.04)], 8)
            m.slab("wood", box(p, top - 0.35, q, top - 0.1).difference(arch((p + q) / 2, (q - p) / 2 - 0.12, top - 0.36, 0.16, top - 0.5)), -reach + 0.02, -reach + 0.07)
        for t in (t0 + 0.01, t1 - 0.05):
            m.box("wood", t, t + 0.04, floor, floor + 0.36, -reach + 0.1, 0.0)
            for d in (-0.55, -0.32, -0.1):
                m.box("wood", t, t + 0.04, floor + 0.4, rail, d - 0.03, d + 0.03, "bu")


_museum_look = {
    "eave": 6.85,
    "eaves": eaves(pitch=0.2, reach=1.0),
    "datum": before(MUSEUM, 22.8),
    "photos": ["Plazoleta Santa Catalina, Cusco 01.jpg", "Plazoleta Santa Catalina, Cusco 02.jpg", "Plazoleta Santa Catalina, Cusco 04.jpg"],
    "wall": (240, 238, 238),
    "joinery": GREEN,
    "base": "smooth",
    "high": 0.62,
    "base_tone": (50, 64, 104),
}
MUSEUM_CORNER = {  # one house on two mapped buildings; the balcony's far end is outside the photographs
    **_museum_look,
    "name": "Plazoleta Santa Catalina, blue balcony",
    "line": part(MUSEUM, 0, 15.04),
    "openings": [  # the door is behind a post of the balcony in every photograph, but there has to be one
        ("window", 8.45, 1.0, 3.45, 5.4, WHITE, {"panes": (2, 3)}),
        ("shop", 9.5, 1.4, 0, 2.6, DARKWOOD, {"tone": (134, 116, 104), "wide": 0.26, "inside": 3}),
    ],
    "bands": [(13.1, 15.04, 3.18, 3.3, 0.07, "plaster", WHITE)],
    "draw": _blue_balcony,
    "flat": [(6.9, 13.1, 3.3, 4.5, BLUE, 0.8), (6.9, 13.1, 6.15, 6.45, BLUE, 0.8), *((t - 0.09, t + 0.09, 4.5, 6.15, BLUE, 0.8) for t in (7.0, 10.0, 13.0))],
}
MUSEUM_HOUSE = {
    **_museum_look,
    "name": "Plazoleta Santa Catalina, blue and white house",
    "line": part(MUSEUM, 15.04, 30.5),
    "openings": [
        ("shop", 0.86, 1.1, 0, 2.5, DARKWOOD, {"tone": (134, 116, 112), "wide": 0.24, "inside": 3}),
        ("gate", 4.35, 1.4, 0, 2.6, (22, 62, 46), {"tone": (134, 116, 112), "wide": 0.26}),
        ("door", 9.15, 1.1, 0, 2.45, (20, 62, 140), {"tone": (110, 84, 72), "wide": 0.14}),
        ("grille", 11.7, 0.45, 1.65, 2.5, IRON, {"panes": (1, 2)}),
        ("open", 14.45, 0.75, 0, 2.0, BROWN, {"frame": None}),
        *(("window", t, 1.16, 3.4, 5.52, GREEN, {"panes": (1, 1)}) for t in GREEN_WINDOWS),
        ("shutter", 11.65, 0.8, 3.45, 5.4, (24, 70, 150), {"louvres": True}),
        ("shutter", 14.45, 0.8, 2.8, 4.6, (24, 70, 150), {"louvres": True}),
    ],
    "bands": [(0, 13.4, 3.18, 3.3, 0.07, "plaster", WHITE)],
    "draw": _museum,
    "flat": [(c - 0.6, c + 0.6, 3.4, 4.5, GREEN, 0.12) for c in GREEN_WINDOWS],
}

TALL = (1.65, 5.2, 8.75, 12.35, 16.0)


def _porch(m, f):
    with paint(m, plaster=(232, 228, 222)):  # slender white posts in front of a grey stone ground floor
        for t in (0.35, 3.35, 11.4, 14.2, 17.2, 19.8):
            m.box("plaster", t - 0.13, t + 0.13, f.street(t) - 0.3, 2.62, -0.3, -0.04)


ARCHED_HOUSE = {
    "name": "Plazoleta Santa Catalina, cream house with tall arches",
    "eaves": eaves((240, 218, 176), (62, 46, 42), gap=0.85),
    "photos": ["Plazoleta Santa Catalina, Cusco 01.jpg", "Plazoleta Santa Catalina, Cusco 02.jpg"],
    "line": ((186.8, -150.2), (197.9, -167.0)),
    "eave": 10.0,
    "wall": (244, 222, 184),
    "joinery": (62, 60, 62),
    "base": "smooth",
    "high": 2.55,
    "base_tone": (128, 122, 122),
    "openings": [
        *(("window", t, 0.95, 6.75, 9.55, (70, 70, 74), {"arched": True, "frame": "plaster", "tone": (244, 242, 240), "wide": 0.2, "panes": (2, 6)}) for t in TALL),
        *(("window", t, 0.6, 3.9, 5.5, (70, 70, 74), {"frame": "plaster", "tone": (244, 242, 240), "wide": 0.16, "panes": (1, 3)}) for t in TALL),
        ("gate", 1.95, 1.9, 0, 2.45, (92, 44, 34), {"frame": None}),
        *(("grille", t, 1.3, 1.0, 2.2, IRON, {"from": "street"}) for t in (5.4, 8.9)),
        ("door", 12.7, 1.4, 0, 2.45, (72, 34, 30), {"frame": None}),
    ],
    "bands": [(0, 20.2, 2.6, 2.82, 0.36, "plaster", (232, 228, 222)), (0, 20.2, 6.1, 6.32, 0.12, "plaster", (244, 236, 214)), (0, 20.2, 5.75, 5.83, 0.06, "plaster", (244, 236, 214))],
    "draw": _porch,
    "flat": [(t - 0.13, t + 0.13, -0.3, 2.62, (232, 228, 222), 0.3) for t in (0.35, 3.35, 11.4, 14.2, 17.2, 19.8)],
}

STEEL = (64, 70, 74)


def _seal(m, f):
    ring = lambda r: Polygon([(4.85 + r * np.cos(a), 8.72 + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 25)[:-1]])
    with paint(m, plaster=(196, 162, 78)):
        m.slab("plaster", ring(0.42), -0.12, -0.05, back=False)
    with paint(m, plaster=(122, 112, 92)):
        m.slab("plaster", ring(0.3), -0.14, -0.12, back=False)
    with paint(m, smooth=(104, 84, 78)):  # stepped stone doorway
        m.slab("smooth", box(2.95, f.street(4) - 0.3, 6.8, 3.05).union(box(3.2, 3.0, 6.55, 3.3)).difference(box(3.95, -2, 5.85, 2.55)), -0.14, 0.05, back=False)


EDUCATION = {
    "name": "Gerencia Regional de Educación, towards the plazoleta",
    "eaves": eaves((240, 220, 178), (62, 46, 42), gap=1.3),
    "photos": ["Plazoleta Santa Catalina, Cusco 01.jpg", "Plazoleta Santa Catalina, Cusco 02.jpg"],
    "line": ((197.9, -167.0), (188.9, -172.7)),
    "eave": 9.85,
    "wall": (243, 219, 172),
    "joinery": STEEL,
    "base": "smooth",
    "high": 0.95,
    "base_tone": (66, 62, 66),
    "openings": [
        *(("window", t, w, u0, u1, STEEL, {"panes": (4, 4)}) for t, w, u0, u1 in ((1.4, 1.62, 7.2, 9.05), (8.45, 2.08, 7.4, 9.1), (1.4, 1.62, 4.2, 5.85), (4.85, 2.0, 4.2, 5.85), (8.45, 2.05, 4.2, 5.85))),
        ("gate", 4.9, 1.9, 0, 2.55, (74, 34, 34), {"frame": None}),
        ("door", 1.75, 1.7, 0, 2.6, (44, 50, 62), {"frame": None}),
        ("shop", 8.5, 2.05, 0, 2.3, DARKWOOD, {"frame": "wood", "tone": (240, 240, 240), "wide": 0.08, "inside": 3}),
    ],
    "bands": [
        *((a, b, 4.2, 9.75, 0.03, "plaster", (240, 238, 236)) for a, b in ((0.55, 2.25), (3.82, 5.88), (7.38, 9.52))),
        (0, 9.7, 3.92, 4.1, 0.18, "plaster", (238, 222, 184)), (7.4, 9.65, 2.4, 3.1, 0.03, "plaster", WHITE), (4.32, 5.38, 8.2, 9.24, 0.05, "smooth", (128, 124, 118)),
    ],
    "draw": _seal,
    "flat": [(2.95, 3.95, -0.3, 3.2, (104, 84, 78)), (5.85, 6.8, -0.3, 3.2, (104, 84, 78)), (3.95, 5.85, 2.55, 3.3, (104, 84, 78)), (4.45, 5.25, 8.32, 9.12, (170, 142, 78))],
}

# Bays read off a photograph from 8 m on; the nearer end was never in a picture and repeats them.
PAIRS_SIDE = (4.2, 13.25, 17.95, 22.55, 27.1)
PIERS = (0.35, 7.0, 10.6, 15.6, 20.25, 24.85, 28.55)
FLOORS = ((1.8, 3.15), (5.25, 6.85), (8.35, 9.7))


def _side(m, f):
    top, ledge = f.top - 0.35, 1.72
    with paint(m, plaster=(232, 231, 230)):  # white piers from the plinth to the eave
        for t in PIERS:
            m.box("plaster", t - 0.3, t + 0.3, ledge, top, -0.16, 0.0, "k")
    with paint(m, plaster=(236, 214, 164)):  # yellow post between two windows
        for c in PAIRS_SIDE:
            for u0, u1 in FLOORS:
                m.box("plaster", c - 0.34, c + 0.34, u0 - 0.05, u1 + 0.05, -0.04, 0.0, "k")
    with paint(m, smooth=(58, 54, 56)):  # plinth of dark slabs with a flat top
        at = np.arange(0, f.length + 0.7, 0.7).clip(0, f.length)
        m.slab("smooth", Polygon([*((t, f.street(t) - 0.3) for t in at), (f.length, ledge), (0, ledge)]), -0.22, 0.0, back=False)
        m.box("smooth", 0, f.length, ledge - 0.08, ledge, -0.26, 0.0, "k")
    with paint(m, plaster=(128, 122, 120)):  # their pale joints
        for u in np.arange(ledge - 0.36, -0.6, -0.3):
            t0 = next((t for t in at if f.street(t) < u), None)
            if t0 is not None:
                m.quad("plaster", [[t0, u, -0.223], [f.length, u, -0.223], [f.length, u + 0.012, -0.223], [t0, u + 0.012, -0.223]], [0, 0, -1], [[t0, 0], [f.length, 0], [f.length, 0.01], [t0, 0.01]])


EDUCATION_SIDE = {
    "name": "Gerencia Regional de Educación, Calle Arequipa side",
    "photos": ["Q’apchik’ijllu, huella de la toponimia cusqueña.jpg", "Plazoleta Santa Catalina, Cusco 01.jpg", "Calle Arequipa Cusco.jpg"],
    "line": ((188.9, -172.7), (204.4, -197.0)),
    "eaves": eaves((240, 218, 170)),
    "wall": (206, 201, 192),
    "joinery": STEEL,
    "base": "smooth",
    "high": 0.9,
    "base_tone": (58, 54, 56),
    "openings": [
        *(("window", c + s, 0.98, u0, u1, STEEL, {"panes": (3, 4)}) for c in PAIRS_SIDE for s in (-0.86, 0.86) for u0, u1 in FLOORS),
        *(("window", 8.8, 1.7, u0, u1, STEEL, {"panes": (4, 4)}) for u0, u1 in FLOORS),
    ],
    "draw": _side,
    "flat": [*((t - 0.3, t + 0.3, 1.72, 10.3, (232, 231, 230), 0.16) for t in PIERS), (0, 28.8, -0.5, 1.72, (58, 54, 56), 0.22)],
}

# ------------------------------------------------------------------------------------------------ Santa Catalina: gate and church

MONASTERY = ((193.6, -191.5), (151.9, -128.2))
RED = (112, 88, 78)


def _gate(m, f):
    """The gate tower: arch, cornice, blind window, pediment with a cross and finials."""
    c, half, low = 1.95, 1.0, f.street(1.95)
    spring, crown = low + 3.1, low + 4.1
    opening = arch(c, half, spring, half, low - 0.3)
    string, eave, apex = low + 5.0, low + 7.15, low + 8.5
    niche = box(c - 0.36, low + 5.72, c + 0.36, low + 6.29)
    with paint(m, smooth=RED, stone=(128, 96, 84), rubble=(116, 100, 92)):
        m.slab("stone", box(c - 1.9, low - 0.5, c + 1.9, string).difference(opening), -0.3, 0.9)
        m.slab("stone", box(c - 1.8, string, c + 1.8, eave).difference(niche), -0.25, 0.9)
        m.box("smooth", c - 0.36, c + 0.36, low + 5.72, low + 6.29, -0.03, 0.05, "k")
        m.slab("smooth", box(c - 0.5, low + 5.58, c + 0.5, low + 6.43).difference(niche), -0.33, -0.25, back=False)
        for k in range(11):  # voussoirs
            a, b = np.pi * k / 11 + 0.012, np.pi * (k + 1) / 11 - 0.012
            wedge = Polygon([(c + r * np.cos(v), spring + r * np.sin(v)) for r, v in ((half, a), (half, (a + b) / 2), (half, b), (half + 0.6, b), (half + 0.6, (a + b) / 2), (half + 0.6, a))])
            with paint(m, smooth=(104, 86, 78) if k % 2 else (118, 92, 82)):
                m.slab("smooth", wedge, -0.33, -0.3, back=False)
        for sign in (-1, 1):
            for t, u0, u1, out in ((1.7, low - 0.4, string, 0.4), (1.62, string, eave, 0.34)):
                with paint(m, smooth=(96, 82, 78)):
                    m.box("smooth", c + sign * t - 0.2, c + sign * t + 0.2, u0, u1, -out, -0.2, "k")
            m.box("smooth", *sorted((c + sign * (half - 0.05), c + sign * (half + 0.62))), spring - 0.16, spring + 0.02, -0.4, 0.3)
            t = c + sign * 1.72
            m.box("smooth", t - 0.2, t + 0.2, eave + 0.2, eave + 0.45, -0.5, -0.1)
            m.turned("smooth", t, -0.3, [(0.16, eave + 0.45), (0.05, eave + 0.75), (0.11, eave + 0.83), (0.11, eave + 0.95), (0.02, eave + 1.03)], 8)
        for u, w in ((string, 1.95), (eave, 1.92)):
            m.box("smooth", c - w - 0.05, c + w + 0.05, u - 0.12, u + 0.02, -0.46, 0.95)
            m.box("smooth", c - w - 0.15, c + w + 0.15, u + 0.02, u + 0.14, -0.58, 1.0)
        gable = Polygon([(c - 2.05, eave + 0.14), (c + 2.05, eave + 0.14), (c, apex)])
        m.slab("smooth", gable, -0.25, 0.9)
        m.slab("smooth", gable.difference(gable.buffer(-0.2, join_style="mitre")), -0.55, 1.0)
        m.box("smooth", c - 0.26, c + 0.26, apex - 0.1, apex + 0.22, -0.5, 0.0)
        m.box("smooth", c - 0.08, c + 0.08, apex + 0.22, apex + 1.0, -0.33, -0.17)
        m.box("smooth", c - 0.36, c + 0.36, apex + 0.6, apex + 0.76, -0.33, -0.17)
        m.box("smooth", c - half, c + half, low - 0.4, low, -0.3, 0.9, "k")
        # What shows through the arch: the white wall across the yard with the inner doorway.
        m.quad("plaster", [[c - half, low, 0.88], [c + half, low, 0.88], [c + half, crown, 0.88], [c - half, crown, 0.88]], [0, 0, -1], [[0, 0], [2, 0], [2, 4], [0, 4]])
        inner = arch(c + 0.35, 0.36, low + 1.95, 0.36, low)
        m.slab("smooth", box(c - 0.2, low, c + 0.9, low + 2.75).difference(inner), 0.8, 0.87, back=False)
        with paint(m, wood=(22, 18, 16)):
            m.slab("wood", inner, 0.85, 0.87, back=False)
            m.box("wood", c - 0.35, c + 0.4, low + 3.2, low + 3.6, 0.84, 0.87, "k")
            m.box("wood", c - half, c - half + 0.06, low, spring, -0.1, 0.75)


_gate_look = {"photos": ["Templo de Santa catalina, Cusco.jpg"], "eave": 7.0, "datum": before(MONASTERY, 69.3), "wall": (238, 234, 228), "high": 0}
GATE = {
    **_gate_look,
    "name": "Monastery of Santa Catalina, gate",
    "line": part(MONASTERY, 67.35, 71.25),
    "eaves": None,
    "cuts": [box(0.55, -1, 3.35, 4.9)],
    "draw": _gate,
    "flat": [(0.05, 3.85, -0.3, 7.2, (128, 96, 84), 0.45), (0.95, 2.95, -0.3, 3.8, (196, 188, 178), 0.5), (0.75, 3.15, 7.2, 7.8, (128, 96, 84), 0.45), (1.45, 2.45, 7.8, 8.3, (128, 96, 84), 0.45)],
}
GATE_LEFT, GATE_RIGHT = (
    {**_gate_look, "name": f"Monastery of Santa Catalina, wall {side} of the gate", "line": part(MONASTERY, a, b), "eaves": eaves((232, 230, 226), reach=0.8, pitch=0.1)}
    for side, a, b in (("left", 60.5, 67.35), ("right", 71.25, 75.8))
)

NAVE, HIGH, DEEP, BREAK = 60.5, 14.8, 10.2, 37.02
PORTALS = (24.2, 35.4)
WINDOWS = [box(t - 0.45, 10.4, t + 0.45, 12.9) for t in (18.1, 22.9, 28.4, 34.0)] + [box(t - 0.23, u, t + 0.23, u + 2.4) for t, u in ((6.9, 9.2), (10.0, 9.2), (12.5, 4.4), (16.0, 4.4))]


def _church_door(m, hole, c, low):
    """Two leaves of dark boards in a frame of flat rails, with a rosette at every crossing and between."""
    leaves(m, hole, c, 1.2, low, low + 6.05, (74, 52, 46), 0.24, studs=False)
    rails = (0.1, 1.35, 2.6, 3.85, 5.0)
    inside = hole.buffer(-0.04)
    with paint(m, wood=(56, 38, 34), metal=(132, 96, 74)):
        frame = unary_union([box(c - 1.2, low + u, c + 1.2, low + u + 0.24) for u in rails] + [box(c - 0.2, low, c + 0.2, low + 6)])
        m.slab("wood", frame.intersection(inside), 0.2, 0.24, back=False)
        for t, u in [*((c + k * 0.24, low + v + 0.12) for v in rails for k in (-4.2, -3, -1.9, 1.9, 3, 4.2)), *((c + k * 0.11, low + v) for v in np.arange(0.3, 5.9, 0.42) for k in (-1, 1))]:
            rosette = Polygon([(t + r * np.cos(a), u + r * np.sin(a)) for a, r in zip(np.arange(8) * np.pi / 4, [0.055, 0.045] * 4)])
            if inside.covers(rosette):
                m.slab("metal", rosette, 0.16, 0.2, back=False)


def _church(m, f):
    low = min(f.street(0), f.street(NAVE)) - 0.4
    doors = [arch(c, 1.2, f.street(c) + 4.9, 1.2, f.street(c) - 0.3) for c in PORTALS]
    face = box(0, low, NAVE, HIGH)
    for shape in WINDOWS + doors:
        face = face.difference(shape)
    with paint(m, stone=(140, 118, 108), smooth=(104, 88, 82)):
        m.slab("stone", face, -0.08, 0.35, back=False)
        for shape in WINDOWS:
            m.slab("glass", shape, 0.33, 0.34, back=False)
            t0, u0, t1, u1 = shape.bounds
            if t1 - t0 > 0.5:  # quoined frames of the upper windows
                for k, u in enumerate(np.arange(u0, u1 - 0.05, 0.42)):
                    w = 0.42 if k % 2 else 0.26
                    for a, b in ((t0 - w, t0), (t1, t1 + w)):
                        m.box("smooth", a, b, u, u + 0.4, -0.11, 0.0, "k")
                m.box("smooth", t0 - 0.4, t1 + 0.4, u1, u1 + 0.4, -0.12, 0.0, "k")
        for u, h, out in ((HIGH - 0.45, 0.12, 0.22), (HIGH - 0.2, 0.14, 0.36), (HIGH, 0.1, 0.5)):
            m.box("smooth", -0.1, NAVE + 0.1, u - h, u + h, -out, 0.3)
        for t in (0.35, NAVE - 0.35):
            m.box("smooth", t - 0.4, t + 0.4, low, HIGH - 0.5, -0.2, 0.0, "k")
        # Vaulted roof and the end walls that stand clear above the neighbours.
        line = [(d, HIGH + 1.9 * (1 - (2 * d / DEEP - 1) ** 2)) for d in np.linspace(0, DEEP, 9)]
        for (d0, u0), (d1, u1) in zip(line, line[1:]):
            n = np.array([0, d1 - d0, u0 - u1]) / np.hypot(d1 - d0, u1 - u0)
            m.quad("roof", [[0, u0, d0], [NAVE, u0, d0], [NAVE, u1, d1], [0, u1, d1]], n, [[0, d0], [NAVE, d0], [NAVE, d1], [0, d1]], linear(128, 104, 90) / linear(*STONE["roof"]))
            for t, side in ((0, -1), (NAVE, 1)):
                m.quad("stone", [[t, low, d0], [t, low, d1], [t, u1, d1], [t, u0, d0]], [side, 0, 0], [[d0, low], [d1, low], [d1, u1], [d0, u0]])
        m.quad("stone", [[0, low, DEEP], [NAVE, low, DEEP], [NAVE, HIGH, DEEP], [0, HIGH, DEEP]], [0, 0, 1], [[0, low], [NAVE, low], [NAVE, HIGH], [0, HIGH]])
        c, d = 52.5, DEEP / 2  # low dome and lantern near the gate
        m.turned("stone", c, d, [(4.95, HIGH), (4.95, HIGH + 1.8), (4.4, HIGH + 2.4), (3.3, HIGH + 3.2), (2.2, HIGH + 3.75), (1.2, HIGH + 4.0)], 24)
        with paint(m, smooth=(206, 176, 140)):
            m.turned("smooth", c, d, [(1.25, HIGH + 3.8), (1.25, HIGH + 4.3), (1.05, HIGH + 4.35), (1.05, HIGH + 6.1), (1.25, HIGH + 6.15), (1.25, HIGH + 6.35)], 12)
        with paint(m, wood=(70, 52, 44), smooth=(104, 96, 104)):
            for a in np.arange(8) * np.pi / 4:
                m.box("wood", c + 0.98 * np.cos(a) - 0.18, c + 0.98 * np.cos(a) + 0.18, HIGH + 4.5, HIGH + 5.9, d + 0.98 * np.sin(a) - 0.18, d + 0.98 * np.sin(a) + 0.18)
            m.turned("smooth", c, d, [(1.15, HIGH + 6.35), (1.0, HIGH + 6.85), (0.6, HIGH + 7.25), (0.12, HIGH + 7.4), (0.05, HIGH + 8.2)], 12)
        for w, u0, u1 in ((0.5, 0.1, 2.6), (0.66, 2.6, 2.85), (0.36, 2.85, 3.5), (0.46, 3.5, 3.65)):  # turret on the far corner
            m.box("smooth", 0.7 - w, 0.7 + w, HIGH + u0, HIGH + u1, 0.7 - w, 0.7 + w)
        m.turned("smooth", 0.7, 0.7, [(0.3, HIGH + 3.65), (0.3, HIGH + 4.0), (0.05, HIGH + 4.35), (0.03, HIGH + 5.1)], 10)
        m.box("smooth", 0.45, 0.95, HIGH + 4.75, HIGH + 4.82, 0.67, 0.73)
        for c, door in zip(PORTALS, doors):
            low_, wide = f.street(c), 2.75
            portal(m, c, 1.2, low_ + 4.9, low_, order=None, reach=0.38, tone=(106, 88, 82), pediment=None, width=1.4)
            cornice = low_ + 4.9 + 1.2 + 0.22 + 0.48
            with paint(m, smooth=(96, 80, 75)):
                for sign in (-1, 1):
                    for r in (1.55, 2.4):  # paired columns ringed with blocks
                        t = c + sign * r
                        m.box("smooth", t - 0.32, t + 0.32, low_ - 0.3, low_ + 1.1, -0.42, 0.0, "k")
                        m.box("smooth", t - 0.36, t + 0.36, low_ + 1.05, low_ + 1.2, -0.44, 0.0, "k")
                        m.turned("smooth", t, -0.18, [(0.22, low_ + 1.2), (0.2, cornice - 0.6), (0.24, cornice - 0.4)], 10)
                        for u in np.arange(low_ + 1.35, cornice - 0.75, 0.52):
                            m.box("smooth", t - 0.27, t + 0.27, u, u + 0.34, -0.42, 0.0, "k")
                    m.slab("smooth", Polygon([(c + sign * (wide + 0.2), cornice), (c + sign * 0.8, cornice), (c + sign * 0.8, cornice + 1.05), (c + sign * 0.95, cornice + 1.05)]), -0.5, 0.0)
                    for r, u in ((2.3, 0.35), (1.0, 1.05)):
                        t = c + sign * r
                        m.box("smooth", t - 0.17, t + 0.17, cornice + u - 0.1, cornice + u + 0.4, -0.45, -0.1)
                        m.turned("smooth", t, -0.27, [(0.16, cornice + u + 0.4), (0.1, cornice + u + 0.7), (0.05, cornice + u + 1.2), (0.09, cornice + u + 1.3), (0.02, cornice + u + 1.42)], 8)
            _church_door(m, door, c, low_)
            m.box("smooth", c - 1.2, c + 1.2, low_ - 0.4, low_ + 0.05, -0.12, 0.4, "k")


_columns = [q for c in PORTALS for q in ((c - 2.9, c + 2.9, -0.8, 6.9, (106, 88, 82), 0.42), (c - 2.0, c + 2.0, 6.9, 7.8, (106, 88, 82), 0.42), (c - 1.2, c + 1.2, -0.8, 5.7, (52, 40, 36), 0.46))]
_flat = [(0, NAVE, -1.4, HIGH + 0.1, (134, 116, 106), 0.68), *((a, b, u, v, colour, gap + 0.3) for a, b, u, v, colour, gap in _columns), *((*np.array(w.bounds)[[0, 2, 1, 3]], (44, 42, 44), 0.72) for w in WINDOWS)]
_church_look = {
    "photos": ["Plazoleta Santa Catalina, Cusco 01.jpg", "Plazoleta Santa Catalina, Cusco 02.jpg", "Calle Arequipa Cusco.jpg", "Calle Santa Catalina Angosta, identidad del paisaje urbano.jpg", "Interesting part of the city center of Cusco 23.jpg"],
    "wall": (134, 116, 106),
    "high": 0,
    "eaves": None,
    "datum": before(MONASTERY, 30.2),
}
CHURCH = {  # the map cuts it in two; the first part draws all of it
    **_church_look,
    "name": "Church of Santa Catalina",
    "line": part(MONASTERY, 0, BREAK),
    "cuts": [*WINDOWS, *(box(c - 1.2, -1.5, c + 1.2, 6.2) for c in PORTALS)],
    "draw": _church,
    "flat": [(max(a, 0), min(b, BREAK), *more) for a, b, *more in _flat if a < BREAK],
}
CHURCH_REST = {
    **_church_look,
    "name": "Church of Santa Catalina, towards the gate",
    "line": part(MONASTERY, BREAK, NAVE),
    "flat": [(max(a, BREAK) - BREAK, b - BREAK, *more) for a, b, *more in _flat if b > BREAK],
}

# ------------------------------------------------------------------------------------------------ Calle Arequipa

AREQUIPA_SOUTH, AREQUIPA_NORTH = ((217.7, -225.5), (201.3, -198.9)), ((204.4, -197.0), (219.5, -222.0))
SLATE = (62, 70, 88)
PAIRS = [c + s for c in (2.65, 8.55) for s in (-0.56, 0.56)]


def _arequipa(m, f):
    ways = [box(t - w, -3, t + w, 3) for t, w in ((1.95, 0.92), (7.9, 0.87), (13.05, 1.24), (17.0, 1.02), (23.6, 1.07))]
    courses(m, f, 0, 27.28, [0.3, 0.28, 0.27], 0.38, ARQ_STONE, holes=ways)
    for c in PAIRS:
        rail_window(m, c, 0.38, 3.45, SLATE)
    for c in (17.4, 23.8):
        rail_window(m, c, 0.42, 3.45, (88, 56, 42))
    c, low = 13.05, f.street(13.05)
    hole, ring = arch(c, 0.86, low + 2.25, 0.86, low - 0.3), arch(c, 1.32, low + 2.25, 1.38, low + 2.25)
    with paint(m, smooth=(112, 98, 92)):
        m.slab("smooth", ring.union(box(c - 1.22, low - 0.3, c + 1.22, low + 2.25)).difference(hole), -0.045, 0.3, back=False)
    with paint(m, smooth=(150, 130, 122)):  # arch of eleven stones on moulded imposts
        for k in range(11):
            a, b = np.pi * k / 11 + 0.012, np.pi * (k + 1) / 11 - 0.012
            m.slab("smooth", ring.difference(hole).intersection(Polygon([(c, low + 2.25), (c + 3 * np.cos(a), low + 2.25 + 3 * np.sin(a)), (c + 3 * np.cos(b), low + 2.25 + 3 * np.sin(b))])), -0.07, 0.2, back=False)
        for sign in (-1, 1):
            m.box("smooth", *sorted((c + sign * 0.86, c + sign * 1.22)), low - 0.3, low + 2.1, -0.05, 0.2, "k")
            m.box("smooth", *sorted((c + sign * 0.8, c + sign * 1.36)), low + 2.08, low + 2.25, -0.13, 0.2, "k")
    for t, w, u0, u1 in ((1.95, 0.675, 0, 2.25), (7.9, 0.625, 0, 2.25), (17.0, 0.775, 0.1, 2.55), (28.55, 1.2, 0, 5.35)):
        foot = max(f.street(t - w), f.street(t + w))
        recess(m, box(t - w, foot + u0, t + w, foot + u1))
    recess(m, hole)
    with paint(m, wood=(66, 88, 132), metal=IRON):  # open leaves, and iron rays in the fanlight
        for sign in (-1, 1):
            m.box("wood", *sorted((c + sign * 0.86, c + sign * 0.78)), low, low + 2.12, -0.02, 0.45)
        m.box("wood", c - 0.86, c + 0.86, low + 2.1, low + 2.2, 0.1, 0.18)
        for a in np.linspace(0, np.pi, 15)[1:-1]:
            p, q, w = np.array([0.1 * np.cos(a), 0.1 * np.sin(a)]), np.array([0.84 * np.cos(a), 0.84 * np.sin(a)]), np.array([-np.sin(a), np.cos(a)]) * 0.012
            m.slab("metal", Polygon([(c + v[0], low + 2.2 + v[1]) for v in (p - w, q - w, q + w, p + w)]), 0.12, 0.14, back=False)
    t0, t1, low = 27.35, 29.75, f.street(28.5)  # the tall iron gate beside the monastery's wall
    iron_rail(m, t0, t1, low + 0.05, low + 5.3, 0.1, 0.17)
    with paint(m, metal=IRON):
        for u in np.arange(low + 0.6, low + 5.2, 0.55):
            m.box("metal", t0, t1, u - 0.012, u + 0.012, 0.085, 0.11)
        m.box("metal", t0, t1, low + 2.45, low + 2.6, 0.07, 0.13)
        for t in np.linspace(t0 + 0.3, t1 - 0.3, 5):  # scrolls
            for u in np.arange(low + 0.9, low + 5.1, 1.1):
                hoop = Polygon([(t + 0.16 * np.cos(a), u + 0.16 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]])
                m.slab("metal", hoop.difference(hoop.buffer(-0.022)), 0.08, 0.1, back=False)


_opening = {"tone": (128, 112, 104), "wide": 0.22}
AREQUIPA_250 = {
    "name": "Calle Arequipa 250",
    "eaves": eaves((226, 220, 204), pitch=0.2),
    "photos": ["Calle Arequipa Nº 250, Núcleo Histórico (fachada).jpg", "Calle Arequipa Nº 250, Núcleo Histórico (detalle 1).jpg", "Calle Arequipa Nº 250, Núcleo Histórico (detalle 4).jpg", "Calle Arequipa Nº 250, Núcleo Histórico (detalle 5).jpg", "Calle Arequipa (Cusco).jpg"],
    "line": AREQUIPA_SOUTH,
    "eave": 6.15,
    "wall": (250, 225, 184),
    "joinery": SLATE,
    "base": "stone",
    "high": 0.85,
    "base_tone": (122, 104, 96),
    "openings": [
        ("open", 1.95, 1.35, 0, 2.25, BROWN, _opening),
        ("open", 7.9, 1.25, 0, 2.25, BROWN, _opening),
        ("open", 17.0, 1.55, 0.1, 2.55, BROWN, _opening),
        ("gate", 23.6, 1.65, 0, 2.4, (40, 34, 32), _opening),
        ("open", 28.55, 2.4, 0, 5.35, BROWN, {"frame": "wood", "tone": (150, 134, 110), "wide": 0.06}),
        *(("window", c, 0.76, 3.45, 5.6, SLATE, {"panes": (1, 2)}) for c in PAIRS),
        ("grille", 13.3, 1.0, 4.4, 5.6, SLATE, {"panes": (2, 3)}),
        *(("window", c, 0.86, 3.45, 5.6, (88, 56, 42), {"panes": (2, 4)}) for c in (17.4, 23.8)),
    ],
    "bands": [(29.85, 31.3, 0, 5.9, 0.09, "stone", (136, 118, 108))],
    "cuts": [arch(13.05, 1.0, 2.13, 1.02, -1)],
    "draw": _arequipa,
    "flat": [(11.73, 14.37, -0.5, 1.9, (138, 120, 110), 0.1), (12.0, 14.1, 1.9, 3.0, (138, 120, 110), 0.1), (12.19, 13.91, -0.5, 2.5, (34, 30, 30), 0.13)],
}


def _crest(m, f):
    """Doorway 251: plain stone frame, moulded cornice, and a carved crest of scrolls running up between the windows."""
    c, half, low = 5.9, 0.68, f.street(5.9)
    head, tone = low + 2.8, (158, 124, 84)
    with paint(m, smooth=tone):
        hole = box(c - half, low - 0.3, c + half, head)
        m.slab("smooth", box(c - 1.32, low - 0.3, c + 1.32, head + 0.42).difference(hole), -0.12, 0.25, back=False)
        for sign in (-1, 1):
            m.box("smooth", *sorted((c + sign * 0.95, c + sign * 1.36)), low - 0.3, head + 0.42, -0.18, 0.0, "k")
        top = head + 0.42
        for u, w, out in ((top, 1.42, 0.24), (top + 0.1, 1.5, 0.34), (top + 0.2, 1.6, 0.42)):
            m.box("smooth", c - w, c + w, u, u + 0.1, -out, 0.0, "k")
        top += 0.3
        crest = Polygon([(c - 1.15, top), (c + 1.15, top), (c + 1.0, top + 0.5), (c + 0.72, top + 0.75), (c + 0.78, top + 1.3), (c + 0.45, top + 1.55), (c + 0.4, top + 2.15), (c - 0.4, top + 2.15), (c - 0.45, top + 1.55), (c - 0.78, top + 1.3), (c - 0.72, top + 0.75), (c - 1.0, top + 0.5)])
        m.slab("smooth", crest, -0.1, 0.0, back=False)
        shield = Polygon([(c - 0.3, top + 0.95), (c, top + 0.72), (c + 0.3, top + 0.95), (c + 0.3, top + 1.75), (c - 0.3, top + 1.75)])
        m.slab("smooth", shield, -0.2, -0.1, back=False)
        m.box("smooth", c - 0.03, c + 0.03, top + 0.8, top + 1.72, -0.23, -0.2, "k")
        m.box("smooth", c - 0.28, c + 0.28, top + 1.3, top + 1.36, -0.23, -0.2, "k")
        for sign in (-1, 1):
            for t, u, r in ((0.78, 0.3, 0.24), (0.32, 0.36, 0.2), (0.55, 1.05, 0.17), (0.2, 1.98, 0.13), (0.42, 0.72, 0.1), (0.6, 1.34, 0.1)):
                disc = Polygon([(c + sign * t + r * np.cos(a), top + u + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 13)[:-1]])
                m.slab("smooth", disc.difference(disc.buffer(-r * 0.35)), -0.18, -0.1, back=False)
                m.slab("smooth", disc.buffer(-r * 0.62), -0.17, -0.1, back=False)
    recess(m, hole.intersection(box(-9, low, 99, 9)), jamb=(136, 106, 72))
    cage(m, 2.8, 4.1, 3.55, 6.0, 0.35)
    cage(m, 8.5, 9.75, 3.75, 6.05, 0.35)
    balconet(m, 12.1, 13.7, 3.75, 0.95, BROWN, 0.65, panels=2, base=0.15)


AREQUIPA_251 = {
    "name": "Calle Arequipa 251",
    "eaves": eaves((196, 172, 138), (92, 60, 44), gap=0.7),
    "photos": ["Calle Arequipa (Cusco).jpg"],
    "line": part(AREQUIPA_NORTH, 13.5, 29.2),
    "eave": 6.6,
    "wall": (242, 216, 166),
    "joinery": BROWN,
    "base": "rubble",
    "high": 0.85,
    "base_tone": (116, 100, 86),
    "openings": [
        ("window", 3.45, 1.1, 3.6, 5.9, BROWN, {"panes": (2, 4)}),
        ("window", 9.1, 1.05, 3.8, 5.95, BROWN, {"panes": (2, 4)}),
        ("window", 12.75, 0.85, 3.8, 5.95, BROWN, {"panes": (2, 4)}),
        ("shutter", 8.75, 0.6, 0.75, 2.6, (150, 132, 98), {"from": "street"}),
        ("door", 12.75, 0.85, 0.6, 2.7, (140, 122, 90), {"frame": None}),
    ],
    "cuts": [box(5.22, -1, 6.58, 2.85)],
    "draw": _crest,
    "flat": [(4.55, 7.25, -0.5, 3.6, (158, 124, 84), 0.1), (5.22, 6.58, -0.5, 2.85, (30, 26, 24), 0.13), (4.9, 6.9, 3.6, 4.6, (158, 124, 84), 0.12), (5.35, 6.45, 4.6, 5.6, (158, 124, 84), 0.12), (2.8, 4.1, 3.45, 3.6, (238, 216, 160), 0.35), (12.1, 13.7, 3.6, 4.7, BROWN, 0.65)],
}

# Really the white house further down is built against this end: what the map leaves open is only a party wall.
AREQUIPA_251_ENDS = [
    {"name": f"Calle Arequipa 251, party wall {k}", "photos": ["Interesting part of the city center of Cusco 21.jpg"], "line": line, "eaves": AREQUIPA_251["eaves"], "wall": AREQUIPA_251["wall"], "high": 0}
    for k, line in enumerate((((219.5, -222.0), (224.1, -219.6)), ((224.1, -219.6), (221.4, -214.4))), 1)
]

# The two houses at the lower end. On the left a blank wall over Inca stones that step up towards number 250.
BLANK = ((225.4, -239.9), (218.4, -227.7))
ARQ_STONE = mixed((116, 100, 90), (104, 92, 86), (124, 106, 94), (92, 84, 82))


def _blank(m, f):
    for t0, t1, count in ((0, 3.4, 7), (3.4, 8.2, 8), (8.2, 14.07, 9)):
        courses(m, f, t0, t1, [0.27] * count, 0.36, ARQ_STONE, seed=count)


AREQUIPA_BLANK = {
    "name": "Calle Arequipa, blank wall below number 250",
    "photos": ["Interesting part of the city center of Cusco 20.jpg", "Calle Arequipa Nº 250 (Perfil 02) - Núcleo Histórico.jpg"],
    "line": BLANK,
    "eave": 6.6,
    "datum": before(AREQUIPA_SOUTH, 15.6),
    "eaves": eaves((226, 220, 204), pitch=0.2),
    "wall": (246, 230, 190),
    "base": "inca",
    "high": 1.85,
    "base_tone": (104, 92, 86),
    "draw": _blank,
}

# On the right a white house with three doorways between remains of Inca masonry. In the photographs it stands in line with
# number 251; the map has its wall seven metres further back. Doorways along it are good to about two metres.
DOORWAYS = ((4.4, 1.25, 0.22, 2.75), (10.3, 1.15, 0.15, 2.6), (14.3, 1.75, 0.28, 3.0))


def _doorways(m, f):
    holes = [box(t - w / 2, f.street(t) - 0.4, t + w / 2, f.street(t) + u) for t, w, _, u in DOORWAYS]
    frames = [unary_union([box(t - w / 2 - 0.36, f.street(t) - 0.4, t + w / 2 + 0.36, f.street(t) + u + 0.5)]) for t, w, _, u in DOORWAYS]
    for t0, t1, count in ((2.6, 3.6, 4), (5.2, 6.1, 10), (6.1, 9.4, 7), (11.2, 12.4, 5), (12.4, 13.1, 9), (15.5, 16.5, 11), (16.5, 17.55, 4)):
        courses(m, f, t0, t1, [0.3] * count, 0.34, ARQ_STONE, holes=frames, relief=0.025, seed=int(t0 * 10))
    for (t, w, sill, u), hole, frame, tone, wood in zip(DOORWAYS, holes, frames, ((98, 78, 72), (96, 82, 76), (118, 116, 116)), ((156, 98, 46), (70, 46, 34), (150, 100, 52))):
        low = f.street(t)
        with paint(m, smooth=tone):
            m.slab("smooth", frame.difference(hole), -0.1, 0.3, back=False)
            m.box("smooth", t - w / 2 - 0.36, t + w / 2 + 0.36, low + u, low + u + 0.5, -0.13, 0.0, "k")
            m.box("smooth", t - w / 2, t + w / 2, low - 0.4, low + sill, -0.14, 0.4, "k")
        leaves(m, box(t - w / 2, low + sill, t + w / 2, low + u), t, w / 2, low + sill, low + u, wood, 0.24, studs=False)
        with paint(m, wood=wood):
            for a in (-0.25, 0.25):
                for k in range(3):
                    m.box("wood", t + a * w - w * 0.17, t + a * w + w * 0.17, low + sill + 0.15 + k * 0.82, low + sill + 0.8 + k * 0.82, 0.21, 0.24, "k")
    with paint(m, plaster=(238, 236, 230)):  # ends of beams over the wide doorway
        for t in (13.5, 14.4, 15.3, 16.2):
            m.box("plaster", t - 0.07, t + 0.07, f.street(14.3) + 3.95, f.street(14.3) + 4.1, -0.42, 0.0, "k")


AREQUIPA_DOORWAYS = {
    "name": "Calle Arequipa, white house with Inca doorways",
    "photos": ["Interesting part of the city center of Cusco 20.jpg", "Interesting part of the city center of Cusco 21.jpg"],
    "line": ((224.6, -215.9), (233.4, -231.2)),
    "eave": 6.9,
    "eaves": eaves((240, 238, 232), (228, 224, 214), 0.9, 0.6),
    "wall": (240, 240, 238),
    "joinery": BROWN,
    "high": 0,
    "openings": [("window", t, 0.85, 3.95, 5.9, BROWN, {"panes": (2, 4)}) for t in (5.6, 8.9, 12.3)],
    "cuts": [box(t - w / 2 - 0.05, -1.2, t + w / 2 + 0.05, u + 0.2) for t, w, _, u in DOORWAYS],
    "draw": _doorways,
    "flat": [
        *((t - w / 2 - 0.36, t + w / 2 + 0.36, -0.4, u + 0.5, (104, 90, 84), 0.12) for t, w, _, u in DOORWAYS), *((t - w / 2, t + w / 2, 0.1, u, (120, 78, 44), 0.15) for t, w, _, u in DOORWAYS),
        (5.2, 9.4, -0.4, 2.1, (108, 95, 88), 0.08), (11.2, 13.1, -0.4, 1.9, (108, 95, 88), 0.08), (15.5, 17.6, -0.4, 1.9, (108, 95, 88), 0.08),
    ],
}

# ------------------------------------------------------------------------------------------------ Calle Loreto

INCA_ROWS = (0.5, 0.46, 0.44, 0.42, 0.4, 0.38, 0.36, 0.34, 0.32, 0.31, 0.3, 0.29, 0.28)
REDDISH = calm([(134, 112, 102), (124, 107, 100), (110, 101, 100), (142, 117, 104), (120, 103, 95)])
SOOT = np.array([(58, 56, 62), (68, 64, 68), (52, 51, 58)], float)


def loreto_stone(random, u):
    """Reddish andesite, blackened up to a man's height."""
    k = np.arange(len(u)) * 7 + random.integers(0, 99, len(u))
    dark = np.clip(1.6 - u / 1.5 + random.normal(0, 0.14, len(u)), 0, 1)[:, None]
    return (SOOT[k % 3] * dark + REDDISH[k % 5] * (1 - dark)) * random.normal(1, 0.045, (len(u), 1))


def _hostel(m, f):
    c, low = 4.9, f.street(4.9)
    portal(m, c, 0.78, low + 2.4, low, arched=False, order="pilaster", reach=0.3, tone=(116, 98, 86), pediment=None, width=0.6)
    leaves(m, box(c - 0.78, low - 0.3, c + 0.78, low + 2.4), c, 0.78, low - 0.12, low + 2.4, (24, 40, 126), 0.18)
    c, low = BLOCKED, f.street(BLOCKED)
    hole = Polygon([(c - 0.6, low + 0.45), (c + 0.6, low + 0.45), (c + 0.5, low + 2.95), (c - 0.5, low + 2.95)])
    with paint(m, rubble=(112, 100, 92), smooth=(112, 98, 90)):  # a doorway of the Incas, walled up with rubble
        m.slab("rubble", hole, 0.3, 0.32, back=False)
        m.slab("smooth", hole.buffer(0.02, join_style="mitre").difference(hole), -0.09, 0.32, back=False)
        m.box("smooth", c - 0.85, c + 0.85, low + 2.96, low + 3.32, -0.1, 0.0, "k")
    beam = box(c - 0.85, low + 2.96, c + 0.85, low + 3.32)
    courses(m, f, 0, f.length, [0.36, 0.34, 0.33, 0.32, 0.31, 0.3, 0.29, 0.28, 0.27, 0.27, 0.27, 0.16], 0.36, mixed((124, 106, 94), (116, 100, 92), (132, 112, 98), (106, 95, 90)), holes=[box(3.5, -3, 6.3, 2.95), hole, beam], relief=0.07, swell=0.45)


BLOCKED = 12.0
HOSTEL = {
    "name": "Calle Loreto, first house on the left",
    "photos": ["Strato Loreto (Kusko) 03.jpg", "Calle Loreto, Cusco.jpg", "Calle Loreto 2009.jpg", "Loreto out (25045195508).jpg", "Calle loreto, Cusco 01.jpg", "Muro lítico calle loreto, Cusco 01.jpg"],
    "line": ((87.3, -110.8), (95.5, -122.7)),
    "eave": 6.05,
    "eaves": eaves(WHITE, (74, 54, 46)),
    "wall": (238, 230, 208),
    "joinery": DARKWOOD,
    "base": "inca",
    "high": 3.45,
    "base_tone": (112, 97, 89),
    "openings": [
        ("window", 1.9, 0.6, 4.65, 5.5, DARKWOOD, {"panes": (2, 2)}),
        ("window", 3.8, 0.7, 4.75, 5.5, DARKWOOD, {"panes": (2, 2)}),
        *(("window", t, 0.95, 4.35, 5.5, DARKWOOD, {"panes": (3, 3)}) for t in (6.5, 8.9, 10.85, 12.95)),
    ],
    "cuts": [box(4.12, -1.5, 5.68, 2.5), box(BLOCKED - 0.61, 0.1, BLOCKED + 0.61, 2.85)],
    "draw": _hostel,
    "flat": [(3.4, 6.4, -0.8, 2.9, (134, 104, 88), 0.15), (4.12, 5.68, -0.8, 2.45, (24, 40, 126), 0.18), (BLOCKED - 0.55, BLOCKED + 0.55, 0.2, 2.7, (140, 118, 102), 0.1)],
}

# The house goes on for ten metres in the photographs, and number 125 follows; both were missing on the map (data/houses.json).
HOSTEL_REST = {
    **{k: HOSTEL[k] for k in ("photos", "eave", "eaves", "wall", "joinery", "base", "high", "base_tone")},
    "name": "Calle Loreto, rest of the first house", "line": ((95.5, -122.7), (101.0, -131.0)), "datum": before(HOSTEL["line"], 7.2),
    "openings": [
        *(("window", t, 0.95, 4.35, 5.5, DARKWOOD, {"panes": (3, 3)}) for t in (1.4, 3.9, 6.4)),
        ("door", 8.3, 1.1, 0.1, 2.75, (34, 62, 58), {"frame": None}),
    ],
}


def _loreto_125(m, f):
    """White wall on low Inca stones; the door stands between tall jambs that lean towards each other."""
    c, low = 13.1, f.street(13.1)
    way = Polygon([(c - 0.67, low - 0.2), (c + 0.67, low - 0.2), (c + 0.6, low + 3.12), (c - 0.6, low + 3.12)])
    jambs = Polygon([(c - 1.0, low - 0.4), (c + 1.0, low - 0.4), (c + 0.88, low + 3.2), (c - 0.88, low + 3.2)])
    courses(m, f, 0, f.length, [0.42, 0.36, 0.34, 0.24], 0.42, mixed((132, 118, 110), (122, 108, 100), (142, 124, 114)), holes=[jambs], relief=0.04, swell=0.35)
    with paint(m, stone=(158, 132, 118), smooth=(52, 54, 58)):
        m.slab("stone", jambs.difference(way), -0.1, 0.24, back=False)
        m.box("smooth", c - 0.72, c + 0.72, low - 0.3, low + 0.12, -0.16, 0.3, "k")
    with paint(m, wood=(28, 44, 56)):
        m.slab("wood", way, 0.2, 0.24, back=False)
        for s in (-1, 1):
            for u0, u1 in ((0.22, 0.98), (1.08, 1.72), (1.82, 2.2)):
                m.box("wood", c + s * 0.32 - 0.25, c + s * 0.32 + 0.25, low + u0, low + u1, 0.165, 0.2, "k")
    with paint(m, wood=(150, 112, 62)):
        for s in (-1, 1):
            for u0, u1 in ((0.36, 0.84), (1.2, 1.6), (1.93, 2.09)):
                m.box("wood", c + s * 0.32 - 0.13, c + s * 0.32 + 0.13, low + u0, low + u1, 0.145, 0.165, "k")
    with paint(m, wood=(206, 158, 108)):
        m.box("wood", c - 0.61, c + 0.61, low + 2.36, low + 3.1, 0.12, 0.2, "k")
    with paint(m, wood=(96, 92, 92)):  # the coat of arms above
        m.slab("wood", Polygon([(c - 0.3, low + 4.2), (c + 0.3, low + 4.2), (c + 0.3, low + 3.75), (c, low + 3.45), (c - 0.3, low + 3.75)]), -0.05, 0.0, back=False)


_barred = {"panes": (2, 3), "frame": None}
LORETO_125 = {
    "name": "Calle Loreto 125",
    "photos": [f"Calle Loreto N° 125 ({k}), núcleo histórico.jpg" for k in ("fachada", "detalle 01", "detalle 02", "detalle 03")],
    "line": ((101.0, -131.0), (115.0, -152.2)),
    "datum": before(((101.0, -131.0), (115.0, -152.2)), 2.6),
    "eave": 5.6,
    "eaves": eaves(WHITE, None),
    "wall": (240, 240, 236),
    "joinery": (48, 44, 42),
    "high": 0,
    "openings": [
        *(("grille", t, 0.95, 1.8, 2.9, (48, 44, 42), _barred) for t in (2.6, 6.75, 9.9, 14.95, 17.8, 23.6)),
        *(("window", t, 0.8, 3.95, 4.85, (60, 44, 36), {"panes": (2, 2), "frame": None}) for t in (2.7, 6.6, 9.8, 15.6, 17.9, 20.7, 23.5)),
    ],
    "cuts": [box(12.4, -3, 13.8, 2.8)],
    "draw": _loreto_125,
    "flat": [(0, 25.4, -1.0, 1.0, (126, 112, 104), 0.08), (12.1, 14.1, -1.0, 2.55, (158, 132, 118), 0.1), (12.45, 13.75, -0.9, 1.7, (28, 44, 56), 0.12)],
}

# The south-west side: Inca stones, a strip of yellow plaster, and tiles just above. The roofs step down with the street;
# each mapped wall can only have one level.
LOW_STONE = mixed((130, 100, 84), (120, 94, 82), (140, 108, 88), (108, 92, 88), (126, 100, 90))
LOW_1, LOW_2, LOW_3, LOW_4 = ((120.8, -177.1), (109.6, -158.8)), ((132.0, -195.4), (120.8, -177.1)), ((145.2, -217.1), (132.0, -195.4)), ((158.5, -238.7), (145.2, -217.1))
LANE_GATE, LANE_DOOR = 2.1, 14.0  # the first from a photograph square on, the second only from down the lane


def _low(m, f):
    courses(m, f, 0, f.length, [0.27, 0.26, 0.26, 0.25, 0.25, 0.25, 0.25, 0.24, 0.24, 0.24, 0.24], 0.3, LOW_STONE, seed=int(f.length * 100))


def _lane_opening(m, f, c, half):
    """A way in whose stones climb in steps to the eave, with one long lintel. Returns the level of the street."""
    low = f.street(c)
    beam = box(c - half - 0.3, low + 2.48, c + half + 0.3, low + 3.02)
    courses(m, f, 0, f.length, [0.27, 0.26, 0.26, 0.25, 0.25, 0.25, 0.25, 0.24, 0.24, 0.24, 0.24], 0.3, LOW_STONE, holes=[box(c - half, low - 0.5, c + half, low + 2.5), beam], seed=int(f.length * 90))
    for k, (a, b) in enumerate(((0.95, 0.9), (0.8, 0.85))):
        courses(m, f, c - half - a, c + half + b, [0.25], 0.36, LOW_STONE, start=2.75 + k * 0.25, holes=[beam], seed=k)
    with paint(m, smooth=(128, 96, 80)):
        m.slab("smooth", beam, -0.1, 0.0, back=False)
        m.box("smooth", c - half, c + half, low + 2.46, low + 2.48, -0.1, 0.5, "k")
        for a, b in ((c - half - 0.02, c - half), (c + half, c + half + 0.02)):
            m.box("smooth", a, b, low, low + 2.5, -0.09, 0.5, "k")
        for a, b in zip(np.arange(-half, half, 0.12), np.arange(-half, half, 0.12) + 0.12):  # the snake on the lintel
            u, v = (low + 2.76 + 0.035 * np.sin(q * 11) for q in (a, b))
            m.slab("smooth", Polygon([(c + a, u), (c + b, v), (c + b, v + 0.03), (c + a, u + 0.03)]), -0.115, -0.1, back=False)
    with paint(m, smooth=(112, 98, 90)):
        m.box("smooth", c - half - 0.05, c + half + 0.05, low - 0.4, low + 0.32, -0.16, 0.5, "k")
    return low


def _lane_gate(m, f):
    c, half = LANE_GATE, 0.75
    low = _lane_opening(m, f, c, half)
    for colour, u0, u1 in (((92, 108, 62), 0.3, 1.15), ((206, 212, 216), 1.15, 2.5)):  # the garden behind
        with paint(m, plaster=colour):
            m.quad("plaster", [[c - half, low + u0, 0.5], [c + half, low + u0, 0.5], [c + half, low + u1, 0.5], [c - half, low + u1, 0.5]], [0, 0, -1], [[0, 0], [1, 0], [1, 1], [0, 1]])
    iron_rail(m, c - half, c + half, low + 0.36, low + 2.44, 0.12, 0.11, (24, 24, 26))
    with paint(m, metal=(24, 24, 26)):
        for t in (c - half + 0.02, c, c + half - 0.02):
            m.box("metal", t - 0.03, t + 0.03, low + 0.34, low + 2.47, 0.09, 0.15, "k")
        for u in (0.55, 1.45, 2.34):
            m.box("metal", c - half, c + half, low + u - 0.022, low + u + 0.022, 0.095, 0.14, "k")
        m.box("metal", c - 0.2, c + 0.2, low + 1.05, low + 1.2, 0.08, 0.14, "k")
        for sign in (-1, 1):
            for u in (0.55, 2.34):  # braces from the hinges to the middle
                a, b = np.array([c + sign * (half - 0.02), low + 1.45]), np.array([c + sign * 0.03, low + u])
                w = np.array([a[1] - b[1], b[0] - a[0]]) / np.hypot(*(a - b)) * 0.02
                m.slab("metal", Polygon([a - w, b - w, b + w, a + w]).buffer(0), 0.1, 0.14, back=False)


def _lane_door(m, f):
    c, half = LANE_DOOR, 0.55
    low = _lane_opening(m, f, c, half)
    leaves(m, box(c - half, low + 0.32, c + half, low + 2.5), c, half, low + 0.32, low + 2.5, (58, 52, 50), 0.3, studs=False)


def _low_wall(k, line, lift, zero, draw=_low, way=None):
    foot = {} if way is None else {"cuts": [box(way[0] - way[1] - 0.02, -2, way[0] + way[1] + 0.02, way[2])]}
    return {
        "name": f"Calle Loreto, low wall {k}",
        "photos": ["Calle Loreto 04.jpg", "Altstadt Cusco Peru 73.jpg", "Calle Loreto 03.jpg", "Strato Loreto (Kusko) 01.jpg", "Strato Loreto (Kusko) 02.jpg", "Cusco city and its detail parts 07.jpg", "Cusco city and its detail parts 06.jpg"],
        "line": line, "eave": lift, "datum": zero, "eaves": eaves((222, 208, 190), (96, 66, 52), 0.85, 0.95), "wall": (255, 228, 196), "base": "inca", "high": 2.79, "base_tone": (118, 95, 84),
        "draw": draw, **foot,
        **({} if way is None else {"flat": [(way[0] - way[1], way[0] + way[1], way[2] - 2.3, way[2], way[3], 0.1)]}),
    }


LOW_WALLS = [
    _low_wall(1, LOW_1, 4.3, before(LOW_1, 0)), _low_wall(2, LOW_2, 4.3, before(LOW_1, 0)),
    _low_wall(3, LOW_3, 4.1, before(LOW_4, 25.4), _lane_gate, (LANE_GATE, 0.75, 2.75, (96, 104, 84))), _low_wall(4, LOW_4, 4.1, before(LOW_4, 25.4), _lane_door, (LANE_DOOR, 0.55, 2.15, (58, 52, 50))),
]

# The Acllahuasi: fine courses that grow lower towards the top. Its plastered wall is highest and has windows near the
# plaza (seen in one photograph without a usable position: they may stand 15 m off), and is low and blank further down.
ACLLAHUASI = ((115.0, -152.2), (177.0, -250.3))
ACLLA_WINDOWS = (24.9, 29.4, 32.0, 35.6)
DOORWAY = 37.2  # on the second part


def _aclla(m, f, rows=INCA_ROWS, **more):
    courses(m, f, 0, f.length, rows, 0.4, loreto_stone, swell=0.34, seed=int(f.length * 10), **more)


def _aclla_upper(m, f):
    _aclla(m, f, INCA_ROWS[:-1])
    with paint(m, plaster=(246, 236, 196)):  # ends of beams in pairs
        for t in (2.5, 7.0, 11.5, 16.0, 20.5, 23.0, 27.2, 30.7, 33.8, 37.4):
            for a in (-0.35, 0.35):
                m.box("plaster", t + a - 0.09, t + a + 0.09, 6.55, 6.73, -0.28, 0.0, "k")


def _aclla_doorway(m, f):
    """The Inca doorway, narrower at the top, walled up in white behind."""
    c, low = DOORWAY, f.street(DOORWAY)
    hole = Polygon([(c - 0.72, low + 0.4), (c + 0.72, low + 0.4), (c + 0.58, low + 3.2), (c - 0.58, low + 3.2)])
    beam = box(c - 1.0, low + 3.2, c + 1.0, low + 3.62)
    _aclla(m, f, holes=[hole, beam])
    with paint(m, plaster=(222, 218, 208), smooth=(104, 92, 88)):
        m.slab("plaster", hole, 0.42, 0.44, back=False)
        m.slab("smooth", hole.buffer(0.02, join_style="mitre").difference(hole), -0.07, 0.44, back=False)
        for a, b in ((-0.73, -0.46), (0.52, 0.73)):  # the jambs step in once
            m.slab("smooth", hole.intersection(box(c + a, low, c + b, low + 3.2)), 0.24, 0.42, back=False)
    with paint(m, smooth=(138, 110, 96)):
        m.slab("smooth", beam, -0.085, 0.0, back=False)


def _inca_wall(name, t0, t1, eave, draw, look, **more):
    line = part(ACLLAHUASI, t0, t1)
    return {
        "name": f"Calle Loreto, wall of the Acllahuasi, {name}",
        "photos": ["Muro lítico calle loreto, Cusco.jpg", "Calle Loreto 03.jpg", "Calle Loreto Cusco.jpg", "Strato Loreto (Kusko) 01.jpg", "Strato Loreto (Kusko) 02.jpg", "Cusco city and its detail parts 07.jpg"],
        "line": line, "eave": eave, "eaves": look, "wall": (250, 238, 212), "base": "inca", "high": 4.8, "base_tone": (106, 92, 88), "draw": draw, **more,
    }


INCA_WALLS = [
    _inca_wall("upper part", 0, 38.23, 8.7, _aclla_upper, eaves((236, 226, 200), (150, 92, 52), 1.0, 0.5), high=4.5, openings=[("grille", t, 0.72, 5.35, 6.9, DARKWOOD, {"panes": (2, 4)}) for t in ACLLA_WINDOWS]),
    _inca_wall("middle", 38.23, 77.94, 8.3, _aclla_doorway, eaves((232, 220, 180), (214, 196, 150), 0.8, 0.5), cuts=[box(DOORWAY - 0.74, -1.2, DOORWAY + 0.74, 2.7)], flat=[(DOORWAY - 0.65, DOORWAY + 0.65, -0.3, 2.5, (200, 195, 186), 0.1)]),
    _inca_wall("lower part", 77.94, 116.05, 7.6, _aclla, eaves((232, 220, 180), (214, 196, 150), 0.8, 0.5)),
]

# Behind the Compañía: a rest of a ruined stone portal, a yellow house on a tall wall of squared stone, and the rubble
# flank of the church, which the church's own model leaves out. The lane is really only half as wide as on the map.
COMPANIA = ((102.7, -149.5), (93.2, -135.3))
SQUARED = mixed((124, 104, 94), (112, 96, 90), (132, 110, 98), (102, 92, 90), (118, 98, 86))
FLANK = 12.1


def _ruin(m, f):
    """What is left of the portal: a plinth, two piers with a niche between them, and broken stones above."""
    with paint(m, smooth=(148, 122, 110), stone=(136, 114, 104)):
        m.box("stone", 0, 2.4, f.street(1.2) - 0.4, 1.95, -0.4, 0.0, "k")
        m.box("smooth", -0.05, 2.45, 1.95, 2.1, -0.45, 0.0, "k")
        for t0, t1 in ((0.05, 0.6), (1.75, 2.35)):
            m.box("smooth", t0, t1, 2.1, 5.2, -0.36, 0.0, "k")
            m.box("smooth", t0 - 0.08, t1 + 0.08, 5.2, 5.5, -0.46, 0.0, "k")
        niche = arch(1.17, 0.42, 5.2, 0.42, 3.2)
        m.slab("smooth", box(0.6, 2.1, 1.75, 6.3).difference(niche), -0.2, 0.0, back=False)
        m.slab("stone", Polygon([(0.1, 5.5), (2.35, 5.5), (2.35, 7.7), (1.9, 7.95), (1.5, 7.6), (1.1, 7.75), (0.8, 7.0), (0.3, 6.9)]).difference(niche), -0.3, 0.5)
        m.box("smooth", 0.0, 1.0, 6.4, 6.62, -0.6, 0.0)


def _ledge(m, f, up, thick, reach):
    """A course of flat grey stones that follows the street."""
    with paint(m, smooth=(108, 104, 104)):
        a, b = f.street(0) + up, f.street(f.length) + up
        m.slab("smooth", Polygon([(0, a), (f.length, b), (f.length, b + thick), (0, a + thick)]), -reach, 0.0, back=False)


def _yellow(m, f):
    slot = box(4.98, 2.6, 5.82, 4.25)
    frame = slot.buffer(0.2, join_style="mitre")
    courses(m, f, 0, f.length, [0.26] * 7, 0.34, SQUARED)
    courses(m, f, 0, f.length, [0.25] * 11, 0.33, SQUARED, start=2.0, holes=[frame], seed=2)
    _ledge(m, f, 1.84, 0.18, 0.16)
    with paint(m, smooth=(108, 104, 104)):
        m.slab("smooth", frame.difference(slot), -0.08, 0.1, back=False)
        m.box("smooth", 4.7, 6.1, 2.3, 2.42, -0.18, 0.0, "k")
    _ledge(m, f, 4.7, 0.2, 0.1)
    with paint(m, smooth=(126, 108, 98)):
        for t in (1.0, 3.9, 7.3):  # spouts
            m.slab("smooth", box(t - 0.12, 4.86, t + 0.12, 5.06), -0.5, 0.0)
    for t in UPPER:
        iron_rail(m, t - 0.6, t + 0.6, 4.96, 6.36, -0.14, 0.15, (58, 48, 46))


def _flank(m, f):
    """The church's side wall, higher than the mapped house and closed at both ends."""
    courses(m, f, 0, f.length, [0.3] * 7 + [0.25] * 38, 0.36, FLANK_STONE, seed=int(f.length * 10))
    _ledge(m, f, 1.95, 0.2, 0.2)
    with paint(m, rubble=(118, 98, 88), smooth=(104, 96, 96)):
        for t, way in ((0, -1), (f.length, 1)):
            side = [[t, 5.5, -0.06], [t, 5.5, 5], [t, FLANK, 5], [t, FLANK, -0.06]][::-way]
            m.quad("rubble", side, [way, 0, 0], [[d, u] for _, u, d in side])
        m.box("smooth", 0, f.length, FLANK - 0.5, FLANK, -0.25, 5.0)


FLANK_STONE = mixed((118, 96, 86), (106, 92, 86), (128, 104, 90), (112, 90, 80), (100, 90, 88), spread=0.08)
UPPER = (2.3, 5.3, 8.9)
_compania_look = {"photos": ["Calle loreto, Cusco.jpg", "Calle loreto, Cusco 01.jpg", "Strato Loreto (Kusko) 03.jpg"], "datum": before(COMPANIA, 7.6), "eave": 6.45}
_flank_look = {**_compania_look, "wall": (118, 98, 88), "base": "rubble", "high": 1.8, "base_tone": (112, 94, 86), "eaves": None}
RUIN = {
    **_compania_look,
    "name": "Calle Loreto, ruined portal behind the Compañía",
    "line": part(COMPANIA, 0, 2.4),
    "eaves": None,
    "wall": (124, 106, 98),
    "high": 0,
    "draw": _ruin,
    "flat": [(0, 2.4, -0.5, 2.1, (136, 114, 104), 0.42), (0.1, 2.35, 2.1, 7.4, (144, 120, 108), 0.34)],
}
YELLOW_HOUSE = {
    **_compania_look,
    "name": "Calle Loreto, yellow house behind the Compañía",
    "line": part(COMPANIA, 2.4, 12.8),
    "eaves": eaves(WHITE, reach=0.9, pitch=0.2),
    "wall": (255, 228, 194),
    "joinery": DARKWOOD,
    "base": "stone",
    "high": 4.7,
    "base_tone": (116, 100, 92),
    "openings": [*(("window", t, 1.05, 5.0, 6.3, DARKWOOD, {"panes": (2, 3)}) for t in UPPER), ("grille", 5.4, 0.84, 2.6, 4.25, (40, 62, 92), {"panes": (2, 4)})],
    "draw": _yellow,
}
CHURCH_FLANK = [
    {**_flank_look, "name": f"Calle Loreto, flank of the Compañía {k}", "line": line, "draw": _flank, "flat": [(0, length, -1.0, FLANK, (114, 96, 87), 0.1)]}
    for k, line, length in ((1, part(COMPANIA, 12.8, 17.08), 4.28), (2, ((93.2, -135.3), (87.7, -127.5)), 9.54))
]
FLANK_RETURN = {**_flank_look, "name": "Calle Loreto, flank of the Compañía, return", "line": ((87.7, -127.5), (87.0, -128.0)), "high": 7}  # hides behind the church's own model

FRONTS = [
    CASA_CONCHA, CASA_ANDINA, WHITE_ANCHA, CREAM_ANCHA, BOX_ANCHA, ANGOSTA_WHITE, ANGOSTA_ARCHES, MUSEUM_CORNER, MUSEUM_HOUSE, ARCHED_HOUSE, EDUCATION, EDUCATION_SIDE,
    GATE, GATE_LEFT, GATE_RIGHT, CHURCH, CHURCH_REST, AREQUIPA_250, AREQUIPA_251, *AREQUIPA_251_ENDS, AREQUIPA_BLANK, AREQUIPA_DOORWAYS, HOSTEL, HOSTEL_REST, LORETO_125, *INCA_WALLS, *LOW_WALLS, RUIN, YELLOW_HOUSE, *CHURCH_FLANK, FLANK_RETURN,
]

# A way in through the masonry without a frame leaves a slit of two centimetres on either side: line it with the stone.
for _front in FRONTS:
    _lining = {"frame": "stone", "wide": 0.02, "tone": _front.get("base_tone", ANDESITE)}
    _front["openings"] = [(*o[:6], {**o[6], **_lining}) if o[0] in ("door", "gate", "shop", "open") and o[6].get("frame", 0) is None else o for o in _front.get("openings", ())]
