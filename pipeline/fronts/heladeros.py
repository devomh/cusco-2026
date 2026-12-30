"""Calle Heladeros, Calle Garcilaso, Plaza Regocijo (Kusipata), Plazoleta and Portal Espinar, Calle Mantas, and Espaderos.

Positions were measured: the camera of each photograph was found from mapped corners, then pixels were cast back onto
the mapped walls. Lengths along a wall are good to about 0.5 m, heights to about 0.5 m;
the houses at the corner of Portal Espinar and Calle Mantas are the least certain (about 0.8 m).

Fronts of one building share a `datum`, so arcades, storeys and eaves run level round its corners while the streets fall.
Some buildings are more than a wall with a roof on it: the hotel's upper floors stand back behind its arcades, some houses
are taller than their neighbour on the same outline, and houses with a passage underneath (the municipality, the corners
of Espaderos and of Calle Mantas) cannot take a front from city.py. Their draw functions build what is missing.
"""
from contextlib import contextmanager

import numpy as np
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

import arcade
from arcade import arch, balcony, door, fret, linear, shop_window
from survey import SECTORS

from .parts import iron_rail, leaves

BLUE = (38, 62, 128)
SAND = (176, 156, 118)
WHITE = (236, 234, 230)
CREAM = (232, 214, 164)
OLD = (150, 128, 110)  # brown andesite
PLAIN = {"plaster": (226, 220, 206), "wood": (170, 165, 160), "smooth": (138, 122, 111), "stone": (126, 112, 102), "rubble": (134, 120, 104), "metal": (235, 235, 235)}
EAVE, PITCH = 0.62, 0.42  # as in city.py
PALE_EAVE = {"boards": (226, 222, 212), "beams": (222, 218, 208), "reach": 0.9, "pitch": 0.2}  # whitewashed boards and rafters, nearly level


# ---------------------------------------------------------------- shared pieces


def paint(m, **colours):
    """From now on these materials have these colours."""
    m.tint = {**m.tint, **{k: linear(*c) / linear(*PLAIN[k]) for k, c in colours.items()}}


@contextmanager
def on(m, a, b, back=0.0):
    """Draw on another wall, from a to b (left to right), `back` metres behind it. Heights go on as before."""
    from ground import Local

    (a, b), before = np.array([a, b], float), (m.frame, m.tint)
    m.frame = Local(*a, np.arctan2(*(b - a)[::-1]))
    m.frame.origin = m.frame.at(0.0, back)
    yield float(np.hypot(*(b - a)))
    m.frame, m.tint = before


def edge(m, a, b, u, reach=EAVE, boards=(120, 84, 58), beams=(98, 66, 46), gap=0.62, over=(1, 1), pitch=PITCH):
    """The tiled eave of a roof whose wall ends at u, from a to b; over: goes past that end too."""
    import city

    frame, before, length = m.frame, m.tint, b - a
    m.frame = type(frame)(*frame.at(a, 0.0), np.arctan2(frame.along[1], frame.along[0]))
    p, q, low = -reach * over[0], length + reach * over[1], u - reach * pitch - 0.03
    paint(m, wood=boards)
    m.quad("wood", [[p, low, -reach], [q, low, -reach], [length, u - 0.03, 0], [0, u - 0.03, 0]], [0, -1, -0.4], [[p, 0], [q, 0], [q, 0.6], [p, 0.6]])
    for t in np.arange(0.2, length, gap):
        m.stamp(("rafter", beams, reach, pitch), lambda n: city.rafter(n, beams, reach, pitch), t, u)
    m.eave(p, q, length, u, reach, pitch)
    m.frame, m.tint = frame, before


def no_roof(m):
    """The roof that city.py is about to draw on this building is left out."""

    def add(material, *rest, **more):
        if material == "roof":
            del m.add
        else:
            type(m).add(m, material, *rest, **more)

    m.add = add


def hide(m, p, q):
    """A generated wall from p to q that was already drawn into this tile gives way to something better."""
    p, way = np.array(p, float), np.subtract(q, p, dtype=float)
    size = np.hypot(*way)
    way = way / size
    for part in m.parts.values():
        for v in part["v"]:
            s, d = (v[:, [0, 2]] - p) @ way, (v[:, [0, 2]] - p) @ [-way[1], way[0]]
            if s.min() > -0.8 and s.max() < size + 0.8 and d.min() > -0.8 and d.max() < 0.3:
                v[:] = v[0]


def no_partition(m, p, q):
    """City blocks are cut up into tiles, and the cut is closed by a wall. Where it stands across an arcade it is left out."""

    def add(material, *rest, **more):
        if material == "roof":  # the last thing drawn, so the wall is there by now
            del m.add
            hide(m, p, q)
        type(m).add(m, material, *rest, **more)

    m.add = add


def reach_of(f):
    """The part of the front that lies on the wall being drawn: f.street stands still beyond its ends."""
    t = np.arange(0, f.length, 0.25)
    street = np.array([f.street(s) for s in t])
    moves = np.nonzero(np.abs(np.diff(street)) > 1e-7)[0]
    return (0.0, f.length) if not len(moves) else (0.0 if moves[0] < 4 else float(t[moves[0]]), f.length if moves[-1] > len(t) - 6 else float(t[moves[-1] + 1]))


def cage(m, t, half, u0, u1, reach=0.2, colour=(44, 46, 52), bars=6, rows=8):
    """An iron grille standing out from the wall."""
    paint(m, metal=colour)
    for s in np.linspace(t - half, t + half, bars):
        m.box("metal", s - 0.012, s + 0.012, u0, u1, -reach, -reach + 0.024, "bu")
    for u in np.linspace(u0, u1, rows):
        m.box("metal", t - half, t + half, u - 0.012, u + 0.012, -reach, -reach + 0.024)
        for s in (t - half, t + half):
            m.box("metal", s - 0.012, s + 0.012, u - 0.012, u + 0.012, -reach, 0.0, "fk")


def lamp(m, t, u, d):
    """A lantern hanging at depth d."""
    m.box("metal", t - 0.01, t + 0.01, u + 0.4, u + 0.95, d - 0.01, d + 0.01)
    m.turned("lamp", t, d, [(0.07, u), (0.12, u + 0.3)], 6)
    m.turned("metal", t, d, [(0.15, u + 0.3), (0.03, u + 0.45)], 6)


def rail_and_floor(m, a, b, u, reach, ends=(True, True), high=0.95, posts=3.0, gap=0.13, scroll=False):
    """A long balcony without a roof: wooden floor on beams, iron rail."""
    m.box("wood", a, b, u - 0.14, u, -reach, 0.0, "k")
    m.box("wood", a - 0.03, b + 0.03, u - 0.2, u - 0.08, -reach - 0.04, -reach + 0.06)
    for t in np.arange(a + 0.25, b, 0.7):
        m.box("wood", t - 0.05, t + 0.05, u - 0.32, u - 0.14, -reach + 0.08, 0.0, "uk")
    iron_rail(m, a, b, u, u + high, -reach + 0.03, gap, (52, 62, 96) if scroll else (34, 44, 74))
    for t, wanted in ((a + 0.02, ends[0]), (b - 0.02, ends[1])):
        if wanted:
            m.box("metal", t - 0.015, t + 0.015, u + high - 0.03, u + high, -reach, 0.0, "k")
            for d in np.arange(-reach + 0.15, 0, 0.14):
                m.box("wood", t - 0.008, t + 0.008, u, u + high, d - 0.008, d + 0.008, "bu")
    for t in np.linspace(a + 0.04, b - 0.04, max(2, round((b - a) / posts) + 1)):
        m.box("wood", t - 0.035, t + 0.035, u, u + high + 0.18, -reach, -reach + 0.07, "b")
    if scroll:  # wrought spirals, as rings between the bars
        for t in np.arange(a + 0.35, b - 0.2, 0.56):
            ring = Point(t, u + high * 0.5).buffer(0.17, 2)
            m.slab("wood", ring.difference(ring.buffer(-0.03)), -reach + 0.01, -reach + 0.05, back=False)


def open_gallery(m, a, b, u, top, reach, bays, ends=(True, True), high=1.0, gap=0.12, beams=0.62):
    """A roofed balcony on square posts with slim bars, open at the sides. Heights: floor u, underside of the eave top."""
    m.box("wood", a, b, u - 0.12, u, -reach, 0.0, "k")
    m.box("wood", a - 0.05, b + 0.05, u - 0.2, u - 0.02, -reach - 0.05, -reach + 0.1)
    for t in np.arange(a + 0.2, b, beams):  # carved beam ends
        m.box("wood", t - 0.07, t + 0.07, u - 0.32, u - 0.12, -reach + 0.12, 0.0, "uk")
        m.box("wood", t - 0.07, t + 0.07, u - 0.46, u - 0.32, -reach * 0.55, 0.0, "uk")
    m.box("wood", a, b, top - 0.2, top, -reach, -reach + 0.14)
    m.box("wood", a - 0.05, b + 0.05, top - 0.07, top + 0.06, -reach - 0.07, -reach + 0.14)
    posts = np.linspace(a + 0.07, b - 0.07, bays + 1)
    if not ends[0]:
        posts = posts[1:]
    if not ends[1]:
        posts = posts[:-1]
    for t in posts:
        m.box("wood", t - 0.075, t + 0.075, u, u + high + 0.14, -reach - 0.01, -reach + 0.14, "b")
        m.box("wood", t - 0.055, t + 0.055, u + high + 0.14, top - 0.2, -reach + 0.01, -reach + 0.12, "bu")
    for low in (u + 0.1, u + high - 0.04):
        m.box("wood", a, b, low, low + 0.07, -reach + 0.03, -reach + 0.1)
    for t in np.arange(a + gap, b, gap):
        m.box("wood", t - 0.013, t + 0.013, u + 0.1, u + high, -reach + 0.05, -reach + 0.076, "bu")
    for t, wanted in ((a + 0.07, ends[0]), (b - 0.07, ends[1])):
        if wanted:
            m.box("wood", t - 0.05, t + 0.05, u + high - 0.04, u + high + 0.03, -reach + 0.1, 0.0, "fk")
            m.box("wood", t - 0.05, t + 0.05, top - 0.2, top, -reach + 0.1, 0.0, "fk")
            for d in np.arange(-reach + 0.2, -0.05, 0.13):
                m.box("wood", t - 0.013, t + 0.013, u, u + high, d - 0.013, d + 0.013, "bu")


def glazed(m, a, b, u, top, reach, panes, ends=(True, True), sill=1.15, frieze=0.0, wood="wood"):
    """An enclosed balcony: boards below, glass above, both ends closed where asked."""
    m.box(wood, a, b, u - 0.1, u + 0.06, -reach - 0.05, 0.0, "k")
    for t in np.arange(a + 0.2, b, 0.7):
        m.box(wood, t - 0.06, t + 0.06, u - 0.26, u - 0.1, -reach + 0.1, 0.0, "uk")
    m.box(wood, a, b, u, u + sill, -reach, -reach + 0.05)
    m.box(wood, a, b, u + sill, top, -reach + 0.05, -reach + 0.06, "lr") if panes == 0 else m.box("glass", a, b, u + sill, top, -reach + 0.05, -reach + 0.06)
    for low, high in ((u + sill - 0.05, u + sill + 0.05), (top - 0.14, top)):
        m.box(wood, a - 0.03, b + 0.03, low, high, -reach - 0.05, -reach + 0.08)
    width = (b - a) / panes
    for k in range(panes + 1):
        t = min(max(a + k * width, a + 0.05), b - 0.05)
        m.box(wood, t - 0.05, t + 0.05, u + sill, top, -reach - 0.01, -reach + 0.07, "bu")
        m.box(wood, t - 0.03, t + 0.03, u + 0.06, u + sill - 0.05, -reach - 0.025, -reach, "bu")
    if frieze:  # little turned bars above a second rail
        m.box(wood, a, b, top - frieze - 0.05, top - frieze, -reach - 0.01, -reach + 0.07)
        for t in np.arange(a + 0.12, b, 0.16):
            m.box(wood, t - 0.03, t + 0.03, top - frieze, top - 0.14, -reach, -reach + 0.05, "bu")
    for t, wanted in ((a, ends[0]), (b - 0.05, ends[1])):
        if wanted:
            m.box(wood, t, t + 0.05, u, u + sill, -reach, 0.0, "k")
            m.box("glass", t + 0.02, t + 0.03, u + sill, top, -reach, 0.0, "k")
            m.box(wood, t, t + 0.05, top - 0.14, top, -reach, 0.0, "k")
            m.box(wood, t, t + 0.05, u + sill, top, -reach * 0.55, -reach * 0.55 + 0.05, "bu")


def column(m, t, d, foot, top, r, material="smooth"):
    m.box(material, t - r * 1.5, t + r * 1.5, foot, foot + 0.14, d - r * 1.5, d + r * 1.5, "b")
    m.turned(material, t, d, [(r * 1.4, foot + 0.14), (r * 1.35, foot + 0.2), (r * 1.04, foot + 0.27), (r, foot + (top - foot) * 0.55), (r * 0.86, top - 0.3), (r * 1.12, top - 0.26), (r * 0.95, top - 0.22), (r * 1.35, top - 0.1)], 10)
    m.box(material, t - r * 1.5, t + r * 1.5, top - 0.1, top, d - r * 1.5, d + r * 1.5, "u")


def walkway(m, t0, t1, floor, ceiling, d0, d1, ends=(True, True), back=None, well=None):
    """The space behind an arcade: paving, back wall, ceiling with beams. Its plaster is darker, being always in shade.

    back: from where to where there is a back wall. well: (t0, t1, d) where steps come up through the paving."""
    before = m.tint
    m.tint = {**before, "plaster": before.get("plaster", 1.0) * np.array([0.5, 0.48, 0.46])}
    a, b, c = well or (t1, t1, d1)
    for p, q, near in ((t0, a, d0), (a, b, c), (b, t1, d0)):
        if q - p > 0.01 and d1 - near > 0.01:
            m.quad("paving", [[p, floor, near], [q, floor, near], [q, floor, d1], [p, floor, d1]], [0, 1, 0], [[p, near], [q, near], [q, d1], [p, d1]], linear(150, 136, 126) / linear(138, 122, 111))
    a, b = back or (t0, t1)
    m.quad("plaster", [[a, floor, d1], [b, floor, d1], [b, ceiling, d1], [a, ceiling, d1]], [0, 0, -1], [[a, floor], [b, floor], [b, ceiling], [a, ceiling]])
    m.quad("plaster", [[t0, ceiling, d0], [t1, ceiling, d0], [t1, ceiling, d1], [t0, ceiling, d1]], [0, -1, 0], [[t0, d0], [t1, d0], [t1, d1], [t0, d1]])
    for t in np.arange(t0 + 0.4, t1, 0.8):
        m.box("plaster", t - 0.06, t + 0.06, ceiling - 0.14, ceiling, d0, d1, "ufk")
    for t, side, wanted in ((t0, 1, ends[0]), (t1, -1, ends[1])):
        if wanted:
            m.quad("plaster", [[t, floor, d0], [t, floor, d1], [t, ceiling, d1], [t, ceiling, d0]], [side, 0, 0], [[d0, floor], [d1, floor], [d1, ceiling], [d0, ceiling]])
    m.tint = before


def steps(m, t0, t1, u0, u1, count, d, run):
    """A flight going in from depth d, with cheeks where it cuts into the paving."""
    for k in range(count):
        m.box("smooth", t0, t1, u0 - 0.5, u0 + (k + 1) * (u1 - u0) / count, d + k * run, d + (k + 1) * run + 0.02, "bk")
    for t in (t0, t1 - 0.04):
        m.box("smooth", t, t + 0.04, u0 - 0.5, u1, 0.0, d + count * run, "bk")


def framed(m, c, half, u0, u1, d, kind="glass", rows=3, columns=2):
    """A window or a door standing against a wall at depth d."""
    m.box("wood", c - half, c + half, u0, u1, d - 0.05, d, "k") if kind == "door" else m.box("glass", c - half, c + half, u0, u1, d - 0.03, d, "k")
    for t in np.linspace(c - half, c + half, columns + 1):
        m.box("wood", t - 0.035, t + 0.035, u0, u1, d - 0.08, d - 0.03, "k")
    for u in [*np.linspace(u0, u1, rows + 1)]:
        m.box("wood", c - half, c + half, u - 0.035, u + 0.035, d - 0.075, d - 0.03, "k")


def quoins(t, side, u0, u1, long=0.75, short=0.45, course=0.42):
    """The toothed edge of dressed stone in plaster: side 1 grows to the right of t."""
    stones = []
    for k, u in enumerate(np.arange(u0, u1 - 0.05, course)):
        a, b = sorted((t, t + side * (long if k % 2 else short)))
        stones.append(box(a, u, b, min(u + course, u1)))
    return unary_union(stones)


# ---------------------------------------------------------------- Calle Heladeros below the museum: three houses


ARDILES = np.array([[-140.6, -197.9], [-149.8, -181.7]])


def _ardiles():
    # Read off photo 018: the front fills 1195 of its 1280 pixels, and is 18.6 m long on the map.
    t = lambda pixel: (pixel - 75) / 1195 * 18.6
    stone = {"frame": "stone", "tone": SAND, "wide": 0.2}
    upper = {"rail": "iron", "frame": "wood", "wide": 0.12, "panes": (2, 4), "reach": 0.45}
    return {
        "name": "Casa Ardiles",
        "photos": ["Casa Ardiles, Núcleo Histórico (fachada).jpg", "Casa Ardiles N.º 129 - Núcleo Histórico 01.jpg", "Casa Ardiles N.º 129 (detalle 01) - Núcleo Histórico.jpg", "Casa Ardiles N.º 129 (Perfil)- Núcleo Histórico.jpg"],
        "line": (tuple(ARDILES[0]), tuple(ARDILES[1])),
        "eave": 7.3,
        "eaves": PALE_EAVE,
        "wall": (236, 234, 230),
        "joinery": BLUE,
        "base": "smooth",
        "high": 0.75,
        "base_tone": SAND,
        "openings": [
            ("shop", t(193), 1.75, 0, 2.95, BLUE, {**stone, "inside": 1}),
            ("door", t(432), 1.6, 0, 2.9, (50, 40, 140), stone),
            ("door", t(604), 1.3, 0, 2.85, (52, 92, 160), {"frame": None}),
            ("gate", t(870), 2.0, 0, 2.9, (52, 92, 160), stone),
            ("shop", t(1135), 1.95, 0, 2.9, BLUE, {**stone, "inside": 2}),
            *(("french", t(p), 0.98, 4.15, 6.25, BLUE, upper) for p in (225, 511, 860, 1138)),
        ],
        "bands": [
            (t(193) - 0.9, t(193) + 0.9, 2.55, 2.95, 0.03, "wood", (38, 48, 92)), (t(432) - 0.8, t(432) + 0.8, 2.4, 2.9, 0.03, "plaster", (240, 240, 238)), (t(1135) - 1.0, t(1135) + 1.0, 2.4, 2.9, 0.03, "plaster", (240, 240, 238)),
            *((t(p) + a, t(p) + b, u0, u1, depth, "wood", BLUE) for p in (225, 511, 860, 1138) for a, b, u0, u1, depth in ((-0.75, 0.75, 6.38, 6.5, 0.12), (-0.7, -0.5, 5.75, 6.38, 0.06), (0.5, 0.7, 5.75, 6.38, 0.06))),  # carved heads of the doors
        ],
    }


def _shutter_house():
    """White, with pairs of boarded blue windows and shops with blue leaves (photos 020, 029 and, obliquely, 005)."""
    line = ((-132.0, -210.1), (-140.6, -197.9))
    glass = {"frame": "wood", "wide": 0.1, "from": "street"}
    leaf = lambda t: ("shutter", t, 0.5, 0.75, 2.95, BLUE, {"from": "street"})
    return {
        "name": "White house with blue shutters, Calle Heladeros",
        "photos": ["Placo Espinar (Kusko).jpg", "Qhaswa Raymi 2025, Carnavales Cusco 01.jpg", "Casa Ardiles N.º 129 (Perfil)- Núcleo Histórico.jpg"],
        "line": line,
        "eave": 7.4,
        "eaves": {**PALE_EAVE, "reach": 0.7},
        "wall": (236, 236, 236),
        "joinery": BLUE,
        "base": "smooth",
        "high": 0.75,
        "base_tone": (96, 96, 98),
        "openings": [
            *(("shutter", t, 0.95, 4.75, 6.2, BLUE, {"frame": "wood", "wide": 0.07}) for t in (1.3, 3.05, 8.5, 10.3)),
            leaf(0.42), ("window", 1.4, 1.35, 0.85, 2.95, BLUE, {**glass, "panes": (1, 1)}), ("window", 3.15, 1.4, 0.85, 2.95, BLUE, {**glass, "panes": (1, 1)}), leaf(4.2),
            ("shop", 5.7, 2.0, 0, 2.9, BLUE, {"frame": "wood", "wide": 0.1, "inside": 2}),
            leaf(8.1), ("shop", 9.3, 1.5, 0, 2.8, BLUE, {"frame": "wood", "wide": 0.1, "inside": 1}), leaf(10.5), ("door", 12.6, 1.2, 0, 2.6, BLUE, {"frame": "wood", "wide": 0.1}),
        ],
    }


YELLOW_CORNER = ((-123.3, -225.2), (-132.0, -210.1))
BOTTLE = (30, 62, 52)


def _yellow_corner_top(m, f):
    paint(m, wood=BOTTLE, metal=(40, 66, 58))
    for a, b, ends in ((-0.85, 7.4, (False, True)), (10.9, 16.2, (True, True))):
        m.box("wood", a, b, 3.25, 3.55, -0.85, 0.0, "k")
        iron_rail(m, a, b, 3.55, 4.5, -0.82, 0.13, (34, 62, 54))
        for t, wanted in zip((a, b), ends):
            if wanted:
                m.box("metal", t - 0.015, t + 0.015, 4.46, 4.5, -0.82, 0.0, "k")
                for d in np.arange(-0.7, 0, 0.14):
                    m.box("metal", t - 0.008, t + 0.008, 3.55, 4.5, d - 0.008, d + 0.008, "bu")


def _yellow_corner():
    """The yellow house with green balconies at the corner of Marqués, its side towards Heladeros (photos 029, 028, 020, 005).

    What the ground floor holds left of the shop is hidden behind people in every photograph: two plain doors stand for it."""
    stone, tall = {"frame": "stone", "tone": (92, 84, 80), "wide": 0.22}, {"frame": "wood", "wide": 0.08, "panes": (2, 4)}
    dark = (52, 46, 42)
    return {
        "name": "Yellow house with green balconies, Calle Heladeros",
        "photos": ["Qhaswa Raymi 2025, Carnavales Cusco 01.jpg", "Qhaswa Raymi 2025, Carnavales Cusco 02.jpg", "Placo Espinar (Kusko).jpg", "Casa Ardiles N.º 129 (Perfil)- Núcleo Histórico.jpg"],
        "line": YELLOW_CORNER,
        "eave": 7.2,
        "eaves": {"reach": 0.8, "boards": (214, 190, 130), "beams": (150, 120, 84)},
        "wall": (236, 212, 140),
        "joinery": dark,
        "base": "smooth",
        "high": 0.9,
        "base_tone": (100, 98, 96),
        "openings": [
            ("shop", 14.7, 1.35, 0, 2.5, dark, {**stone, "inside": 3}), ("door", 4.2, 1.4, 0, 2.5, dark, stone), ("door", 9.4, 1.2, 0, 2.4, dark, stone),
            *(("window", t, 1.35, 3.6, 5.75, dark, tall) for t in (1.8, 6.1, 13.4)),
        ],
        "draw": _yellow_corner_top,
        "flat": [(0, 7.4, 3.3, 4.3, BOTTLE, 0.85), (10.9, 16.2, 3.3, 4.3, BOTTLE, 0.85)],
    }


HELADEROS = np.array([[-149.8, -181.7], [-175.4, -141.1]])  # from Casa Ardiles to the corner of Calle Garcilaso
GARCILASO = np.array([[-175.4, -141.1], [-204.2, -158.1]])
MUSEUM_ZERO = (-175.15, -142.3, 0.3)  # shared by the museum and its neighbour: the kerb at the corner is plain in every photo


def along(wall, t):
    a, b = np.array(wall, float)
    return tuple(a + (b - a) / np.hypot(*(b - a)) * t)


def _cream_balconies(m, f):
    """Wooden balconies with turned bars above, low balustrades in the tall windows below."""
    maroon = (112, 50, 40)
    for t in (2.7, 7.6, 15.0):
        paint(m, wood=maroon)
        a, b, u = t - 0.95, t + 0.95, 4.75
        m.box("wood", a - 0.05, b + 0.05, u - 0.3, u - 0.05, -0.62, 0.0, "k")
        m.box("wood", a, b, u - 0.42, u - 0.3, -0.45, 0.0, "k")
        for k, (reach, u0, half) in enumerate(((0.6, u - 0.05, 0.92), (0.12, 1.35, 0.62))):
            m.box("wood", t - half, t + half, u0 + 0.92, u0 + 1.0, -reach, -reach + 0.08)
            m.box("wood", t - half, t + half, u0, u0 + 0.12, -reach, -reach + 0.08, "k")
            for s in np.linspace(t - half + 0.06, t + half - 0.06, 11 if k == 0 else 8):
                m.turned("wood", s, -reach + 0.04, [(0.025, u0 + 0.1), (0.045, u0 + 0.35), (0.02, u0 + 0.6), (0.04, u0 + 0.8), (0.025, u0 + 0.94)], 5)
        for s in (a, b - 0.05):
            m.box("wood", s, s + 0.05, u + 0.87, u + 0.95, -0.56, 0.0, "k")
            for d in (-0.42, -0.27, -0.12):
                m.box("wood", s + 0.01, s + 0.04, u - 0.05, u + 0.9, d - 0.015, d + 0.015, "bu")


def _cream_house():
    """Cream, three floors over a course of squared stone, between Casa Ardiles and the museum (photos 005, 019, 071)."""
    maroon, stone = (84, 38, 32), {"frame": "stone", "tone": OLD, "wide": 0.24}
    tall = {"frame": "wood", "wide": 0.09, "panes": (2, 4)}
    return {
        "name": "Cream house, Calle Heladeros",
        "photos": ["Casa Ardiles N.º 129 (Perfil)- Núcleo Histórico.jpg", 'CALLE HELADEROS - GARCILAZO "NUCLEO HISTORICO" 01.jpg', "Museo de la Casa Garcilaso, Cusco 02.jpg"],
        "line": (along(HELADEROS, 0), along(HELADEROS, 17.9)),
        "datum": MUSEUM_ZERO,
        "eave": 7.95,
        "eaves": {"boards": (214, 206, 190), "beams": None, "reach": 0.9},
        "wall": CREAM,
        "joinery": maroon,
        "high": 0,
        "bands": [(-0.05, 17.9, -4, 1.2, 0.05, "stone", (138, 112, 94))],
        "openings": [
            ("shop", 2.7, 1.9, 0, 2.5, (60, 44, 38), {**stone, "inside": 1}), ("shop", 9.0, 2.2, 0, 2.5, (60, 44, 38), {**stone, "inside": 2}), ("door", 14.0, 1.0, 0, 2.1, (52, 38, 32), stone),
            *(("window", t, 1.05, 1.35, 3.6, maroon, tall) for t in (2.7, 7.6, 15.0)), *(("window", t, 1.05, 4.75, 6.95, maroon, tall) for t in (2.7, 7.6, 15.0)),
        ],
        "draw": _cream_balconies,
        "flat": [(t - 0.95, t + 0.95, 4.4, 5.65, (112, 50, 40), 0.6) for t in (2.7, 7.6, 15.0)],
    }


# ---------------------------------------------------------------- Casa Garcilaso (Museo Histórico Regional)

# Along the front from the house next door; the wall is measured from t = 17.9 on Calle Heladeros.
COLUMNS = np.array([20.1, 22.95, 25.55, 28.25, 29.4, 32.35, 35.25, 38.1, 40.95, 43.75, 46.45]) - 17.9
LOW, SPRING, CROWN = 1.25, 3.67, 4.85  # top of the parapet, start of the arches, crowns
MUSEUM = 47.996 - 17.9
MUSEUM_EAVE = {**PALE_EAVE, "reach": 1.2}  # it also covers the balcony
OVAL = scale(Point(24.95, 6.75).buffer(0.38), 0.8, 1.0)


def _arches():
    r = 0.17
    return [arch((a + b) / 2, (b - a) / 2 - r, SPRING, min((b - a) / 2 - r, CROWN - SPRING) if b - a > 2 else CROWN - SPRING - 0.05, LOW) for a, b in zip(COLUMNS, COLUMNS[1:])]


def _museum(m, f):
    floor, deep, last = 0.35, 3.0, COLUMNS[-1]
    paint(m, plaster=WHITE, smooth=(112, 96, 86), stone=(132, 110, 96))
    holes = unary_union(_arches())
    m.slab("plaster", box(COLUMNS[0] - 0.17, SPRING, last, 5.5).difference(holes), 0.2, 0.42)
    for t in COLUMNS[:-1]:
        m.box("plaster", t - 0.27, t + 0.27, SPRING - 0.09, SPRING, -0.05, 0.47, "b")
        m.box("plaster", t - 0.23, t + 0.23, SPRING - 0.18, SPRING - 0.09, -0.02, 0.44, "u")
        m.box("plaster", t - 0.035, t + 0.035, SPRING, 5.27, -0.03, 0.0, "k")  # thin ribs above the columns
        paint(m, smooth=(104, 90, 82))
        column(m, t, 0.21, LOW, SPRING - 0.18, 0.15)
    m.box("plaster", 0.4, last + 0.6, 5.27, 5.33, -0.035, 0.0, "k")
    walkway(m, 0.6, last + 0.35, floor, 5, 0.22, deep, well=(15.1, 16.3, 1.5))
    # The parapet of small squared stones, with the way in, and the corner of large ones.
    way = box(15.1, -3, 16.3, 5)
    m.slab("stone", box(-0.05, -3, last, LOW).difference(way), -0.06, 0.34)
    paint(m, stone=(118, 98, 88))
    corner = unary_union([box(last, -2, MUSEUM + 0.05, 2.95), quoins(last, 1, 2.95, SPRING - 0.1, 0.6, 0.35)])
    m.slab("stone", corner, -0.07, 0.42)
    paint(m, stone=OLD, smooth=OLD)
    steps(m, 15.1, 16.3, f.street(15.7), floor, 5, 0.0, 0.3)
    # Back wall: the doorway in dark dressed stone, barred windows, a stone dado.
    paint(m, stone=(92, 78, 72), wood=(40, 34, 32), metal=(34, 34, 36))
    door_t = (COLUMNS[6] + COLUMNS[8]) / 2 + 0.3
    m.slab("stone", unary_union([box(door_t - 1.7, floor, door_t + 1.7, 4.85), quoins(door_t - 1.7, -1, floor, 4.65, 0.4, 0.15), quoins(door_t + 1.7, 1, floor, 4.65, 0.4, 0.15)]), deep - 0.05, deep, back=False)
    m.box("wood", door_t - 0.85, door_t + 0.85, floor, 4.15, deep - 0.06, deep - 0.05, "k")
    paint(m, wood=(22, 20, 20))
    m.box("wood", door_t - 0.7, door_t + 0.7, floor, 4.0, deep - 0.08, deep - 0.06, "k")
    m.box("stone", door_t + 2.1, last, floor, floor + 0.55, deep - 0.05, deep, "k")
    paint(m, wood=(30, 36, 60))
    for t, half in ((6.7, 0.42), (12.9, 0.4), (23.6, 0.42), (27.3, 0.5)):
        framed(m, t, half, 2.8, 4, deep, "glass", 4, 3)
    paint(m, metal=(40, 38, 36))
    for k in (2, 4, 6, 7, 9):
        lamp(m, (COLUMNS[k] + COLUMNS[k + 1]) / 2, 3.75, 1.0)
    # Upstairs: the glazed gallery flush with the wall, and the balcony round the corner.
    paint(m, wood=(46, 74, 134))
    a, b = 1.75, 10.2
    m.box("wood", a, b, 5.5, 6.4, -0.06, 0.05, "k")
    for t in np.arange(a + 0.1, b, 0.19):
        m.box("wood", t - 0.022, t + 0.022, 5.55, 6.35, -0.09, -0.06, "k")
    paint(m, wood=(30, 36, 50))
    m.box("wood", a, b, 6.4, 7.65, 0.1, 0.12, "k")
    paint(m, wood=(34, 56, 112))
    for t in np.linspace(a + 0.09, b - 0.09, 8):
        m.box("wood", t - 0.09, t + 0.09, 6.4, 7.65, -0.04, 0.1, "k")
    m.box("wood", a - 0.04, b + 0.04, 6.35, 6.45, -0.1, 0.12, "k")
    m.box("wood", a - 0.04, b + 0.04, 7.55, 7.97, -0.1, 0.12, "k")
    paint(m, wood=(42, 74, 146))
    m.slab("glass", OVAL, 0.08, 0.1, back=False)
    corner_balcony(m, 25.9, MUSEUM, 5.45, 7.72)


def corner_balcony(m, a, corner, u, top):
    reach, reach_side = 0.95, 4.45
    open_gallery(m, a, corner + reach, u, top, reach, 4, (True, False), 1.05, 0.13)
    framed(m, (a + corner) / 2 + 0.35, 0.55, u, u + 2.1, 0.0, "door", 3)
    with on(m, *GARCILASO):
        open_gallery(m, -reach, reach_side, u, top, reach, 3, (False, True), 1.05, 0.13)
        framed(m, 2.2, 0.55, u, u + 2.1, 0.0, "door", 3)
        m.box("wood", -reach - 0.02, -reach + 0.14, u, top, -reach - 0.02, -reach + 0.14)


def _garcilaso():
    upper = {"rail": "iron", "frame": "wood", "wide": 0.08, "panes": (2, 3), "reach": 0.4}
    arches = _arches()
    return {
        "name": "Casa Garcilaso, Calle Heladeros",
        "photos": ["Museo de la Casa Garcilaso, Cusco 01.jpg", "Museo de la Casa Garcilaso, Cusco 02.jpg", "Museo de la casa Garcilaso, Cusco.jpg", "Casa Garcilaso.jpg", 'CALLE HELADEROS - GARCILAZO "NUCLEO HISTORICO" 01.jpg'],
        "line": (along(HELADEROS, 17.9), tuple(HELADEROS[1])),
        "datum": MUSEUM_ZERO,
        "eave": 8.0,
        "eaves": MUSEUM_EAVE,
        "wall": WHITE,
        "joinery": (42, 74, 146),
        "high": 0,
        "openings": [("french", t - 17.9, 0.95, 5.45, 7.3, (42, 74, 146), upper) for t in (30.4, 33.85, 39.6)],
        "cuts": [unary_union([*arches, box(COLUMNS[0] - 0.17, LOW, COLUMNS[-1], SPRING), box(15.1, -3, 16.3, LOW + 0.1)]), OVAL],
        "draw": _museum,
        "flat": [(-0.05, MUSEUM, -2, LOW, OLD), (COLUMNS[-1], MUSEUM, LOW, 2.95, OLD), *((a + 0.17, b - 0.17, LOW, SPRING + 0.7, (120, 110, 100)) for a, b in zip(COLUMNS, COLUMNS[1:])), (1.75, 10.2, 5.5, 6.4, (46, 74, 134)), (1.75, 10.2, 6.4, 7.7, (34, 44, 74)), (25.9, MUSEUM + 0.9, 5.15, 6.45, (42, 74, 146), 0.95), (25.9, MUSEUM + 0.9, 7.6, 7.85, (42, 74, 146), 0.95)],
    }


def _museum_side(m, f):
    if reach_of(f)[0] > 1:  # the wall is mapped in two pieces
        return
    c = 18.35
    foot, tone = f.street(c), (96, 80, 72)
    paint(m, smooth=tone, stone=tone, wood=(38, 46, 84))
    for side in (-1, 1):
        t = c + side * 1.12
        m.box("smooth", t - 0.3, t + 0.3, foot - 0.4, foot + 0.55, -0.3, 0.0, "k")
        m.box("smooth", t - 0.22, t + 0.22, foot + 0.55, foot + 3.35, -0.2, 0.0, "k")
        m.box("smooth", t - 0.28, t + 0.28, foot + 3.2, foot + 3.35, -0.27, 0.0, "k")
        m.box("smooth", c + side * 0.84 - 0.1, c + side * 0.84 + 0.1, foot - 0.4, foot + 3.0, -0.1, 0.2, "k")
    m.box("smooth", c - 1.45, c + 1.45, foot + 3.0, foot + 3.55, -0.16, 0.2, "k")
    m.box("smooth", c - 1.62, c + 1.62, foot + 3.55, foot + 3.7, -0.34, 0.0, "k")
    leaves(m, box(c - 0.75, foot, c + 0.75, foot + 3.0), c, 0.75, foot, foot + 3.0, (36, 84, 140), metal=(70, 72, 80))
    m.box("smooth", c - 0.95, c + 0.95, foot - 0.4, foot + 0.02, -0.25, 0.4)
    # Two carved slabs stand on the lintel, a ledge between them; the upper one bears a coat of arms in an oval.
    m.box("smooth", c - 0.32, c + 0.32, foot + 3.7, foot + 4.95, -0.07, 0.0, "k")
    m.box("smooth", c - 0.5, c + 0.5, foot + 4.95, foot + 5.07, -0.16, 0.0, "k")
    m.box("smooth", c - 0.42, c + 0.42, foot + 5.07, foot + 6.15, -0.07, 0.0, "k")
    for u, size in ((foot + 4.4, 0.24), (foot + 5.62, 0.36)):
        oval = scale(Point(c, u).buffer(size, 4), 0.85, 1.15)
        m.slab("smooth", oval.difference(oval.buffer(-0.07)), -0.12, -0.07, back=False)
        m.slab("smooth", oval.buffer(-0.14), -0.1, -0.07, back=False)
    for t in (17.0, 19.9):
        cage(m, t, 0.52, 5.0, 7.0)


def _garcilaso_side():
    upper = {"rail": "iron", "frame": "wood", "wide": 0.08, "panes": (2, 3), "reach": 0.4}
    stone = {"frame": "stone", "tone": (104, 88, 80), "wide": 0.2}
    return {
        "name": "Casa Garcilaso, Calle Garcilaso",
        "photos": ["Casa Garcilaso.jpg", 'CALLE HELADEROS - GARCILAZO "NUCLEO HISTORICO" 01.jpg'],
        "line": (along(GARCILASO, 0), along(GARCILASO, 22.4)),
        "datum": MUSEUM_ZERO,
        "eave": 8.0,
        "eaves": MUSEUM_EAVE,
        "wall": WHITE,
        "joinery": BLUE,
        "base": "stone",
        "high": 1.45,
        "base_tone": (112, 94, 84),
        "openings": [
            ("door", 4.85, 1.1, 0, 2.45, (58, 100, 146), stone),
            ("grille", 10.7, 0.75, 1.5, 2.55, (40, 40, 48), stone),
            ("french", 6.15, 1.0, 5.45, 7.4, (42, 74, 146), upper),
            ("window", 13.7, 0.42, 5.3, 6.25, (40, 40, 48), {}),
            *(("window", t, 0.85, 5.1, 6.9, (52, 64, 104), {"panes": (2, 4)}) for t in (17.0, 19.9)),
        ],
        "cuts": [box(17.6, -2, 19.1, 3.9)],
        "draw": _museum_side,
        "flat": [(16.9, 19.8, 0, 4.6, (96, 80, 72)), (17.6, 19.1, 0, 3.9, (40, 50, 92), 0.16)],
    }


def _museum_door(m, f):
    """The balcony over the wide doorway, and its jambs of squared stone; there is no stone over it (photo 043)."""
    paint(m, smooth=(112, 94, 84), wood=(42, 74, 146))
    c, foot = 3.6, f.street(3.6)
    for side in (-1, 1):
        for k in range(5):
            w = 0.36 if k % 2 else 0.3
            m.box("smooth", *sorted((c + side * 1.25, c + side * (1.25 + w))), foot - 0.3 if k == 0 else foot + 0.5 * k, foot + 0.5 * (k + 1) + (0.1 if k == 4 else 0), -0.07, 0.24)
    m.box("wood", c - 0.95, c + 0.95, 5.0, 5.28, -0.5, 0.0, "k")
    iron_rail(m, c - 0.92, c + 0.92, 5.28, 6.25, -0.46, 0.14)
    for t in (c - 0.92, c + 0.92):
        m.box("metal", t - 0.012, t + 0.012, 6.21, 6.25, -0.46, 0.0, "k")
        for d in (-0.32, -0.16):
            m.box("metal", t - 0.008, t + 0.008, 5.28, 6.25, d - 0.008, d + 0.008, "bu")
    paint(m, wood=(24, 22, 22))
    m.box("wood", c - 1.4, c + 1.4, foot - 0.3, foot + 2.7, 0.2, 0.24, "k")  # dark inside


def _museum_end():
    """The same wall further up Calle Garcilaso; the photograph ends some 2 m before its end."""
    return {
        "name": "Casa Garcilaso, upper end of Calle Garcilaso",
        "photos": ["Cusco DSCF1199.jpg"],
        "line": (along(GARCILASO, 22.4), tuple(GARCILASO[1])),
        "datum": MUSEUM_ZERO,
        "eave": 8.0,
        "eaves": MUSEUM_EAVE,
        "wall": WHITE,
        "joinery": BLUE,
        "base": "stone",
        "high": 1.45,
        "base_tone": (112, 94, 84),
        "openings": [("open", 3.6, 2.5, 0, 2.6, BLUE, {"frame": None}), ("window", 3.6, 1.05, 5.28, 7.35, (42, 74, 146), {"frame": "wood", "wide": 0.08, "panes": (2, 3)})],
        "draw": _museum_door,
        "flat": [(2.65, 4.55, 5.0, 5.3, (42, 74, 146), 0.5)],
    }


# ---------------------------------------------------------------- the old Hotel Cusco (Hotel de Turistas)

# Heights count from the arcade floor towards Regocijo; the one towards Espinar lies 2.95 m lower. The upper floors stand
# back behind the arcades and at the four corners, but come forward to the street along the middle of both long sides.
# Photos show the whole of both ends, the southern half of the side towards Calle del Medio (028, 029) and the
# southern corner of the other (025): the northern halves of the long sides are drawn as their mirror images.
HOTEL = np.array([[-122.0, -115.9], [-157.8, -138.8], [-124.4, -196.2], [-87.4, -174.5]])  # corners, left to right
HOTEL_ZERO = (-140.2, -126.85, 1.18)  # in front of the steps in the middle of the arcade
COURT = [(-126.23, -136.81), (-116.28, -154.14), (-123.99, -158.51), (-133.93, -141.16)]
TOWER, BACK, SIDE, FLUSH = 12.8, 4.5, 3.4, 11.3  # eaves; how far the block stands back at the ends, at the sides; where that stops
NORTH = {"floor": 0.0, "cap": 2.5, "line": 5.85, "top": 6.9}  # towards Plaza Regocijo
SOUTH = {"floor": -2.95, "cap": -0.5, "line": 2.0, "top": 3.0}  # towards Plazoleta Espinar
BAYS = 21.25 + (np.arange(10) - 4.5) * 3.85  # columns towards Regocijo
MID = 21.45
SOUTH_BAYS = [[MID - x for x in (17.45, 13.6, 9.75, 5.9)], [MID + x for x in (5.9, 9.75, 13.6, 17.45)]]
HOTEL_WHITE, HOTEL_BLUE, PINK = (238, 235, 226), (44, 54, 110), (172, 148, 134)
SIDE_ARCHES = (4.75, 8.45)  # their middles, from the corner


def _z(u):
    """Heights of the south portal, first drawn 6 m up and a little too small."""
    return SOUTH["floor"] + (u - 6.0) * 1.064


def _hotel_holes(side):
    at = side["cap"]
    half = 3.85 / 2 - 0.2
    rows = [BAYS] if side is NORTH else SOUTH_BAYS
    holes = [arch((a + b) / 2, half, at, half, side["floor"]) for row in rows for a, b in zip(row, row[1:])]
    legs = [box(row[0] + 0.2, side["floor"], row[-1] - 0.2, at) for row in rows]
    if side is SOUTH:  # beside the portal the arcade goes on for one bay with a straight lintel
        legs += [box(MID - 5.95, side["floor"], MID - 3.6, at), box(MID + 3.6, side["floor"], MID + 5.95, at), box(MID - 1.7, -5.5, MID + 1.7, _z(10.2))]
        legs += [box(MID + s * 4.9 - 0.2, _z(9.8), MID + s * 4.9 + 0.2, _z(10.35)) for s in (-1, 1)]
    else:
        legs += [box(19.6, -3.0, 22.9, 0.1)]
    return holes, unary_union(holes + legs)


def _hotel_arcade(m, side, length):
    floor, at, top = side["floor"], side["cap"], side["top"]
    _, everything = _hotel_holes(side)
    paint(m, plaster=HOTEL_WHITE, smooth=PINK, stone=(178, 156, 142), wood=HOTEL_BLUE)
    rows = [BAYS] if side is NORTH else SOUTH_BAYS
    for row in rows:
        m.slab("plaster", box(row[0], at, row[-1], side["line"] - 0.4).difference(everything), 0.2, 0.5)
    for t in [t for row in rows for t in row]:
        column(m, t, 0.25, floor, at, 0.2)
    m.box("plaster", 0.0, length, side["line"], side["line"] + 0.09, -0.07, 0.0, "k")
    m.box("plaster", 0.0, length, top - 0.06, top + 0.06, -0.09, 0.3, "k")
    m.box("plaster", 0.3, length - 0.3, top - 1.0, top, 0.21, 0.3)
    ends_ = (rows[0][0], rows[-1][-1])
    for a, b in ((-0.03, ends_[0]), (ends_[1], length + 0.03)):
        m.box("stone", a, b, floor, at - 0.1, -0.05, 0.4)
        m.box("smooth", a - 0.02, b + 0.02, at - 0.1, at, -0.1, 0.45)
    gap = (19.6, 22.9) if side is NORTH else (MID - 1.4, MID + 1.4)
    for a, b in ((0.3, gap[0]), (gap[1], length - 0.3)):
        m.box("smooth", a, b, floor - 0.1, floor + 0.012, -0.065, 0.55)  # the coping under the columns
    paint(m, plaster=HOTEL_WHITE)
    walkway(m, 0.3, length - 0.3, floor, side["line"] - 0.55, 0.5, BACK, (False, False), (SIDE, length - SIDE), (*gap, 1.5))


def _hotel_corner(m, side, wall, near):
    """Two arches of the arcade's return along a long side, and the upper wall that stands back behind them."""
    floor, at, top = side["floor"], side["cap"], side["top"]
    a, b = HOTEL[wall], HOTEL[(wall + 1) % 4]
    with on(m, a, b) as length:
        t = (lambda s: s) if near else (lambda s: length - s)
        span = lambda p, q: sorted((t(p), t(q)))
        paint(m, plaster=HOTEL_WHITE, smooth=PINK, stone=(178, 156, 142), wood=HOTEL_BLUE)
        p, q = span(2.9, 10.3)
        m.slab("plaster", box(p, at, q, side["line"] - 0.4).difference(_side_holes(side, length, near)), 0.2, 0.5)
        p, q = span(0, FLUSH)
        m.box("plaster", p, q, side["line"], side["line"] + 0.09, -0.07, 0.0, "k")
        m.box("plaster", p, q, top - 0.06, top + 0.06, -0.09, 0.3, "k")
        p, q = span(0.3, FLUSH)
        m.box("plaster", p, q, top - 1.0, top, 0.21, 0.3)
        p, q = span(BACK, FLUSH)
        walkway(m, p, q, floor, side["line"] - 0.55, 0.5, SIDE, (not near, near))
        column(m, t(6.6), 0.25, floor, at, 0.2)
        for p, q in (span(-0.03, 2.95), span(10.25, FLUSH)):
            m.box("stone", p, q, floor, at - 0.1, -0.05, 0.4)
            m.box("smooth", p - 0.02, q + 0.02, at - 0.1, at, -0.1, 0.45)
        p, q = span(0.3, FLUSH)
        m.box("smooth", p, q, floor - 0.1, floor + 0.012, -0.065, 0.55)


def _side_holes(side, length, near):
    at, floor = side["cap"], side["floor"]
    t = [s if near else length - s for s in SIDE_ARCHES]
    a, b = sorted(s if near else length - s for s in (3.15, 10.05))
    return unary_union([*(arch(s, 1.6, at, 1.6, floor) for s in t), box(a, floor, b, at)])


def _hotel_north(m, f):
    no_roof(m)
    _hotel_arcade(m, NORTH, f.length)
    floor = NORTH["floor"]
    for k, t in enumerate((BAYS[:-1] + BAYS[1:]) / 2):
        if k == 4:
            m.box("wood", t - 1.35, t + 1.35, floor, floor + 3.1, BACK - 0.08, BACK, "k")
            for s in np.linspace(t - 1.3, t + 1.3, 7):
                m.box("wood", s - 0.03, s + 0.03, floor, floor + 3.1, BACK - 0.12, BACK - 0.08, "k")
        elif k == 5:  # an older stone doorway kept in the wall
            m.slab("stone", box(t - 1.5, floor, t + 1.5, floor + 3.4).difference(box(t - 0.8, floor, t + 0.8, floor + 2.6)), BACK - 0.12, BACK, back=False)
            framed(m, t, 0.8, floor, floor + 2.6, BACK, "glass", 2, 2)
        else:
            framed(m, t, 1.25, floor + (0.05 if k % 2 else 0.6), floor + 2.75, BACK, "glass", 2, 4)
    paint(m, smooth=(176, 156, 144))
    steps(m, 19.6, 22.9, f.street(21.25), floor, 6, -0.35, 0.3)
    _hotel_corner(m, NORTH, 1, True)
    _hotel_corner(m, NORTH, 3, False)
    _hotel_block(m, True)


def _hotel_south(m, f):
    no_roof(m)
    _hotel_arcade(m, SOUTH, f.length)
    floor, c = SOUTH["floor"], MID
    for t in [(a + b) / 2 for row in SOUTH_BAYS for a, b in zip(row, row[1:])] + [c - 4.8, c + 4.8]:
        framed(m, t, 0.95 if abs(t - c) < 5 else 1.35, floor + 0.35, floor + 2.6, BACK, "glass", 1, 3)
    framed(m, c, 1.4, floor, floor + 3.2, BACK, "glass", 2, 4)
    _hotel_portal(m, c, floor, f.street(c))
    _hotel_corner(m, SOUTH, 1, False)
    _hotel_corner(m, SOUTH, 3, True)
    _hotel_block(m, False)


def _hotel_portal(m, c, floor, street):
    """The great stone portal towards Espinar, higher than the arcade it stands in."""
    tone = (160, 134, 120)
    paint(m, stone=tone, smooth=tone)
    hole = box(c - 1.3, _z(4.0), c + 1.3, _z(9.85))
    m.slab("stone", box(c - 3.75, _z(4.4), c + 3.75, _z(11.5)).difference(hole), -0.2, 0.6)
    for k in range(3):  # stepped frame around the door
        w = 1.3 + 0.17 * (k + 1)
        m.slab("smooth", box(c - w, floor, c + w, _z(9.85) + 0.17 * (k + 1)).difference(box(c - w + 0.17, _z(4.0), c + w - 0.17, _z(9.85) + 0.17 * k)), -0.2 - 0.07 * (3 - k), -0.2, back=False)
    for s in (-1, 1):
        t = c + s * 2.95
        for w, u0, u1, d in ((1.0, 4.4, 5.6, 0.44), (0.92, 5.6, 7.25, 0.4), (1.0, 7.25, 7.4, 0.5), (0.9, 7.4, 7.6, 0.44), (0.78, 7.6, 11.05, 0.3), (0.55, 7.75, 10.9, 0.4), (0.7, 7.6, 7.78, 0.46), (0.68, 10.8, 10.95, 0.5), (0.85, 10.95, 11.25, 0.55)):
            m.box("smooth", t - w, t + w, _z(u0), _z(u1), -d, 0.0, "k")
        # Relief over the door: a frame of straight bands with a head in it.
        m.slab("smooth", box(min(c + s * 0.6, c + s * 1.75), _z(10.35), max(c + s * 0.6, c + s * 1.75), _z(11.2)).difference(box(min(c + s * 0.75, c + s * 1.6), _z(10.5), max(c + s * 0.75, c + s * 1.6), _z(11.05))), -0.3, -0.2, back=False)
        m.turned("smooth", c + s * 1.17, -0.25, [(0.02, _z(10.62)), (0.14, _z(10.68)), (0.17, _z(10.8)), (0.13, _z(10.92)), (0.02, _z(10.97))], 8)
    m.turned("smooth", c, -0.22, [(0.1, _z(10.05)), (0.26, _z(10.15)), (0.24, _z(10.25)), (0.36, _z(10.7)), (0.42, _z(11.15)), (0.34, _z(11.25)), (0.4, _z(11.35)), (0.4, _z(11.45))], 12)
    for w, u0, u1, d in ((3.95, 11.5, 11.75, 0.5), (4.15, 11.75, 12.0, 0.65), (4.4, 12.0, 12.25, 0.85), (4.5, 12.25, 12.45, 0.95)):
        m.box("smooth", c - w, c + w, _z(u0), _z(u1), -d + 0.22, 0.7)
        for s in (-1, 1):  # the cornice comes forward over the pilasters
            m.box("smooth", c + s * 2.95 - (w - 2.9), c + s * 2.95 + (w - 2.9), _z(u0), _z(u1), -d, 0.0, "k")
    m.box("smooth", c - 4.1, c + 4.1, _z(12.45), _z(12.85), -0.5, 0.6, "b")
    m.box("smooth", c - 3.3, c + 3.3, _z(12.85), _z(13.55), -0.4, 0.6, "b")
    m.box("smooth", c - 3.45, c + 3.45, _z(13.55), _z(13.8), -0.55, 0.65)
    paint(m, smooth=(186, 164, 150))
    m.box("smooth", c - 1.95, c + 1.95, street - 0.5, street + 0.17, -0.45, 0.0, "bk")
    steps(m, c - 1.3, c + 1.3, street + 0.17, floor, 5, -0.2, 0.3)
    paint(m, wood=(34, 30, 28))
    for s in (-1, 1):
        m.box("wood", c + s * 4.9 - 0.2, c + s * 4.9 + 0.2, _z(9.8), _z(10.35), 0.16, 0.2, "k")


def _block_corners():
    """The outline of the upper floors, left to right as seen from outside, beginning towards Regocijo."""
    way = np.roll(HOTEL, -1, 0) - HOTEL
    size = np.hypot(*way.T)
    way = way / size[:, None]
    into = np.column_stack([-way[:, 1], way[:, 0]])

    def meet(i, di, j, dj):
        p, q = HOTEL[i] + into[i] * di, HOTEL[j] + into[j] * dj
        return p + way[i] * np.linalg.solve(np.column_stack([way[i], -way[j]]), q - p)[0]

    on_wall = lambda i, t, d: HOTEL[i] + way[i] * t + into[i] * d
    out = []
    for end, side in ((0, 1), (2, 3)):
        a, b = FLUSH, size[side] - FLUSH
        out += [meet(end, BACK, (end - 1) % 4, SIDE), meet(end, BACK, side, SIDE), on_wall(side, a, SIDE), on_wall(side, a, 0), on_wall(side, b, 0), on_wall(side, b, SIDE)]
    return np.array(out)


def flat_roof(m, polygon, u, tint=(150, 140, 130)):
    from city import flat_triangles

    frame, m.frame = m.frame, None
    for p in getattr(polygon, "geoms", [polygon]):
        flat, tri = flat_triangles(p)
        m.add("paving", np.column_stack([flat[:, 0], np.full(len(flat), u), flat[:, 1]]), np.tile([0, 1, 0], (len(flat), 1)), flat, tri, linear(*tint) / linear(150, 140, 130))
    m.frame = frame


def _hotel_block(m, north):
    """One end of the two upper floors that stand back behind terraces, and the eaves of that half. The roof goes with the north."""
    import city

    corners = _block_corners()
    block, middle = Polygon(corners), HOTEL.mean(0)
    for terrace in Polygon(HOTEL).buffer(-0.02).difference(block).geoms:
        if (terrace.centroid.y > middle[1]) == north:
            flat_roof(m, terrace, (NORTH["top"] if north else SOUTH["top"]) - 0.9)
    if north:
        frame, m.frame = m.frame, None
        shape, uv, normal = city.slopes(block.difference(Polygon(COURT)), TOWER + 0.1)
        type(m).add(m, "roof", shape.reshape(-1, 3), np.repeat(normal, 3, 0), uv.reshape(-1, 2), np.arange(len(shape) * 3).reshape(-1, 3), np.array([0.95, 0.85, 0.78]))
        m.frame = frame
    foot = (NORTH["top"] if north else SOUTH["top"]) - 0.95
    # Walls 0-5 belong to the north, 6-11 to the south: the end wall, a short return on each side of it, and the flush middle.
    for k in (0, 1, 2, 3, 9, 10, 11) if north else (6, 7, 8, 9, 3, 4, 5):
        p, q = corners[k], corners[(k + 1) % 12]
        with on(m, p, q) as length:
            paint(m, plaster=HOTEL_WHITE, wood=HOTEL_BLUE, smooth=HOTEL_WHITE)
            a, b = (0.0, length) if k not in (3, 9) else (0.0, length / 2) if (k == 3) == north else (length / 2, length)
            if k not in (3, 9):  # those are ordinary front walls, drawn by city.py
                holes = _block_north(m, length) if k == 0 else _block_south(m, length) if k == 6 else _return(m, length, k in (2, 4, 8, 10), foot)
                m.slab("plaster", box(0, foot, length, TOWER).difference(unary_union(holes)), 0.0, 0.25, back=False)
            over = [-1.0 if i % 6 in (2, 5) else 1.0 for i in (k, k + 1)]  # at an inner corner the eave stops short
            if a > 0:
                over[0] = 0.0
            if b < length:
                over[1] = 0.0
            m.quad("plaster", [[a - over[0], TOWER - 0.12, -1.05], [b + over[1], TOWER - 0.12, -1.05], [b, TOWER, 0], [a, TOWER, 0]], [0, -1, 0], [[a, 0], [b, 0], [b, 1], [a, 1]])
            for t in np.arange(a + 0.4, b, 0.85):  # the wide eave rests on plastered brackets
                m.box("plaster", t - 0.09, t + 0.09, TOWER - 0.34, TOWER - 0.08, -0.95, 0.0, "uk")
            m.tiles(a - 1.1 * over[0], b + 1.1 * over[1], TOWER - 0.06, TOWER + 0.44, -1.12, 0.1, (over[0] > 0, over[1] > 0), 2)


def _opening(m, holes, t, wide, u0, u1, rows=2):
    holes.append(box(t - wide / 2, u0, t + wide / 2, u1))
    framed(m, t, wide / 2, u0, u1, 0.16, "glass", rows, 2)


def _return(m, length, short, foot):
    """The walls behind the terraces at the corners: a window on each floor, a little loggia at the very top of the short ones."""
    holes = []
    if short:
        _opening(m, holes, length / 2, 1.2, 6.5, 8.0)
        for s in (-0.7, 0.7):
            holes.append(arch(length / 2 + s, 0.5, 11.2, 0.5, 10.2))
            m.box("glass", length / 2 + s - 0.5, length / 2 + s + 0.5, 10.2, 11.7, 0.2, 0.22, "k")
    else:
        for u in (6.5, 10.15):
            _opening(m, holes, length / 2, 0.95, u, u + 1.3)
    if foot < 4:
        _opening(m, holes, length / 2, 0.95, foot + 1.2, foot + 2.6)
    return holes


def _small_balcony(m, a, b, u):
    """A blue wooden balcony with short turned bars above panels."""
    reach = 0.75
    m.box("wood", a, b, u - 0.12, u, -reach, 0.0, "k")
    for t in np.linspace(a + 0.35, b - 0.35, 4):
        m.box("wood", t - 0.08, t + 0.08, u - 0.4, u - 0.12, -reach * 0.8, 0.0, "uk")
    m.box("wood", a - 0.05, b + 0.05, u - 0.05, u + 0.08, -reach - 0.05, -reach + 0.08)
    m.box("wood", a, b, u + 0.08, u + 0.42, -reach + 0.02, -reach + 0.06)
    m.box("wood", a, b, u + 0.42, u + 0.48, -reach - 0.02, -reach + 0.09)
    m.box("wood", a - 0.05, b + 0.05, u + 0.9, u + 1.0, -reach - 0.05, -reach + 0.1)
    for t in np.arange(a + 0.12, b, 0.17):
        m.box("wood", t - 0.03, t + 0.03, u + 0.48, u + 0.9, -reach + 0.01, -reach + 0.07, "bu")
    for t in (a, b - 0.07):
        m.box("wood", t, t + 0.07, u, u + 0.45, -reach, 0.0, "k")
        m.box("wood", t, t + 0.07, u + 0.9, u + 1.0, -reach, 0.0, "k")


def _block_north(m, length):
    c, holes = length / 2, []
    for s in (-1, 1):
        _opening(m, holes, c + s * 16.45, 0.95, 10.1, 11.45)
        _opening(m, holes, c + s * 12.1, 1.05, 9.5, 11.45, 3)
        _small_balcony(m, c + s * 12.1 - 1.8, c + s * 12.1 + 1.8, 9.3)
        for x in (7.55, 8.75):
            _opening(m, holes, c + s * x, 0.62, 10.1, 11.3)
        _opening(m, holes, c + s * 4.0, 0.95, 10.1, 11.3)
    _opening(m, holes, c, 0.95, 10.1, 11.3)
    for t in (0, -4.0, 4.0, -8.15, 8.15, -12.1, 12.1, -16.45, 16.45):  # the floor behind the terrace
        _opening(m, holes, c + t, 1.0, 6.45, 8.0)
    # Between the balconies runs a row of blind arches on little columns.
    centres = [(0.0, 1.12), *((s * x, h) for x, h in ((2.05, 0.68), (4.0, 1.02), (5.95, 0.68), (8.15, 1.28)) for s in (-1, 1))]
    for x, h in centres:
        m.slab("plaster", arch(c + x, h + 0.1, 11.22, min(h, 0.72) + 0.1, 11.22).difference(arch(c + x, h - 0.03, 11.22, min(h, 0.72) - 0.03, 10.9)), -0.12, 0.0, back=False)
    for x in (-9.5, -6.75, -5.15, -2.85, -1.25, 1.25, 2.85, 5.15, 6.75, 9.5):
        m.turned("plaster", c + x, -0.1, [(0.15, 9.9), (0.15, 9.98), (0.1, 10.04), (0.09, 11.0), (0.14, 11.08), (0.16, 11.22)], 8)
    m.box("plaster", c - 9.9, c + 9.9, 9.76, 9.9, -0.32, 0.0, "k")
    m.box("plaster", c - 9.8, c + 9.8, 9.56, 9.76, -0.2, 0.0, "k")
    for t in np.linspace(c - 9.3, c + 9.3, 12):
        m.box("plaster", t - 0.2, t + 0.2, 9.32, 9.56, -0.17, 0.0, "k")
    m.box("metal", c - 10.35, c - 10.25, 6.0, TOWER - 0.2, -0.13, -0.03, "k")
    return holes


def _block_south(m, length):
    c, holes = length / 2, []
    pitch = 2.2
    loggia = [arch(c + (k - 2) * pitch, pitch / 2 - 0.13, 11.45, pitch / 2 - 0.17, 10.05) for k in range(5)]
    holes += loggia + [box(c - 2.5 * pitch + 0.13, 10.05, c + 2.5 * pitch - 0.13, 11.45)]
    for k in range(6):
        column(m, c + (k - 2.5) * pitch, 0.12, 10.05, 11.45, 0.1, "plaster")
    walkway(m, c - 2.5 * pitch, c + 2.5 * pitch, 9.9, 12.6, 0.25, 2.0)
    for k in (-1.8, 0, 1.8):
        framed(m, c + k * pitch, 0.6, 10.0, 11.5, 2.0, "glass", 2, 2)
    for s in (-1, 1):
        for u in (10.15, 6.5):
            _opening(m, holes, c + s * 16.45, 1.2, u, u + 1.35)
            for x in (7.7, 8.85):
                _opening(m, holes, c + s * x, 0.55, u + 0.15, u + 1.15)
        _opening(m, holes, c + s * 12.2, 1.0, 10.15, 11.45)
        _opening(m, holes, c + s * 12.2, 1.05, 5.4, 7.9, 3)
        _small_balcony(m, c + s * 12.2 - 1.8, c + s * 12.2 + 1.8, 5.25)
        m.box("metal", c + s * 10.0 - 0.05, c + s * 10.0 + 0.05, 2.2, TOWER - 0.2, -0.13, -0.03, "k")
    for x in (-4.65, 0.0, 4.65):
        _opening(m, holes, c + x, 1.4, 6.4, 8.0)
    for x in (-16.45, -12.2, -8.3, 8.3, 12.2, 16.45):  # their heads look over the parapet
        _opening(m, holes, c + x, 1.0, 2.2, 3.6)
    return holes


def _hotel(side, name, photos, line, draw):
    _, holes = _hotel_holes(side)
    dark, low, top = (104, 92, 84), side["floor"], side["top"]
    rows = [BAYS] if side is NORTH else SOUTH_BAYS
    flat = [((a + b) / 2 - 1.7, (a + b) / 2 + 1.7, low, side["cap"] + 1.1, dark) for row in rows for a, b in zip(row, row[1:])]
    if side is SOUTH:
        flat += [(MID - 3.8, MID + 3.8, -5.0, _z(13.8), (160, 134, 120), 0.4), (MID - 1.3, MID + 1.3, low, _z(9.85), (60, 52, 48), 0.45)]
    flat += [(MID + t - 0.5, MID + t + 0.5, 10.1, 11.4, (46, 52, 70), 0.05) for t in (0, -4.0, 4.0, -8.2, 8.2, -12.1, 12.1, -16.4, 16.4)]
    if side is SOUTH:
        flat += [(MID + t - 0.65, MID + t + 0.65, 6.4, 7.9, (46, 52, 70), 0.05) for t in (-16.4, -12.1, -4.65, 0.0, 4.65, 12.1, 16.4)]
    flat += [(MID + s * 12.1 - 1.8, MID + s * 12.1 + 1.8, u, u + 1.1, HOTEL_BLUE, 0.7) for s in (-1, 1) for u in (9.2 if side is NORTH else 5.2,)]
    return {
        "name": name,
        "photos": photos,
        "line": line,
        "datum": HOTEL_ZERO,
        "eave": TOWER,
        "eaves": None,
        "wall": HOTEL_WHITE,
        "joinery": HOTEL_BLUE,
        "high": 0,
        "bands": [(-0.1, 43.0, -6.0, low, 0.06, "stone", (178, 156, 142))],
        "cuts": [*getattr(holes, "geoms", [holes]), box(-1, top, 45, 20)],
        "draw": draw,
        "flat": flat,
    }


def _hotel_side(m, f):
    paint(m, wood=HOTEL_BLUE)
    first, last = reach_of(f)
    for t in (23.3, f.length - 23.3):
        if first <= t <= last:
            _small_balcony(m, t - 1.3, t + 1.3, 5.25)


def _hotel_sides():
    out = []
    blue, stone = {"frame": "wood", "wide": 0.07, "panes": (2, 3)}, {"frame": "stone", "tone": (172, 150, 136), "wide": 0.18}
    for name, k, photos, south in (
        ("Hotel Cusco, side towards Calle del Medio", 3, ["Qhaswa Raymi 2025, Carnavales Cusco 02.jpg", "Qhaswa Raymi 2025, Carnavales Cusco 01.jpg"], True),
        ("Hotel Cusco, side of Calle Heladeros", 1, ["Plazoleta Espinar, Cusco 01.jpg"], False),
    ):
        a, b = HOTEL[k], HOTEL[(k + 1) % 4]
        length = float(np.hypot(*(b - a)))
        both = lambda ts: sorted({round(s, 2) for t in ts for s in (t, length - t)})
        first, last = (SOUTH, NORTH) if south else (NORTH, SOUTH)  # seen from the street, left to right
        tall, wide = both((12.6, 17.6, 23.0, 27.8, 31.6)), both((16.2, 20.2, 27.8, 31.6))
        doors = [t if south else length - t for t in (17.6, 23.0)]
        out.append({
            "name": name, "photos": photos, "line": (tuple(a), tuple(b)), "datum": HOTEL_ZERO, "eave": TOWER, "eaves": None, "wall": HOTEL_WHITE, "joinery": HOTEL_BLUE, "high": 0, "draw": _hotel_side,
            "bands": [(-0.05, FLUSH, -6, first["floor"], 0.06, "stone", (178, 156, 142)), (FLUSH, length - FLUSH, -6, -0.2, 0.05, "stone", (178, 156, 142)), (length - FLUSH, length + 0.05, -6, last["floor"], 0.06, "stone", (178, 156, 142))],
            "cuts": [_side_holes(first, length, True), _side_holes(last, length, False), box(-1, first["top"], FLUSH, 20), box(length - FLUSH, last["top"], length + 1, 20)],
            "openings": [
                *(("door", t, 1.5, 0, 2.1, HOTEL_BLUE, stone) for t in doors), *(("window", t, 0.75, 0.4, 2.9, HOTEL_BLUE, {**blue, "panes": (2, 5)}) for t in tall),
                *(("window", t, 1.25, 6.4, 8.0, HOTEL_BLUE, blue) for t in both((12.6,))), *(("window", t, 0.65, 6.6, 7.7, HOTEL_BLUE, blue) for t in wide), *(("window", t, 1.05, 5.35, 7.9, HOTEL_BLUE, blue) for t in both((23.3,))),
                *(("window", t, 0.95, 10.15, 11.45, HOTEL_BLUE, blue) for t in both((16.2, 20.2, 23.3, 27.8, 31.6))), *(("window", t, 0.85, 10.2, 11.7, HOTEL_BLUE, {**blue, "frame": None, "arched": True}) for t in both((11.95, 12.95))),
            ],
            "flat": [(s - 1.5, s + 1.5, e["floor"], e["cap"] + 1.0, (104, 92, 84)) for e, near in ((first, True), (last, False)) for s in ((x if near else length - x) for x in SIDE_ARCHES)] + [(t - 1.3, t + 1.3, 5.15, 6.25, HOTEL_BLUE, 0.75) for t in both((23.3,))],
        })
    return out


# ---------------------------------------------------------------- the west side of Plaza Regocijo

WEST = np.array([[-179.6, -129.6], [-214.3, -64.6]])
SKY = (62, 104, 196)


def _white_house():
    """White, three floors: shops, small windows, blue balconies. The way in at the left shows only in photo 042."""
    stone = {"frame": "stone", "tone": OLD, "wide": 0.16}
    blue = {"frame": "wood", "wide": 0.13, "panes": (2, 4), "reach": 0.42, "side": 0.28, "high": 1.0}
    return {
        "name": "White house, Plaza Regocijo",
        "photos": ["Plaza Regocijo, Cusco.jpg", "Cusco DSCF1121.jpg"],
        "line": (along(WEST, 42.0), along(WEST, 54.4)),
        "eave": 8.95,
        "wall": (238, 236, 230),
        "joinery": (46, 74, 128),
        "high": 0,
        "openings": [
            ("door", 1.15, 1.9, 0, 2.65, (44, 36, 32), {**stone}), ("shop", 5.9, 1.7, 0, 2.65, (44, 36, 32), {**stone, "inside": 2}), ("shop", 9.9, 1.6, 0, 2.65, (44, 36, 32), {**stone, "inside": 0}),
            ("window", 2.1, 0.9, 3.5, 4.9, (46, 74, 128), {"panes": (2, 2)}), ("window", 5.8, 0.95, 3.55, 4.7, (60, 60, 64), {"panes": (1, 1)}), ("window", 10.1, 1.05, 3.6, 4.8, (60, 60, 64), {"panes": (2, 2)}),
            ("french", 6.5, 1.0, 5.7, 8.0, (46, 74, 128), blue), ("french", 10.5, 0.95, 5.8, 7.9, (46, 74, 128), {**blue, "side": 0.14}),
        ],
    }


def _long_white():
    """The same white front goes on to the corner of Calle Garcilaso. Trees hide much of it in photo 042: the shops at 17.4,
    22.3 and 39.0 and the windows at 17.8 are read off it (to about 2 m), the other openings repeat them at the same rhythm."""
    stone = {"frame": "stone", "tone": OLD, "wide": 0.2}
    blue = {"frame": "wood", "wide": 0.13, "panes": (2, 4), "reach": 0.42, "side": 0.2, "high": 1.0}
    night, navy = (44, 36, 32), (46, 74, 128)
    return {
        "name": "Long white house, Plaza Regocijo",
        "photos": ["Cusco DSCF1121.jpg", "Museo de la Casa Garcilaso, Cusco 02.jpg"],
        "line": (tuple(WEST[0]), along(WEST, 42.0)),
        "wall": (238, 236, 230),
        "joinery": navy,
        "high": 0,
        "eaves": PALE_EAVE,
        "openings": [
            *(("shop", t, 1.9, 0, 2.75, night, {**stone, "inside": k}) for k, t in enumerate((17.4, 22.3, 39.0))), *(("door", t, 1.4, 0, 2.6, night, stone) for t in (6.0, 11.5, 30.0)),
            *(("window", t, 1.05, 3.7, 5.2, navy, {"panes": (2, 2)}) for t in (9.4, 17.8, 30.8)), *(("french", t, 1.0, 5.8, 8.05, navy, blue) for t in (5.2, 9.4, 13.6, 17.8, 22.2, 26.5, 30.8, 35.0, 39.2)),
        ],
    }


GARCILASO_NORTH = ((-201.7, -143.2), (-179.6, -129.6))


def _garcilaso_north():
    """Its side up Calle Garcilaso: blue windows with iron balconies, a high wall over them with an oval window near the corner,
    a tall stone doorway (right edge of photos 071 and 072). Counted there, but seen so obliquely that places are good to 2 m only.
    The house's roof is one plane in the model; in the photo it steps down about 1.5 m some 9 m from the corner."""
    far = 25.95
    iron = {"rail": "iron", "frame": "wood", "wide": 0.1, "panes": (2, 4), "reach": 0.45, "from": "street"}
    old, dark, navy = {"frame": "stone", "tone": (134, 112, 96), "wide": 0.22}, (52, 46, 44), (44, 66, 132)
    return {
        "name": "White house with iron balconies, Calle Garcilaso",
        "photos": ["Museo de la Casa Garcilaso, Cusco 02.jpg", "Museo de la Casa Garcilaso, Cusco 01.jpg"],
        "line": GARCILASO_NORTH,
        "wall": (238, 236, 230),
        "joinery": navy,
        "base": "stone",
        "high": 0.9,
        "base_tone": (138, 118, 104),
        "eaves": {**PALE_EAVE, "beams": (150, 134, 118)},
        "openings": [
            *(("french", far - s, 1.0, 3.3, 5.45, navy, iron) for s in (2.4, 6.0, 9.5, 13.0, 16.5, 20.0, 23.5)),
            ("shop", far - 8.2, 1.4, 0, 2.5, dark, {**old, "inside": 3}), ("gate", far - 12.8, 1.6, 0, 2.6, dark, {**old, "wide": 0.32}), *(("door", far - s, 1.1, 0, 2.3, dark, old) for s in (15.9, 18.8, 22.0)),
        ],
        "cuts": [OVAL_NORTH],
        "draw": _garcilaso_north_top,
    }


OVAL_NORTH = scale(Point(21.5, 6.9).buffer(0.38), 0.8, 1.0)


def _garcilaso_north_top(m, f):
    m.slab("glass", OVAL_NORTH, 0.12, 0.14, back=False)


YELLOW, LONG = (240, 222, 172), 19.27
YELLOW_EAVE = 8.56  # where the neighbour's roof ends; this house goes on to 11.9


def _yellow_top(m, f):
    paint(m, wood=SKY, plaster=YELLOW)
    rail_and_floor(m, 0.1, LONG + 0.2, 5.1, 0.95, high=0.95, posts=2.7, gap=0.28, scroll=True)
    high, depth, rise = 11.9, 9.0, 2.0
    holes = balcony(m, 5.8, 15.1, 8.2, 11.5, 8, "arched", [7.6, 10.4, 13.2])
    for t in (4.2, 17.2):
        rail_and_floor(m, t - 1.35, t + 1.35, 8.35, 0.9, high=0.95, posts=1.4, gap=0.28, scroll=True)
        holes.append(box(t - 0.55, 8.4, t + 0.55, 10.7))
        door(m, t, 0.55, 8.4, 10.7, 0.0, 2, 3)
        m.slab("wood", box(t - 0.68, 8.35, t + 0.68, 10.83).difference(holes[-1]), -0.06, 0.02, back=False)
        m.box("wood", t - 0.78, t + 0.78, 10.83, 10.95, -0.12, 0.0, "k")
    m.slab("plaster", box(0, YELLOW_EAVE, LONG, high).difference(unary_union(holes)), 0.0, 0.25, back=False)
    a, b = np.array(WEST, float)
    way = (b - a) / np.hypot(*(b - a))
    start, back = np.array(along(WEST, 54.4)), np.array([-way[1], way[0]]) * depth
    gable = lambda p: Polygon([(0, 6.0), (p, 6.0), (p, high), (p / 2, high + rise), (0, high)])
    for p, q, tone in ((start + back, start, (168, 112, 88)), (start + way * LONG, start + way * LONG + back, YELLOW)):
        with on(m, p, q):
            paint(m, plaster=tone)
            m.slab("plaster", gable(depth), 0.0, 0.05, back=False)
    with on(m, start + way * LONG + back, start + back):
        paint(m, plaster=YELLOW)
        m.quad("plaster", [[0, 6, 0], [LONG, 6, 0], [LONG, high, 0], [0, high, 0]], [0, 0, -1], [[0, 6], [LONG, 6], [LONG, high], [0, high]])
    for d0, d1 in ((0.0, depth / 2), (depth, depth / 2)):
        slope = np.hypot(depth / 2, rise)
        corners = [[-0.3, high, d0], [LONG + 0.3, high, d0], [LONG + 0.3, high + rise, d1], [-0.3, high + rise, d1]]
        m.quad("roof", corners, [0, 1, -0.44 if d1 > d0 else 0.44], [[0, 0], [LONG, 0], [LONG, slope], [0, slope]], np.array([1.0, 0.82, 0.72]))
    edge(m, 0.0, LONG, high)
    paint(m, wood=(120, 70, 50))
    for t in (0.9, 3.3, 5.5, 13.8, 16.5, 18.4):  # flower pots under the balcony
        m.turned("wood", t, -0.12, [(0.08, 4.15), (0.15, 4.4), (0.17, 4.45)], 6)


def _yellow_house():
    tall = {"frame": "wood", "wide": 0.13, "panes": (2, 3)}
    return {
        "name": "Yellow house with the long balcony, Plaza Regocijo",
        "photos": ["Plaza Regocijo, Cusco.jpg", "Plaza regocijo, Cusco 01.jpg", "Plaza regocijo, Cusco 02.jpg"],
        "line": (along(WEST, 54.4), tuple(WEST[1])),
        "eave": YELLOW_EAVE,
        "eaves": None,
        "wall": YELLOW,
        "joinery": SKY,
        "base": "stone",
        "high": 2.7,
        "base_tone": (142, 118, 102),
        "openings": [("door", 15.0, 1.3, 0, 2.5, (70, 44, 34), {"frame": "stone", "tone": OLD, "wide": 0.2}), *(("window", t, 1.05, 5.15, 7.5, SKY, tall) for t in (3.5, 6.8, 11.85, 14.95))],
        "draw": _yellow_top,
        "flat": [(0, LONG, YELLOW_EAVE - 0.3, 11.9, YELLOW, 0.02), (5.8, 15.1, 8.1, 9.6, SKY, 0.85), (5.8, 15.1, 9.6, 11.5, (70, 90, 130), 0.8), (0.1, LONG, 5.0, 6.0, (100, 116, 160), 0.9), *((-0.5, LONG + 0.5, 11.7 + 0.4 * k, 12.12 + 0.4 * k, (158, 112, 90), 0.5 - 0.95 * k) for k in range(5))],
    }


# ---------------------------------------------------------------- the municipality (north side), drawn from the corner house in the same tile

TOWN_HALL = np.array([[-197.7, -60.1], [-148.9, -44.0]])
HALL_ZERO = (-196.55, -60.35, 0.14)  # the arcade floor, level with the pavement at the left end
STONEWARE = (168, 146, 132)


def _municipality(m):
    """Fourteen arches with small windows above, and a tall stone portal with a balcony and a stepped gable, right of the middle.

    city.py gives no fronts to buildings over a passage: its plain wall is taken out again and this one put in its place.
    Heights count from the arcade floor. Trees hide parts of the front in every photograph; the rhythm is regular.
    """
    spring, string, sill, top, face = 2.1, 3.75, 4.6, 7.77, -0.06
    hide(m, *TOWN_HALL)
    for p, q in (((-199.25, -58.15), (-197.71, -60.15)), ((-148.93, -43.97), (-148.08, -43.55))):  # the ends
        with on(m, p, q) as length:
            paint(m, stone=STONEWARE)
            m.slab("stone", box(0.0, -2.5, length, top), -0.05, 0.05)
    with on(m, *TOWN_HALL) as length:
        c = 28.8
        lower = [c + 4.5 + 3.1 * k for k in range(6)] + [c - 4.5 - 3.1 * k for k in range(8)]
        upper = [c + 3.5 + 1.55 * k for k in range(12)] + [c - 3.5 - 1.55 * k for k in range(16)]
        paint(m, plaster=(236, 232, 224), wood=(52, 40, 34), stone=STONEWARE, smooth=(176, 154, 140))
        walkway(m, 0.3, length - 0.3, 0.0, 3.8, 0.4, 4.2, well=(c - 1.6, c + 1.6, 1.5))
        paint(m, smooth=(104, 90, 82))
        m.box("smooth", 0.3, c - 1.3, 0.0, 1.2, 4.12, 4.2, "k")
        m.box("smooth", c + 1.3, length - 0.3, 0.0, 1.2, 4.12, 4.2, "k")
        for t in lower:
            m.slab("smooth", box(t - 0.8, 1.0, t + 0.8, 2.75).difference(box(t - 0.5, 1.15, t + 0.5, 2.55)), 4.1, 4.2, back=False)
            framed(m, t, 0.5, 1.15, 2.55, 4.18, "glass", 2, 2)
        m.slab("smooth", box(c - 1.5, 0.0, c + 1.5, 3.4).difference(box(c - 1.05, 0.0, c + 1.05, 3.0)), 4.05, 4.2, back=False)
        paint(m, wood=(40, 56, 120))
        framed(m, c, 1.05, 0.0, 3.0, 4.19, "door", 5, 4)
        paint(m, stone=STONEWARE, smooth=(176, 154, 140))
        steps(m, c - 1.6, c + 1.6, -0.95, 0.0, 5, -0.35, 0.3)
        # The wall: arches below, small arched windows above.
        holes = [arch(t, 1.25, spring, 1.25, 0.0) for t in lower]
        lights = [arch(t, 0.58, 5.8, 0.58, sill + 0.05) for t in upper]
        m.slab("stone", unary_union([box(0.0, 0.0, c - 2.9, top), box(c + 2.9, 0.0, length, top)]).difference(unary_union(holes + lights)), face, 0.4)
        paint(m, stone=(112, 94, 84))
        for a, b in ((0.0, c - 1.6), (c + 1.6, length)):
            m.slab("stone", box(a, -2.4, b, 0.0), face - 0.05, 0.4)
            m.box("smooth", a, b, -0.06, 0.02, face - 0.09, 0.42, "k")
        for t in lower:
            m.slab("smooth", arch(t, 1.45, spring, 1.45, spring).difference(arch(t, 1.25, spring, 1.25, spring - 1)), face - 0.04, face, back=False)
            for s in (-1, 1):
                m.box("smooth", *sorted((t + s * 1.22, t + s * 1.56)), spring - 0.14, spring, face - 0.07, 0.43)
        paint(m, wood=(46, 40, 38))
        for t in upper:
            m.slab("glass", arch(t, 0.58, 5.8, 0.58, sill + 0.05), 0.12, 0.14, back=False)
            m.box("wood", t - 0.02, t + 0.02, sill + 0.05, 6.35, 0.09, 0.12, "k")
            m.box("wood", t - 0.58, t + 0.58, 5.77, 5.83, 0.09, 0.12, "k")
        for t in upper:  # slender columns between the lights
            side = 1 if t > c else -1
            for s in (-0.775, 0.775) if t in (upper[0], upper[12]) else (0.775 * side,):
                m.turned("smooth", t + s, face - 0.02, [(0.16, sill), (0.1, sill + 0.16), (0.09, 5.58), (0.17, 5.8)], 6)
        for u, h, d in ((string, 0.14, 0.12), (sill - 0.1, 0.12, 0.1), (top - 0.75, 0.14, 0.08)):
            for a, b in ((0, c - 2.95), (c + 2.95, length)):
                m.box("smooth", a, b, u, u + h, face - d, face, "k")
        for a, b, over in ((0.0, c - 2.95, (1, 0)), (c + 2.95, length, (0, 1))):
            edge(m, a, b, top, 0.9, (228, 222, 210), (70, 50, 40), 0.7, over, 0.1)
        paint(m, metal=(40, 40, 42))
        for t in [(a + b) / 2 for a, b in zip(sorted(lower), sorted(lower)[1:]) if b - a < 3.2][::2]:
            m.box("metal", t - 0.02, t + 0.02, 3.55, 3.6, -0.5, face, "k")
            lamp(m, t, 2.6, -0.42)
        _hall_portal(m, c)


def _hall_portal(m, c):
    """The middle of the municipality: arch, balcony, gable. The outline of the gable is stepped off photo 047."""
    paint(m, stone=STONEWARE, smooth=(182, 160, 146), wood=(122, 56, 42), metal=(38, 38, 42))
    z, w = lambda y: (858 - y) / 62.5 * 1.07, 1.15 / 62.5
    outline = [(158, 262), (150, 262), (150, 238), (136, 238), (136, 214), (118, 214), (118, 146), (104, 146), (104, 118), (90, 118), (90, 100), (75, 100), (75, 70)]
    side = [(x * w, z(y)) for x, y in outline]
    front = Polygon([(c - 2.9, -2.4), *((c - x, u) for x, u in side), *((c + x, u) for x, u in side[::-1]), (c + 2.9, -2.4)])
    way, light, eye = arch(c, 1.63, 2.1, 1.6, -3.0), box(c - 0.62, 5.25, c + 0.62, 7.5), Point(c, z(212)).buffer(0.45)
    m.slab("stone", front.difference(unary_union([way, light, eye])), -0.3, 0.4)
    m.slab("smooth", arch(c, 1.95, 2.1, 1.92, 2.1).difference(way), -0.4, -0.3, back=False)
    m.slab("smooth", arch(c, 2.2, 2.1, 2.17, 2.1).difference(arch(c, 2.07, 2.1, 2.04, 1.0)), -0.44, -0.3, back=False)
    for s in (-1, 1):
        m.box("smooth", *sorted((c + s * 1.6, c + s * 2.3)), 1.95, 2.1, -0.43, 0.4)
        m.box("smooth", *sorted((c + s * 2.35, c + s * 2.85)), -2.4, 0.5, -0.4, -0.3, "k")
        m.box("smooth", *sorted((c + s * 0.95, c + s * 2.95)), 7.62, 7.8, -0.45, -0.3, "k")  # the cornice breaks over the door
        m.box("smooth", *sorted((c + s * 0.8, c + s * 1.0)), 5.2, 7.62, -0.38, -0.3, "k")
        m.box("smooth", *sorted((c + s * 0.8, c + s * 2.36)), z(222), z(212), -0.42, -0.3, "k")
        m.box("smooth", *sorted((c + s * 1.17, c + s * 1.59)), z(250), z(204), -0.44, -0.3, "k")
    for r, d in ((1.15, 0.45), (0.92, 0.4)):
        m.slab("smooth", arch(c, r, 7.62, r * 0.85, 7.62).difference(arch(c, r - 0.13, 7.62, (r - 0.13) * 0.85, 7.0)), -d, -0.3, back=False)
    m.slab("smooth", eye.buffer(0.18).difference(eye), -0.38, -0.3, back=False)
    m.box("smooth", c - 1.55, c + 1.55, z(76), z(66), -0.42, 0.45)
    m.box("smooth", c - 0.4, c + 0.4, z(128), z(112), -0.42, -0.3, "k")
    m.box("smooth", c - 0.2, c + 0.2, z(165), z(128), -0.38, -0.3, "k")
    framed(m, c, 0.62, 5.25, 7.5, 0.0, "door", 4, 2)
    # The balcony: a half round of stone with an iron rail.
    for u0, u1, r in ((4.35, 4.6, 0.55), (4.6, 4.85, 0.85), (4.85, 5.2, 1.15)):
        ring = [(c + r * 1.15 * np.cos(a), -0.3 - r * 0.8 * np.sin(a)) for a in np.linspace(0, np.pi, 13)]
        for (t0, d0), (t1, d1) in zip(ring, ring[1:]):
            m.quad("smooth", [[t0, u0, d0], [t1, u0, d1], [t1, u1, d1], [t0, u1, d0]], [((t0 + t1) / 2 - c) / r, 0, (d0 + d1) / 2 + 0.3], [[t0, u0], [t1, u0], [t1, u1], [t0, u1]])
            for u, n in ((u0, -1), (u1, 1)):
                m.quad("smooth", [[t0, u, d0], [t1, u, d1], [c, u, -0.3], [c, u, -0.3]], [0, n, 0], [[t0, d0], [t1, d1], [c, 0], [c, 0]])
    for a in np.linspace(0.0, np.pi, 19):
        t, d = c + 1.27 * np.cos(a), -0.3 - 0.87 * np.sin(a)
        m.box("metal", t - 0.012, t + 0.012, 5.2, 6.2, d - 0.012, d + 0.012, "bu")
    ring = [(c + 1.27 * np.cos(a), -0.3 - 0.87 * np.sin(a)) for a in np.linspace(0, np.pi, 13)]
    for (t0, d0), (t1, d1) in zip(ring, ring[1:]):
        for u in (5.3, 6.2):
            m.quad("metal", [[t0, u - 0.025, d0], [t1, u - 0.025, d1], [t1, u + 0.025, d1], [t0, u + 0.025, d0]], [t0 + t1 - 2 * c, 0, d0 + d1 + 0.6], [[0, 0], [1, 0], [1, 0.1], [0, 0.1]])
    m.turned("smooth", c, 0.05, [(0.34, z(66)), (0.34, z(60)), (0.16, z(52)), (0.13, z(40)), (0.29, z(34)), (0.25, z(28)), (0.09, z(20)), (0.05, z(2))], 8)
    m.turned("metal", c, 0.05, [(0.035, z(2)), (0.025, z(2) + 3.2)], 6)


# ---------------------------------------------------------------- corner of San Juan de Dios and Santa Teresa

SAN_JUAN = np.array([[-230.0, -62.1], [-216.1, -57.2]])
SANTA_TERESA = np.array([[-216.1, -57.2], [-230.5, -32.9]])
TURQUOISE, PALE = (84, 156, 206), (236, 228, 206)  # painted as plaster: tinted wood would come out too green


def _shutters(m, t, half, u0, u1):
    """The two leaves of a door, folded back against the wall."""
    for s in (-1, 1):
        a, b = sorted((t + s * (half + 0.05), t + s * (half + 0.62)))
        m.box("plaster", a, b, u0, u1, -0.09, -0.03)
        m.box("plaster", a + 0.08, b - 0.08, u0 + 0.12, (u0 + u1) / 2 - 0.05, -0.11, -0.09, "k")
        m.box("plaster", a + 0.08, b - 0.08, (u0 + u1) / 2 + 0.05, u1 - 0.12, -0.11, -0.09, "k")


def _corner_top(m, f):
    reach, u, top = 0.9, 5.1, 8.15
    over = reach * 1.22  # the streets meet at 79 degrees, so the two sides run on a little further
    _municipality(m)
    paint(m, plaster=TURQUOISE)
    glazed(m, -over, 4.4, u, top, reach, 6, (False, True), 1.15, 0.5, "plaster")
    m.box("plaster", -over - 0.02, -over + 0.12, u, top, -reach - 0.04, -reach + 0.1)
    m.tiles(-over - 0.43, 4.7, top - 0.02, top + 0.5, -reach - 0.35, 0.0, (True, True))
    _shutters(m, 2.6, 0.6, f.street(2.6) + 0.05, f.street(2.6) + 2.55)
    with on(m, *SAN_JUAN) as length:
        glazed(m, length - 3.4, length + over, u, top, reach, 4, (True, False), 1.15, 0.5, "plaster")
        m.tiles(length - 3.7, length + over + 0.43, top - 0.02, top + 0.5, -reach - 0.35, 0.0, (True, True))


def _corner_side(m, f):
    paint(m, plaster=TURQUOISE)
    _shutters(m, 3.4, 0.6, f.street(3.4) + 0.05, f.street(3.4) + 2.55)


def _corner_house():
    look = {"frame": "stone", "tone": OLD, "wide": 0.1}
    common = {"photos": ["Plaza Regocijo, Cusco.jpg", "Plaza regocijo, Cusco 01.jpg", "Plaza regocijo, Cusco 02.jpg"], "datum": HALL_ZERO, "eave": 9.1, "wall": PALE, "joinery": TURQUOISE, "base": "stone", "high": 0.9, "base_tone": (142, 118, 102)}
    cream = {"frame": "wood", "wide": 0.1, "panes": (2, 3), "reach": 0.5, "side": 0.4, "high": 0.95}
    deep = (44, 62, 140)
    return [
        {**common, "name": "Corner with the turquoise balcony, San Juan de Dios", "line": (along(SAN_JUAN, 5.0), tuple(SAN_JUAN[1])), "openings": [("shop", 3.4, 1.2, 0, 2.6, TURQUOISE, {**look, "inside": 1})], "draw": _corner_side},
        {
            **common, "name": "Corner with the turquoise balcony, Santa Teresa", "line": (along(SANTA_TERESA, 0), along(SANTA_TERESA, 14.2)), "draw": _corner_top,
            "openings": [("shop", 2.6, 1.2, 0, 2.6, TURQUOISE, {**look, "inside": 2}), ("window", 8.6, 1.0, 5.6, 7.2, (70, 62, 56), {"frame": "wood", "wide": 0.08, "panes": (2, 3)})],
            "flat": [(-0.9, 4.4, 5.0, 6.25, TURQUOISE, 0.9), (-0.9, 4.4, 6.25, 8.15, (110, 140, 150), 0.85)],
        },
        {
            **common, "name": "Yellow house with blue balconies, Santa Teresa", "line": (along(SANTA_TERESA, 14.2), tuple(SANTA_TERESA[1])), "wall": (240, 220, 160), "joinery": deep, "high": 0.7,
            "openings": [("door", 3.0, 1.2, 0, 2.5, TURQUOISE, look), ("door", 7.2, 1.2, 0, 2.5, (60, 44, 36), look), ("door", 11.3, 1.2, 0, 2.5, (60, 44, 36), look), *(("french", t, 0.95, 5.9, 8.0, deep, cream) for t in (3.1, 7.2, 11.3))],
        },
    ]


# ---------------------------------------------------------------- the east side: stone arches at the corner of Espaderos

EAST = np.array([[-141.5, -58.6], [-132.8, -72.4]])
EAST_ZERO = (-137.65, -65.8, 0.0)  # both fronts of this house count from the street in the middle of the one on the square
SANDY = (186, 158, 126)
PILLARS = [2.35, 5.6, 8.85, 12.1]


def _east_arches():
    return [arch(t, 1.12, 3.05, 1.12, -2.0) for t in PILLARS]


def _east(m, f):
    paint(m, stone=SANDY, smooth=SANDY, plaster=WHITE, wood=(60, 76, 130))
    wall = unary_union([box(-0.04, -2, f.length, 4.95), box(-0.04, 4.95, 1.25, 7.1)])
    m.slab("stone", wall.difference(unary_union(_east_arches())), -0.06, 0.5)
    for a, b in zip([-0.04, *(t + 1.12 for t in PILLARS)], [*(t - 1.12 for t in PILLARS), f.length]):
        m.box("smooth", a, b, 2.92, 3.05, -0.12, 0.55, "k")
    m.box("smooth", -0.08, f.length, 4.9, 5.05, -0.14, 0.0, "k")
    m.box("smooth", -0.04, f.length, 8.32, 8.42, -0.07, 0.0, "k")
    a, b, deep = 0.9, f.length - 0.6, 2.7
    paint(m, plaster=(150, 128, 106))  # in shade
    ga, gb = f.street(a) + 0.03, f.street(b) + 0.03
    m.quad("paving", [[a, ga, 0], [b, gb, 0], [b, gb, deep], [a, ga, deep]], [0, 1, 0], [[a, 0], [b, 0], [b, deep], [a, deep]])
    m.quad("plaster", [[a, gb, deep], [b, gb, deep], [b, 4.6, deep], [a, 4.6, deep]], [0, 0, -1], [[a, gb], [b, gb], [b, 4.6], [a, 4.6]])
    m.quad("plaster", [[a, 4.6, 0.5], [b, 4.6, 0.5], [b, 4.6, deep], [a, 4.6, deep]], [0, -1, 0], [[a, 0], [b, 0], [b, 2], [a, 2]])
    for t, s in ((a, 1), (b, -1)):
        m.quad("plaster", [[t, gb, 0.4], [t, gb, deep], [t, 4.6, deep], [t, 4.6, 0.4]], [s, 0, 0], [[0, 0], [2, 0], [2, 4], [0, 4]])
    paint(m, wood=(52, 44, 42))
    for k, t in enumerate(PILLARS):  # shop windows behind the arches
        g = f.street(t) + 0.03
        framed(m, t, 1.1, g, g + 2.7, deep, "door" if k == 0 else "glass", 2 + (k == 0) * 2, 3)


def _east_side():
    blue = {"frame": "wood", "wide": 0.14, "panes": (2, 3), "reach": 0.16, "side": 0.02, "high": 0.95}
    return {
        "name": "House on stone arches, corner of Espaderos",
        "photos": ["Altstadt Cusco Peru 88.jpg", "Plaza regocijo, Cusco 01.jpg", "Plaza regocijo, Cusco 02.jpg"],
        "line": (tuple(EAST[0]), tuple(EAST[1])),
        "datum": EAST_ZERO,
        "eave": 11.0,
        "wall": (240, 234, 214),
        "joinery": (52, 78, 152),
        "high": 0,
        "openings": [("french", t, 1.15, u, u + 2.05, (52, 78, 152), blue) for t in (3.95, 8.6, 13.1) for u in (5.1, 8.5)],
        "cuts": [p.buffer(0.03) for p in _east_arches()],
        "draw": _east,
        "flat": [(0, 16.3, -2, 4.95, SANDY), *((t - 1.1, t + 1.1, -0.8, 3.9, (84, 72, 62)) for t in PILLARS)],
    }


ARCHED = [(2.4, 1.15, 2.75), (5.8, 1.4, 3.0), (9.2, 1.9, 3.0)]  # doors on Espaderos: middle, width, height


def _door_sides(m, f):
    """city.py leaves the thickness of the wall open around arched doors that stand in masonry."""
    paint(m, smooth=(150, 122, 98))
    for t, wide, high in ARCHED:
        shape = arch(t, wide / 2, f.street(t) + high - wide / 2, wide / 2, f.street(t) - 0.05)
        m.slab("smooth", shape.buffer(0.04).difference(shape), -0.02, 0.27)


def _east_espaderos():
    """The same house from Espaderos: rough stone with arched doors, blue balustrades above (photos 089 and Strato Espaderos)."""
    blue = {"frame": "wood", "wide": 0.12, "panes": (2, 3), "reach": 0.2, "side": 0.04, "high": 1.0}
    deep, stone = (38, 66, 150), {"frame": "stone", "tone": (150, 122, 98), "wide": 0.22}
    line = np.array([[-121.5, -45.2], [-141.5, -58.6]])
    return {
        "name": "House on stone arches, Espaderos side",
        "photos": ["Calle Espaderos, Cusco.jpg", "Strato Espaderos (Kusko) 01.jpg"],
        "line": (along(line, 0), along(line, 12.0)),
        "datum": EAST_ZERO,
        "eave": 11.0,
        "wall": (236, 232, 220),
        "joinery": deep,
        "base": "rubble",
        "high": 4.6,
        "base_tone": (170, 138, 108),
        "openings": [
            *((kind, t, wide, 0, high, tone, {**stone, "arched": True, "inside": 1}) for kind, tone, (t, wide, high) in zip(("door", "gate", "shop"), ((50, 60, 110), (52, 42, 38), (60, 46, 38)), ARCHED)),
            *(("french", t, 1.05, u, u + 2.0, deep, blue) for t in (1.7, 5.5, 8.9) for u in (5.1, 8.35)),
        ],
        "draw": _door_sides,
    }


# ---------------------------------------------------------------- Espaderos, north side: blue balconies

# Along the street from the corner stone, which photo 105 shows about 8 m before the barred window of photo 089.
ESPADEROS = np.array([[-144.4, -50.5], [-124.7, -41.7], [-121.3, -37.9]])
CORNER = np.array([[-147.4, -44.7], [-144.4, -50.5]])  # the end of the house towards the square
INDIGO = (42, 72, 142)


def _hood(m, a, b, u, reach):
    """The projecting beam and little roof over a balcony."""
    for k, (h, d) in enumerate(((0.1, 0.0), (0.1, 0.07), (0.12, 0.16))):
        m.box("wood", a - d, b + d, u + k * 0.1, u + k * 0.1 + h, -reach - d, 0.0, "k")
    for t in np.arange(a + 0.2, b, 0.55):
        m.box("wood", t - 0.05, t + 0.05, u - 0.14, u, -reach + 0.05, 0.0, "uk")


def _espaderos_balconies(m, f):
    floor, top, reach = 3.5, 5.95, 0.95
    paint(m, wood=INDIGO)
    open_gallery(m, -reach, 7.2, floor, top, reach, 4, (False, True), 1.0, 0.13, 0.9)
    with on(m, *CORNER) as length:  # the gallery goes on round the corner
        open_gallery(m, 0.8, length + reach, floor, top, reach, 3, (True, False), 1.0, 0.13, 0.9)
        m.box("wood", length + reach - 0.14, length + reach + 0.02, floor, top, -reach - 0.02, -reach + 0.14)
    for a, b, out in ((7.6, 9.8, 0.62), (10.6, 14.2, 0.85)):
        rail_and_floor(m, a, b, floor, out, high=1.0, posts=1.6)
        _hood(m, a - 0.1, b + 0.1, top - 0.45, out + 0.05)
        paint(m, metal=(34, 40, 70))
        for t in (a + 0.05, b - 0.05):
            m.box("metal", t - 0.012, t + 0.012, floor + 1.0, top - 0.45, -out + 0.03, -out + 0.054, "bu")
    # The little balustrade over the narrow stone door.
    t, u = 13.2, 2.45
    m.box("wood", t - 0.55, t + 0.55, u - 0.12, u, -0.42, 0.0, "k")
    m.box("wood", t - 0.55, t + 0.55, u + 0.72, u + 0.8, -0.42, -0.34)
    for s in np.linspace(t - 0.48, t + 0.48, 6):
        m.turned("wood", s, -0.38, [(0.03, u), (0.05, u + 0.2), (0.025, u + 0.42), (0.05, u + 0.6), (0.03, u + 0.72)], 6)
    for s in (t - 0.52, t + 0.52):
        m.box("wood", s - 0.03, s + 0.03, u + 0.72, u + 0.8, -0.4, 0.0, "k")
        m.box("wood", s - 0.02, s + 0.02, u, u + 0.72, -0.2, -0.16, "bu")
    paint(m, smooth=(126, 108, 98))
    for t, half, h in ((4.2, 0.85, 2.6), (10.1, 0.6, 2.55), (13.2, 0.5, 2.0)):  # stone lintels and capitals
        g = max(f.street(t - half), f.street(t + half))
        m.box("smooth", t - half - 0.42, t + half + 0.42, g + h + 0.12, g + h + 0.42, -0.14, 0.0, "k")
        m.box("smooth", t - half - 0.5, t + half + 0.5, g + h + 0.42, g + h + 0.52, -0.22, 0.0, "k")


def _espaderos():
    stone = {"frame": "stone", "tone": (126, 108, 98), "wide": 0.32}
    tall = {"frame": "wood", "wide": 0.12, "panes": (2, 4)}
    common = {"photos": ["Calle Espaderos, Cusco.jpg", "Strato Espaderos (Kusko) 01.jpg", "Plaza regocijo, Cusco 02.jpg", "Altstadt Cusco Peru 88.jpg"], "wall": WHITE, "joinery": INDIGO, "base": "rubble", "high": 0.95}
    dark = (44, 36, 34)
    return [
        {
            **common, "name": "Blue balconies, Espaderos", "line": (tuple(ESPADEROS[0]), tuple(ESPADEROS[1])),
            "openings": [
                ("shop", 4.2, 1.7, 0, 2.6, (60, 40, 32), {**stone, "inside": 1}), ("grille", 8.0, 1.05, 0.55, 2.45, INDIGO, {**stone, "wide": 0.16}),
                ("shop", 10.1, 1.15, 0, 2.55, dark, {**stone, "inside": 3}), ("door", 13.2, 0.95, 0, 2.0, (60, 42, 34), {**stone, "wide": 0.22}), ("window", 13.2, 0.85, 2.5, 3.2, INDIGO, {"panes": (2, 1)}),
                ("shutter", 16.0, 0.7, 1.9, 3.3, INDIGO, {}), ("shop", 18.2, 1.3, 0, 2.3, (60, 42, 34), {**stone, "wide": 0.16, "inside": 1}),
                *(("window", t, wide, 3.55, 5.45, INDIGO, tall) for t, wide in ((3.5, 1.15), (8.7, 0.95), (11.6, 0.95), (13.2, 0.95))), ("french", 18.3, 1.0, 3.5, 5.4, INDIGO, {**tall, "reach": 0.7, "side": 0.6, "high": 1.0, "rail": "iron"}),
            ],
            "bands": [(-0.05, 1.9, -1.5, 2.9, 0.07, "stone", (134, 116, 104))],
        },
        {
            **common, "name": "Blue balconies, end towards the square", "line": (tuple(CORNER[0]), tuple(CORNER[1])),
            "openings": [("door", 3.6, 0.95, 0, 2.2, dark, {**stone, "wide": 0.12}), ("window", 3.4, 1.1, 3.55 - 0.72, 5.45 - 0.72, INDIGO, tall)],
        },
        {
            **common, "name": "Blue balconies, Espaderos, last bay", "line": (tuple(ESPADEROS[1]), tuple(ESPADEROS[2])),
            "openings": [("door", 2.3, 1.1, 0, 2.3, (60, 42, 34), {**stone, "wide": 0.16}), ("window", 2.3, 0.9, 4.0, 5.6, INDIGO, tall)],
        },
    ]


def covered(m, number, up, plan, draws):
    """Give fronts to a building over a passage, which city.describe leaves without: when its turn comes in this tile,
    draw it as an ordinary house with the fronts of `plan` on its walls, its eaves `up` above the street of the first."""
    import city
    import fronts

    kind, passage, tops, white = type(m), [], [], linear(*plan[0]["wall"]) / linear(*PLAIN["plaster"])

    def wall(w, a, b, **more):
        length = float(np.hypot(*(b - a)))
        t = np.linspace(0, length, max(2, int(length / 1.5) + 1))
        s = (a + (b - a) / length * t[:, None] - w["a"]) @ w["along"]
        return {**w, "a": a, "along": (b - a) / length, "length": length, "t": t, "ground": np.interp(s, w["t"], w["ground"]), "holes": [], "balconies": [], **more}

    def building(b):
        if b["number"] != number:
            return kind.building(m, b)
        if b["low"] is not None:
            passage.append(b)
            return None
        walls = []
        for w in b["walls"]:
            a, z = w["a"], w["a"] + w["along"] * w["length"]
            front = next((p for p in plan if np.hypot(*(np.array(p["line"][0]) - a)) < 0.6 and np.hypot(*(np.array(p["line"][1]) - z)) < 0.6), None)
            if front is None:
                walls.append({**w, "holes": [], "balconies": [], "wall": white})
                continue
            front = {**front, "ref": float(np.interp(w["length"] / 2, w["t"], w["ground"]))}
            if front["name"] == plan[0]["name"]:
                tops.append(front["ref"] + up)
            fronts.DRAW[front["name"]] = draws.get(front["name"])
            new = wall(w, a, z, kind="street", front=front, shift=0.0, wall=linear(*front["wall"]) / linear(*PLAIN["plaster"]), rules={**w["rules"], "base": front["base"], "high": front["high"]})
            city.real(front, new, 0.0, lambda s, new=new: float(np.interp(s, new["t"], new["ground"])), front["joinery"])
            walls.append(new)
        top = tops[0]
        kind.building(m, {**b, "flat": False, "top": top, "walls": walls})
        for p in passage:  # what stands over the passage itself
            for strip in getattr(p["piece"].difference(b["piece"].buffer(0.02)), "geoms", [p["piece"].difference(b["piece"].buffer(0.02))]):
                if strip.area < 0.5:
                    continue
                ring = np.array(city.orient(strip).exterior.coords)
                near = b["piece"].buffer(0.1)
                sides = [wall(p["walls"][0], q, r, kind="street", front=None, wall=white, rules={"base": "smooth", "high": 0.0}) for q, r in zip(ring, ring[1:]) if np.hypot(*(r - q)) > 0.3 and not near.contains(Point((q + r) / 2))]
                kind.building(m, {**p, "piece": strip, "top": top, "walls": sides})

    m.building = building


def _beside_espaderos(m, f):
    plan = _espaderos()
    covered(m, 584984491, 6.2, plan, {plan[0]["name"]: _espaderos_balconies})


def _espaderos_end():
    """The low cream house between the blue balconies and the Plaza de Armas."""
    line = np.array([[-121.3, -37.9], [-108.5, -25.8]])
    dark, stone = (56, 44, 38), {"frame": "stone", "tone": OLD, "wide": 0.2}
    return {
        "name": "Low cream house, Espaderos",
        "photos": ["Strato Espaderos (Kusko) 01.jpg"],
        "line": (tuple(line[0]), (-114.9, -31.9)),
        "eave": 5.9,
        "wall": (236, 222, 184),
        "joinery": dark,
        "base": "smooth",
        "high": 2.5,
        "base_tone": (150, 126, 106),
        "openings": [*(("door", t, 1.25, 0, 2.3, (96, 58, 38), stone) for t in (1.7, 4.4, 7.1)), *(("grille", t, 0.95, 3.1, 4.9, dark, {"panes": (2, 3)}) for t in (1.7, 4.4, 7.1))],
        "draw": _beside_espaderos,
    }


# ---------------------------------------------------------------- Portal Espinar and the north-west side of Calle Mantas

# One stone arcade runs down Portal Espinar and round the corner, under several houses. Heights of the three at the corner
# count from the pavement there, which photo 033 shows with people on it. The string course runs round the corner at one
# level; the arches towards Espinar stand on a wall, those in Calle Mantas on a low base that the falling street lays bare.
ESPINAR = np.array([[-88.4, -132.2], [-60.9, -178.9]])
MANTAS = np.array([[-60.9, -178.9], [-40.1, -163.7]])
CORNER_ZERO = (-61.7, -178.7, 0.0)
ANDESITE, DARK_WOOD = (132, 114, 102), (50, 41, 38)
STONE_TOP, ROOF_AT = 4.3, 8.05  # top of the stone storey, eaves
ARCHES = [1.3 + 2.65 * k for k in range(7)]  # Espinar, from t = 32.2 on that wall
MANTAS_ARCHES = [5.04 + 2.68 * k for k in range(8)]


def taller(m, a, b, low, high, depth, rise, front, side, holes=(), **eave):
    """The part of a house that stands above its neighbour's eaves on the same outline: wall, gables, roof."""
    paint(m, plaster=front)
    m.slab("plaster", box(a, low, b, high).difference(unary_union(list(holes))), 0.0, 0.25, back=False)
    paint(m, plaster=side)
    for t, s in ((a, -1), (b, 1)):
        m.quad("plaster", [[t, low, 0], [t, low, depth], [t, high, depth], [t, high, 0]], [s, 0, 0], [[0, low], [depth, low], [depth, high], [0, high]])
        m.quad("plaster", [[t, high, 0], [t, high, depth], [t, high + rise, depth / 2], [t, high + rise, depth / 2]], [s, 0, 0], [[0, 0], [depth, 0], [depth / 2, rise], [depth / 2, rise]])
    for d, s in ((0.0, -1), (depth, 1)):
        slope = np.hypot(depth / 2, rise)
        m.quad("roof", [[a - 0.25, high, d], [b + 0.25, high, d], [b + 0.25, high + rise, depth / 2], [a - 0.25, high + rise, depth / 2]], [0, 1, 0.44 * s], [[0, 0], [b - a, 0], [b - a, slope], [0, slope]], np.array([0.9, 0.74, 0.66]))
    edge(m, a, b, high, **eave)


def _arcade_holes(centres, half, spring, foot, corner=None):
    return [arch(c, half, spring, half * 0.97, foot) for c in centres] + [box(centres[0] - half, foot, centres[-1] + half, spring)] + ([corner] if corner else [])


def _stone_arcade(m, a, b, centres, half, spring, foot, top, corner=None, grade=None):
    """Arches of dressed stone on columns over a low wall, and the string course above, from a to b."""
    paint(m, smooth=ANDESITE, stone=ANDESITE)
    holes = unary_union(_arcade_holes(centres, half, spring, foot, corner))
    if grade:  # down Mantas the columns stand directly on sloping paving, also one at the left join
        m.slab("smooth", box(a, spring, b, top).difference(holes), -0.06, 0.5)
        columns = [(a, 0.21)]
    else:
        m.slab("smooth", box(a, -3.0, b, top - 0.05).difference(holes), -0.06, 0.5, back=False)
        m.box("smooth", centres[0] - half, centres[-1] + half, foot - 0.12, foot + 0.02, -0.12, 0.55)
        columns = []
    columns += [((p + q) / 2, 0.21 if grade else min(0.24, (q - p) / 2 - half + 0.03)) for p, q in zip(centres, centres[1:])]
    for t, r in columns:
        column(m, t, 0.25, grade(t) - 0.06 if grade else foot, spring, r)
        for s in (-1, 1):  # scrolls of the capitals
            m.box("smooth", t + s * 0.28 - 0.07, t + s * 0.28 + 0.07, spring - 0.26, spring - 0.08, -0.06, 0.56)
    for k, d in enumerate((0.1, 0.17, 0.12)):
        m.box("smooth", a, b, top - 0.12 + k * 0.08, top - 0.04 + k * 0.08, -d, 0.0, "k")


def _dark_windows(m, centres, sill):
    """The panelled lower part, the low iron rail and the plastered sill of the dark windows."""
    paint(m, plaster=(232, 236, 238), wood=DARK_WOOD)
    for t in centres:
        m.box("wood", t - 0.55, t + 0.55, sill, sill + 0.72, 0.03, 0.12, "k")
        iron_rail(m, t - 0.66, t + 0.66, sill - 0.02, sill + 0.86, -0.07, 0.11)
        m.box("plaster", t - 0.75, t + 0.75, sill - 0.24, sill - 0.1, -0.14, 0.0, "k")


def _boarded(m, t, sill):
    """The boarded front of a brown window."""
    m.box("wood", t - 0.72, t + 0.72, sill - 0.05, sill + 0.95, -0.2, 0.0, "k")
    m.box("wood", t - 0.76, t + 0.76, sill + 0.95, sill + 1.02, -0.24, 0.0, "k")
    m.box("wood", t - 0.03, t + 0.03, sill - 0.05, sill + 0.95, -0.22, -0.2, "k")


CORNER_ESPINAR, CORNER_MANTAS = arch(8.28, 0.9, 1.95, 0.9, -3.0), arch(1.75, 0.95, 1.9, 0.95, -3.0)
ESPINAR_LIGHTS, MANTAS_LIGHTS = [3.05, 5.75, 8.45], [13.1, 15.8, 18.5, 21.1]
SILL = 5.7
CARVED_ARCHES, CORNER_ARCHES = ARCHES[:5], [c - 12.0 for c in ARCHES[4:7]]


def _guevara_espinar(m, f):
    floor, deep, end = 1.2, 3.0, 7.25
    _stone_arcade(m, 0.0, f.length + 0.05, CORNER_ARCHES, 1.1, 2.98, 1.4, STONE_TOP, CORNER_ESPINAR)
    paint(m, plaster=(232, 236, 238), wood=(84, 46, 36))
    walkway(m, 0.0, end, floor, STONE_TOP - 0.1, 0.5, deep, (False, False))
    m.box("smooth", end - 0.05, end, -1.0, floor, 0.4, deep, "lk")
    far = f.length - 0.1 * deep  # the streets do not meet at a right angle
    for u, n, material in ((0.05, 1, "paving"), (3.2, -1, "plaster")):
        m.quad(material, [[end, u, 0.0], [f.length, u, 0.0], [far, u, deep], [end, u, deep]], [0, n, 0], [[0, 0], [3, 0], [3, 3], [0, 3]])
    paint(m, smooth=ANDESITE)
    m.box("smooth", 7.38, 9.18, -1.0, 0.06, -0.04, 0.5, "b")
    for k, d in enumerate((0.08, 0.14, 0.1)):  # a second string on the corner pier
        m.box("smooth", 6.75, f.length + 0.05, 3.35 + k * 0.08, 3.43 + k * 0.08, -d, 0.0, "k")
    paint(m, wood=(84, 46, 36))
    for t in (0.55, 2.35):
        framed(m, t, 0.75, floor, floor + 2.35, deep, "door", 4, 2)
    _dark_windows(m, ESPINAR_LIGHTS, SILL)


def _guevara_mantas(m, f):
    floor, deep = -0.35, 3.0
    if reach_of(f)[0] > 1:
        return
    _stone_arcade(m, -0.05, 25.7, MANTAS_ARCHES, 1.12, 2.45, floor, STONE_TOP, CORNER_MANTAS)
    m.box("smooth", 0.8, 2.7, -1.0, 0.06, -0.04, 0.5, "b")
    paint(m, plaster=(232, 236, 238), wood=(70, 62, 58))
    walkway(m, 3.0, 25.7, floor, STONE_TOP - 0.15, 0.5, deep, (False, False))
    for t in MANTAS_ARCHES[1:]:  # roller shutters
        framed(m, t, 1.0, floor, floor + 2.5, deep, "door", 9, 1)
    _dark_windows(m, MANTAS_LIGHTS, SILL)
    m.box("plaster", 5.4, 11.2, STONE_TOP + 0.13, ROOF_AT - 0.45, -0.62, 0.0, "k")  # a closed bay without ornament


def _carved_espinar(m, f):
    """Next to it: brown woodwork over the same arcade (photo 025)."""
    floor, deep = 1.2, 3.0
    _stone_arcade(m, 0.0, f.length, CARVED_ARCHES, 1.1, 2.98, 1.4, STONE_TOP)
    paint(m, plaster=(232, 236, 238), wood=(84, 46, 36))
    walkway(m, 0.0, f.length, floor, STONE_TOP - 0.1, 0.5, deep, (True, False))
    for k, t in enumerate(CARVED_ARCHES[:-1]):
        framed(m, t, 0.95, floor + (0.6 if k == 3 else 0), floor + 2.35, deep, "glass" if k % 2 else "door", 3, 3)
    paint(m, wood=(132, 84, 48))
    _boarded(m, 10.1, SILL)
    paint(m, wood=(84, 58, 42))
    _boarded(m, 2.7, SILL)


def _guevara():
    white, dark = (232, 236, 238), (52, 46, 44)
    photos = ["Plaza espinar y templo de la merced, Cusco.jpg", "Plazoleta Espinar, un rincón cultural del Centro Histórico.jpg", "Plazoleta Espinar, Cusco 01.jpg", "Calle Mantas - Cuzco.jpg", "Calle-Mantas-Cusco.jpg"]
    whole = {"photos": photos, "datum": CORNER_ZERO, "eave": ROOF_AT, "wall": white, "joinery": DARK_WOOD, "high": 0}
    plain = {"reach": 0.85, "boards": (222, 222, 220), "beams": None}
    lights = lambda ts, sill: [("window", t, 1.1, sill, sill + 1.95, DARK_WOOD, {"panes": (2, 5), "frame": None}) for t in ts]
    brown = lambda t, tone: ("window", t, 0.95, SILL, SILL + 1.95, tone, {"panes": (2, 1), "frame": "wood", "wide": 0.06})
    shade = lambda centres, half, spring, foot: [(c - half + 0.1, c + half - 0.1, foot, spring + 0.7, dark) for c in centres]
    return [
        {
            **whole, "name": "House with the carved balcony, Portal Espinar", "line": (along(ESPINAR, 32.2), along(ESPINAR, 44.2)), "draw": _carved_espinar,
            "openings": [brown(10.1, (132, 84, 48)), brown(2.7, (84, 58, 42))],
            "balconies": [(4.0, 8.7, 5.25, 7.8, "carved", (74, 48, 36))],
            "bands": [(0, 12.1, -3, STONE_TOP, 0.05, "smooth", ANDESITE)],
            "cuts": [unary_union(_arcade_holes(CARVED_ARCHES, 1.1, 2.98, 1.4)).buffer(0.03)], "flat": shade(CARVED_ARCHES, 1.1, 2.98, 1.4),
        },
        {
            **whole, "name": "House on arches, Plazoleta Espinar", "line": (along(ESPINAR, 44.2), tuple(ESPINAR[1])), "eaves": plain, "draw": _guevara_espinar,
            "openings": lights(ESPINAR_LIGHTS, SILL), "bands": [(0, 10.1, -3, STONE_TOP, 0.05, "smooth", ANDESITE)],
            "cuts": [unary_union(_arcade_holes(CORNER_ARCHES, 1.1, 2.98, 1.4, CORNER_ESPINAR)).buffer(0.03)], "flat": [*shade(CORNER_ARCHES, 1.1, 2.98, 1.4), (7.4, 9.1, 0, 2.7, dark)],
        },
        {
            **whole, "name": "House on arches, Calle Mantas", "line": (tuple(MANTAS[0]), along(MANTAS, 22.3)), "eaves": plain, "draw": _guevara_mantas,
            "openings": lights(MANTAS_LIGHTS, SILL), "bands": [(0, 22.4, -3, STONE_TOP, 0.05, "smooth", ANDESITE)],
            "cuts": [unary_union(_arcade_holes(MANTAS_ARCHES, 1.12, 2.45, -0.35, CORNER_MANTAS)).buffer(0.03)],
            "flat": [*shade(MANTAS_ARCHES[:7], 1.12, 2.45, -0.35), (0.9, 2.6, 0, 2.6, dark), (5.4, 11.2, STONE_TOP + 0.13, ROOF_AT - 0.45, white, 0.62)],
        },
    ]


# The tall white house with blue boxes at its windows (photo 102), and the strip of it that reaches over the house on arches.
TALL = np.array([[-40.1072, -163.654], [-29.71362, -156.68375]])
TALL_ZERO = (*CORNER_ZERO[:2], -0.9)  # its arcade floor
TALL_ARCHES = [1.25 + 2.5 * k for k in range(5)]
TALL_STONE, TALL_EAVE, ULTRA = 4.65, 11.4, (44, 78, 140)
TALL_EAVES = {"boards": (232, 232, 230), "beams": (48, 72, 116), "reach": 0.95, "gap": 0.8}
TALL_BOXES, TALL_GRILLES = [(t, u) for t in (1.4, 6.1, 9.05) for u in (4.95, 7.95)] + [(11.6, 4.95)], [(3.75, 5.45), (3.75, 8.5), (11.3, 8.5)]


def _blue_box(m, t, u):
    """A panelled wooden box with a row of turned bars, in front of a tall window."""
    paint(m, wood=ULTRA)
    a, b, reach = t - 0.72, t + 0.72, 0.36
    m.box("wood", a - 0.04, b + 0.04, u - 0.2, u - 0.08, -reach - 0.04, 0.0, "k")
    m.box("wood", a, b, u - 0.08, u + 0.72, -reach, 0.0, "k")
    for k in range(4):
        p = a + 0.06 + k * 0.335
        m.box("wood", p, p + 0.27, u + 0.02, u + 0.62, -reach - 0.025, -reach, "k")
    m.box("wood", a - 0.03, b + 0.03, u + 0.72, u + 0.79, -reach - 0.03, 0.0, "k")
    for s in np.linspace(a + 0.08, b - 0.08, 9):
        m.turned("wood", s, -reach + 0.04, [(0.02, u + 0.79), (0.04, u + 0.88), (0.018, u + 1.0), (0.03, u + 1.12)], 5)
    m.box("wood", a - 0.04, b + 0.04, u + 1.12, u + 1.2, -reach - 0.03, -reach + 0.09)
    for s in (a, b - 0.05):
        m.box("wood", s, s + 0.05, u + 1.12, u + 1.2, -reach, 0.0, "k")
        m.box("wood", s, s + 0.05, u + 0.79, u + 1.12, -reach * 0.5, -reach * 0.5 + 0.04, "bu")


# Hotel Plaza de Armas (photo 102 and streets/img3/115). The map leaves 35 m after the downpipe.
# Repeat the tall house's pitch up to the hip of 5.07, then five bays to its square corner pier.
COMERCIO = next(s for s in SECTORS if s.name == "Portal de Comercio")
BEND, PLAZA = COMERCIO.at(0, arcade.BACK), COMERCIO.origin
MANTAS_LINE = np.array([*TALL, BEND, PLAZA])
HOTEL_BAYS = (5, 8, 5)
DEEP = arcade.MANTAS * COMERCIO.scale  # three survey metres along the plaza front


def mantas_passage():
    line = LineString(MANTAS_LINE)
    return line.buffer(DEEP, single_sided=True, join_style="mitre").union(line.buffer(-0.45, single_sided=True, join_style="mitre"))


def mantas_partition(number, a, b):
    if number == 648754978:
        return np.linalg.norm(a - TALL[1]) < 0.1
    return number == 584931683 and LineString([a, b]).intersection(mantas_passage()).length > 0.1


def mantas_columns():
    from ground import Local

    for a, b, count in zip(MANTAS_LINE, MANTAS_LINE[1:], HOTEL_BAYS):
        frame = Local(*a, np.arctan2(*(b - a)[::-1]))
        for t in np.linspace(0, np.linalg.norm(b - a), count + 1)[:-1]:
            yield Polygon(frame.at(t + np.array([-0.31, 0.31, 0.31, -0.31]), [-0.06, -0.06, 0.56, 0.56]))


def _mantas_portal(m, i):
    length = np.linalg.norm(MANTAS_LINE[i + 1] - MANTAS_LINE[i])
    pitch = length / HOTEL_BAYS[i]
    centres = (np.arange(HOTEL_BAYS[i]) + 0.5) * pitch
    # Grid heights at quarter points. Ground falls away from the level string and climbs again towards the plaza.
    levels = ((0, -0.18, -0.4, -0.58, -0.76), (-0.76, -1, -1.2, -1.08, -0.92), (-0.92, -0.81, -0.71, -0.55, -0.32))[i]
    floor = lambda t: np.interp(t / length * 4, np.arange(5), levels)
    _stone_arcade(m, 0, length, centres, pitch / 2 - 0.22, 2.5, -2, TALL_STONE, grade=floor)
    paint(m, plaster=(162, 163, 166), wood=(34, 52, 96))
    # The plaza front supplies the ceiling over the turn. Mitre the two joins in the long run.
    end = length - arcade.WALKWAY if i == 2 else length
    angles = np.arctan2(*np.diff(MANTAS_LINE, axis=0).T[::-1])
    mitres = np.r_[0, np.tan(np.diff(angles) / 2), 0]
    left, right = mitres[i], -mitres[i + 1]
    m.box("plaster", left * DEEP - 0.04, end + right * DEEP + 0.04, -1.8, 4.22, DEEP, DEEP + 0.24, "buk")
    corners = [[a * d + t, 4.2, d] for a, t, d in ((left, 0, arcade.WALL), (right, end, arcade.WALL), (right, end, DEEP), (left, 0, DEEP))]
    m.quad("plaster", corners, [0, -1, 0], [[t, d] for t, _, d in corners])
    if i:
        m.box("plaster", -0.04, max(0.06, left * DEEP + 0.04), 4.06, 4.21, 0.49, DEEP, "ufk")
    if i == 2:
        m.box("plaster", end - 0.08, end, 4.02, 4.21, 0.48, DEEP + 0.02)
    for t in np.arange(0.4, end - 0.25, 0.8):
        m.box("plaster", t - 0.06, t + 0.06, 4.06, 4.2, 0.5, DEEP, "ufk")
    for k, t in enumerate(centres):
        if t + 1 > end:
            break
        u = floor(t)
        if not i:
            framed(m, t, 0.9, u + (0 if k in (0, 2) else 0.7), u + 2.6, DEEP, "glass", 1, 2)
        elif k % 3 == 1:
            door(m, t, 0.8, u - 0.08, u + 2.55, DEEP - 0.21)
        else:
            shop_window(m, t, 0.93, u + 0.7, u + 2.55, DEEP - 0.14, (1, 0, 2, 1, 0, 0, 1)[k])
    if not i:
        return
    paint(m, wood=ULTRA)
    for t in centres:
        framed(m, t, 0.69, 5.05, 7.32, 0, "glass", 2, 2)
        m.box("wood", t - 0.88, t + 0.88, 4.86, 5.02, -0.26, 0.03, "k")
        m.box("wood", t - 0.93, t + 0.93, 4.99, 5.05, -0.29, 0.04, "k")
        cage(m, t, 0.8, 5.04, 7.52, 0.23, (32, 35, 43), 7, 10)
    t = pitch * (4 if i == 1 else 2)
    m.box("metal", t - 0.04, t + 0.04, 5.4, 6.12, -0.09, 0)
    m.box("metal", t - 0.03, t + 0.03, 6.04, 6.1, -0.86, 0)
    lamp(m, t, 5.14, -0.83)
    m.turned("metal", t, -0.83, [(0.02, 5.06), (0.1, 5.13), (0.1, 5.16)], 6)
    for s in (-0.08, 0.08):
        m.box("metal", t + s - 0.012, t + s + 0.012, 5.15, 5.45, -0.91, -0.89)
    x, n = m.frame.at(t, -0.83)
    m.lanterns.append([round(float(v), 2) for v in (x, m.lift + 5.29, n)])


def _plaza_mantas(m, f):
    _mantas_portal(m, 1)
    with on(m, BEND, PLAZA) as length:
        _mantas_portal(m, 2)
        # Lower skirt of the double roof, hipped against the tiles on the plaza front.
        m.tiles(-0.25, length + 1.35, 8.13, 8.98, -COMERCIO.scale, 3.35 * COMERCIO.scale, (False, True))
        paint(m, wood=TALL_EAVES["boards"])
        m.box("wood", -0.2, length - 0.28, 8.03, 8.08, -1.02, 0.12)
        paint(m, wood=TALL_EAVES["beams"])
        for t in np.arange(0.2, length, 0.62):
            m.box("wood", t - 0.05, t + 0.05, 7.91, 8.03, -0.98, 0.05, "uk")


def _tall_mantas(m, f):
    _mantas_portal(m, 0)
    for t, u in TALL_BOXES:
        _blue_box(m, t, u)
    for t, u in TALL_GRILLES:
        cage(m, t, 0.52, u - 0.1, u + 1.6, 0.22)
    paint(m, metal=(214, 214, 212))
    m.box("metal", f.length - 0.12, f.length - 0.04, TALL_STONE, TALL_EAVE - 0.4, -0.1, -0.02, "k")
    paint(m, metal=(36, 38, 40))
    lamp(m, 3.0, 4.5, -0.85)
    m.box("metal", 2.98, 3.02, 5.4, 5.46, -0.87, 0.0, "k")


def _tall_strip(m, f):
    """On the lower house's outline: what stands above its eaves, and the boxes."""
    boxes, grille = [(2.4, 4.6), (2.4, 7.05)], 0.75
    holes = [box(1.92, 7.5, 2.88, 9.3)]
    taller(m, 0.0, 3.46, ROOF_AT, TALL_EAVE + TALL_ZERO[2], 9.0, 1.9, (238, 238, 236), (228, 226, 220), holes, **{**TALL_EAVES, "over": (1, 0)})
    paint(m, wood=ULTRA)
    framed(m, 2.4, 0.48, 7.05, 9.3, 0.14, "glass", 4, 2)
    for t, u in boxes:
        _blue_box(m, t, u)
    for u in (4.95, 7.0):
        cage(m, grille, 0.45, u - 0.1, u + 1.4, 0.22)


def _tall_white():
    tall = {"frame": "wood", "wide": 0.07, "panes": (2, 2)}
    common = {"photos": ["Calle Mantas, continuidad histórica y comercial.jpg"], "wall": (238, 238, 236), "joinery": ULTRA, "high": 0}
    return [
        {
            **common, "photos": ["Calle Mantas, continuidad histórica y comercial.jpg", "Balcones del centro histórico de Cusco 06.jpg"], "name": "Hotel Plaza de Armas, Calle Mantas", "line": tuple(map(tuple, MANTAS_LINE[1:3])), "datum": TALL_ZERO,
            "eave": 8.22, "eaves": {**TALL_EAVES, "pitch": 0.2}, "draw": _plaza_mantas,
            "cuts": [box(-0.1, -3, 21.2, TALL_STONE)],
            "flat": [(0, 21, -1, TALL_STONE, ANDESITE), *((t - 0.75, t + 0.75, 5, 7.4, ULTRA) for t in np.arange(1.31, 21, 2.63))],
        },
        {
            **common, "name": "Tall white house with blue boxes, Calle Mantas", "line": (tuple(TALL[0]), tuple(TALL[1])), "datum": TALL_ZERO, "eave": TALL_EAVE, "eaves": TALL_EAVES, "draw": _tall_mantas,
            "openings": [*(("window", t, 0.98, u, u + 2.35, ULTRA, tall) for t, u in TALL_BOXES), *(("window", t, 0.8, u, u + 1.5, ULTRA, tall) for t, u in TALL_GRILLES)],
            "cuts": [box(-0.1, -3, 12.7, TALL_STONE)],
            "flat": [*((c - 0.95, c + 0.95, 0.0, 3.1, (56, 50, 48)) for c in TALL_ARCHES), *((t - 0.72, t + 0.72, u - 0.2, u + 1.15, ULTRA, 0.36) for t, u in TALL_BOXES)],
        },
        {
            **common, "name": "Tall white house, over the arches", "line": (along(MANTAS, 22.3), tuple(MANTAS[1])), "datum": CORNER_ZERO, "eave": ROOF_AT, "eaves": None, "draw": _tall_strip,
            "openings": [("window", 2.4, 0.98, 4.6, 6.7, ULTRA, tall), ("window", 0.75, 0.75, 4.95, 6.3, ULTRA, tall), ("window", 0.75, 0.75, 7.0, 7.95, ULTRA, tall)],
            "bands": [(0, 3.6, -3, STONE_TOP, 0.05, "smooth", ANDESITE)], "cuts": [translate(unary_union(_arcade_holes(MANTAS_ARCHES, 1.12, 2.45, -0.35)).buffer(0.03), -22.3, 0), box(1.92, 7.05, 2.88, 9)],
            "flat": [(0, 3.46, ROOF_AT - 0.2, TALL_EAVE + TALL_ZERO[2], (238, 238, 236), 0.02), (0.4, 2.6, -0.35, 2.8, (56, 50, 48)), *((1.68, 3.12, u - 0.2, u + 1.15, ULTRA, 0.36) for u in (4.6, 7.05)), (0, 3.6, 10.3, 10.7, (158, 112, 90), 0.8), (0, 3.6, 10.7, 11.7, (158, 112, 90), -1.5)],
        },
    ]


# Portal Espinar 140-142: a stone arcade, an open carved balcony and three little ones (photos 033, 034). Which bays of this
# long side they show is known only from the camera's position, to about 8 m.
PORTAL_ARCHES = [1.55 + 2.65 * k for k in range(5)]
CHESTNUT = (70, 46, 36)


def _portal_espinar(m, f):
    _stone_arcade(m, 0.0, f.length, PORTAL_ARCHES, 1.08, 2.55, 0.45, 4.4)
    paint(m, smooth=ANDESITE)
    for u, h, d in ((3.86, 0.12, 0.08), (4.0, 0.22, 0.05), (4.3, 0.12, 0.22)):  # the cornice under the balconies
        m.box("smooth", 0.0, f.length, u, u + h, -d, 0.0, "k")
    m.box("smooth", f.length - 0.45, f.length, -1.0, 4.4, -0.12, 0.0, "k")
    paint(m, plaster=(232, 228, 220), wood=(66, 48, 40))
    walkway(m, 0.05, f.length - 0.05, 0.45, 4.0, 0.5, 3.0)
    for k, t in enumerate(PORTAL_ARCHES):
        framed(m, t, 0.85, 0.45, 2.9, 3.0, "door" if k % 2 else "glass", 3, 3)
    paint(m, wood=CHESTNUT)
    balcony(m, 0.8, 5.5, 4.4, 7.35, 3, "carved", [])
    for t in (7.3, 9.42, 11.54):
        a, b, u, reach = t - 0.66, t + 0.66, 4.45, 0.42
        m.box("wood", a - 0.04, b + 0.04, u - 0.08, u + 0.08, -reach - 0.04, 0.0, "k")
        m.box("wood", a, b, u + 0.08, u + 0.56, -reach + 0.02, -reach + 0.06)
        for s in (-0.32, 0.32):
            fret(m, t + s, u + 0.32, 0.26, 0.19, -reach + 0.02)
        for v in (0.56, 1.0):
            m.box("wood", a - 0.02, b + 0.02, u + v, u + v + 0.07, -reach - 0.02, -reach + 0.09)
            for s in (a, b - 0.06):
                m.box("wood", s, s + 0.06, u + v, u + v + 0.07, -reach, 0.0, "k")
        for s in np.linspace(a + 0.08, b - 0.08, 9):
            m.turned("wood", s, -reach + 0.04, [(0.022, u + 0.63), (0.042, u + 0.74), (0.018, u + 0.86), (0.03, u + 1.0)], 5)
        for s in (a, b - 0.05):
            m.box("wood", s, s + 0.05, u + 0.08, u + 0.56, -reach, 0.0, "k")


def _portal_140():
    look = {"frame": "wood", "wide": 0.1, "panes": (2, 3)}
    return {
        "name": "House with carved balconies, Portal Espinar",
        "photos": ["Balcony - Portal Espinar 140 - Cusco - Peru - brown.jpg", "Balcony - Portal Espinar 142 - Cusco - Peru - brown.jpg"],
        "line": (along(ESPINAR, 4.5), along(ESPINAR, 18.2)),
        "eave": 7.75,
        "wall": (234, 230, 222),
        "joinery": CHESTNUT,
        "high": 0,
        "openings": [("window", t, 0.88, 4.5, 6.65, CHESTNUT, look) for t in (4.5, 7.3, 9.42, 11.54)],
        "bands": [(0, 13.8, -3, 4.4, 0.05, "smooth", ANDESITE)],
        "cuts": [unary_union(_arcade_holes(PORTAL_ARCHES, 1.08, 2.55, 0.45)).buffer(0.03)],
        "draw": _portal_espinar,
        "flat": [*((c - 0.95, c + 0.95, 0.45, 3.3, (52, 46, 44)) for c in PORTAL_ARCHES), *((t - 0.66, t + 0.66, 4.4, 5.5, CHESTNUT, 0.42) for t in (7.3, 9.42, 11.54)), (0.8, 5.5, 4.4, 5.75, CHESTNUT, 0.85), (0.8, 5.5, 6.75, 7.3, CHESTNUT, 0.82)],
    }


# ---------------------------------------------------------------- Calle Mantas, the other side: cream house, white house on arches, gate of La Merced

MERCED_SIDE = np.array([[-26.5, -165.5], [-53.5, -186.3]])
LOW_EAVE, HIGH_EAVE = 5.44, 6.59  # above the street at the middle of the white house, which is the taller one
WHITE_ARCHES = [1.05 + 2.1 * k for k in range(6)]

def _cream_mantas(m, f):
    paint(m, plaster=(214, 164, 142), wood=(66, 52, 46))
    for t, half in ((1.2, 0.4), (3.5, 0.4), (6.8, 0.42), (9.95, 0.5)):  # keystones over the pink frames
        m.slab("plaster", Polygon([(t - 0.08, 5.33), (t + 0.08, 5.33), (t + 0.15, 5.68), (t - 0.15, 5.68)]), -0.12, 0.0, back=False)
        if t < 6:  # a little balustrade within the frame
            m.box("wood", t - half, t + half, 3.98, 4.05, 0.0, 0.07)
            for s in np.linspace(t - half + 0.06, t + half - 0.06, 6):
                m.box("wood", s - 0.02, s + 0.02, 3.25, 3.98, 0.02, 0.06, "bu")
    m.box("wood", 9.45, 10.45, 3.25, 3.6, 0.04, 0.1, "k")
    paint(m, plaster=(228, 206, 164))
    for u, h, d in ((2.92, 0.1, 0.08), (3.02, 0.1, 0.16), (5.86, 0.12, 0.1)):
        m.box("plaster", 0.0, 12.5, u, u + h, -d, 0.0, "k")


def _white_mantas(m, f):
    if reach_of(f)[1] < 6:  # the wall is mapped in two pieces; the longer one draws it all
        return
    no_partition(m, (-39.83, -175.77), (-20.47, -200.22))
    ref, base = 1.16, f.street  # first measured from another zero
    string, spring, high = 4.75 - ref, 3.25 - ref, HIGH_EAVE
    paint(m, smooth=ANDESITE, stone=ANDESITE)
    holes = [arch(c, 0.87, spring, 0.87, -2.0) for c in WHITE_ARCHES]
    m.slab("smooth", box(0.0, -2, 12.6, string).difference(unary_union([*holes, box(0.18, -2.1, 12.42, spring)])), -0.06, 0.42, back=False)
    for p, q in zip(WHITE_ARCHES, WHITE_ARCHES[1:]):
        t = (p + q) / 2
        column(m, t, 0.2, base(t) - 0.05, spring, 0.15)
    m.box("smooth", 0.0, 12.6, string - 0.08, string + 0.06, -0.12, 0.0, "k")
    paint(m, plaster=(150, 150, 146), wood=(74, 52, 42))
    a, b, deep = 0.05, 12.55, 2.6
    ways = np.linspace(a, b, 9)
    for p, q in zip(ways, ways[1:]):
        m.quad("paving", [[p, base(p) + 0.03, -0.1], [q, base(q) + 0.03, -0.1], [q, base(q) + 0.03, deep], [p, base(p) + 0.03, deep]], [0, 1, 0], [[p, 0], [q, 0], [q, deep], [p, deep]])
    m.quad("plaster", [[a, -1, deep], [b, -1, deep], [b, string, deep], [a, string, deep]], [0, 0, -1], [[a, 0], [b, 0], [b, 4], [a, 4]])
    m.quad("plaster", [[a, string - 0.1, 0.4], [b, string - 0.1, 0.4], [b, string - 0.1, deep], [a, string - 0.1, deep]], [0, -1, 0], [[a, 0], [b, 0], [b, 2], [a, 2]])
    for t, s in ((a, 1), (b, -1)):
        m.quad("plaster", [[t, -1, 0.2], [t, -1, deep], [t, string, deep], [t, string, 0.2]], [s, 0, 0], [[0, 0], [2, 0], [2, 4], [0, 4]])
    for c in WHITE_ARCHES[1:5]:
        framed(m, c, 0.72, base(c) + 0.03, base(c) + 2.3, deep, "glass", 2, 2)
    # Upper floor: two doors behind boarded fronts, three caged windows, a slit.
    holes = [box(0.7, 6.35 - ref, 1.05, 7.25 - ref)]
    m.box("glass", 0.7, 1.05, 6.35 - ref, 7.25 - ref, 0.12, 0.14, "k")
    for t in (2.95, 9.35):
        holes.append(box(t - 0.4, 5.2 - ref, t + 0.4, 7.05 - ref))
        paint(m, wood=(108, 72, 48))
        door(m, t, 0.4, 5.2 - ref, 7.05 - ref, 0.0, 2, 3)
        paint(m, wood=(150, 104, 66))
        m.box("wood", t - 0.55, t + 0.55, 5.15 - ref, 6.1 - ref, -0.16, 0.0, "k")
        for s in np.linspace(t - 0.55, t + 0.55, 6):
            m.box("wood", s - 0.02, s + 0.02, 5.15 - ref, 6.1 - ref, -0.18, -0.16, "k")
    paint(m, metal=(60, 62, 62), wood=(60, 56, 54))
    for t in (5.2, 7.25, 11.4):
        holes.append(box(t - 0.36, 6.0 - ref, t + 0.36, 7.3 - ref))
        framed(m, t, 0.36, 6.0 - ref, 7.3 - ref, 0.16, "glass", 3, 2)
        for s in np.linspace(t - 0.42, t + 0.42, 5):
            m.box("metal", s - 0.012, s + 0.012, 5.95 - ref, 7.35 - ref, -0.12, -0.096, "bu")
        for u in np.linspace(5.97, 7.33, 4):
            m.box("metal", t - 0.43, t + 0.43, u - ref - 0.012, u - ref + 0.012, -0.12, -0.096)
            for s in (t - 0.42, t + 0.42):
                m.box("metal", s - 0.012, s + 0.012, u - ref - 0.012, u - ref + 0.012, -0.12, 0.0, "fk")
    paint(m, metal=(36, 38, 40))
    for t in (1.9, 4.2, 8.3, 10.5):  # lamps
        m.box("metal", t - 0.015, t + 0.015, 4.95 - ref, 5.3 - ref, -0.22, -0.19)
        m.turned("lamp", t, -0.2, [(0.06, 5.3 - ref), (0.1, 5.5 - ref)], 6)
        m.turned("metal", t, -0.2, [(0.12, 5.5 - ref), (0.03, 5.6 - ref)], 6)
    taller(m, 0.0, 12.6, string, high, 8.0, 1.75, (228, 233, 233), (222, 216, 204), holes)


def _merced_gate(m, f):
    """The stone wall with the arched way in beside the tower of La Merced."""
    ref, w, c, tone = 1.46, 8.95, 4.6, (164, 132, 114)
    paint(m, stone=tone, smooth=tone, metal=(38, 38, 40), plaster=(110, 96, 88))
    spring, half, top = 6.95 - ref, 1.7, 10.2 - ref
    hole = arch(c, half, spring, half, -2.0)
    m.slab("stone", box(0.0, -1.5, w, top).difference(hole), -0.2, 1.0)
    m.slab("smooth", arch(c, half + 0.32, spring, half + 0.32, -1.5).difference(hole), -0.3, -0.2, back=False)
    m.box("stone", w - 0.4, w + 1.45, -1.5, top, -0.2, 3.0)  # and on to the corner of the tower
    for t in (c - half - 0.9, c + half + 0.9):
        m.box("smooth", t - 0.3, t + 0.3, -1.5, top - 0.9, -0.3, -0.2, "k")
    for u, h, d in ((spring - 0.15, 0.15, 0.36),):
        for s in (-1, 1):
            m.box("smooth", *sorted((c + s * half, c + s * (half + 0.4))), u, u + h, -d, 0.9)
    for u, h, d in ((top - 0.9, 0.16, 0.38), (top - 0.35, 0.15, 0.42), (top - 0.2, 0.2, 0.6)):
        m.box("smooth", -0.05, w + 1.42, u, u + h, -d, 1.05)
    for k, t in enumerate((1.3, 4.3, 7.4)):  # blocks with pinnacles, and the cross on the last
        s = 0.55 if k < 2 else 0.75
        m.box("smooth", t - s, t + s, top, top + 1.05 + 0.25 * (k == 2), -0.3, 0.8, "b")
        m.box("smooth", t - s - 0.12, t + s + 0.12, top + 1.05 + 0.25 * (k == 2), top + 1.2 + 0.25 * (k == 2), -0.42, 0.92)
        if k < 2:
            m.turned("smooth", t, 0.25, [(0.34, top + 1.2), (0.36, top + 1.35), (0.16, top + 1.6), (0.24, top + 1.85), (0.05, top + 2.5)], 8)
    m.box("smooth", 7.31, 7.49, top + 1.45, top + 3.3, 0.16, 0.34)
    m.box("smooth", 6.95, 7.85, top + 2.6, top + 2.78, 0.16, 0.34)
    # The way in: iron gate, and the passage in shade behind it.
    foot = f.street(c)
    m.quad("paving", [[c - 2, foot + 0.04, 0], [c + 2, foot + 0.04, 0], [c + 2, foot + 0.04, 4], [c - 2, foot + 0.04, 4]], [0, 1, 0], [[0, 0], [4, 0], [4, 4], [0, 4]])
    m.quad("plaster", [[c - 2, -1, 4], [c + 2, -1, 4], [c + 2, top, 4], [c - 2, top, 4]], [0, 0, -1], [[0, 0], [4, 0], [4, 9], [0, 9]])
    for t, s in ((c - 2, 1), (c + 2, -1)):
        m.quad("plaster", [[t, -1, 1], [t, -1, 4], [t, top, 4], [t, top, 1]], [s, 0, 0], [[0, 0], [3, 0], [3, 9], [0, 9]])
    for t in np.arange(c - half + 0.1, c + half, 0.17):
        m.box("metal", t - 0.014, t + 0.014, foot + 0.05, spring + np.sqrt(max(0.0, half**2 - (t - c) ** 2)), 0.6, 0.628, "bu")
    for u in (foot + 0.15, foot + 1.3, foot + 2.9, spring):
        m.box("metal", c - half, c + half, u - 0.03, u + 0.03, 0.58, 0.64, "lr")
    m.box("metal", c - 0.04, c + 0.04, foot, spring, 0.57, 0.65)
    for r in (0.75, 1.25):
        m.slab("metal", arch(c, r, spring, r, spring).difference(arch(c, r - 0.05, spring, r - 0.05, spring)), 0.59, 0.63)


def _mantas_south():
    pink, stone = {"frame": "plaster", "tone": (214, 164, 142), "wide": 0.17, "panes": (1, 3)}, {"frame": "stone", "tone": (112, 98, 92), "wide": 0.2}
    old, night, corner = "Calle Mantas - Cuzco.jpg", "Calle-Mantas-Cusco.jpg", "Plaza espinar y templo de la merced, Cusco.jpg"
    square = "Plazoleta Espinar, un rincón cultural del Centro Histórico.jpg"
    grey, tone = (92, 84, 80), (164, 132, 114)
    glass = (66, 56, 50)
    return [
        {
            "name": "Cream house, Calle Mantas", "photos": [old, corner, square], "line": (along(MERCED_SIDE, 0), along(MERCED_SIDE, 12.5)), "eave": LOW_EAVE + 0.47,
            "wall": (238, 218, 176), "joinery": glass, "base": "stone", "high": 0.75, "base_tone": (138, 120, 110), "draw": _cream_mantas,
            "openings": [
                *(("grille", t, 1.15, 0, 2.3, (38, 34, 34), {**stone, "from": "street", "panes": (2, 1)}) for t in (1.05, 3.45)),
                ("door", 6.8, 1.2, 0, 2.3, (28, 108, 168), stone), ("door", 10.2, 1.4, 0, 2.35, (172, 86, 46), stone),
                *(("window", t, 0.8, 3.25, 5.2, glass, pink) for t in (1.2, 3.5)), ("french", 6.8, 0.85, 3.25, 5.25, glass, {**pink, "reach": 0.62, "side": 0.5, "high": 1.0}), ("window", 9.95, 1.0, 3.25, 5.3, glass, {**pink, "panes": (2, 3)}),
            ],
            "bands": [(5.87, 7.73, 3.13, 3.55, 0.64, "wood", (92, 76, 66))],
        },
        {
            "name": "White house on arches, Calle Mantas", "photos": [corner, square, night], "line": (along(MERCED_SIDE, 12.5), along(MERCED_SIDE, 25.1)), "eave": LOW_EAVE, "eaves": None,
            "wall": (228, 233, 233), "joinery": (150, 104, 66), "high": 0, "draw": _white_mantas,
            "bands": [(0, 12.6, -2, 4.75 - 1.16, 0.05, "smooth", ANDESITE)],
            "cuts": [box(-1, 4.75 - 1.16, 14, 12), *(arch(c, 0.9, 3.25 - 1.16, 0.9, -2.0) for c in WHITE_ARCHES), box(0.15, -2, 12.45, 3.25 - 1.16)],
            "flat": [(0, 12.6, 3.59, HIGH_EAVE, (228, 233, 233), 0.02), *((c - 0.8, c + 0.8, -0.6, 2.8, grey) for c in WHITE_ARCHES), *((t - 0.5, t + 0.5, 3.99, 4.94, (150, 104, 66), 0.16) for t in (2.95, 9.35)), *((t - 0.36, t + 0.36, 4.84, 6.14, (60, 64, 68)) for t in (5.2, 7.25, 11.4)), (-0.3, 12.9, 6.35, 6.75, (158, 112, 90), 0.5), (-0.3, 12.9, 6.75, 8.3, (158, 112, 90), -2.0)],
        },
        {
            "name": "Gate of La Merced", "photos": [square, corner, night], "line": (along(MERCED_SIDE, 25.1), tuple(MERCED_SIDE[1])), "eave": LOW_EAVE - 0.4, "eaves": None,
            "wall": tone, "high": 0, "draw": _merced_gate, "cuts": [box(-1, -3, 12, 20)],
            "flat": [(0, 9.0, -1, 8.74, tone, 0.2), (2.9, 6.3, -0.5, 6.6, (60, 54, 52), 0.25), (0.6, 2.0, 8.7, 9.9, tone, 0.25), (3.6, 5.0, 8.7, 9.9, tone, 0.25), (6.6, 8.2, 8.7, 10.2, tone, 0.25)],
        },
    ]


# ---------------------------------------------------------------- Espaderos, south side: the house with the dark carved balcony

CARVED = np.array([[-110.0, -36.0], [-121.5, -45.2]])
WALNUT = (74, 56, 46)


def _carved_bay(m, a, b, u, top, reach, panes, ends=(True, True)):
    """Glazed above, two rows of carved panels below."""
    glazed(m, a, b, u, top, reach, panes, ends, 1.0)
    width = (b - a) / panes
    for k in range(panes):
        for row in (0.32, 0.74):
            fret(m, a + (k + 0.5) * width, u + row, width * 0.36, 0.15, -reach)


def _carved_house(m, f):
    ref, length = 3.62, 10.2
    paint(m, wood=WALNUT, plaster=(240, 238, 232))
    u, top = 6.05 - ref, 8.7 - ref
    _carved_bay(m, 0.1, 4.2, u, top, 0.85, 6)
    _carved_bay(m, 4.35, 6.75, u, top, 0.16, 3, (False, True))
    _carved_bay(m, 6.9, 9.2, u, top, 0.16, 3, (False, True))
    # One tiled roof over all of it, white underneath, and the upper floor standing above that.
    low, reach = 9.0 - ref, 1.15
    m.quad("plaster", [[0, top, 0], [length, top, 0], [length, low - 0.12, -reach], [0, low - 0.12, -reach]], [0, -1, 0], [[0, 0], [length, 0], [length, 1], [0, 1]])
    m.box("plaster", 0, length, low - 0.16, low, -reach - 0.02, -reach + 0.05)
    m.tiles(-0.1, length, low, low + 0.75, -reach - 0.08, 0.0)
    for t, s in ((0.0, -1), (length, 1)):
        m.quad("plaster", [[t, top, 0], [t, low - 0.1, -reach], [t, low, -reach], [t, low + 0.7, 0]], [s, 0, 0], [[0, 0], [1, 0], [1, 0.1], [0, 1]])
    holes = [box(t - w / 2, 9.95 - ref, t + w / 2, 10.95 - ref) for t, w in UPPER]
    for (t, w), hole in zip(UPPER, holes):
        framed(m, t, w / 2, 9.95 - ref, 10.95 - ref, 0.16, "glass", 1, 2 if w > 0.6 else 1)
    taller(m, 4.2, length, 9.3 - ref, 11.2 - ref, 7.0, 1.4, (240, 238, 232), (232, 226, 210), holes)


UPPER = [(9.0, 1.1), (7.6, 0.45), (6.7, 0.45), (5.5, 0.45)]


def _carved_front():
    stone, brown = {"frame": "stone", "tone": (136, 118, 104), "wide": 0.18}, (72, 54, 44)
    return {
        "name": "House with the dark carved balcony, Espaderos",
        "photos": ["Calle Espaderos, Cusco.jpg", "Strato Espaderos (Kusko) 01.jpg"],
        "line": (along(CARVED, 4.5), tuple(CARVED[1])),
        "eave": 9.3 - 3.62,
        "eaves": None,
        "wall": (240, 238, 232),
        "joinery": brown,
        "base": "stone",
        "high": 0.6,
        "base_tone": (136, 118, 104),
        "openings": [("shop", 1.3, 1.3, 0, 2.0, brown, {**stone, "inside": 1}), ("door", 3.2, 0.95, 0, 2.0, brown, stone), ("door", 5.1, 1.1, 0, 2.0, brown, stone), ("door", 6.75, 0.85, 0, 2.0, (120, 74, 48), stone), ("door", 7.95, 0.85, 0, 2.0, (120, 74, 48), stone), ("door", 9.4, 1.15, 0, 2.0, (70, 58, 50), stone)],
        "draw": _carved_house,
        "flat": [(0.1, 4.2, 2.35, 3.45, WALNUT, 0.85), (0.1, 4.2, 3.45, 5.1, (66, 62, 60), 0.8), (4.35, 9.2, 2.4, 5.1, WALNUT, 0.16), (0, 10.2, 5.2, 5.5, (158, 112, 90), 1.1), (0, 10.2, 5.5, 5.95, (158, 112, 90), 0.4), (4.2, 10.2, 5.95, 7.58, (240, 238, 232), 0.02), *((t - w / 2, t + w / 2, 6.33, 7.33, (60, 60, 62), 0.08) for t, w in UPPER), (4.0, 10.2, 7.4, 7.7, (158, 112, 90), 0.5), (4.0, 10.2, 7.7, 8.8, (158, 112, 90), -1.5)],
    }


FRONTS = [
    _ardiles(),
    _shutter_house(),
    _yellow_corner(),
    _cream_house(),
    _garcilaso(),
    _garcilaso_side(),
    _museum_end(),
    _hotel(NORTH, "Hotel Cusco, Plaza Regocijo", ["Antiguo Hotel Cusco 01.jpg", "Antiguo Hotel Cusco 02.jpg"], (tuple(HOTEL[0]), tuple(HOTEL[1])), _hotel_north),
    _hotel(SOUTH, "Hotel Cusco, Plazoleta Espinar", ["Fachada del Hotel Cusco.jpg", "Hotel de Turistas del Cusco.jpg", "Antiguo Hotel Cusco Plazoleta Espinar, Cusco 05.jpg", "Plazoleta Espinar, Cusco 01.jpg"], (tuple(HOTEL[2]), tuple(HOTEL[3])), _hotel_south),
    *_hotel_sides(),
    _garcilaso_north(),
    _long_white(),
    _white_house(),
    _yellow_house(),
    *_corner_house(),
    _east_side(),
    _east_espaderos(),
    _espaderos_end(),
    _portal_140(),
    *_guevara(),
    *_tall_white(),
    *_mantas_south(),
    _carved_front(),
]
