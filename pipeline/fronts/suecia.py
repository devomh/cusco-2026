"""The slope north of the plaza: Suecia, Procuradores, Teqsicocha, Huaynapata, Pumacurco, Arco Iris and Kiskapata.

Most photographs here look along a street, so positions were measured by undoing the perspective of the wall and
fitting it to the mapped length. Where a photograph shows only a part of a wall, the front ends there and the rest
stays an invented house. Fronts that share a roof share a datum, so their storeys run on around the corner. Lines are
given to the centimetre, because draw follows the line and not the mapped wall: an end 10 cm off would turn its shapes
into the wall.
"""
import numpy as np
from shapely import union_all
from shapely.geometry import Point, Polygon, box

from arcade import balusters, linear

from .parts import iron_rail, portal

STONE = (128, 108, 94)
RED = (142, 118, 102)  # the reddish field stones of Huaynapata and Pumacurco
CREAM = (242, 218, 176)
WHITE = (238, 238, 236)
BLUE = (26, 84, 160)
MUYU = (30, 66, 92)
PALE = (140, 180, 226)
FADED = (98, 126, 158)  # the same as wood: the wood texture cannot be tinted brighter than itself
BROWN = (58, 36, 30)
PLAIN = {"frame": None}
PAINTED = {"boards": (238, 238, 234), "beams": (238, 238, 234)}  # eaves with everything painted white
SMOOTH = {"boards": (232, 232, 226), "beams": None}  # an eave cast in concrete


def _part(a, b, t0, t1):
    """The stretch t0..t1 of the mapped wall from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    way = (b - a) / np.hypot(*(b - a))
    return tuple(a + way * t0), tuple(a + way * t1)


def _sill(f, c, half):
    """Where a door opening counted from the street begins."""
    return max(f.street(c - half), f.street(c + half))


def _here(f, t):
    """Whether t lies on the mapped building being drawn. A front that runs over two of them is drawn once for each, and beyond its own wall the street is held level."""
    return f.street(t - 0.05) != f.street(t + 0.05)


def _blocks(m, c, half, u0, top, jamb, beam=0.35, tone=STONE, cap=0.0, corbels=True, cornice=0.16, ragged=0.14):
    """A doorway of squared stones: uneven jambs, a lintel, small corbels under it and a cornice."""
    before = m.tint
    base = linear(*tone) / linear(138, 122, 111)
    shades = np.random.default_rng(int(c * 100) + int(top * 10)).uniform(0.72, 1.12, 40)

    def stone(k, *extent, skip="k"):
        m.tint = {**before, "smooth": base * shades[k % 40]}
        m.box("smooth", *extent, skip)

    m.tint = {**before, "smooth": base * 0.5}  # mortar
    for side in (-1, 1):
        t0, t1 = sorted((c + side * (half - 0.01), c + side * (half + jamb)))
        m.box("smooth", t0, t1 - 0.004, u0 - 0.25, top + beam, -0.085, 0.24, "k")
    if beam:
        m.box("smooth", c - half, c + half, top - 0.01, top + beam, -0.085, 0.24, "k")
    levels = np.linspace(u0 - 0.25, top, 7)
    k = 0
    for side in (-1, 1):
        for i, (a, b) in enumerate(zip(levels, levels[1:])):
            wide = jamb + (0.0, ragged)[(i + (side > 0)) % 2]
            t0, t1 = sorted((c + side * (half - 0.02), c + side * (half + wide)))
            stone(k, t0, t1, a, b - 0.012, -0.1, 0.25)
            k += 1
        if corbels:
            for i, reach in enumerate((0.05, 0.1)):
                t0, t1 = sorted((c + side * half, c + side * (half - reach)))
                stone(k, t0, t1, top - 0.24 + i * 0.12, top - 0.12 + i * 0.12, -0.1, 0.25)
            k += 1
    if beam:
        cuts = np.linspace(c - half - jamb, c + half + jamb, 4)
        for a, b in zip(cuts, cuts[1:]):
            stone(k, a, b - 0.012, top - 0.02, top + beam, -0.1, 0.25)
            k += 1
        if cornice:
            w = half + jamb + 0.1 + cap
            stone(k, c - w + 0.06, c + w - 0.06, top + beam, top + beam + cornice * 0.5, -0.15, 0.0)
            stone(k, c - w, c + w, top + beam + cornice * 0.5, top + beam + cornice, -0.21, 0.0)
    m.tint = before


def _studs(m, c, half, u0, u1, rows, d=0.19):
    m.tint = {**m.tint, "metal": linear(30, 32, 36) / linear(235, 235, 235)}
    for u in np.linspace(u0 + 0.3, u1 - 0.2, rows):
        for t in np.linspace(c - half + 0.1, c + half - 0.1, 12):
            m.box("metal", t - 0.022, t + 0.022, u - 0.022, u + 0.022, d - 0.03, d, "k")


def _cage(m, c, half, u0, u1, reach=0.16, colour=(28, 30, 34), gap=0.13, step=0.19, pots=False):
    """A window grille standing off the wall like a cage."""
    before = m.tint
    m.tint = {**before, "metal": linear(*colour) / linear(235, 235, 235)}
    a, b, r = c - half - 0.06, c + half + 0.06, 0.008
    for t in np.linspace(a, b, max(3, round((b - a) / gap) + 1)):
        m.box("metal", t - r, t + r, u0 - 0.05, u1 + 0.08, -reach - r, -reach + r, "bu")
    for u in np.linspace(u0 - 0.03, u1 + 0.05, max(3, round((u1 - u0) / step) + 1)):
        m.box("metal", a, b, u - r, u + r, -reach - r, -reach + r, "lr")
        for t in (a, b):
            m.box("metal", t - r, t + r, u - r, u + r, -reach, 0.02, "fk")
    m.tint = before
    if pots:
        _pots(m, c, half * 0.85, u0, -reach + 0.02, -0.01)


def _pots(m, c, half, u, d0, d1, flowers=None):
    """A clay box with plants in it."""
    before = m.tint
    m.tint = {**before, "wood": linear(120, 62, 44) / linear(170, 165, 160)}
    m.box("wood", c - half, c + half, u, u + 0.16, d0, d1)
    random = np.random.default_rng(int(c * 50))
    for t in np.linspace(c - half * 0.8, c + half * 0.8, max(3, round(half * 13))):
        colour = flowers if flowers and random.random() < 0.45 else (70, 104, 48)
        m.tint = {**before, "wood": linear(*colour) / linear(170, 165, 160) * random.uniform(0.7, 1.3)}
        m.box("wood", t - 0.05, t + 0.05, u + 0.14, u + random.uniform(0.24, 0.36), d0 + 0.01, d1 - 0.01)
    m.tint = before


def _lining(m, f, c, half, u0, u1, colour, deep=0.15, door=False, front=-0.045):
    """Boards along the sides and the head of an opening, where the plaster would show."""
    if door:
        u0, u1 = u0 + _sill(f, c, half), u1 + _sill(f, c, half)
    before = m.tint
    m.tint = {**before, "wood": linear(*colour) / linear(170, 165, 160)}
    m.box("wood", c - half, c - half + 0.02, u0, u1, front, deep, "kl")
    m.box("wood", c + half - 0.02, c + half, u0, u1, front, deep, "kr")
    m.box("wood", c - half, c + half, u1 - 0.02, u1, front, deep, "ku")
    if not door:
        m.box("wood", c - half, c + half, u0, u0 + 0.02, front, deep, "kb")
    m.tint = before


def _rail(m, c, half, u0, colour, high=0.85, d=0.03):
    """Turned balusters standing in the lower part of a window, flush with the wall."""
    before = m.tint
    m.tint = {**before, "wood": linear(*colour) / linear(170, 165, 160)}
    for u in (u0, u0 + high - 0.07):
        m.box("wood", c - half, c + half, u, u + 0.07, d - 0.035, d + 0.035, "k")
    balusters(m, c - half, c + half, u0 + 0.07, u0 + high - 0.07, d, 0.14, 0.03)
    m.tint = before


def _rough(m, top, tone, holes=(), foot=-1.0, seed=1):
    """Field stones at the foot of a wall, ending above in an uneven line through the points `top`."""
    random = np.random.default_rng(seed)
    t, u = np.array(top, float).T
    at = np.sort(np.concatenate([np.arange(t[0], t[-1], 0.28), t]))
    edge = np.interp(at, t, u) + random.uniform(-0.07, 0.07, len(at))
    shape = Polygon([(t[0], foot), *zip(at, edge), (t[-1], foot)]).difference(union_all([box(*h) for h in holes]))
    before = m.tint
    m.tint = {**before, "rubble": linear(*tone) / linear(134, 120, 104)}
    add = m.add
    m.add = lambda material, v, n, uv, *more: add(material, v, n, np.asarray(uv) * 1.6, *more)  # stones the size of a head
    m.slab("rubble", shape, -0.08, 0.0, back=False)
    del m.add
    m.tint = before


def _stones(m, f, high, tone, doors=(), seed=1, t0=0.0, t1=None):
    """Field stones to an even height above the sloping street, with gaps (middle, half width) for the doors."""
    t = np.linspace(t0, f.length if t1 is None else t1, 9)
    top = [(a, f.street(a) + high) for a in t]
    _rough(m, top, tone, [(c - half, -9, c + half, 9) for c, half in doors], min(u for _, u in top) - high - 0.6, seed)


def _perch(m, c, half, u, reach, colour, low=0.52, high=1.15, panels=2):
    """An open balcony with floor at u: panelled up to `low`, turned balusters between there and the rail at `high`."""
    before = m.tint
    m.tint = {**before, "wood": linear(*colour) / linear(170, 165, 160)}
    m.box("wood", c - half, c + half, u - 0.1, u, -reach, 0.1, "k")
    for v in (0.0, low, high - 0.07):
        m.box("wood", c - half, c + half, u + v, u + v + 0.07, -reach, -reach + 0.07)
        for t in (c - half, c + half - 0.07):
            m.box("wood", t, t + 0.07, u + v, u + v + 0.07, -reach + 0.07, 0.0, "fk")
    m.box("wood", c - half + 0.03, c + half - 0.03, u + 0.07, u + low, -reach + 0.03, -reach + 0.05)
    wide = 2 * half / panels
    for k in range(panels):
        t = c - half + (k + 0.5) * wide
        m.box("wood", t - wide * 0.36, t + wide * 0.36, u + 0.14, u + low - 0.06, -reach + 0.01, -reach + 0.03, "k")
        m.box("wood", t - wide * 0.16, t + wide * 0.16, u + 0.22, u + low - 0.14, -reach - 0.01, -reach + 0.01, "k")
    for t in (c - half + 0.03, c + half - 0.05):
        m.box("wood", t, t + 0.02, u + 0.07, u + low, -reach + 0.03, 0.0, "fk")
    shape = [(r, u + low + 0.07 + v * (high - low - 0.14)) for r, v in ((0.034, 0.0), (0.034, 0.18), (0.045, 0.27), (0.026, 0.51), (0.04, 0.76), (0.034, 1.0))]
    for t in np.linspace(c - half + 0.035, c + half - 0.035, round(2 * half / 0.24) + 1):
        m.turned("wood", t, -reach + 0.035, shape, 5)
    for t in (c - half + 0.035, c + half - 0.035):
        for d in np.arange(-reach + 0.24, -0.05, 0.2):
            m.turned("wood", t, d, shape, 5)
    m.tint = before


def _tiers(m, c, half, u, colour, reach=0.42, high=1.0):
    """A small balcony with floor at u and two rows of short turned balusters, one above the other."""
    before = m.tint
    m.tint = {**before, "wood": linear(*colour) / linear(170, 165, 160)}
    m.box("wood", c - half, c + half, u - 0.12, u, -reach, 0.1, "k")
    for t in (c - half * 0.7, c + half * 0.7):
        m.box("wood", t - 0.05, t + 0.05, u - 0.26, u - 0.12, -reach * 0.75, 0.0, "uk")
    middle = high / 2
    for v in (middle - 0.03, high - 0.06):
        m.box("wood", c - half, c + half, u + v, u + v + 0.06, -reach, -reach + 0.07)
        for t in (c - half, c + half - 0.07):
            m.box("wood", t, t + 0.07, u + v, u + v + 0.06, -reach + 0.07, 0.0, "fk")
    for t in (c - half, c + half - 0.07):
        m.box("wood", t, t + 0.07, u, u + high, -reach, -reach + 0.07, "bu")
    spots = [(t, -reach + 0.035) for t in np.linspace(c - half + 0.035, c + half - 0.035, round(2 * half / 0.15) + 1)[1:-1]]
    spots += [(t, d) for t in (c - half + 0.035, c + half - 0.035) for d in (-reach * 0.62, -reach * 0.28)]
    for low, top in ((u, u + middle - 0.03), (u + middle + 0.03, u + high - 0.06)):
        for t, d in spots:
            m.turned("wood", t, d, [(0.024, low), (0.036, low + (top - low) * 0.35), (0.018, low + (top - low) * 0.55), (0.028, top)], 4)
    m.tint = before


def _coat(m, top, foot, colour, holes=(), d=0.02):
    """A differently coloured coat over the lower wall, ending above in the line through the points `top`."""
    from city import PLASTER

    before = m.tint
    m.tint = {**before, "plaster": linear(*colour) / PLASTER}
    shape = Polygon([(top[0][0], foot), *top, (top[-1][0], foot)]).difference(union_all([box(*h) for h in holes]))
    m.slab("plaster", shape, -d, 0.0, back=False)
    m.tint = before


def _peel(m, spots, colour, seed=1, flat=1.0):
    """Places (t, u, size) where paint or plaster has come off. flat: how much wider than high they are."""
    from city import PLASTER

    before, random = m.tint, np.random.default_rng(seed)
    m.tint = {**before, "plaster": linear(*colour) / PLASTER}
    for t, u, size in spots:
        a = np.linspace(0, 2 * np.pi, 12)[:-1]
        r = size * random.uniform(0.35, 1.0, 11)
        m.slab("plaster", Polygon(np.column_stack([t + r * np.cos(a) * flat, u + r * np.sin(a)])), -0.008, 0.0, back=False)
    m.tint = before


def _flag(m, t, u, stripes, across=False, tall=1.7):
    """A flag drooping from a pole that leans out of the wall. across: the stripes run along the cloth."""
    from city import PLASTER

    before = m.tint
    foot, tip = np.array([t, u, -0.04]), np.array([t + 0.12, u + tall, -0.55])
    way = (tip - foot) / np.linalg.norm(tip - foot)
    side = np.cross(way, [1, 0, 0])
    side /= np.linalg.norm(side)
    m.tint = {**before, "metal": linear(30, 32, 34) / linear(235, 235, 235)}
    for a, b in ((np.array([1, 0, 0]), side), (side, np.array([-1, 0, 0])), (np.array([-1, 0, 0]), -side), (-side, np.array([1, 0, 0]))):
        p, q = a * 0.014, b * 0.014
        m.quad("metal", [foot + p, tip + p, tip + q, foot + q], (a + b) / 1.4142, [[0, 0], [1, 0], [1, 0.03], [0, 0.03]])
    a, w = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 13), indexing="ij")
    folds = 0.055 * np.sin(9 * a + 3 * w) * w ** 0.5
    cloth = tip - a[..., None] * 0.8 * way * (1 - 0.35 * w[..., None]) + w[..., None] * np.array([0.34, -0.98, 0.06]) + folds[..., None] * np.array([0.5, 0, 1.0])
    normal = np.cross(np.gradient(cloth, axis=0), np.gradient(cloth, axis=1))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    for i in range(7):
        for j in range(12):
            corners = [cloth[i, j], cloth[i + 1, j], cloth[i + 1, j + 1], cloth[i, j + 1]]
            normals = np.array([normal[i, j], normal[i + 1, j], normal[i + 1, j + 1], normal[i, j + 1]])
            k = (i + 0.5) / 7 if across else (j + 0.5) / 12
            colour = linear(*stripes[int(k * len(stripes))]) / PLASTER
            uv = [[i / 9, j / 12], [(i + 1) / 9, j / 12], [(i + 1) / 9, (j + 1) / 12], [i / 9, (j + 1) / 12]]
            m.add("plaster", corners, normals, uv, [[0, 1, 2], [0, 2, 3]], colour)
            m.add("plaster", corners, -normals, uv, [[2, 1, 0], [3, 2, 0]], colour)
    m.tint = before


PERU = ((200, 24, 40), (240, 240, 238), (200, 24, 40))
RAINBOW = ((200, 30, 44), (236, 120, 36), (240, 208, 50), (40, 140, 70), (120, 190, 226), (40, 70, 160), (90, 50, 130))  # the city's


def _globe(m, t, u):
    """A glass globe on a short black arm."""
    before = m.tint
    m.tint = {**before, "metal": linear(30, 32, 34) / linear(235, 235, 235)}
    m.box("metal", t - 0.03, t + 0.03, u - 0.2, u - 0.1, -0.16, 0.0, "k")
    m.turned("metal", t, -0.16, [(0.06, u - 0.15), (0.06, u - 0.1)], 8)
    a = np.linspace(-1.3, 1.5, 7)
    m.turned("lamp", t, -0.16, [(0.12 * np.cos(q), u + 0.12 * np.sin(q)) for q in a], 10)
    m.tint = before


def _rock(m, f, t1, high, tone, reach=0.4, seed=3):
    """Living rock at the foot of a wall, falling away towards t1."""
    before, random = m.tint, np.random.default_rng(seed)
    t, v = np.linspace(0, t1, 17), np.linspace(0, 1, 9)
    fade = np.sqrt(np.clip(1.02 - t / t1, 0, 1))
    street = np.array([f.street(a) for a in t])
    top = np.maximum(high * fade + street[0] * (1 - t / t1) + street[-1] * (t / t1) + random.uniform(-0.12, 0.12, 17), street + 0.05)
    u = (street - 0.3) + v[:, None] * (top - street + 0.3) + random.uniform(-0.05, 0.05, (9, 17)) * np.sin(np.pi * v)[:, None]
    d = -np.minimum(0.44, 0.05 + (reach * (1 - v[:, None] ** 2) * fade * random.uniform(0.55, 1.1, (9, 17))))
    d[-1] = 0.0
    p = np.stack([np.tile(t, (9, 1)), u, d], 2)
    m.tint = {**before, "rubble": linear(*tone) / linear(134, 120, 104)}
    for (_, u0, d0), (_, u1, d1) in zip(p[:, 0], p[1:, 0]):  # its end
        m.quad("rubble", [[0, u0, 0], [0, u1, 0], [0, u1, d1], [0, u0, d0]], [-1, 0, 0], [[0, u0], [0, u1], [d1, u1], [d0, u0]])
        m.quad("rubble", [[0, u0, d0], [0, u1, d1], [0, u1, 0], [0, u0, 0]], [-1, 0, 0], [[d0, u0], [d1, u1], [0, u1], [0, u0]])
    for i in range(8):
        for j in range(16):
            tint = linear(*tone) / linear(134, 120, 104) * random.uniform(0.8, 1.15)
            for tri in ((p[i, j], p[i, j + 1], p[i + 1, j + 1]), (p[i, j], p[i + 1, j + 1], p[i + 1, j])):
                normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                normal *= -np.sign(normal[2] or -1) / max(np.linalg.norm(normal), 1e-9)
                m.add("rubble", tri, np.tile(normal, (3, 1)), np.array(tri)[:, :2] * 1.3, [[0, 1, 2]], tint)
    m.tint = before


def _steps(top, tone):
    """What _rough looks like from far away."""
    return [(a, b, -0.5, min(u, v), tone, 0.06) for (a, u), (b, v) in zip(top, top[1:]) if b - a > 0.3]


def _hall(m, f, c, half, high, front=0.03):
    """Dark sides and ceiling for an open doorway."""
    before, u = m.tint, _sill(f, c, half)
    m.tint = {**before, "wood": linear(24, 20, 18) / linear(170, 165, 160)}
    for t0, t1 in ((c - half, c - half + 0.015), (c + half - 0.015, c + half)):
        m.box("wood", t0, t1, u, u + high, front, 0.52, "kbu")
    m.box("wood", c - half, c + half, u + high - 0.015, u + high, front, 0.52, "klr")
    m.box("wood", c - half, c + half, u - 0.02, u, 0.2, 0.52, "fklr")
    m.tint = before


def _lamp(m, t, u, reach=0.35):
    before = m.tint
    m.tint = {**before, "metal": linear(30, 32, 34) / linear(235, 235, 235)}
    m.box("metal", t - 0.018, t + 0.018, u + 0.34, u + 0.375, -reach, 0.0, "k")
    m.box("metal", t - 0.04, t + 0.04, u + 0.2, u + 0.45, -0.03, 0.0, "k")
    m.turned("lamp", t, -reach, [(0.06, u), (0.1, u + 0.24)], 4)
    m.turned("metal", t, -reach, [(0.12, u + 0.24), (0.11, u + 0.27), (0.02, u + 0.36)], 4)
    m.tint = before


# ---------------------------------------------------------------- Huaynapata and Pumacurco


def _pacheco():
    foot_w = [(0, 1.0), (6.0, 1.05), (8.1, 1.05), (8.9, 1.22), (9.6, 1.1), (10.85, 1.1), (10.9, 0.35), (11.55, 0.35), (11.6, 1.1), (13.0, 1.15), (14.9, 1.4), (16.0, 1.5), (17.2, 1.75), (18.79, 1.95)]
    foot_e = [(0, 1.8), (1.3, 1.75), (1.36, 2.05), (5.2, 1.95), (8.3, 1.75), (10.47, 1.6)]

    def west(m, f):
        doors = [(c - half, -2, c + half, _sill(f, c, half) + 2.5) for c, half in ((7.0, 0.72), (15.5, 0.46))]
        _rough(m, foot_w, RED, doors)
        for t in (4.0, 7.2, 11.2, 14.9):
            _cage(m, t, 0.46, 2.98 if t != 7.2 else 3.06, 4.28, pots=True)
        u = _sill(f, 7.0, 0.72)
        _blocks(m, 7.0, 0.72, u, u + 2.3, 0.34, 0.42, cap=0.04)
        _studs(m, 7.0, 0.72, u, u + 2.3, 6)
        u = _sill(f, 15.5, 0.46) + 0.24
        _blocks(m, 15.5, 0.46, u, u + 2.2, 0.22, 0.0, ragged=0.03)
        m.tint = {"smooth": linear(116, 106, 100) / linear(138, 122, 111)}
        m.box("smooth", 14.65, 16.35, u + 2.2, u + 2.32, -0.2, 0.0, "k")
        m.box("smooth", 14.9, 16.1, u - 0.7, u + 0.03, -0.42, 0.24, "k")  # the kerb climbs to it in two steps
        m.box("smooth", 14.6, 16.4, u - 0.9, u - 0.17, -0.44, 0.0, "k")
        m.tint = {}
        _globe(m, 5.4, 3.05)
        _globe(m, 8.6, 3.05)
        _lamp(m, 15.65, 2.62)
        _flag(m, 8.95, 2.8, PERU)
        _flag(m, 9.3, 2.8, RAINBOW, True)
        for t in np.linspace(4.85, 6.75, 6):  # bosses in the plaster
            m.slab("plaster", Point(t, 4.86).buffer(0.055, 4), -0.045, 0.0, back=False)
        m.tint = {"metal": linear(30, 32, 34) / linear(235, 235, 235)}
        for t in (8.95, 9.3, 9.65):  # sockets for the flags
            m.box("metal", t - 0.05, t + 0.05, 2.7, 2.9, -0.06, 0.0, "k")

    def east(m, f):
        _rough(m, foot_e, RED, [(2.6, 1.9, 3.4, 3.0), (8.32, 1.35, 9.18, 3.0)])
        _cage(m, 2.75, 0.48, 3.35, 4.6, pots=True)
        m.tint = {"wood": linear(70, 84, 100) / linear(170, 165, 160)}
        ring = box(2.6, 1.93, 3.4, 2.87).difference(box(2.68, 2.01, 3.32, 2.79))
        m.slab("wood", ring, -0.07, 0.02, back=False)

    photos = ["Casa Pacheco, Calle Waynapata 385, Barrio de San Cristóbal.jpg", "Portón en el Centro Histórico, Cusco 2026 01.jpg"]
    window = {"frame": None, "panes": (2, 3)}
    return [
        {
            "name": "Casa Pacheco, Huaynapata",
            "datum": (80.1, 251.7, 0.0),
            "eaves": PAINTED,
            "photos": photos,
            "line": ((71.48, 247.82), (88.05, 256.59)),
            "eave": 5.35,
            "wall": WHITE,
            "joinery": BLUE,
            "base": "rubble",
            "high": 0.3,
            "base_tone": RED,
            "openings": [
                ("gate", 7.0, 1.44, 0, 2.3, BLUE, PLAIN),
                ("door", 15.5, 0.92, 0.24, 2.44, (24, 52, 116), PLAIN),
                *(("window", t, 0.92, 2.98 if t != 7.2 else 3.06, 4.28, BLUE, window) for t in (4.0, 7.2, 11.2, 14.9)),
                ("window", 1.5, 0.3, 3.1, 4.1, (40, 50, 70), window),
                ("window", 11.1, 0.55, 1.6, 2.1, (40, 50, 70), {"frame": None, "panes": (1, 1)}),
            ],
            "draw": west,
            "flat": [(5.9, 8.1, 0.0, 2.9, STONE, 0.07), (14.8, 16.2, 0.0, 2.3, STONE, 0.07), *_steps(foot_w, RED)],
        },
        {
            "name": "Casa Pacheco, Pumacurco",
            "datum": (80.1, 251.7, 0.0),
            "eaves": PAINTED,
            "photos": photos,
            "line": ((88.05, 256.59), (83.11, 265.81)),
            "eave": 5.35,
            "wall": WHITE,
            "joinery": BLUE,
            "base": "rubble",
            "high": 0.3,
            "base_tone": RED,
            "openings": [
                ("window", 2.75, 0.96, 3.35, 4.6, BLUE, window),
                ("window", 3.0, 0.64, 2.01, 2.79, (30, 48, 70), {"frame": None, "panes": (1, 1)}),
                ("window", 7.9, 0.85, 3.2, 4.5, (34, 40, 52), window),
                ("grille", 8.75, 0.85, 1.35, 2.75, (84, 42, 36), {"frame": None}),
            ],
            "bands": [(7.4, 10.47, 1.6, 2.95, 0.012, "plaster", (226, 208, 158))],
            "draw": east,
            "flat": _steps(foot_e, RED),
        },
    ]


def _cebe():
    # Rectified from the photograph: x runs from the left edge of the first upper window (0) to the last one's right edge (1).
    t = lambda x: 17.8 * x + 1.4
    upper = [(t(0.03), 0.55), (t(0.367), 0.55), (t(0.725), 0.55), (t(0.975), 0.45)]
    grey = (138, 126, 118)
    doors = [(t(0.02), 0.75, 2.3, 0.36, 0.22), (t(0.365), 0.76, 2.5, 0.62, 0.62), (t(0.71), 0.46, 2.3, 0.38, 0.0)]

    def draw(m, f):
        for c, half in upper:
            _rail(m, c, half, 3.7, BROWN, 0.88)
            _lining(m, f, c, half, 3.7, 5.4, BROWN)
        m.tint = {"smooth": linear(196, 186, 170) / linear(138, 122, 111)}
        m.box("smooth", upper[0][0] - 0.62, upper[0][0] + 0.62, 3.58, 3.7, -0.12, 0.05, "k")
        m.tint = {}
        for c, half, top, jamb, beam in doors:
            u = _sill(f, c, half)
            _blocks(m, c, half, u, u + top, jamb, beam, (126, 104, 92), cornice=0.12 if beam > 0.5 else 0.0, corbels=beam > 0, ragged=0.0)
        _studs(m, doors[1][0], 0.76, _sill(f, doors[1][0], 0.76), 2.5, 5)
        _stones(m, f, 0.85, grey, [(c, half) for c, half, *_ in doors])

    return {
        "name": "CEBE San Francisco de Asís",
        "photos": ["CEBE San Francisco de Asís, Cusco 02.jpg"],
        "line": ((48.02, 234.65), (66.13, 243.15)),
        "eave": 6.1,
        "wall": CREAM,
        "joinery": BROWN,
        "base": "rubble",
        "high": 0.85,
        "base_tone": grey,
        "openings": [
            *(("window", c, half * 2, 3.7, 5.4, BROWN, {"frame": "wood", "wide": 0.05, "panes": (2, 3)}) for c, half in upper),
            *(("gate" if half > 0.5 else "door", c, half * 2, 0, top, (62, 38, 32), PLAIN) for c, half, top, *_ in doors),
            *(("grille", t(x), 0.52, 1.5, 2.02, BROWN, {"frame": None, "panes": (1, 1)}) for x in (0.255, 0.475)),
            ("grille", t(0.965), 0.72, 2.3, 3.15, BROWN, {"frame": None}),
        ],
        "draw": draw,
        "flat": [(c - half - jamb, c + half + jamb, 0.0, top + beam + 0.1, (126, 104, 92), 0.07) for c, half, top, jamb, beam in doors],
    }


def _cebe_neighbour():
    """The pinkish house joined to the west end of the CEBE. Its other half stands where the map has a gap of 7 m."""

    def draw(m, f):
        u = _sill(f, 1.3, 0.65)
        _blocks(m, 1.3, 0.65, u, u + 2.2, 0.42, 0.12, (150, 136, 122), corbels=False, cornice=0.0, ragged=0.04)
        iron_rail(m, 0.65, 1.95, u + 0.05, u + 2.15, -0.02, 0.11)
        _rail(m, 1.3, 0.62, 3.45, BROWN, 0.8)
        _lining(m, f, 1.3, 0.62, 3.45, 5.0, BROWN)

    return {
        "name": "Pinkish house beside the CEBE, Huaynapata",
        "photos": ["CEBE San Francisco de Asís, Cusco 01.jpg"],
        "line": ((44.18, 232.85), (48.02, 234.65)),
        "wall": (238, 212, 186),
        "joinery": BROWN,
        "base": "rubble",
        "high": 0.5,
        "openings": [("gate", 1.3, 1.3, 0, 2.2, (62, 44, 38), PLAIN), ("window", 1.3, 1.24, 3.45, 5.0, BROWN, {"frame": None, "panes": (2, 3)})],
        "draw": draw,
        "flat": [(0.23, 2.37, 0.0, 2.3, (150, 136, 122), 0.07)],
    }


CHESTNUT = (122, 70, 52)  # balconies at the crossing of Huaynapata and Arco Iris


def _huaynapata_cream():
    """The cream house between the CEBE and Arco Iris, with red-brown balconies.

    The photograph was fitted with the known windows of the CEBE. It makes the front 21 m long, the map 17 m."""
    ochre = (178, 138, 92)

    def south(m, f):
        for c, half in ((5.5, 2.0), (14.6, 1.8)):
            _perch(m, c, half, 3.75, 0.7, CHESTNUT, 0.7, 1.25, 4)
        _lamp(m, 0.55, 2.7, 0.4)
        for c, half in ((12.75, 0.95), (15.35, 1.15)):
            _hall(m, f, c, half, 2.4)

    common = {"photos": ["CEBE San Francisco de Asís, Cusco 01.jpg"], "datum": (22.9, 222.6, 0.0), "eave": 6.6, "eaves": SMOOTH, "wall": (240, 226, 186), "joinery": CHESTNUT, "high": 0}
    glazed = {"frame": None, "panes": (2, 4)}
    return [
        {
            **common,
            "name": "Cream house with red-brown balconies, Huaynapata",
            "line": ((22.60, 223.11), (37.52, 231.06)),
            "openings": [
                *(("window", t, 1.3, 3.77, 6.05, CHESTNUT, glazed) for t in (6.65, 15.1)),
                *(("window", t, 0.75, 4.85, 5.85, CHESTNUT, {"frame": None}) for t in (3.6, 11.6)),
                *(("open", t, wide, 0, 2.4, BROWN, PLAIN) for t, wide in ((12.75, 1.9), (15.35, 2.3))),
                ("gate", 9.9, 1.5, 0, 2.5, ochre, PLAIN),
                ("door", 6.8, 1.0, 0, 2.2, (92, 56, 40), PLAIN),
                ("window", 4.5, 0.85, 1.2, 2.3, BROWN, {"frame": None}),
                ("door", 0.95, 0.9, 0, 2.2, (58, 44, 40), PLAIN),
            ],
            "draw": south,
            "flat": [(c - half, c + half, 3.65, 5.0, CHESTNUT, 0.65) for c, half in ((5.5, 2.0), (14.6, 1.8))],
        },
        {
            **common,
            "name": "Cream house with red-brown balconies, west corner",
            "line": _part((18.17, 231.30), (22.60, 223.11), 5.6, 9.32),
            "openings": [("window", 2.2, 1.0, 3.77, 6.05, CHESTNUT, glazed)],
            "draw": lambda m, f: _perch(m, 2.0, 1.4, 3.75, 0.7, CHESTNUT, 0.7, 1.25, 3),
            "flat": [(0.6, 3.4, 3.65, 5.0, CHESTNUT, 0.65)],
        },
    ]


def _muyucmarca():
    """The white guesthouse where Huaynapata flattens out. The map leaves a gap of 4 m in it, with one of its four windows."""
    zero = (-32.6, 192.0, 0.0)  # the street at its door

    def window(m, t):
        _rail(m, t, 0.5, 3.35, MUYU, 0.8)

    def east(m, f):
        for t in (1.1, 4.3):
            window(m, t)
            _pots(m, t, 0.4, 4.15, -0.12, 0.02, (190, 60, 50))
        u = _sill(f, 1.0, 0.55)
        _rough(m, [(0, 1.1), (2.4, 1.15), (4.4, 1.1), (6.16, 1.15)], RED, [(0.45, -2, 1.55, u + 2.3)], seed=2)
        _blocks(m, 1.0, 0.55, u, u + 2.35, 0.36, 0.28, cornice=0.0)
        for t in (0.25, 1.9):
            _lamp(m, t, 2.75, 0.3)

    def west(m, f):
        window(m, 1.4)
        _rough(m, [(0, 1.15), (2.98, 1.2)], RED, seed=3)
        _cage(m, 1.4, 0.36, 1.5, 2.5, 0.12)
        m.tint = {"metal": linear(28, 30, 34) / linear(235, 235, 235)}
        for t, high in ((1.04, 0.1), (1.22, 0.17), (1.4, 0.28), (1.58, 0.17), (1.76, 0.1)):  # its cresting
            m.box("metal", t - 0.01, t + 0.01, 2.55, 2.55 + high, -0.13, -0.11, "b")
        m.tint = {}
        _flag(m, 2.6, 3.2, PERU)

    common = {
        "photos": ["Mirador cusqueño de Waynapata.jpg"],
        "eave": 5.9,
        "eaves": {"boards": (232, 232, 228), "beams": (104, 78, 62)},
        "datum": zero,
        "wall": (232, 234, 236),
        "joinery": MUYU,
        "base": "rubble",
        "high": 0.9,
        "base_tone": RED,
    }
    upper = lambda *ts: [("window", t, 1.0, 3.35, 5.0, MUYU, {"frame": None, "panes": (2, 3)}) for t in ts]
    return [
        {
            **common,
            "name": "White guesthouse, Huaynapata, east part",
            "line": ((-33.25, 192.36), (-27.52, 194.60)),
            "openings": [*upper(1.1, 4.3), ("door", 1.0, 1.1, 0, 2.35, (98, 48, 34), PLAIN)],
            "draw": east,
            "flat": [(0.1, 1.9, 0.0, 2.65, STONE, 0.07)],
        },
        {
            **common,
            "name": "White guesthouse, Huaynapata, west part",
            "line": _part((-47.41, 188.20), (-38.33, 188.61), 6.1, 9.09),
            "openings": [*upper(1.4), ("window", 1.4, 0.7, 1.5, 2.5, BROWN, {"frame": None})],
            "draw": west,
        },
        {
            **common,
            "name": "White guesthouse, Huaynapata, bend in the wall",
            "line": ((-38.33, 188.61), (-36.70, 189.22)),
            "draw": lambda m, f: _rough(m, [(0, 1.2), (1.74, 1.1)], RED, seed=4),
        },
    ]


def _auxiliadora():
    """Colegio María Auxiliadora: 27 m with five bays, then 28 m with three rows of nine windows."""
    wall = (244, 224, 182)
    dark = {"frame": None, "panes": (2, 4)}
    five = (23.4, 20.4, 17.7, 12.6, 9.9)
    nine = [27.2 - 3.1 * k + (0.3 if k == 5 else 0) for k in range(9)]  # the sixth would stand across a joint of the mapped house
    level = (107.92, 240.23)  # the street in front of the corner building
    red = {"boards": (126, 62, 42), "beams": (92, 42, 30)}

    def corner(m, f):
        if not _here(f, 15.2):
            return
        for t in five:
            _rail(m, t, 0.52, 5.65, BROWN, 0.75, 0.05)
            _rail(m, t, 0.52, 2.85, BROWN, 0.75, 0.05)
        u = _sill(f, 15.2, 0.5)
        _blocks(m, 15.2, 0.5, u, u + 2.1, 0.32, 0.5, (142, 112, 98), cap=0.1, cornice=0.2, ragged=0.03)
        _rough(m, [(8.0, 1.95), (26.84, 1.95)], RED, [(14.7, -3, 15.7, 3)], -1.8)
        _rough(m, [(0.0, 0.5), (8.0, 0.5)], RED, [], -2.1, 2)

    def wing(m, f):
        if not _here(f, 20.0):
            return
        _rough(m, [(0.0, 1.5), (22.9, 1.5)], RED, [], -2.1, 3)
        _rough(m, [(22.9, 2.0), (28.1, 2.0)], RED, [], -2.1, 4)

    photos = ["Fachada Colegio María Auxiliadora, Cusco.jpg"]
    return [
        {
            "name": "Colegio María Auxiliadora, corner",
            "datum": (*level, 0.0),
            "eaves": red,
            "photos": photos,
            "line": ((113.66, 228.10), (101.12, 251.80)),
            "eave": 8.0,
            "wall": wall,
            "joinery": BROWN,
            "high": 0,
            "openings": [
                *(("window", t, 1.05, u, u + tall, BROWN, dark) for t in five for u, tall in ((2.85, 1.75), (5.65, 1.6))),
                ("door", 15.2, 1.0, 0, 2.1, (110, 50, 40), PLAIN),
                *(("window", t, w, u0, u1, BROWN, dark) for t, w, u0, u1 in ((6.4, 0.95, 5.3, 7.05), (6.1, 0.95, 2.1, 3.95), (3.6, 0.6, 6.3, 7.05), (3.4, 0.9, 3.65, 5.4), (3.2, 0.9, 0.7, 2.65), (5.0, 0.5, 0.6, 1.2))),
            ],
            "bands": [(8.0, 26.84, -1.6, 1.95, 0.06, "rubble", RED), (0.0, 8.0, -1.9, 0.5, 0.06, "rubble", RED), (7.85, 8.0, 0.5, 7.9, 0.03, "plaster", (222, 204, 158))],
            "draw": corner,
            "flat": [(14.3, 16.1, 0.3, 2.8, (142, 112, 98), 0.07)],
        },
        {
            "name": "Colegio María Auxiliadora, long wing",
            "datum": (*level, -2.28),
            "eaves": red,
            "photos": photos,
            "line": ((126.81, 203.25), (113.66, 228.10)),
            "eave": 10.28,  # level with the corner
            "wall": wall,
            "joinery": BROWN,
            "high": 0,
            "openings": [("window", t, 1.4, u0, u1, BROWN, {"frame": None, "panes": (2, 3)}) for t in nine for u0, u1 in ((2.05, 3.7), (4.9, 6.75), (8.2, 9.95))],
            "bands": [(0.0, 28.13, 4.72, 4.9, 0.05, "plaster", None), (0.0, 28.13, 8.02, 8.2, 0.05, "plaster", None), (0.0, 22.9, -1.9, 1.5, 0.06, "rubble", RED), (22.9, 28.13, -0.5, 2.0, 0.06, "rubble", RED)],
            "draw": wing,
        },
        {
            "name": "Colegio María Auxiliadora, Huaynapata side",
            "datum": (*level, 0.0),
            "eaves": red,
            "photos": photos,
            "line": ((101.12, 251.80), (90.17, 246.34)),
            "wall": wall,
            "base": "rubble",
            "high": 1.25,
            "base_tone": RED,
            "draw": lambda m, f: _stones(m, f, 1.25, RED, seed=5),
        },
    ]


def _steps_house():
    """The tall house above the steps where Huaynapata begins, with a small turquoise balcony."""

    def draw(m, f):
        u = _sill(f, 6.3, 0.5)
        _blocks(m, 6.3, 0.5, u, u + 2.05, 0.3, 0.3, (150, 128, 104), cap=0.05, cornice=0.14)
        m.tint = {"wood": linear(92, 128, 158) / linear(170, 165, 160)}
        for t in (3.62, 5.14):  # posts of the balcony, tied back above the rail
            m.box("wood", t, t + 0.09, 3.35, 4.62, -0.45, -0.36)
        m.tint = {}
        _rock(m, f, 5.1, 2.0, (140, 120, 104))
        m.tint = {}
        _stones(m, f, 1.15, (140, 128, 116), [(6.3, 0.5)], 6, 5.0)

    turquoise = (92, 128, 158)
    return {
        "name": "House above the steps, Huaynapata",
        "eaves": {"boards": (236, 230, 214), "beams": None},
        "photos": ["Bajada de la calle Teqsicocha.jpg", "Strato Huaynapata (Kusko) 01.jpg", "Subida de la calle Huaynapata.jpg"],
        "line": ((-91.56, 171.73), (-83.14, 175.49)),
        "eave": 6.5,
        "wall": (236, 230, 212),
        "joinery": turquoise,
        "base": "rubble",
        "high": 1.15,
        "base_tone": (140, 128, 116),
        "openings": [
            ("french", 4.42, 0.95, 3.4, 5.4, turquoise, {"frame": None, "side": 0.3, "reach": 0.45, "high": 1.0}),
            ("door", 6.3, 1.0, 0, 2.05, (72, 48, 40), PLAIN),
            ("window", 7.6, 0.7, 4.0, 5.3, (74, 64, 56), {"frame": None}),
            ("window", 4.75, 0.35, 1.75, 2.2, BROWN, {"frame": None, "panes": (1, 1)}),
            ("window", 2.2, 0.5, 2.3, 3.2, BROWN, {"frame": None, "panes": (1, 2)}),
        ],
        "draw": draw,
        "flat": [(5.5, 7.1, 0.0, 2.6, (150, 128, 104), 0.07)],
    }


# ---------------------------------------------------------------- Suecia


def _suecia_322():
    upper = (2.75, 5.5, 7.45)

    def draw(m, f):
        for t in upper:
            _cage(m, t, 0.4, 3.15, 4.8, 0.14, PALE, 0.14, 0.17)
        for t, w in ((1.6, 0.42), (3.2, 0.38)):
            _cage(m, t, w, 0.95, 2.4, 0.1, PALE, 0.13, 0.17)
        m.tint = {"metal": linear(*PALE) / linear(235, 235, 235)}
        for t, half, u0, u1 in [(1.6, 0.42, 0.95, 2.4), (3.2, 0.38, 0.95, 2.4), *((t, 0.4, 3.15, 4.8) for t in upper)]:
            m.box("metal", t + 0.03, t + half, u0, u1, 0.03, 0.06, "k")  # one leaf of the shutters closed
            if u0 > 3:
                m.box("metal", t - half, t - half * 0.45, u0, u1, 0.03, 0.06, "k")
        m.box("metal", 7.58, 7.92, 1.7, 2.4, 0.03, 0.06, "k")
        u = _sill(f, 5.35, 0.58)
        for a, b in zip(np.linspace(4.79, 5.91, 7), np.linspace(4.79, 5.91, 7)[1:]):  # the boarded door
            m.box("metal", a + 0.006, b - 0.006, u, u + 2.2, 0.14, 0.18, "k")
        m.tint = {}
        _blocks(m, 5.35, 0.58, u, u + 2.2, 0.27, 0.38, (152, 126, 108), cornice=0.14, ragged=0.04)
        shades = np.random.default_rng(322).uniform(0.7, 1.1, 12)
        for t0 in (0.62, 2.2):  # stone posts of older doorways, left bare in the plaster
            foot = f.street(t0) - 0.3
            for k, (a, b) in enumerate(zip(np.linspace(foot, 2.6, 6), np.linspace(foot, 2.6, 6)[1:])):
                m.tint = {"smooth": linear(150, 124, 108) / linear(138, 122, 111) * shades[k + int(t0) * 2]}
                m.box("smooth", t0, t0 + 0.27, a, b - 0.012, -0.025, 0.0, "k")
        m.tint = {}

    inside = {"frame": None, "panes": (2, 3)}
    return {
        "name": "White house with pale blue shutters, Suecia 322",
        "photos": ["Calle Suecia, Centro histórico Cusco 02.jpg"],
        "line": _part((-37.67, 86.81), (-28.70, 75.87), 0, 8.2),
        "eave": 5.75,
        "wall": WHITE,
        "joinery": FADED,
        "high": 0,
        "openings": [
            *(("window", t, 0.8, 3.15, 4.8, FADED, inside) for t in upper),
            ("window", 1.6, 0.84, 0.95, 2.4, FADED, inside),
            ("window", 3.2, 0.76, 0.95, 2.4, FADED, inside),
            ("window", 7.75, 0.35, 1.7, 2.4, FADED, {"frame": None, "panes": (1, 2)}),
            ("door", 5.35, 1.16, 0, 2.2, (150, 184, 208), PLAIN),
        ],
        "draw": draw,
        "flat": [(4.5, 6.2, -0.6, 2.55, (152, 126, 108), 0.07), (0.62, 0.89, -0.2, 2.6, (150, 124, 108), 0.04), (2.2, 2.47, -0.2, 2.6, (150, 124, 108), 0.04)],
    }


def _suecia_white():
    dark = (52, 46, 44)
    return {
        "name": "White house beside Suecia 322",
        "eaves": PAINTED,
        "photos": ["Calle Suecia, Centro histórico Cusco 02.jpg"],
        "line": _part((-37.67, 86.81), (-28.70, 75.87), 8.2, 14.14),
        "wall": (236, 234, 226),
        "joinery": dark,
        "base": "rubble",
        "high": 0.3,
        "openings": [
            ("window", 1.5, 0.45, 3.4, 4.6, (120, 124, 60), {"frame": None, "panes": (1, 2)}),
            ("window", 3.4, 0.45, 3.4, 4.6, dark, {"frame": None, "panes": (1, 2)}),
            ("door", 1.5, 0.75, 0, 2.05, dark, {"wide": 0.14}),
            ("open", 2.95, 1.0, 0, 2.2, dark, {"wide": 0.16}),
            ("door", 4.4, 0.8, 0, 2.15, (122, 66, 46), PLAIN),
        ],
        "draw": lambda m, f: (_hall(m, f, 2.95, 0.5, 2.2), _lamp(m, 3.7, 2.5, 0.25), _lamp(m, 5.2, 2.5, 0.25)),
    }


def _suecia_310():
    """The cream house at the foot of the street, with blue balustrades and a blue balcony."""
    bright = (28, 90, 160)
    upper = (1.7, 3.9, 5.5)

    def draw(m, f):
        m.tint = {"wood": linear(*bright) / linear(170, 165, 160)}
        for t in upper:  # flat sawn balusters, each with an eye in the middle
            for u in (2.95, 3.68):
                m.box("wood", t - 0.5, t + 0.5, u, u + 0.07, -0.02, 0.05, "k")
            for s in np.linspace(t - 0.36, t + 0.36, 5):
                m.box("wood", s - 0.05, s + 0.05, 3.27, 3.45, 0.0, 0.04, "k")
                for a, b in ((3.02, 3.27), (3.45, 3.68)):
                    m.box("wood", s - 0.028, s + 0.028, a, b, 0.0, 0.04, "kbu")
        m.tint = {}
        u = _sill(f, 5.3, 0.6)
        _blocks(m, 5.3, 0.6, u, u + 2.2, 0.28, 0.0, (120, 104, 92), corbels=False, ragged=0.05)
        m.tint = {"wood": linear(58, 46, 40) / linear(170, 165, 160)}
        m.box("wood", 4.75, 5.85, u + 2.16, u + 2.38, -0.05, 0.2, "k")
        for sign in (-1, 1):  # carved capitals under a wooden lintel
            m.tint = {"smooth": linear(96, 84, 76) / linear(138, 122, 111)}
            m.box("smooth", 5.3 + sign * 0.78 - 0.24, 5.3 + sign * 0.78 + 0.24, u + 2.1, u + 2.38, -0.16, 0.0, "k")
        m.tint = {}
        _lamp(m, 4.4, 2.5, 0.2)

    return {
        "name": "Cream house with blue balcony, Suecia 310",
        "photos": ["Calle Suecia, Centro histórico Cusco 05.jpg", "Calle Suecia, Centro histórico Cusco 02.jpg"],
        "line": ((-28.70, 75.87), (-22.27, 69.67)),
        "wall": (236, 218, 178),
        "joinery": bright,
        "high": 0,
        "openings": [
            *(("window", t, 1.0, 2.95, 4.5, bright, {"frame": None, "panes": (2, 3)}) for t in upper),
            ("shop", 1.2, 1.1, 0, 2.2, (60, 48, 42), {"frame": None, "inside": 0}),
            ("shop", 3.1, 1.2, 0, 2.2, (60, 48, 42), {"frame": None, "inside": 1}),
            ("door", 5.3, 1.2, 0, 2.2, (30, 62, 112), PLAIN),
        ],
        "balconies": [(6.7, 8.7, 2.7, 4.75, "rail", bright)],
        "draw": draw,
        "flat": [(4.4, 6.2, -0.4, 2.3, (120, 104, 92), 0.07)],
    }


def _suecia_ochre():
    return {
        "name": "Ochre house, Suecia",
        "photos": ["Calle Suecia, Centro histórico Cusco 02.jpg"],
        "line": ((-36.49, 79.21), (-44.03, 87.49)),
        "wall": (222, 170, 44),
        "joinery": BROWN,
        "high": 0,
        "openings": [("door", 4.2, 0.95, 0, 2.1, (54, 44, 40), PLAIN), ("window", 1.9, 0.18, 1.5, 2.1, (90, 100, 110), {"frame": None, "panes": (1, 1)})],
        "bands": [(4.75, 4.82, 0.0, 2.75, 0.03, "plaster", (206, 154, 40))],
    }


def _suecia_blue_rails():
    """The long white house with four small balconies. The two downhill ones are seen at a slant only."""
    navy = (30, 72, 134)
    stone = (156, 134, 112)
    glazed = {"frame": None, "panes": (2, 3)}
    balconies = [(2.25, 0.645, 2.7, 1.0), (5.4, 0.645, 2.7, 1.0), (8.9, 0.55, 2.8, 0.9), (11.4, 0.55, 2.8, 0.9)]
    doors = [(2.1, 0.5), (5.7, 0.5), (9.0, 0.48), (12.3, 0.4)]

    def draw(m, f):
        for t, half, u, high in balconies:
            _tiers(m, t, half, u, navy, high=high)
        u = _sill(f, 5.7, 0.5)  # an iron gate in front of the second door
        iron_rail(m, 5.2, 6.2, u + 0.05, u + 2.1, -0.06, 0.1)
        m.tint = {"metal": linear(34, 36, 40) / linear(235, 235, 235)}
        m.box("metal", 5.2, 6.2, u + 0.05, u + 0.4, -0.07, -0.05)
        for k in (1.0, 1.3):
            m.box("metal", 5.2, 6.2, u + k, u + k + 0.03, -0.075, -0.045)
        m.tint = {}
        _stones(m, f, 0.75, stone, doors, 7)

    return {
        "name": "White house with blue rails, Suecia",
        "eaves": PAINTED,
        "photos": ["Calle Suecia, Centro histórico Cusco 03.jpg", "Calle Suecia, Centro histórico Cusco 01.jpg"],
        "line": ((-84.23, 137.69), (-74.12, 128.34)),
        "datum": (-81.8, 134.6, 0.0),
        "eave": 5.1,
        "wall": (234, 230, 222),
        "joinery": navy,
        "base": "rubble",
        "high": 0.75,
        "base_tone": stone,
        "openings": [
            *(("window", t, half * 2 - 0.24, u, 4.65, navy, glazed) for t, half, u, _ in balconies),
            *(("door", t, half * 2, 0, 2.15, (30, 56, 104), PLAIN) for t, half in doors),
        ],
        "draw": draw,
        "flat": [(t - half, t + half, u - 0.12, u + high, navy, 0.4) for t, half, u, high in balconies],
    }


def _suecia_yellow():
    yellow, plinth = (232, 200, 116), (112, 112, 112)
    photos = ["Calle Suecia (Cusco).jpg", "Calle Suecia, Centro histórico Cusco 03.jpg"]
    green = (36, 56, 48)

    def house(m, f):
        _cage(m, 6.3, 0.42, 3.3, 5.0, 0.12)
        _lamp(m, 4.3, 3.0, 0.45)
        _hall(m, f, 1.7, 0.42, 2.2)
        _hall(m, f, 3.3, 0.45, 2.2)
        random = np.random.default_rng(372)
        clear = [(0.0, 1.27), (2.13, 2.84), (3.76, 5.91), (6.89, 9.42)]  # between the doors
        for a, b in clear:  # a plinth painted and scored like ashlar
            m.tint = {"smooth": linear(60, 60, 60) / linear(138, 122, 111)}
            m.box("smooth", a, b, -0.9, 1.26, -0.03, 0.0, "k")
            for row in range(5):
                for t in np.arange(-0.4 * (row % 2), 9.4, 0.8):
                    t0, t1 = max(t, a) + 0.008, min(t + 0.8, b) - 0.008
                    if t1 - t0 > 0.05:
                        m.tint = {"smooth": linear(*plinth) / linear(138, 122, 111) * random.uniform(0.85, 1.15)}
                        m.box("smooth", t0, t1, row * 0.42 - 0.84, row * 0.42 - 0.436, -0.045, 0.0, "k")
        m.tint = {}

    def gate(m, f):
        c, half = 2.35, 1.0
        u = _sill(f, c, half)
        portal(m, c, half, u + 2.45, u, arched=False, order="column", reach=0.3, tone=(134, 130, 126), pediment=None, width=0.5)
        m.tint = {"smooth": linear(120, 116, 112) / linear(138, 122, 111)}
        for t0, t1 in ((c - half - 0.02, c - half + 0.02), (c + half - 0.02, c + half + 0.02)):  # stone lining
            m.box("smooth", t0, t1, u, u + 2.45, -0.1, 0.24, "k")
        m.box("smooth", c - half, c + half, u + 2.43, u + 2.47, -0.1, 0.24, "k")
        m.tint = {}
        _cage(m, c, 0.5, u + 3.5, u + 4.7, 0.2, step=0.24)

    return [
        {
            "name": "Yellow house, Suecia 368",
            "photos": photos,
            "line": ((-88.03, 149.54), (-81.47, 142.83)),
            "eave": 5.9,
            "wall": yellow,
            "joinery": green,
            "high": 0,
            "openings": [
                ("window", 6.3, 0.84, 3.3, 5.0, green, {"frame": None}),
                ("open", 1.7, 0.85, 0, 2.2, green, PLAIN),
                ("open", 3.3, 0.9, 0, 2.2, green, PLAIN),
                ("door", 6.4, 0.95, 0, 2.2, (48, 44, 42), PLAIN),
            ],
            "bands": [(4.55, 4.95, 1.3, 5.7, 0.12, "plaster", (214, 176, 84))],
            "draw": house,
            "flat": [(0.0, 9.33, -0.6, 1.26, plinth, 0.05)],
        },
        {
            "name": "Stone gateway, Suecia 368",
            "photos": photos,
            "line": ((-94.78, 150.44), (-91.79, 147.13)),
            "wall": yellow,
            "joinery": green,
            "high": 0,
            "openings": [("gate", 2.35, 2.0, 0, 2.45, (30, 50, 42), PLAIN), ("window", 2.35, 1.0, 3.5, 4.6, green, {"frame": None})],
            "draw": gate,
            "flat": [(0.85, 3.85, -0.5, 3.0, (134, 130, 126), 0.07)],
        },
    ]


def _suecia_corner():
    """The low white house at the crossing of Suecia and the steps of Huaynapata."""
    foot = (150, 130, 114)
    on_street = {"frame": None, "panes": (1, 1), "from": "street"}

    def upper(m, f):
        u = _sill(f, 2.3, 0.45)
        iron_rail(m, 1.85, 2.75, u + 0.05, u + 2.0, -0.05, 0.12)
        _stones(m, f, 0.7, foot, [(2.3, 0.6)], 8)

    common = {"photos": ["Bajada de la calle Teqsicocha.jpg"], "wall": (236, 236, 234), "joinery": (92, 112, 134), "base": "rubble", "high": 0.6, "base_tone": foot}
    return [
        {
            **common,
            "name": "Low white house at the crossing, upper part",
            "line": ((-94.89, 163.54), (-98.12, 160.66)),
            "openings": [("window", 0.8, 0.3, 0.85, 2.05, (60, 52, 48), on_street), ("door", 2.3, 0.9, 0, 2.05, (64, 46, 38), {"frame": "plaster", "wide": 0.14})],
            "draw": upper,
        },
        {
            **common,
            "name": "Low white house at the crossing, lower part",
            "line": ((-98.12, 160.66), (-101.38, 157.76)),
            "openings": [("window", 3.05, 0.5, 0.82, 1.9, (92, 112, 134), on_street)],
            "draw": lambda m, f: _stones(m, f, 0.8, foot, [], 9),
        },
    ]


def _suecia_hostal():
    deep = (34, 48, 128)

    def draw(m, f):
        _hall(m, f, 8.3, 0.5, 2.2, -0.045)
        for t in (0.75, 2.6):
            _lamp(m, t, 3.0, 0.25)
        _stones(m, f, 1.2, (168, 160, 150), [(1.5, 0.4), (4.0, 0.425), (8.3, 0.6)], 10)
        _perch(m, 8.4, 0.72, 2.85, 0.6, deep)
        m.tint = {"wood": linear(*deep) / linear(170, 165, 160)}
        for t in (7.715, 9.085):
            m.turned("wood", t, -0.565, [(0.02, 4.0), (0.045, 4.06), (0.0, 4.12)], 6)
        m.tint = {}

    return {
        "name": "White house above the crossing, Suecia",
        "eaves": PAINTED,
        "photos": ["Vista Calle Suecia.jpg"],
        "line": ((-115.06, 174.62), (-108.55, 166.39)),
        "eave": 5.0,
        "wall": (240, 236, 228),
        "joinery": deep,
        "base": "rubble",
        "high": 1.2,
        "base_tone": (168, 160, 150),
        "openings": [
            ("window", 2.8, 0.55, 3.5, 4.55, (96, 92, 86), {"frame": None, "panes": (1, 2)}),
            ("window", 4.9, 0.55, 3.5, 4.55, (96, 92, 86), {"frame": None, "panes": (1, 2)}),
            ("window", 8.4, 0.85, 2.85, 4.6, deep, {"frame": None}),
            ("door", 1.5, 0.8, 0, 2.3, (128, 124, 118), PLAIN),
            ("door", 4.0, 0.85, 0, 2.3, (128, 124, 118), PLAIN),
            ("open", 8.3, 1.0, 0, 2.2, (70, 44, 36), {"frame": "wood", "wide": 0.1}),
        ],
        "bands": [(9.2, 10.46, -1.2, 4.9, 0.012, "plaster", (230, 204, 126))],
        "draw": draw,
        "flat": [(7.68, 9.12, 2.75, 3.4, deep, 0.5)],
    }


def _suecia_bare():
    """Opposite the yellow house: a house left unfinished, and the white one below it with a barred shop window."""
    brick, wood = (120, 74, 60), (176, 116, 58)
    raw = [(1.7, 0.92, 2.8, 4.75), (3.15, 0.8, 3.7, 4.85)]  # the frames were never put in
    small = [(4.12, 0.3, 4.55, 4.9), (4.6, 0.3, 3.95, 4.3), (4.16, 0.3, 3.4, 3.75)]

    def unfinished(m, f):
        _coat(m, [(1.15, 2.9), (2.2, 3.0), (3.1, 3.05), (4.05, 3.15), (5.07, 3.17)], -0.6, (168, 170, 172), [(2.5, 0.77, 3.54, 1.97), (4.2, 1.42, 4.52, 2.0)])
        for t, wide, u0, u1 in raw + small:
            m.tint = {"smooth": linear(*brick) / linear(138, 122, 111)}
            for side in (-1, 1):
                a, b = sorted((t + side * wide / 2, t + side * (wide / 2 - 0.015)))
                m.box("smooth", a, b, u0, u1, 0.0, 0.3, "k")
            for u in (u0, u1 - 0.01):
                m.box("smooth", t - wide / 2, t + wide / 2, u, u + 0.01, 0.0, 0.3, "k")
            if wide > 0.5:
                m.box("smooth", t - 0.06, t + 0.06, u0, u1, 0.16, 0.3, "k")
                m.tint = {"wood": linear(*wood) / linear(170, 165, 160)}
                m.box("wood", t, t + wide / 2, u0, u1, 0.2, 0.24, "k")
            m.tint = {"wood": linear(26, 22, 20) / linear(170, 165, 160)}
            m.box("wood", t - wide / 2, t + wide / 2, u0, u1, 0.29, 0.31, "k")
        m.tint = {}
        _lining(m, f, 3.02, 0.52, 0.77, 1.97, wood)
        _lamp(m, 0.1, 2.7, 0.2)

    def barred(m, f):
        _stones(m, f, 0.45, (112, 92, 82), [(11.1, 0.36)], 21)
        _cage(m, 8.7, 0.78, 0.75, 3.2, 0.14, gap=0.15, step=0.55)
        _hall(m, f, 11.1, 0.36, 2.6)
        _lining(m, f, 10.25, 0.4, 0.95, 3.3, wood, 0.2)

    plain = {"frame": None, "panes": (1, 1)}
    return [
        {
            "name": "House left unfinished, Suecia",
            "photos": ["Calle Suecia (Cusco).jpg"],
            "line": ((-87.71, 136.26), (-91.08, 140.04)),
            "eave": 5.45,
            "eaves": SMOOTH,
            "wall": (232, 234, 236),
            "joinery": BROWN,
            "high": 0,
            "openings": [
                ("window", 3.02, 1.04, 0.77, 1.97, wood, plain),
                ("window", 4.36, 0.32, 1.42, 2.0, wood, plain),
                ("door", 0.7, 0.85, 0, 2.1, (166, 100, 46), PLAIN),
            ],
            "cuts": [box(t - wide / 2, u0, t + wide / 2, u1) for t, wide, u0, u1 in raw + small],
            "draw": unfinished,
            "flat": [*((t - wide / 2, t + wide / 2, u0, u1, (60, 40, 34), 0.05) for t, wide, u0, u1 in raw + small), (1.15, 5.07, -0.4, 3.05, (168, 170, 172), 0.03)],
        },
        {
            "name": "White house with a barred window, Suecia",
            "photos": ["Calle Suecia, Centro histórico Cusco 03.jpg", "Calle Suecia, Centro histórico Cusco 01.jpg"],
            "line": _part((-76.56, 122.59), (-84.55, 131.16), 0, 11.71),
            "eaves": PAINTED,
            "wall": WHITE,
            "joinery": BROWN,
            "high": 0,
            "openings": [
                ("window", 8.7, 1.5, 0.8, 3.1, (40, 38, 38), {"frame": None, "panes": (3, 3)}),
                ("window", 10.25, 0.8, 0.95, 3.3, wood, {"frame": None, "panes": (1, 4)}),
                ("open", 11.1, 0.72, 0.35, 2.6, BROWN, PLAIN),
                ("window", 10.4, 0.6, 3.75, 4.65, BROWN, {"frame": None, "panes": (1, 2)}),
            ],
            "draw": barred,
        },
        {
            "name": "White house with a barred window, uphill side",
            "photos": ["Calle Suecia, Centro histórico Cusco 01.jpg"],
            "line": ((-84.55, 131.16), (-88.99, 127.08)),
            "eaves": PAINTED,
            "wall": WHITE,
            "joinery": BROWN,
            "high": 0,
            "openings": [("window", 2.4, 3.8, 3.1, 4.2, (58, 38, 32), {"frame": None, "panes": (10, 3)})],
        },
    ]


# ---------------------------------------------------------------- Procuradores, Teqsicocha


def _cloth(m, t, u, high, *colours):
    """Woven cloth hung in folds beside a shop door, in bands of the given colours."""
    from city import PLASTER

    before, random = m.tint, np.random.default_rng(int(t * 100))
    levels = np.linspace(0, high, len(colours) + 1)
    for k in range(5):
        a, d, low = t + (k - 2.5) * 0.075, (-0.07, -0.11)[k % 2], random.uniform(-0.05, 0.05)
        for colour, u0, u1 in zip(colours, levels, levels[1:]):
            m.tint = {**before, "plaster": linear(*colour) / PLASTER * random.uniform(0.75, 1.1)}
            m.box("plaster", a, a + 0.075, u + u0 + (low if u0 == 0 else 0), u + u1, d, 0.0, "k" if u1 == high or u0 == 0 else "kbu")
    m.tint = before


def _bay(m, c, half, u0, u1, colour, reach=0.55):
    """A box balcony: panels below, tall panes that mirror the sky above."""
    before = m.tint
    m.tint = {**before, "wood": linear(*colour) / linear(170, 165, 160), "metal": linear(168, 186, 190) / linear(235, 235, 235)}
    rail = u0 + (u1 - u0) * 0.42
    for a, b, grow in ((u0 - 0.14, u0, 0.05), (rail - 0.04, rail + 0.04, 0.03), (u1 - 0.1, u1, 0.03)):
        m.box("wood", c - half - grow, c + half + grow, a, b, -reach - grow, 0.0, "k")
    for a, b in ((u0, rail), (rail, u1)):  # boards below, panes above
        m.box("metal" if a == rail else "wood", c - half + 0.03, c + half - 0.03, a, b, -reach + 0.03, 0.0, "kbu")
    for t in np.linspace(c - half, c + half - 0.06, 4):
        m.box("wood", t, t + 0.06, u0, u1, -reach, -reach + 0.06, "bu")
    for side in (c - half, c + half - 0.05):
        for d in (-reach * 0.5, -0.06):
            m.box("wood", side, side + 0.05, u0, u1, d, d + 0.06, "bu")
    wide = (2 * half - 0.06) / 3
    for k in range(3):
        a = c - half + 0.06 + k * wide
        ring = box(a + 0.05, u0 + 0.1, a + wide - 0.11, rail - 0.12)
        m.slab("wood", ring.difference(ring.buffer(-0.05, join_style="mitre")), -reach, -reach + 0.03, back=False)
        m.box("wood", a + wide / 2 - 0.1, a + wide / 2 + 0.04, u0 + 0.28, rail - 0.3, -reach, -reach + 0.03, "k")
        m.box("wood", a, a + wide - 0.06, rail + (u1 - rail) * 0.62, rail + (u1 - rail) * 0.62 + 0.04, -reach + 0.005, -reach + 0.03, "k")
    for t in (c - half * 0.75, c + half * 0.75):
        m.box("wood", t - 0.06, t + 0.06, u0 - 0.28, u0 - 0.14, -reach * 0.8, 0.0, "k")
    m.tint = before


def _procuradores():
    photos = ["Cusco streets IMG-20241116-WA0093 04.jpg"]
    mint, black, navy = (112, 150, 142), (30, 34, 40), (30, 52, 92)

    def upper_house(m, f):
        c = 4.3
        m.tint = {"metal": linear(222, 224, 222) / linear(235, 235, 235)}
        for t in np.linspace(c - 0.56, c + 0.56, 6):  # scrolls of the white iron rail
            for u in (3.85, 4.15):
                m.box("metal", t - 0.05, t + 0.05, u, u + 0.02, -0.41, -0.39)
        m.tint = {}
        iron_rail(m, c - 0.62, c + 0.62, 3.6, 4.5, -0.4, 0.1, (222, 224, 222))
        m.tint = {"wood": linear(*mint) / linear(170, 165, 160)}
        m.box("wood", c - 0.68, c + 0.68, 3.42, 3.58, -0.44, 0.05)
        m.box("wood", c - 0.6, c + 0.6, 5.55, 5.65, -0.1, 0.02)
        m.tint = {"metal": linear(222, 224, 222) / linear(235, 235, 235)}
        for t in (c - 0.62, c + 0.62):
            for u in (3.62, 4.5):
                m.box("metal", t - 0.012, t + 0.012, u - 0.012, u + 0.012, -0.4, 0.02)
        m.tint = {}
        _lamp(m, 3.0, 3.5, 0.5)
        _lining(m, f, c, 0.475, 3.58, 5.55, mint)
        _lining(m, f, 3.0, 0.75, 0, 2.35, (52, 46, 42), 0.26, True)
        u = _sill(f, 3.0, 0.75)
        _cloth(m, 4.13, u + 0.55, 1.35, (150, 166, 176), (206, 210, 210), (150, 166, 176), (206, 210, 210), (40, 58, 110))  # ponchos beside the door

    bays = (1.25, 3.4, 9.25)

    def black_house(m, f):
        for c in (c for c in (1.4, 3.5) if _here(f, c)):
            _lining(m, f, c, 0.575, 0, 2.3, black, 0.26, True)
            u = _sill(f, c, 0.575)
            _cloth(m, c + 0.83, u + 0.6, 1.5, (190, 60, 50), (214, 120, 60), (60, 50, 60), (190, 60, 50), (214, 150, 90))
        for c in (c for c in bays if _here(f, c)):
            _bay(m, c, 0.85, 3.6, 5.52, black)

    def market(m, f):
        for t in (17.0, 11.3, 4.0, 1.2):
            _rail(m, t, 0.55, 3.75, navy, 0.95, -0.03)
        u = _sill(f, 16.5, 1.1)
        for t in (15.45, 17.35):
            iron_rail(m, t, t + 0.25, u + 0.05, u + 2.4, -0.05, 0.09)
        colours = iter(((128, 104, 168), (196, 84, 44), (150, 40, 52), (60, 140, 72), (206, 188, 84), (40, 58, 110), (206, 150, 150), (128, 104, 168)))
        for c, half in ((10.0, 0.6), (4.6, 0.9)):  # clothes hung out beside the shop doors
            u = _sill(f, c, half)
            for t in (c - half - 0.25, c - half - 0.68, c + half + 0.25, c + half + 0.68):
                a = next(colours)
                _cloth(m, t, u + 0.75, 1.3, a, tuple(int(v * 0.6) for v in a), a)
        for t in (17.0, 11.3, 4.0, 1.2):
            _lining(m, f, t, 0.55, 3.75, 5.75, navy)
        _pots(m, 17.0, 0.4, 3.78, -0.2, -0.06, (206, 50, 60))
        for c, half, high in ((16.5, 1.1, 2.5), (10.0, 0.6, 2.3), (4.6, 0.9, 2.3)):
            _lining(m, f, c, half, 0, high, black, 0.26, True)

    return [
        {
            "name": "Grey-white house, Procuradores",
            "eaves": {"boards": (206, 206, 200), "beams": (92, 88, 84)},
            "photos": photos,
            "line": _part((-98.6, 103.9), (-59.4, 59.7), 52.6, 59.08),
            "eave": 6.5,
            "wall": (222, 228, 224),
            "joinery": mint,
            "base": "smooth",
            "high": 1.0,
            "base_tone": (58, 60, 62),
            "openings": [("window", 4.3, 0.95, 3.58, 5.55, mint, {"frame": "wood", "wide": 0.07, "panes": (2, 4)}), ("shop", 3.0, 1.5, 0, 2.35, black, {"wide": 0.16, "inside": 0})],
            "draw": upper_house,
        },
        {
            "name": "House with black balconies, Procuradores",
            "eaves": {"boards": (222, 222, 216), "beams": (92, 88, 84)},
            "photos": photos,
            "line": ((-58.14, 58.66), (-49.58, 49.56)),
            "eave": 6.0,
            "wall": (228, 230, 226),
            "joinery": black,
            "base": "smooth",
            "high": 0.9,
            "base_tone": (62, 64, 66),
            "openings": [
                ("shop", 1.4, 1.15, 0, 2.3, black, {"frame": None, "inside": 0}),
                ("shop", 3.5, 1.15, 0, 2.3, black, {"frame": None, "inside": 0}),
                ("door", 7.2, 1.2, 0, 2.4, (74, 66, 60), {"wide": 0.24}),
                *(("window", t, 0.55, 3.9, 5.1, (90, 96, 92), {"frame": None, "panes": (1, 2)}) for t in (5.4, 6.7)),
                *(("grille", t, 0.7, 1.15, 2.1, black, PLAIN) for t in (9.3, 11.0)),
            ],
            "draw": black_house,
            "flat": [(c - 0.85, c + 0.85, *part, 0.5) for c in bays for part in ((3.46, 4.41, black), (4.41, 5.52, (150, 166, 170)))],
        },
        {
            "name": "Shops opposite, Procuradores",
            "eaves": {"boards": (214, 214, 208), "beams": (214, 214, 208)},
            "photos": photos,
            "line": _part((-52.4, 46.6), (-126.6, 132.2), 2.4, 24.4),
            "wall": (224, 222, 208),
            "joinery": navy,
            "base": "rubble",
            "high": 0.55,
            "openings": [
                *(("window", t, 1.1, 3.75, 5.75, navy, {"frame": "wood", "wide": 0.06, "panes": (2, 4)}) for t in (17.0, 11.3, 4.0, 1.2)),
                ("shop", 16.5, 2.2, 0, 2.5, black, {"frame": None, "inside": 2}),
                ("shop", 10.0, 1.2, 0, 2.3, black, {"frame": None, "inside": 0}),
                ("shop", 4.6, 1.8, 0, 2.3, black, {"frame": None, "inside": 0}),
            ],
            "draw": market,
        },
    ]


def _teqsicocha_171():
    dark, blue, frame = (66, 40, 28), (30, 88, 172), (134, 90, 54)

    def draw(m, f):
        c, u0 = 3.0, 3.25
        iron_rail(m, c - 0.92, c + 0.92, u0, u0 + 0.95, -0.52, 0.16, blue)
        m.tint = {"metal": linear(*blue) / linear(235, 235, 235)}
        for t in np.arange(c - 0.84, c + 0.8, 0.32):  # lozenges between the bars
            for u in (u0 + 0.25, u0 + 0.6):
                m.slab("metal", Polygon([(t - 0.13, u), (t, u - 0.17), (t + 0.13, u), (t, u + 0.17)], [[(t - 0.11, u), (t, u - 0.145), (t + 0.11, u), (t, u + 0.145)]]), -0.53, -0.515)
        for t in (c - 0.92, c + 0.92):
            m.box("metal", t - 0.012, t + 0.012, u0 + 0.93, u0 + 0.96, -0.52, 0.0)
        m.tint = {"wood": linear(*dark) / linear(170, 165, 160)}
        m.box("wood", c - 0.98, c + 0.98, u0 - 0.12, u0, -0.56, 0.1)
        for t in (c - 0.85, c, c + 0.85):
            m.box("wood", t - 0.07, t + 0.07, u0 - 0.34, u0 - 0.12, -0.45, 0.0, "k")
        u = _sill(f, c, 0.61)  # two glazed leaves, boarded below
        m.box("wood", c - 0.04, c + 0.04, u, u + 1.75, 0.1, 0.17, "k")
        m.box("wood", c - 0.6, c + 0.6, u + 0.02, u + 0.62, 0.13, 0.18, "k")
        for v in (0.62, 1.0, 1.38, 1.7):
            m.box("wood", c - 0.6, c + 0.6, u + v, u + v + 0.05, 0.1, 0.17, "k")
        m.tint = {}
        _lining(m, f, c, 0.61, 0, 2.2, frame, 0.26, True)
        _lining(m, f, c, 0.55, 3.27, 5.1, blue)
        _stones(m, f, 0.9, (134, 120, 104), [(c, 0.68)], 11)

    return {
        "name": "House with an iron balcony, Teqsicocha 171",
        "photos": ["Juda restoracio Sueño Azul en strato Teqsicocha (Kusko).jpg", "Jewish restraunt in Cusco.jpeg"],
        "line": ((-129.21, 138.62), (-123.99, 142.34)),
        "wall": (238, 236, 230),
        "joinery": blue,
        "base": "rubble",
        "high": 0.9,
        "openings": [
            ("shop", 3.0, 1.22, 0, 2.2, frame, {"frame": "wood", "wide": 0.07, "inside": 3}),
            ("window", 3.0, 1.1, 3.27, 5.1, blue, {"frame": "wood", "wide": 0.07, "panes": (2, 4)}),
        ],
        "draw": draw,
        "flat": [(2.08, 3.92, 3.13, 3.27, dark, 0.5)],
    }


# ---------------------------------------------------------------- Arco Iris, Kiskapata


def _arco_iris():
    """At the corner of Kiskapata: a low house, and the blank wall of a tall one uphill (on the map one building with one roof)."""
    maroon, foot = (74, 30, 30), (146, 132, 116)
    common = {"photos": ["Calle cusqueña - Arco Iris.jpg"], "eaves": {"boards": (92, 34, 30), "beams": None}, "wall": (236, 218, 166), "joinery": maroon, "base": "rubble", "base_tone": foot}

    def low(m, f):
        _stones(m, f, 0.45, foot, [(3.3, 0.7)], 12)
        m.tint = {"wood": linear(*maroon) / linear(170, 165, 160)}
        m.box("wood", 2.78, 3.82, 2.95, 3.82, -0.41, -0.34)  # the balcony is boarded
        for t in (2.78, 3.77):
            m.box("wood", t, t + 0.05, 2.95, 3.82, -0.34, 0.0, "fk")
        m.tint = {}

    return [
        {
            **common,
            "name": "Low house at the corner, Arco Iris",
            "line": ((-35.75, 278.39), (-37.51, 282.19)),
            "high": 0.45,
            "openings": [("french", 3.3, 0.7, 2.95, 4.35, maroon, {"frame": None, "side": 0.16, "reach": 0.4, "high": 0.92}), ("gate", 3.3, 1.05, 0, 2.15, (58, 36, 32), {"wide": 0.16})],
            "draw": low,
        },
        {
            **common,
            "name": "Blank wall uphill of the corner, Arco Iris",
            "line": ((-37.51, 282.19), (-39.37, 286.21)),
            "high": 0.35,
            "openings": [("grille", 3.2, 0.75, 2.7, 3.45, maroon, {"frame": None})],
            "draw": lambda m, f: _stones(m, f, 0.35, foot, [], 13),
        },
    ]


def _arco_iris_foot():
    """Both sides of the street from Huaynapata up. East: a long house in two halves and a white one. West: walls on old masonry."""
    zero = (-4.6, 220.1, -0.18)  # the street where the two halves meet
    lattice, old = (52, 46, 44), (92, 80, 60)
    cream, bare = (240, 230, 192), (170, 134, 104)
    glazed = {"frame": None, "panes": (2, 3)}

    def south(m, f):
        _perch(m, 4.1, 1.45, 2.7, 0.75, CHESTNUT, 0.75, 1.35, 4)
        for c, half, u0, u1 in ((9.0, 1.2, 0.25, 1.86), (5.7, 1.02, 0.33, 1.87)):
            _cage(m, c, half, u0, u1, 0.07, gap=0.12, step=0.5)
        m.tint = {"smooth": linear(214, 200, 176) / linear(138, 122, 111)}
        m.box("smooth", 7.7, 10.3, 3.84, 3.96, -0.1, 0.0, "k")
        m.tint = {}
        u = _sill(f, 0.56, 0.4)
        iron_rail(m, 0.16, 0.96, u + 0.05, u + 2.1, 0.02, 0.1)
        _coat(m, [(1.05, 2.6), (11.97, 2.6)], -2.5, (236, 224, 188), [(2.5, -2, 3.66, 2.3), (7.78, 0.23, 10.22, 1.88), (4.66, 0.31, 6.74, 1.89)], 0.03)
        m.tint = {"smooth": linear(44, 40, 40) / linear(138, 122, 111)}
        m.box("smooth", 3.72, 11.97, -2.5, -0.03, -0.045, 0.0, "k")
        shades = np.random.default_rng(236).uniform(0.75, 1.15, 90)
        k = 0
        for row in range(5):  # squared dark stones, buried further and further by the climbing street
            u1 = -0.02 - row * 0.44
            for t in np.arange(3.72 + 0.35 * (row % 2), 11.97, 0.8):
                t1 = min(t + 0.785, 11.97)
                if f.street(t1) < u1 - 0.03:
                    m.tint = {"smooth": linear(84, 76, 76) / linear(138, 122, 111) * shades[k % 90]}
                    m.box("smooth", t, t1, u1 - 0.425, u1, -0.06, 0.0, "k")
                k += 1
        m.tint = {}

    def north(m, f):
        _perch(m, 1.85, 0.98, 3.75, 0.7, CHESTNUT, 0.65, 1.2, 3)
        u = _sill(f, 2.37, 0.58)
        iron_rail(m, 1.79, 2.95, u + 0.05, u + 2.2, 0.02, 0.1)
        _stones(m, f, 0.55, (120, 106, 96), [(2.37, 0.58)], 22)

    def wall(m, f):
        """Old masonry, squared stones over field stones, and paint coming off above."""
        stones = [(0.0, 1.5), (4.3, 1.55), (4.35, 2.2), (8.53, 2.2)]
        _rough(m, [(t, f.street(t) + high) for t, high in stones], (126, 104, 92), foot=-1.2, seed=23)
        random = np.random.default_rng(24)
        _peel(m, [(random.uniform(0.6, 7.8), random.uniform(2.1, 5.5), 0.02 + 0.1 * random.random() ** 2) for _ in range(130)], bare, 25)
        _lamp(m, 5.85, 4.1, 0.6)

    def yard(m, f):
        u = _sill(f, 3.5, 0.75)
        _blocks(m, 3.5, 0.75, u, u + 2.2, 0.3, 0.32, corbels=False, cornice=0.0)
        _rail(m, 3.5, 0.7, 3.4, (62, 146, 150), 0.85)
        random = np.random.default_rng(28)
        spots = [(random.normal(3.5, 1.7), random.uniform(1.0, 5.4), 0.03 + 0.12 * random.random() ** 2) for _ in range(110)]
        clear = [(2.35, 4.65, -1.0, 2.6), (2.65, 4.35, 3.2, 5.35)]  # door and window
        _peel(m, [(t, u, r) for t, u, r in spots if 0.3 < t < 9 and not any(a < t < b and c < u < e for a, b, c, e in clear)], bare, 29)

    east = {"photos": ["Calles del Centro Histórico, Cusco 2026 02.jpg"], "datum": zero, "eaves": SMOOTH, "wall": cream, "joinery": CHESTNUT}
    west = {"photos": east["photos"], "wall": (238, 226, 182), "joinery": BROWN, "base": "rubble"}
    return [
        {
            **east,
            "name": "Cream house at the foot of Arco Iris, south half",
            "line": ((-4.05, 220.38), (1.63, 209.84)),
            "eave": 5.6,
            "high": 0,
            "openings": [
                ("window", 9.0, 2.35, 3.97, 5.21, (84, 52, 42), {"frame": None, "panes": (5, 3)}),
                ("window", 9.0, 2.4, 0.25, 1.86, (62, 46, 40), {"frame": None, "panes": (4, 2)}),
                ("window", 5.7, 2.04, 0.33, 1.87, (62, 46, 40), {"frame": None, "panes": (4, 2)}),
                ("window", 4.75, 1.2, 2.72, 5.0, CHESTNUT, {"frame": None, "panes": (3, 4)}),
                ("door", 3.08, 1.12, 0, 2.2, old, PLAIN),
                ("door", 0.56, 0.8, 0, 2.15, lattice, PLAIN),
            ],
            "draw": south,
            "flat": [(2.65, 5.55, 2.6, 4.05, CHESTNUT, 0.7), (3.72, 11.97, -2.4, -0.02, (84, 76, 76), 0.07)],
        },
        {
            **east,
            "name": "Cream house at the foot of Arco Iris, north half",
            "line": _part((-9.77, 231.00), (-4.05, 220.38), 8.4, 12.06),
            "eave": 6.3,
            "base": "rubble",
            "high": 0.55,
            "base_tone": (120, 106, 96),
            "openings": [
                ("window", 1.9, 1.6, 3.77, 5.75, CHESTNUT, {"frame": None, "panes": (4, 3)}),
                ("door", 2.37, 1.16, 0, 2.3, lattice, {"frame": "wood", "wide": 0.08}),
                ("window", 0.88, 0.85, 1.7, 2.96, BROWN, glazed),
            ],
            "draw": north,
            "flat": [(0.87, 2.83, 3.65, 4.95, CHESTNUT, 0.65)],
        },
        {
            "name": "Cream house at the foot of Arco Iris, east side",
            "photos": ["CEBE San Francisco de Asís, Cusco 01.jpg"],
            "line": ((14.57, 216.72), (9.08, 226.90)),
            "wall": cream,
            "joinery": (62, 146, 150),
            "base": "rubble",
            "high": 0.4,
            "openings": [("window", 3.5, 1.4, 3.4, 5.2, (62, 146, 150), {"frame": None, "panes": (3, 3)}), ("gate", 3.5, 1.5, 0, 2.2, (40, 92, 150), PLAIN)],
            "draw": yard,
            "flat": [(2.4, 4.6, 0.0, 2.5, STONE, 0.07)],
        },
        {
            **east,
            "name": "White house on the climb, Arco Iris",
            "line": _part((-9.77, 231.00), (-4.05, 220.38), 5.2, 8.4),
            "wall": WHITE,
            "high": 0,
            "openings": [("door", 2.33, 0.85, 0, 1.95, (46, 42, 44), PLAIN), ("window", 0.95, 0.66, 2.64, 3.16, BROWN, {"frame": None, "panes": (2, 1)})],
        },
        {
            **west,
            "name": "Peeling wall at the foot of Arco Iris",
            "line": ((-7.26, 204.23), (-10.54, 212.11)),
            "eave": 5.9,
            "eaves": SMOOTH,
            "high": 1.4,
            "base_tone": (126, 104, 92),
            "openings": [("window", 5.37, 0.36, 4.5, 5.0, (40, 34, 32), {"frame": None, "panes": (1, 1)})],
            "draw": wall,
        },
        {
            **west,
            "name": "Wall under a wooden eave, Arco Iris",
            "line": ((-10.29, 213.79), (-14.92, 223.89)),
            "eave": 4.4,
            "eaves": {"boards": (176, 128, 84), "beams": (150, 104, 66)},
            "high": 0.55,
            "base_tone": (118, 100, 90),
            "draw": lambda m, f: (_rough(m, [(t, f.street(t) + high) for t, high in ((0.0, 1.7), (4.0, 1.35), (8.0, 0.9), (11.11, 0.6))], (118, 100, 90), foot=-1.6, seed=26), _peel(m, [(1.2, 3.1, 0.12), (2.6, 2.4, 0.07), (4.7, 2.6, 0.09), (6.9, 3.0, 0.06)], bare, 27)),
        },
    ]


def _arco_iris_488():
    """The white house with ultramarine joinery. Where exactly along its 18 m wall the door stands is not certain."""
    ultra, coat = (22, 40, 176), (160, 166, 172)
    c, half = 4.6, 0.66

    def draw(m, f):
        u = _sill(f, c, half)
        door = (c - half, -3, c + half, 3)
        # The coat of grey roughcast climbs with the steps on the left.
        _coat(m, [(0.0, f.street(0) + 1.3), (c - 0.88, u + 1.45), (c - 0.8, u + 1.0), (c + 0.88, u + 0.95), (8.5, f.street(8.5) + 0.95)], -1.6, coat, [door], 0.03)
        _blocks(m, c, half, u, u + 2.05, 0.24, 0.34, (122, 104, 96), cornice=0.0, ragged=0.1)
        m.tint = {"smooth": linear(118, 104, 96) / linear(138, 122, 111)}
        m.box("smooth", c - 0.86, c + 0.86, u + 2.56, u + 2.62, -0.07, 0.0, "k")
        m.box("smooth", c - half - 0.1, c + half + 0.1, u - 0.6, u, -0.12, 0.2, "k")
        for sign in (-1, 1):  # shields on the lintel
            m.box("smooth", c + sign * 0.28 - 0.08, c + sign * 0.28 + 0.08, u + 2.12, u + 2.26, -0.115, -0.1, "k")
        m.tint = {"wood": linear(*ultra) / linear(170, 165, 160)}
        m.box("wood", c - 0.035, c + 0.035, u, u + 2.05, 0.12, 0.19, "k")
        for sign in (-1, 1):
            a, b = sorted((c + sign * 0.05, c + sign * (half - 0.02)))
            mid = (a + b) / 2
            m.box("wood", a, b, u + 1.45, u + 1.51, 0.13, 0.19, "k")
            m.tint = {"wood": linear(*ultra) * 1.7 / linear(170, 165, 160)}
            for v0, v1 in ((0.1, 1.4), (1.56, 1.99)):  # mouldings around the panels
                ring = box(a + 0.03, u + v0, b - 0.03, u + v1)
                m.slab("wood", ring.difference(ring.buffer(-0.04, join_style="mitre")), 0.14, 0.19, back=False)
            m.slab("wood", Point(mid, u + 1.77).buffer(0.11, 3), 0.15, 0.19, back=False)
            m.slab("wood", Point(mid, u + 1.77).buffer(0.045, 3), 0.12, 0.15, back=False)
            m.slab("wood", Polygon([(mid - 0.1, u + 0.86), (mid + 0.1, u + 0.86), (mid + 0.12, u + 0.74), (mid + 0.05, u + 0.52), (mid, u + 0.44), (mid - 0.05, u + 0.52), (mid - 0.12, u + 0.74)]), 0.14, 0.19, back=False)
            m.slab("wood", box(mid - 0.12, u + 0.86, mid + 0.12, u + 0.92), 0.13, 0.19, back=False)
            m.tint = {"wood": linear(*ultra) / linear(170, 165, 160)}
        for t, u0 in ((c, 3.02), (c + 2.65, 2.7)):  # the windows are boarded in their lower part
            for sign in (-1, 1):
                a, b = sorted((t + sign * 0.03, t + sign * 0.42))
                m.box("wood", a, b, u0, u0 + 0.46, 0.1, 0.17, "k")
                m.box("wood", a + 0.07, b - 0.07, u0 + 0.09, u0 + 0.38, 0.08, 0.1, "k")
        m.tint = {}
        for t in (c - 0.8, c + 0.95):
            _lamp(m, t, 3.0, 0.14)
        _lamp(m, c + 1.3, 3.65, 0.6)

    def gate(m, f):
        u = _sill(f, 1.0, 0.75)
        m.tint = {"wood": linear(*ultra) / linear(170, 165, 160)}
        for v in (0.25, 1.15, 2.0):
            m.box("wood", 0.27, 1.73, u + v, u + v + 0.1, 0.12, 0.19, "k")
        m.tint = {}
        _coat(m, [(0.0, 0.95), (1.97, 0.8)], -1.0, coat, [(0.25, -2, 1.75, 3)])

    common = {"eaves": PAINTED, "wall": (240, 241, 243), "joinery": ultra, "high": 0}
    pane = {"frame": None, "panes": (2, 4)}
    return [
        {
            **common,
            "name": "House with ultramarine doors, Arco Iris 488",
            "photos": ["Portón en el Centro Histórico, Cusco 2026 02.jpg", "Calle cusqueña - Arco Iris.jpg"],
            "line": ((-28.87, 272.84), (-25.02, 265.25)),
            "datum": (-26.3, 269.0, 0.0),  # at the door
            "eave": 4.5,
            "openings": [
                ("door", c, half * 2, 0, 2.05, ultra, PLAIN),
                ("window", c, 0.9, 3.02, 4.3, ultra, pane),
                ("window", c + 2.65, 0.9, 2.7, 3.98, ultra, pane),
            ],
            "draw": draw,
            "flat": [(c - 0.9, c + 0.9, 0.0, 2.4, (122, 104, 96), 0.07)],
        },
        {
            **common,
            "name": "Blue plank gate at the corner of Ese",
            "photos": ["Calle Ese.jpg", "Calle cusqueña - Arco Iris.jpg"],
            "line": ((-27.96, 274.59), (-28.87, 272.84)),
            "openings": [("gate", 1.0, 1.5, 0, 2.3, ultra, PLAIN)],
            "draw": gate,
        },
    ]


def _kiskapata():
    """The mouth of Kiskapata: the long side of the corner house on the right, and the old white houses on the left."""
    cream, foot, maroon = (236, 218, 166), (142, 122, 110), (74, 30, 30)
    white, mud, grey = (238, 236, 230), (128, 94, 70), (150, 136, 122)
    shutter = {"frame": "wood", "wide": 0.05, "panes": (2, 2)}

    def right(m, f):
        _rough(m, [(0.0, 2.55), (1.9, 2.45), (1.95, 1.3), (4.2, 1.45), (5.6, 1.4), (7.0, 1.05), (9.25, 1.15)], foot, seed=31)
        edge = [(8.95, 1.0), (8.75, 1.7), (8.35, 2.1), (8.45, 2.5), (8.9, 2.75), (8.75, 3.3), (9.0, 3.9), (9.25, 3.95), (9.25, 1.0)]
        m.tint = {"rubble": linear(134, 108, 84) / linear(134, 120, 104)}  # stones left bare at the corner
        m.slab("rubble", Polygon(edge), -0.05, 0.0, back=False)
        random = np.random.default_rng(32)
        for t, u in ((8.95, 1.35), (8.72, 2.28), (9.02, 2.0), (9.05, 3.05), (9.1, 2.55), (9.08, 3.6)):
            m.tint = {"rubble": linear(92, 84, 82) / linear(134, 120, 104) * random.uniform(0.8, 1.2)}
            m.slab("rubble", Polygon([(t - 0.17, u - 0.1), (t + 0.14, u - 0.13), (t + 0.16, u + 0.08), (t + 0.02, u + 0.15), (t - 0.15, u + 0.1)]), -0.09, -0.05, back=False)
        m.tint = {}
        _rail(m, 3.7, 0.3, 3.05, maroon, 0.6)
        _lamp(m, 1.6, 3.5, 0.5)

    def left(m, f):
        _rough(m, [(0.0, 1.3), (1.5, 1.0), (6.0, 0.8), (14.6, 0.75)], foot, seed=33)
        random = np.random.default_rng(35)
        spots = [(random.uniform(0.4, 3.4), random.uniform(1.4, 2.5), random.uniform(0.1, 0.3)) for _ in range(12)]
        spots += [(random.uniform(2.0, 13.5), random.uniform(0.85, 1.3), random.uniform(0.12, 0.34)) for _ in range(16)]
        _peel(m, spots, mud, 36, 2.1)  # adobe where the plaster has fallen

    def corner(m, f):
        _coat(m, [(0.0, 2.35), (3.0, 2.3), (6.0, 2.2), (7.8, 2.1)], -1.6, grey, [(3.45, 0.45, 4.35, 1.65)], 0.03)
        _rough(m, [(5.9, -0.2), (6.4, 1.0), (7.2, 1.55), (7.8, 1.75)], foot, seed=34)
        _cage(m, 3.9, 0.42, 0.5, 1.6, 0.1)

    def below(m, f):
        _flag(m, 7.9, 3.0, PERU, tall=1.0)

    photo = "Calles del Centro Histórico, Cusco 2026 24.jpg", "Calle cusqueña - Arco Iris.jpg"
    old = {"wall": white, "joinery": (120, 112, 104), "base": "rubble", "base_tone": foot}
    return [
        {
            "name": "Long side of the corner house, Kiskapata",
            "photos": [*photo],
            "line": ((-44.15, 274.50), (-35.75, 278.39)),
            "eaves": {"boards": (92, 34, 30), "beams": None},
            "wall": cream,
            "joinery": maroon,
            "base": "rubble",
            "high": 0.95,
            "base_tone": foot,
            "openings": [("window", 7.7, 0.55, 2.45, 3.15, maroon, {"frame": None, "panes": (2, 3)}), ("window", 3.7, 0.62, 3.05, 4.4, maroon, {"frame": None, "panes": (2, 3)})],
            "draw": right,
        },
        {
            **old,
            "name": "Old white house, Kiskapata side",
            "photos": [*photo],
            "line": ((-33.67, 268.16), (-47.23, 262.73)),
            "high": 0.6,
            "draw": left,
            "flat": [(0.0, 3.0, 1.3, 2.4, (190, 170, 152), 0.03)],
        },
        {
            **old,
            "name": "Old white house, Arco Iris side",
            "photos": [photo[1]],
            "line": ((-30.74, 260.93), (-33.67, 268.16)),
            "eave": 4.9,
            "high": 0,
            "openings": [*(("window", t, 0.8, 2.75, 3.75, (128, 122, 114), shutter) for t in (1.6, 4.7)), ("window", 3.9, 0.84, 0.5, 1.6, (60, 48, 42), {"frame": None})],
            "draw": corner,
            "flat": [(0.0, 7.8, -1.0, 2.2, grey, 0.04)],
        },
        {
            **old,
            "name": "White house with dark gates, Arco Iris",
            "photos": [photo[1]],
            "line": ((-26.73, 248.44), (-31.39, 258.32)),
            "high": 0.35,
            "openings": [
                *(("window", t, 0.85, 3.4, 4.35, (128, 122, 114), shutter) for t in (3.6, 6.7, 9.8)),
                ("gate", 9.3, 2.1, 0, 2.05, (52, 44, 42), PLAIN),
                ("door", 6.6, 1.2, 0, 2.15, (52, 44, 42), PLAIN),
                ("door", 3.3, 1.1, 0, 2.2, (112, 44, 36), PLAIN),
            ],
            "draw": below,
        },
    ]


def _arco_iris_top():
    """Where the street turns to steps: a white house on field stones, and one of tan blocks above it."""
    yellow, dark = (200, 130, 56), (56, 44, 40)
    stone = (188, 166, 146)

    def white(m, f):
        u = _sill(f, 0.78, 0.5)
        _blocks(m, 0.78, 0.5, u, u + 2.1, 0.12, 0.0, (150, 156, 164), corbels=False, ragged=0.0)
        m.tint = {"wood": linear(*yellow) / linear(170, 165, 160)}
        m.box("wood", 0.14, 1.42, u + 2.1, u + 2.24, -0.1, 0.2, "k")
        for v in (0.12, 0.62, 1.12, 1.6):
            for a in (0.34, 0.82):
                m.box("wood", a, a + 0.4, u + v, u + v + 0.4, 0.14, 0.19, "k")
        m.tint = {}
        _stones(m, f, 0.75, (156, 132, 116), [(0.78, 0.6)], 41)
        _cage(m, 1.75, 0.4, 2.4, 3.75, 0.3, pots=True)
        _cage(m, 4.6, 0.5, 2.1, 3.65, 0.3, pots=True)
        _lamp(m, 0.7, 3.2, 0.35)

    def side(m, f):
        courses(m, f, [box(-1, -9, -0.5, -8)])

    def blocks(m, f):
        courses(m, f, [box(*h) for h in ((1.9, 2.95, 3.0, 4.15), (5.2, 2.75, 6.2, 3.95), (8.1, 2.65, 9.0, 3.85), (7.55, -3, 8.65, _sill(f, 8.1, 0.55) + 2.1), (2.9, -3, 4.0, _sill(f, 3.45, 0.55) + 2.1))])

    def courses(m, f, holes):
        """Squared stone over the whole height."""
        shades = np.random.default_rng(42).uniform(0.82, 1.12, 400)
        k = 0
        for row, u in enumerate(np.arange(-1.4, f.top - 0.4, 0.46)):
            for t in np.arange(-0.45 * (row % 2), f.length, 0.9):
                a, b = max(t, 0) + 0.006, min(t + 0.9, f.length) - 0.006
                k += 1
                if b - a < 0.1 or u + 0.46 < min(f.street(a), f.street(b)):
                    continue
                shape = box(a, u + 0.006, b, min(u + 0.454, f.top - 0.05)).difference(union_all(holes))
                m.tint = {"smooth": linear(*stone) / linear(138, 122, 111) * shades[k % 400]}
                m.slab("smooth", shape, -0.03, 0.0, back=False)
        m.tint = {}

    photo = ["Calles del Centro Histórico, Cusco 2026 25.jpg"]
    return [
        {
            "name": "White house with caged windows, upper Arco Iris",
            "photos": photo,
            "line": ((-44.20, 312.12), (-39.88, 304.01)),
            "datum": (-44.4, 311.3, 0.4),
            "eave": 4.15,
            "eaves": PAINTED,
            "wall": (240, 240, 240),
            "joinery": (150, 84, 48),
            "base": "rubble",
            "high": 0.75,
            "base_tone": (156, 132, 116),
            "openings": [
                ("window", 1.75, 0.76, 2.4, 3.7, (150, 84, 48), {"frame": None, "panes": (2, 3)}),
                ("window", 4.6, 0.95, 2.1, 3.6, (150, 84, 48), {"frame": None, "panes": (2, 3)}),
                ("window", 1.72, 0.42, 0.05, 0.97, (30, 32, 36), {"frame": None, "panes": (2, 5)}),
                ("door", 0.78, 1.0, 0, 2.1, yellow, PLAIN),
            ],
            "draw": white,
        },
        {
            "name": "House of tan blocks, upper Arco Iris",
            "photos": photo,
            "line": ((-50.32, 323.35), (-47.04, 313.98)),
            "eave": 4.7,
            "eaves": PAINTED,
            "wall": stone,
            "joinery": dark,
            "high": 0,
            "openings": [
                ("window", 2.45, 1.1, 2.95, 4.15, dark, {"frame": None}),
                ("window", 5.7, 1.0, 2.75, 3.95, dark, {"frame": None}),
                ("window", 8.55, 0.9, 2.65, 3.85, dark, {"frame": None}),
                ("door", 8.1, 1.1, 0, 2.1, dark, PLAIN),
                ("door", 3.45, 1.1, 0, 2.1, dark, PLAIN),
            ],
            "draw": blocks,
        },
        {
            "name": "House of tan blocks, side above the gate",
            "photos": photo,
            "line": _part((-47.04, 313.98), (-37.9, 317.2), 0, 3.5),
            "eaves": PAINTED,
            "wall": stone,
            "high": 0,
            "draw": side,
        },
    ]


def _apart(front):
    """Moves openings by a few millimetres. Exactly aligned corners are dropped when the wall is cut into triangles, and leave hairline cracks."""
    return front | {"openings": [(kind, t + k % 5 * 0.002, wide, u0 + k * 0.0015, u1 + k * 0.0015, *more) for k, (kind, t, wide, u0, u1, *more) in enumerate(front.get("openings", ()))]}


def _stepped(front):
    """Stone thresholds. Without them the plaster of the wall shows on the ground inside the doorways."""
    doors = [(t, wide / 2 - 0.002, u0) for kind, t, wide, u0, *_ in front.get("openings", ()) if kind in ("door", "gate", "shop", "open")]
    inner = front.get("draw")

    def draw(m, f):
        for t, half, u0 in (door for door in doors if _here(f, door[0])):
            u = _sill(f, t, half) + u0
            m.box("smooth", t - half, t + half, u, u + 0.012, -0.1, 0.26, "bklr")
        if inner:
            inner(m, f)

    return front | {"draw": draw} if doors else front


FRONTS = [_stepped(_apart(front)) for front in (
    *_pacheco(), _cebe(), _cebe_neighbour(), *_muyucmarca(), *_huaynapata_cream(), *_auxiliadora(), _steps_house(),
    _suecia_322(), _suecia_white(), _suecia_310(), _suecia_ochre(), _suecia_blue_rails(), *_suecia_yellow(), *_suecia_corner(), _suecia_hostal(), *_suecia_bare(),
    *_procuradores(), _teqsicocha_171(), *_arco_iris(), *_arco_iris_foot(), *_arco_iris_488(), *_kiskapata(), *_arco_iris_top(),
)]
