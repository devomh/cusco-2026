"""Calle Triunfo, Hatunrumiyoc and Inka Roq'a: the Archbishop's Palace on its Inca walls, and what stands around it.

The great walls are laid stone by stone. Those of the wall with the puma and of the west end (`TRACED`), the stone of twelve angles and
those around it, and one group on Inka Roq'a were traced on photographs; elsewhere (`fitted`, `courses`) only the sizes, tones and
stepped joints are those of the photographs. Windows of the long walls were placed by fitting one row of positions to four photos.
Ends of the fronts are the exact corners of the mapped walls: draw functions are aligned to them, and the stones lie close.
"""
from types import SimpleNamespace

import numpy as np
import shapely
import shapely.affinity
from mapbox_earcut import triangulate_float64
from shapely.geometry import LineString, Point, Polygon, box

from arcade import WOOD, arch, linear

GRAIN = linear(171, 136, 119)  # average of the jointless stone texture
WHITE, BLACK, BROWN = (236, 234, 228), (40, 33, 31), (92, 66, 56)
WARM = [(146, 122, 108), (138, 117, 104), (152, 128, 112), (132, 115, 104), (122, 109, 100)]
GREEN = [(132, 128, 115), (137, 130, 115), (124, 122, 111), (138, 126, 112), (124, 116, 106)]
MOSS = [(125, 127, 117), (131, 130, 118), (116, 121, 112), (133, 127, 115), (120, 120, 114), (126, 117, 107)]  # no brighter: tints end at GRAIN
PINK = (142, 117, 105)


def ends(a, b, t0, t1):
    """The stretch from t0 to t1 metres of the mapped wall a -> b."""
    a, b = np.array(a, float), np.array(b, float)
    way = (b - a) / np.hypot(*(b - a))
    return tuple(a + way * t0), tuple(a + way * t1)


# ---------------------------------------------------------------- stones


def pebble(m, shape, colour, d, rise):
    """A small stone with one bevel, for walls that have hundreds of them."""
    p = np.asarray(shapely.simplify(shape, 0.03).exterior.coords)[:-1]
    if len(p) < 3 or not (inner := Polygon(p).buffer(-min(0.035, rise), join_style="mitre")).is_valid or inner.geom_type != "Polygon" or len(inner.exterior.coords) != len(p) + 1:
        return stone(m, shape, colour, d, rise)
    q = np.asarray(inner.exterior.coords)[:-1]
    q = q[(np.arange(len(p)) + np.argmin(np.hypot(*(q - p[0]).T))) % len(p)]
    if np.sum(p[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * p[:, 1]) < 0:
        p, q = p[::-1], q[::-1]
    count, i, j = len(p), np.arange(len(p)), np.roll(np.arange(len(p)), -1)
    middle = p.mean(0)
    n = np.concatenate([np.c_[(p - middle) * 3, np.full(count, -0.5)], np.c_[(p - middle) * 0.8, np.full(count, -1.0)]])
    v = np.concatenate([np.c_[p, np.full(count, d)], np.c_[q, np.full(count, d - rise)]])
    faces = np.concatenate([np.c_[i, j, j + count], np.c_[i, j + count, i + count], np.c_[np.zeros(count - 2, int), i[1:-1], i[2:]] + count])
    m.add("pinksmooth", v, n / np.linalg.norm(n, axis=1, keepdims=True), np.r_[p, q] + middle * 1.7, faces, np.r_[np.tile(colour * 0.5, (count, 1)), np.tile(colour, (count, 1))].clip(0, 1))


def stone(m, shape, colour, d, rise):
    """One cushioned stone with the outline `shape`, its foot at depth d."""
    p = np.asarray(shapely.simplify(shape, 0.012).exterior.coords)[:-1]
    if len(p) < 3 or shape.area < 0.004:
        return
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    edge = np.roll(p, -1, 0) - p
    out = np.column_stack([edge[:, 1], -edge[:, 0]]) / np.maximum(np.hypot(*edge.T), 1e-9)[:, None]
    corner = out + np.roll(out, 1, 0)
    corner /= np.maximum((corner * out).sum(1), 0.6)[:, None]
    count, c = len(p), np.asarray(shape.representative_point().coords[0] if not shape.convex_hull.area < shape.area * 1.08 else shape.centroid.coords[0])
    soft = min(0.1, rise * 1.1, 0.8 * shape.area / shape.length)
    while soft > 0.005 and not Polygon(p - corner * soft).is_valid:  # a rim too wide for a notch would fold over
        soft *= 0.6
    flat = np.concatenate([p - corner * 0.005, p - corner * soft, [c]])
    depth = np.concatenate([np.full(count, d), np.full(count, d - rise), [d - rise * 1.3]])
    n = np.concatenate([np.c_[corner * 0.9, np.full(count, -0.55)], np.c_[corner * 0.36, np.full(count, -1.0)], [[0, 0, -1]]])
    i, j = np.arange(count), np.roll(np.arange(count), -1)
    a, b = flat[count:2 * count] - c, flat[count + j] - c
    face = np.c_[i, j, np.full(count, count)]  # a fan around the middle, unless the outline is too hollow for one
    if (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).min() < 0:
        face = triangulate_float64(flat[count:2 * count], np.array([count], np.uint32)).reshape(-1, 3).astype(int)
    faces = np.concatenate([np.c_[i, j, j + count], np.c_[i, j + count, i + count], face + count])
    tint = np.concatenate([np.tile(colour * 0.45, (count, 1)), np.tile(colour, (count + 1, 1))])
    m.add("pinksmooth", np.c_[flat, depth], n / np.linalg.norm(n, axis=1, keepdims=True), flat + c * 1.7, faces, tint.clip(0, 1))


def lay(m, shapes, ground, tones, random, gaps=(), d=-0.07, rise=0.05, back=(58, 50, 45), joint=0, make=stone):
    """Stones of the given outlines on a dark ground that shows in the joints; gaps are left free, joint is for mortar."""
    gaps = shapely.union_all([g.buffer(0.004, join_style="mitre") for g in gaps]) if len(gaps) else Polygon()
    before = m.tint
    m.tint = {"smooth": linear(*back) / linear(138, 122, 111)}
    m.slab("smooth", ground.difference(gaps.simplify(0.03)), d, 0, back=False)
    m.tint = before
    for shape in shapes:
        shape = shape.buffer(-joint, join_style="mitre")
        if shape.intersects(gaps):  # cut to fit, without slivers
            shape = shape.difference(gaps).buffer(-0.05, join_style="mitre").buffer(0.05, join_style="mitre")
        colour = linear(*np.array(tones[random.integers(len(tones))]) * random.uniform(0.94, 1.06)) / GRAIN
        for part in getattr(shape, "geoms", [shape]):
            if part.geom_type == "Polygon" and part.area > 0.01:
                make(m, part, colour, d, rise)


def between(t0, t1, foot, top):
    """The wall from t0 to t1 between the lines foot(t) and top(t)."""
    t = np.linspace(t0, t1, max(2, round(t1 - t0) + 1))
    return Polygon([*((x, foot(x)) for x in t), *((x, top(x)) for x in t[::-1])])


def polygons(random, t0, t1, foot, top, cell, ragged=0.3, loose=0.27):
    """Outlines of polygonal masonry: blocks of two to four cells each way, whose shared corners are then pushed about."""
    across, rows = max(2, round((t1 - t0) / cell[0])), max(2, round((top((t0 + t1) / 2) - foot((t0 + t1) / 2)) / cell[1]))
    taken, blocks = np.zeros((across, rows), bool), []
    for j in range(rows):
        for i in range(across):
            if taken[i, j]:
                continue
            wide, tall = random.choice([1, 2, 3, 4], p=[0.06, 0.42, 0.36, 0.16]), random.choice([1, 2, 3], p=[0.12, 0.6, 0.28])
            free = next((k for k in range(wide) if i + k >= across or taken[i + k, j]), wide)
            wide = free + 1 if i + free == across - 1 else free  # no sliver at the end
            tall = rows - j if rows - j - tall == 1 else min(tall, rows - j)
            taken[i:i + wide, j:j + tall] = True
            blocks.append((i, j, i + wide, j + tall))
    used = {(i, j) for a, b, c, e in blocks for i in (a, c) for j in (b, e)}
    push = random.uniform(-loose, loose, (across + 1, rows + 1, 2))
    push[[0, -1], :, 0] = push[:, 0, 1] = 0
    push[:, -1, 1] *= ragged

    def place(i, j):
        t = t0 + (t1 - t0) * (i + push[i, j, 0]) / across
        return t, foot(t) + (top(t) - foot(t)) * (j + push[i, j, 1]) / rows

    shapes = []
    for a, b, c, e in blocks:
        ring = [*((i, b) for i in range(a, c)), *((c, j) for j in range(b, e)), *((i, e) for i in range(c, a, -1)), *((a, j) for j in range(e, b, -1))]
        shapes.append(Polygon([place(*q) for q in ring if q in used]))
    return shapes


def fitted(m, t0, t1, foot, top, cell, tones, seed, ragged=0.3, loose=0.27, **more):
    random = np.random.default_rng(seed)
    lay(m, polygons(random, t0, t1, foot, top, cell, ragged, loose), between(t0, t1, foot, top), tones, random, **more)


def courses(m, t0, t1, foot, top, size, tones, seed, step=0.0, slant=0.03, ragged=0.0, within=(-99, 99), **more):
    """Stones in rows between the lines foot(t) and top(t). step: how far the bed joints jump up and down; within: ends of the dark ground."""
    random = np.random.default_rng(seed)
    wide, tall = size
    rows = max(1, round((top((t0 + t1) / 2) - foot((t0 + t1) / 2)) / tall))
    share = np.cumsum(np.r_[0, random.uniform(1 - step, 1 + step, rows) * np.linspace(1.12, 0.88, rows)])
    beds = []
    for k in range(rows + 1):
        at = [t0 - 1]
        while at[-1] < t1 + 1:
            at.append(at[-1] + wide * random.uniform(0.8, 1.9))
        jump = random.uniform(-1, 1, len(at)) * tall * (0 if k == 0 else ragged if k == rows else step * 0.55)
        beds.append(np.array([(t, foot(t) + (top(t) - foot(t)) * share[k] / share[-1] + v) for a, b, v in zip(at, at[1:], jump) for t in (a + 0.03, b - 0.03)]))
    height = lambda bed, t: float(np.interp(t, bed[:, 0], bed[:, 1]))
    shapes = []
    for low, high in zip(beds, beds[1:]):
        joints = [t0]
        while joints[-1] < t1 - wide * 0.9:
            joints.append(joints[-1] + wide * random.uniform(0.55, 1.45))
        joints[-1 if len(joints) > 1 and t1 - joints[-1] < wide * 0.45 else len(joints):] = [t1]
        lean = random.uniform(-slant, slant, len(joints))
        lean[[0, -1]] = 0
        for a, b, la, lb in zip(joints, joints[1:], lean, lean[1:]):
            below = [(t, u) for t, u in low if a - la + 0.05 < t < b - lb - 0.05]
            above = [(t, u) for t, u in high if a + la + 0.05 < t < b + lb - 0.05]
            shapes.append(Polygon([(a - la, height(low, a - la)), *below, (b - lb, height(low, b - lb)), (b + lb, height(high, b + lb)), *above[::-1], (a + la, height(high, a + la))]))
    lay(m, shapes, between(max(t0, within[0]), min(t1, within[1]), foot, top), tones, random, **more)


# ---------------------------------------------------------------- carpentry


def beam(m, p, q, wide, high, material="wood"):
    """A straight timber from p to q, both (t, u, d) at the middle of its upper face."""
    p, q = np.array(p, float), np.array(q, float)
    along = q - p
    side = np.array([along[2], 0, -along[0]])
    side *= wide / 2 / np.linalg.norm(side)
    down = np.array([0, -high, 0])
    size = float(np.linalg.norm(along))
    ring = [side, side + down, -side + down, -side]
    for a, b in zip(ring, ring[1:]):
        n = np.cross(a - b, along)
        n *= np.sign(n @ (a + b - down)) / np.linalg.norm(n)
        across = float(np.linalg.norm(a - b))
        m.quad(material, [p + a, q + a, q + b, p + b], n, [[0, 0], [size, 0], [size, across], [0, across]])
    m.quad(material, [p + r for r in ring], -along / size, [[0, 0], [0, high], [wide, high], [wide, 0]])


def edge(m, t0, t1, top, boards, beams, reach=0.62, pitch=0.42, gap=0.5, size=(0.09, 0.12), mitre=(0.0, 0.0)):
    """The edge of a roof whose eave lies at another height than that of its building: boards, rafters, a row of tiles.
    mitre: how much further than the wall its outer edge goes at either end, to meet the eave around a corner."""
    paint(m, wood=boards)
    low, size_, a, b = top - reach * pitch, float(np.hypot(reach, reach * pitch)), t0 - mitre[0], t1 + mitre[1]
    m.quad("wood", [[a, low - 0.03, -reach], [b, low - 0.03, -reach], [t1, top - 0.03, 0], [t0, top - 0.03, 0]], [0, -1, -pitch], [[a, 0], [b, 0], [t1, size_], [t0, size_]])
    paint(m, wood=beams)
    for t in np.arange(t0 + 0.2, t1, gap):
        beam(m, (t, low - 0.02, -reach + 0.06), (t, top - 0.035, 0), *size)
    own = m.frame
    m.frame = SimpleNamespace(at=lambda t, d: own.at(np.asarray(t) + t0, d), along=own.along, back=own.back)
    m.eave(-mitre[0], b - t0, t1 - t0, top, reach, pitch)
    m.frame = own


def lowered(m, f, t0, t1, top, boards, beams, ends, **more):
    """A stretch whose eave is lower than that of its building: the front has to cut its wall off at `top` (`cuts`). Its strip of roof
    ends at a wall set back a little, over which the building's own roof hangs, or runs into that roof.
    ends: how high the wall is that closes it on either side, or None."""
    deep = min(1.3, (f.top - top) / 0.42)
    back = top + deep * 0.42
    m.quad("roof", [[t0, top + 0.03, 0], [t1, top + 0.03, 0], [t1, back, deep], [t0, back, deep]], [0, 1, -0.42], [[0, t0], [0, t1], [deep * 1.08, t1], [deep * 1.08, t0]])
    paint(m, plaster=(238, 236, 230))
    for t, side, high in ((t0, 1, ends[0]), (t1, -1, ends[1])):
        if high:
            m.quad("plaster", [[t, top, 0], [t, back, deep], [t, high + deep * 0.42, deep], [t, high, 0]], [side, 0, 0], [[0, 0], [deep, 1], [deep, 3], [0, 3]])
    if back < f.top - 0.05:
        m.quad("plaster", [[t0, back, deep], [t1, back, deep], [t1, f.top, deep], [t0, f.top, deep]], [0, 0, -1], [[t0, 0], [t1, 0], [t1, 2], [t0, 2]])
        paint(m, wood=boards)
        m.quad("wood", [[t0, f.top - 0.03, 0], [t1, f.top - 0.03, 0], [t1, f.top - 0.03, deep], [t0, f.top - 0.03, deep]], [0, -1, 0], [[t0, 0], [t1, 0], [t1, deep], [t0, deep]])
        paint(m, wood=beams)
        for t in np.arange(t0 + 0.25, t1, 0.6):
            beam(m, (t, f.top - 0.03, 0.03), (t, f.top - 0.03, deep), 0.09, 0.12)
        m.frame, own = SimpleNamespace(at=lambda t, d, at=m.frame.at: at(np.asarray(t) + t0, d), along=m.frame.along, back=m.frame.back), m.frame
        m.eave(0, t1 - t0, t1 - t0, f.top, 0.12)
        m.frame = own
    edge(m, t0, t1, top, boards, beams, **more)


def raised(m, f, t0, t1, top, boards, beams, wall=(238, 236, 230), deep=3.0, start=None, **more):
    """A stretch of wall that is higher than the roof of its building, with an eave and a strip of roof of its own."""
    paint(m, plaster=wall)
    low, ridge = f.top - 0.6, top + deep * 0.42
    m.slab("plaster", box(t0, low, t1, top), 0.0, 0.2)
    first = t0 if start is None else t0 + 0.1  # at a corner the wall around it closes this end
    for t, side in ((t0, -1), (t1, 1))[start is not None and t0 == 0:]:
        m.quad("plaster", [[t, low, 0], [t, low, deep], [t, ridge, deep], [t, top, 0]], [side, 0, 0], [[0, 0], [deep, 0], [deep, 2], [0, 1]])
    m.quad("plaster", [[first, low, deep], [t1, low, deep], [t1, ridge, deep], [first, ridge, deep]], [0, 0, 1], [[t0, 0], [t1, 0], [t1, 2], [t0, 2]])
    m.quad("roof", [[t0, top + 0.03, 0], [t1, top + 0.03, 0], [t1, ridge + 0.03, deep], [t0, ridge + 0.03, deep]], [0, 1, -0.42], [[0, t0], [0, t1], [deep * 1.08, t1], [deep * 1.08, t0]])
    edge(m, t0 if start is None else start, t1, top, boards, beams, **more)


def paint(m, **colours):
    average = {"wood": WOOD, "smooth": linear(138, 122, 111), "plaster": linear(226, 220, 206), "pinksmooth": GRAIN, "metal": linear(235, 235, 235)}
    m.tint = {k: linear(*c) / average[k] for k, c in colours.items()}


def jambs(m, f, t, wide, high, tone, material="smooth", low=0.0):
    """A narrow edging around a doorway through masonry, standing a little proud of it: city.py leaves a slit there."""
    paint(m, **{material: tone})
    a, b, s = t - wide / 2, t + wide / 2, max(f.street(t - wide / 2), f.street(t + wide / 2))
    for x in (a - 0.06, b):
        m.box(material, x, x + 0.06, s + low - 0.5, s + high + 0.06, -0.075, 0.03, "k")
    for x in (a, b - 0.02):  # the reveals, too, are of stone
        m.box(material, x, x + 0.02, s + low, s + high, -0.075, 0.13, "k")
    m.box(material, a, b, s + high - 0.03, s + high + 0.06, -0.075, 0.13, "k")


FLOWER = shapely.union_all([shapely.affinity.rotate(shapely.affinity.translate(shapely.affinity.scale(Point(0, 0).buffer(1, 2), 0.3 * r, 0.17 * r), 0.55 * r), a, origin=(0, 0)) for r, turn in ((1, 45), (0.8, 0)) for a in range(turn, 360 + turn, 90)] + [Point(0, 0).buffer(0.24, 2)])


def carving(m, t, u, wide, high, d):
    """A sunk panel with a leafy flower in it, its ground at depth d."""
    own = m.tint["wood"]
    m.tint["wood"] = own * 0.45
    m.box("wood", t - wide / 2, t + wide / 2, u - high / 2, u + high / 2, d, d + 0.03, "k")
    m.tint["wood"] = own * 1.25
    m.slab("wood", shapely.affinity.translate(shapely.affinity.scale(FLOWER, wide * 0.58, high * 0.58, origin=(0, 0)), t, u), d - 0.022, d, back=False)
    m.tint["wood"] = own


# ---------------------------------------------------------------- the Archbishop's Palace, Hatunrumiyoc side

EAST, WEST = (294.387, 49.470), (237.266, 16.882)  # left and right end of the palace's wall on Hatunrumiyoc
CORNER, YARDS = (244.451, 3.917), (248.286, -3.003)  # on its side towards Herrajes
HIGH = lambda t: float(np.interp(t, [0, 16.5, 22, 48, 53], [4.1, 3.8, 3.6, 2.75, 2.7]))  # of the Inca wall above the street


CREAM, DARK = (222, 219, 210), (48, 42, 38)  # boards and rafters of the palace's eaves
NORTH = (295.5, 50.5)  # its north-east corner; the eaves are level from here to the portal (photos 041, 120)
SMALL = 13.3  # how far the small stones above the Inca wall go up to the eaves (photo 041); white plaster after that


def _patched(m, f):
    """The end towards Inka Roq'a: Inca stones below, small ones fitted above them up to the eaves."""
    line = lambda t: f.street(t) + HIGH(t)
    fitted(m, 0, f.length, lambda t: f.street(t) - 0.15, line, (0.34, 0.32), GREEN, 11, rise=0.09)
    courses(m, 0, SMALL, line, lambda t: f.top - 0.16, (0.44, 0.33), [*GREEN, (160, 138, 116), (112, 110, 105)], 12, step=0.3, slant=0.05, rise=0.03, make=pebble)


# Photo 063: the stone of twelve angles (first) and those around it, traced on the picture. Its place along the wall is
# only known from the camera's position, to some 10 m.
TWELVE = [[(215, 270), (332, 270), (332, 298), (645, 308), (660, 365), (1028, 390), (1028, 555), (1095, 562), (1120, 1020), (240, 1022), (152, 530), (197, 526)],
          [(-40, 245), (215, 262), (197, 524), (-60, 530)], [(-30, -20), (330, -10), (330, 268), (-30, 243)], [(334, -10), (652, 0), (645, 306), (334, 294)], [(652, 98), (1030, 102), (1026, 387), (662, 363), (647, 300)],
          [(1034, 102), (1290, 92), (1330, 568), (1030, 553)], [(1097, 564), (1300, 568), (1280, 1072), (1122, 1070), (1122, 1020)], [(-60, 532), (150, 530), (238, 1020), (-20, 1050)],
          [(190, 1030), (460, 1026), (500, 1180), (480, 1290), (150, 1280), (110, 1150)], [(462, 1026), (650, 1026), (665, 1100), (520, 1190), (490, 1120)], [(652, 1026), (862, 1026), (840, 1104), (667, 1100)],
          [(864, 1026), (1118, 1024), (1122, 1072), (1280, 1074), (1290, 1290), (900, 1280), (852, 1100)], [(667, 1104), (838, 1108), (810, 1290), (560, 1290), (580, 1175)], [(-30, 1052), (188, 1030), (108, 1150), (50, 1175), (-30, 1160)], [(498, 1184), (520, 1193), (574, 1178), (556, 1290), (482, 1290)], [(840, 1108), (851, 1104), (896, 1290), (814, 1290)]]


def _windows_wall(m, f):
    line = lambda t: f.street(t) + HIGH(t + 16.5)
    known = [Polygon([(3.4 + x / 745, f.street(4.2) + 2.3 - y / 745) for x, y in ring]) for ring in TWELVE]
    split = 13.0  # greenish stone to the east, reddish towards the portal
    fitted(m, 0, split, lambda t: f.street(t) - 0.15, line, (0.33, 0.32), GREEN, 254, gaps=known, rise=0.09)
    paint(m, smooth=(58, 50, 45))
    m.slab("smooth", shapely.union_all([k.buffer(0.02, join_style="mitre") for k in known]), -0.069, 0, back=False)
    for k, shape in enumerate(known):
        stone(m, shape, linear(*GREEN[(k * 3 + 1) % 5]) / GRAIN, -0.07, 0.1 if k == 0 else 0.085)
    fitted(m, split, f.length, lambda t: f.street(t) - 0.15, line, (0.31, 0.32), [*WARM, *WARM, *GREEN], 22, rise=0.09)
    paint(m, wood=BROWN)
    for t in WINDOWS:
        foot = max(f.street(t - 0.36), f.street(t + 0.36)) + HIGH(t + 16.5) + 0.08
        m.box("wood", t - 0.47, t + 0.47, foot + 1.24, foot + 1.36, -0.13, 0.0, "k")
        m.box("wood", t - 0.43, t + 0.43, foot + 1.17, foot + 1.24, -0.09, 0.0, "k")
        hoop = arch(t, 0.43, foot + 1.36, 0.45, foot + 1.36)
        m.slab("wood", hoop.difference(arch(t, 0.33, foot + 1.36, 0.35, foot + 1.3)), -0.08, 0.0, back=False)


WINDOWS = [5.5, 8.8, 12.7, 16.5, 21.9, 25.8, 31.3]


def twisted(m, t, d, r, u0, u1, turns, sides=14):
    """A column with grooves winding around it."""
    u = np.linspace(u0, u1, 44)
    angle = np.linspace(0, 2 * np.pi, sides + 1)
    wave = np.cos(2 * angle[None] - (u[:, None] - u0) / (u1 - u0) * turns * 4 * np.pi)
    radius = r * (1 + 0.13 * wave) * (1.06 - 0.12 * (u[:, None] - u0) / (u1 - u0))
    v = np.stack([t + radius * np.cos(angle), np.repeat(u[:, None], sides + 1, 1), d + radius * np.sin(angle)], 2)
    n = np.cross(np.gradient(v, axis=0), np.gradient(v, axis=1))
    n *= np.sign((n * np.stack([np.cos(angle), 0 * angle, np.sin(angle)], 1)).sum(2, keepdims=True))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    shade = np.repeat((m.tint["pinksmooth"] * (0.8 + 0.2 * wave[..., None])).reshape(-1, 3), 1, 0)
    i = np.arange(43 * (sides + 1)).reshape(43, sides + 1)[:, :-1].ravel()
    m.add("pinksmooth", v.reshape(-1, 3), n.reshape(-1, 3), np.c_[np.tile(angle * r, 44), np.repeat(u, sides + 1)], np.concatenate([np.c_[i, i + 1, i + sides + 2], np.c_[i, i + sides + 2, i + sides + 1]]), shade.clip(0, 1))


GATE = 2.7  # middle of the portal from the left end of its front


def _palace_portal(m, f):
    """The portal of photo 062: twisted columns beside studded pilasters, and a round gable with cross and two shields."""
    c, s, half = GATE, f.street(GATE), 0.92  # a little narrower than the hole in the wall, to cover its edges
    P = "pinksmooth"
    paint(m, pinksmooth=PINK)
    block = lambda t0, t1, u0, u1, d, skip="k": m.box(P, c + t0, c + t1, s + u0, s + u1, d, 0.05, skip)
    own = m.tint[P]
    m.tint[P] = own * 0.72  # the ground of the carving lies in the shade
    m.slab(P, box(c - 2.05, s - 0.4, c + 2.05, s + 5.3).difference(box(c - half, s + 0.86, c + half, s + 4.16)), -0.14, 0.5, back=False)
    m.tint[P] = own
    for sign in (-1, 1):
        for middle, wide, reach in ((1.72, 0.33, 0.43), (1.19, 0.21, 0.33)):  # pedestals, the outer one for the column
            for grow, u0, u1 in ((0.06, -0.4, 0.42), (0.0, 0.42, 1.3), (0.05, 1.3, 1.42), (0.09, 1.42, 1.56)):
                block(sign * middle - wide - grow, sign * middle + wide + grow, u0, u1, -reach - grow * 0.2)
            block(sign * middle - wide * 0.55, sign * middle + wide * 0.55, 0.62, 1.12, -reach - 0.025)
        t = c + sign * 1.72
        m.turned(P, t, -0.24, [(0.29, s + 1.56), (0.29, s + 1.64), (0.23, s + 1.74)], 14)
        twisted(m, t, -0.24, 0.205, s + 1.74, s + 3.72, 6)
        m.turned(P, t, -0.24, [(0.25, s + 2.96), (0.27, s + 3.0), (0.25, s + 3.04)], 14)
        m.turned(P, t, -0.24, [(0.19, s + 3.7), (0.22, s + 3.76), (0.2, s + 3.82), (0.25, s + 4.0), (0.33, s + 4.08)], 10)
        block(sign * 1.19 - 0.21, sign * 1.19 + 0.21, 1.56, 3.95, -0.22)
        block(sign * 1.19 - 0.25, sign * 1.19 + 0.25, 3.72, 4.08, -0.27)
        m.tint[P] = own * 0.72
        block(sign * 1.19 - 0.15, sign * 1.19 + 0.15, 1.66, 3.68, -0.225)
        m.tint[P] = np.minimum(own * 1.25, 1)
        for k in range(7):  # rosettes
            u = s + 1.86 + k * 0.29
            r = 0.075 if k % 2 else 0.09
            m.box(P, c + sign * 1.19 - r, c + sign * 1.19 + r, u - r, u + r, -0.25, -0.2, "k")
            m.box(P, c + sign * 1.19 - r * 0.45, c + sign * 1.19 + r * 0.45, u - r * 0.45, u + r * 0.45, -0.285, -0.25, "k")
        m.tint[P] = own
        for middle, wide, reach in ((1.72, 0.36, 0.5), (1.19, 0.25, 0.32)):  # entablature, breaking forward over each
            for grow, u0, u1 in ((0.05, 4.08, 4.18), (0.0, 4.18, 4.62), (0.06, 4.62, 4.72), (0.13, 4.72, 4.86), (0.2, 4.86, 5.0)):
                block(sign * middle - wide - grow, sign * middle + wide + grow, u0, u1, -reach - grow)
            block(sign * middle - 0.12, sign * middle + 0.12, 4.28, 4.52, -reach - 0.03)
        block(sign * 1.2 - 0.27, sign * 1.2 + 0.27, 5.0, 5.62, -0.26)
        # the upper tier's side blocks, their cornices and small pyramids
        block(sign * 1.72 - 0.3, sign * 1.72 + 0.3, 5.0, 5.5, -0.42)
        block(sign * 1.72 - 0.13, sign * 1.72 + 0.13, 5.1, 5.38, -0.45)
        for grow, u0, u1 in ((0.08, 5.5, 5.6), (0.2, 5.6, 5.74), (0.3, 5.74, 5.9)):
            block(sign * 1.72 - 0.3 - grow, sign * 1.72 + 0.3 + grow, u0, u1, -0.42 - grow, "")
        m.turned(P, c + sign * 1.4, -0.2, [(0.2, s + 5.9), (0.19, s + 6.0), (0.01, s + 6.45)], 4)
    paint(m, pinksmooth=(128, 116, 112))
    block(-half - 0.05, half + 0.05, 4.16, 4.62, -0.2)
    paint(m, pinksmooth=(92, 82, 78))
    for grow, u0, u1 in ((0.0, 4.62, 4.74), (0.08, 4.74, 4.87), (0.16, 4.87, 5.0)):
        block(-1.1, 1.1, u0, u1, -0.34 - grow)
    paint(m, pinksmooth=(138, 111, 98))
    face = arch(c, 1.0, s + 5.95, 1.0, s + 5.0)
    m.slab(P, face, -0.22, 0.5)
    paint(m, pinksmooth=PINK)
    outer = arch(c, 1.2, s + 5.95, 1.2, s + 5.95).difference(face)
    m.slab(P, outer, -0.5, 0.5)
    m.slab(P, arch(c, 1.09, s + 5.95, 1.09, s + 5.95).difference(face.buffer(-0.02)), -0.4, -0.2, back=False)
    m.tint[P] = np.minimum(own * 1.35, 1)
    for t0, t1, u0, u1, d in ((-0.05, 0.05, 6.02, 6.78, -0.3), (-0.24, 0.24, 6.42, 6.53, -0.3), (-0.17, 0.17, 6.6, 6.68, -0.29), (-0.1, 0.1, 5.0, 5.14, -0.32), (-0.28, -0.24, 6.1, 6.86, -0.25), (0.24, 0.28, 6.1, 6.86, -0.25), (-0.28, 0.28, 6.86, 6.9, -0.25)):
        block(t0, t1, u0, u1, d)
    m.turned(P, c, -0.26, [(0.07, s + 5.14), (0.1, s + 5.4), (0.06, s + 5.5), (0.15, s + 5.74), (0.1, s + 5.95), (0.05, s + 6.05)], 10)
    for sign in (-1, 1):  # the two coats of arms
        shield = Polygon([(c + sign * 0.64 + a, s + 5.12 + b) for a, b in ((0, 0), (0.2, 0.07), (0.25, 0.28), (0.2, 0.55), (-0.2, 0.55), (-0.25, 0.28), (-0.2, 0.07))])
        m.slab(P, shield, -0.29, -0.2, back=False)
        m.tint[P] = own * 0.85
        m.slab(P, shapely.affinity.scale(shield, 0.72, 0.74), -0.3, -0.29, back=False)
        m.tint[P] = np.minimum(own * 1.35, 1)
        m.slab(P, shapely.affinity.scale(shield, 0.4, 0.45), -0.33, -0.3, back=False)
    paint(m, pinksmooth=(112, 104, 104), wood=(74, 44, 36))
    for k in range(4):  # steps
        block(*((-1.95, 1.95), (-1.45, 1.45), (-0.98, 0.98), (-0.94, 0.94))[k], -0.4, 0.21 * (k + 1), (-0.45, -0.4, -0.22, -0.05)[k])
    _vestibule(m, c, half, s + 0.84)


def _vestibule(m, c, half, s):
    """What the open gate shows (photos 062, 204): a hall with an ochre wall, its lamp, and the arch to the courtyard."""
    paint(m, smooth=(92, 84, 80), wood=(58, 42, 34), plaster=(206, 190, 164), metal=(40, 36, 34))
    a, b, back, top = c - 1.6, c + 1.9, 5.0, s + 3.6
    m.box("smooth", a, b, s - 0.1, s, 0.05, back, "bk")
    m.box("wood", a, b, top, top + 0.05, 0.3, back, "uk")
    for d in np.arange(0.9, back, 0.7):
        m.box("wood", a, b, top - 0.14, top, d, d + 0.14, "uk")
    door = arch(c + 0.45, 0.62, s + 1.75, 0.62, s + 0.36)
    m.slab("plaster", box(a, s, b, top).difference(door), back, back + 0.3, back=False)
    m.quad("plaster", [[b, s, 0.4], [b, s, back], [b, top, back], [b, top, 0.4]], [-1, 0, 0], [[0, 0], [5, 0], [5, 4], [0, 4]])
    paint(m, plaster=(184, 104, 74), smooth=(128, 112, 102), wood=(74, 44, 36))
    m.quad("plaster", [[a, s, 0.4], [a, s, back], [a, top, back], [a, top, 0.4]], [1, 0, 0], [[0, 0], [5, 0], [5, 4], [0, 4]])
    m.slab("smooth", arch(c + 0.45, 0.82, s + 1.75, 0.82, s).difference(door), back - 0.06, back, back=False)
    m.box("smooth", c - 0.3, c + 1.2, s, s + 0.36, back - 0.3, back + 0.3, "bk")
    paint(m, plaster=(232, 226, 212), smooth=(150, 126, 110), wood=(54, 41, 37))
    m.box("plaster", c - 0.8, c + 1.7, s, s + 2.6, back + 1.2, back + 1.25, "k")  # the courtyard behind
    for t in (c + 0.1, c + 0.8):
        m.slab("smooth", arch(t, 0.35, s + 1.2, 0.35, s + 0.4).difference(arch(t, 0.28, s + 1.2, 0.28, s + 0.4)), back + 1.12, back + 1.2, back=False)
    m.box("metal", c + 0.14, c + 0.16, s + 2.7, top, 2.4, 2.42)
    for k in range(6):
        x, d = 0.32 * np.cos(k * np.pi / 3), 0.32 * np.sin(k * np.pi / 3)
        m.box("lamp", c + 0.12 + x, c + 0.18 + x, s + 2.62, s + 2.7, 2.38 + d, 2.44 + d)
        beam(m, (c + 0.15, s + 2.6, 2.41), (c + 0.15 + x, s + 2.62, 2.41 + d), 0.02, 0.02, "metal")
    for sign in (-1, 1):  # the open leaves
        t = c + sign * (half - 0.04)
        m.box("wood", t - 0.04, t + 0.04, s, s + 3.35, 0.16, 1.0, "b")


LANE, YARD = 3.85, 10.3  # the tower's length on Herrajes; where it begins on Hatunrumiyoc


def _arch_front(m, f):
    """Portal, gable wall and the corner tower's Hatunrumiyoc side."""
    _palace_portal(m, f)
    c, end, s = GATE + 2.05, f.length, f.street
    corner = s(end)
    ridge = corner + 7.35
    gate = [box(5.05, s(5.6) + 3.3, 6.25, s(5.6) + 4.75), box(5.35, s(5.6) + 1.8, 5.95, s(5.6) + 2.5), box(GATE - 2.0, -9, c, 30)]
    courses(m, 0, 0.7, lambda t: s(t) - 0.15, lambda t: s(t) + 2.7, (0.6, 0.6), WARM, 31, step=0.3, rise=0.08)
    low = lambda t: s(t) + 1.75
    top = lambda t: float(np.interp(t, [c, YARD, end], [s(c) + 3.75, corner + 3.75, corner + 3.6]))
    fitted(m, c, end - 1.75, lambda t: s(t) - 0.15, low, (0.28, 0.3), GREEN, 32, gaps=gate, rise=0.08)
    courses(m, c, end - 1.75, low, top, (0.3, 0.24), [*WARM, (152, 126, 106), (120, 100, 84)], 33, step=0.4, slant=0.06, rise=0.035, gaps=gate, ragged=0.3)
    paint(m, smooth=(124, 108, 98))
    for g, hole in ((gate[0], box(5.09, s(5.6) + 3.35, 6.21, s(5.6) + 4.7)), (gate[1], box(5.39, s(5.6) + 1.85, 5.91, s(5.6) + 2.45))):
        m.slab("smooth", g.buffer(0.03, join_style="mitre").difference(hole), -0.05, 0.0, back=False)
    # the gable, and the roof of the Herrajes wing behind it
    paint(m, plaster=WHITE, wood=(226, 222, 212))
    slope = [(c - 0.3, s(c) + 4.0), (YARD, s(c) + 4.0), (YARD, ridge), (c - 0.3, s(c) + 5.2)]
    m.slab("plaster", Polygon(slope).difference(box(5.05, 0, 6.25, s(5.6) + 4.75)), -0.004, 0.3)
    a, b, deep = np.array([c - 0.5, s(c) + 5.14, 0]), np.array([YARD, ridge + 0.04, 0]), 7.55
    lift, way = np.array([0, 0.1, 0]), np.array([0, 0, 1.0])
    size = float(np.linalg.norm(b - a))
    normal = np.cross(way, b - a) / size
    m.quad("roof", [a + lift - way * 0.5, b + lift - way * 0.5, b + lift + way * deep, a + lift + way * deep], normal if normal[1] > 0 else -normal, [[0, 0], [0, size], [deep + 0.5, size], [deep + 0.5, 0]])
    m.quad("wood", [a - way * 0.5, b - way * 0.5, b, a], -np.abs(normal), [[0, 0], [size, 0], [size, 0.5], [0, 0.5]])
    m.quad("tile", [a - way * 0.5, b - way * 0.5, b + lift - way * 0.5, a + lift - way * 0.5], [0, 0, -1], [[0, 0], [size, 0], [size, 0.1], [0, 0.1]], np.array([0.3, 0.16, 0.1]))
    paint(m, wood=(70, 68, 66), plaster=WHITE)
    for q in np.arange(0.12, 0.95, 0.17):
        p = a + (b - a) * q
        beam(m, p - way * 0.46 - [0, 0.0, 0], p, 0.1, 0.1)
    m.quad("plaster", [[c - 0.3, s(c) + 3, deep], [YARD, s(c) + 3, deep], [YARD, ridge, deep], [c - 0.3, s(c) + 5.2, deep]], [0, 0, 1], [[0, 0], [5, 0], [5, 3], [0, 1]])
    _tower(m, end, -1, corner)
    _tower_roof(m, end, corner)


def _tower(m, corner, way, s):
    """One face of the corner tower of photo 016, `way` pointing from the corner along the wall; s: street at the corner."""
    at = lambda *x: sorted(corner + way * v for v in x)
    bar = lambda material, x0, x1, u0, u1, d0, d1, skip="": m.box(material, *at(x0, x1), s + u0, s + u1, d0, d1, skip)
    long = 2.5 if way < 0 else LANE
    m.tint = {}
    ashlar = {"step": 0.05, "slant": 0.02, "d": -0.06, "rise": 0.035, "within": at(-0.03, 9)}  # the two faces meet around the corner
    courses(m, *at(-0.1, 1.76), lambda t: s - 0.5, lambda t: s + 3.62, (0.42, 0.33), WARM, 40 + way, **ashlar)
    if way > 0:
        courses(m, *at(1.76, 2.6), lambda t: s - 0.5, lambda t: s + 3.05, (0.42, 0.33), WARM, 42, ragged=0.5, **ashlar)
    paint(m, plaster=(240, 239, 234))
    hole = arch(corner + way * 0.8, 0.54, s + 6.02, 0.54, s + 4.7)
    face = box(*np.array([at(0, long)[0], s + 3.6, at(0, long)[1], s + 8.1])).difference(hole)
    m.slab("plaster", face, -0.03, 0.22)
    m.slab("plaster", arch(corner + way * 0.8, 0.66, s + 6.02, 0.66, s + 4.7).difference(hole), -0.065, -0.03, back=False)
    bar("plaster", 0.0, 0.14, 3.95, 6.85, -0.05, -0.03, "k")
    white = m.tint["plaster"]
    for u0, u1, out in ((3.5, 3.62, 0.1), (3.62, 3.76, 0.17), (3.76, 3.86, 0.24), (6.86, 6.94, 0.08), (6.94, 7.04, 0.13), (7.04, 7.12, 0.18), (7.5, 7.6, 0.1), (7.6, 7.7, 0.17), (7.7, 7.8, 0.24)):
        m.tint["plaster"] = white * (0.86 if out < 0.12 else 0.94 if out < 0.18 else 1)  # the shaded hollows of the cornices
        bar("plaster", -out if way < 0 else 0, 1.6, u0, u1, -out, 0.0, "k")
        bar("plaster", 1.34 - out * 0.3, 1.8 + out * 0.4, u0, u1, -out - 0.12, 0.0, "k")  # breaks forward over the pilaster
    m.tint["plaster"] = white * 0.97
    bar("plaster", 1.36, 1.78, 3.86, 4.75, -0.1, 0, "k")
    bar("plaster", 1.36, 1.78, 7.12, 7.5, -0.13, 0, "k")
    for x in (1.46, 1.68):
        m.turned("plaster", corner + way * x, -0.09, [(0.09, s + 4.7), (0.08, s + 4.9), (0.075, s + 6.5), (0.1, s + 6.62), (0.09, s + 6.68), (0.13, s + 6.86)], 8)
    for u0, u1, d in ((3.2, 3.5, 0.2), (2.95, 3.2, 0.15), (2.78, 2.95, 0.09)):  # the console below the pilaster
        bar("plaster", 1.38, 1.76, u0, u1, -d - 0.04, 0, "k")
    # inside the arches: a dark lattice (photo 163)
    paint(m, wood=(56, 42, 35), plaster=(170, 164, 152))
    bar("glass", 0.35, 1.3, 4.6, 6.6, 0.62, 0.64, "k")
    slats = shapely.union_all([LineString([(0, k), (3, k + sign * 3)]).buffer(0.032, cap_style="flat") for sign in (-1, 1) for k in np.arange(-3, 6, 0.36)])
    m.slab("wood", shapely.affinity.translate(slats, *(at(0.3, 1.35)[0], s + 4.6)).intersection(box(*np.array([at(0.3, 1.35)[0], s + 4.6, at(0.3, 1.35)[1], s + 6.6]))), 0.55, 0.6, back=False)
    # the balcony, nearly black
    paint(m, wood=BLACK)
    b, L = 0.78, 2.2
    start = -b if way < 0 else -b + 0.1
    bar("wood", start, L, 4.62, 4.72, -b, 0.0)
    bar("wood", start - 0.02, L + 0.03, 4.72, 4.78, -b - 0.04, -b + 0.08)
    bar("wood", start, L, 4.78, 5.02, -b + 0.02, -b + 0.06, "u")
    bar("wood", start - 0.02, L + 0.03, 5.02, 5.08, -b - 0.04, -b + 0.08)
    bar("wood", start, L, 5.44, 5.6, -b - 0.01, -b + 0.08)
    bar("wood", start - 0.02, L + 0.04, 5.6, 5.66, -b - 0.05, -b + 0.12)
    carve = m.tint["wood"]
    for x in np.arange(-b + 0.24, L - 0.1, 0.36):  # carved panels
        m.tint["wood"] = carve * 1.35
        carving(m, corner + way * x, s + 4.9, 0.3, 0.22, -b + 0.015)
        m.tint["wood"] = carve
    for x in np.arange(-b + 0.2, L - 0.05, 0.155):
        m.turned("wood", corner + way * x, -b + 0.04, [(0.022, s + 5.08), (0.04, s + 5.2), (0.018, s + 5.3), (0.03, s + 5.36), (0.022, s + 5.44)], 6)
    for x in np.arange(-b + 0.14, -0.05, 0.16):  # the open end of the balcony
        m.turned("wood", corner + way * (L - 0.03), x, [(0.022, s + 5.08), (0.04, s + 5.2), (0.018, s + 5.3), (0.03, s + 5.36), (0.022, s + 5.44)], 6)
    for u0, u1 in ((4.72, 5.08), (5.44, 5.66)):
        bar("wood", L - 0.07, L, u0, u1, -b, 0.0)
    for x in (-b + 0.05, L - 0.04) if way < 0 else (L - 0.04,):  # posts with pine cones
        bar("wood", x - 0.06, x + 0.06, 4.6, 5.7, -b - 0.03, -b + 0.09)
        m.turned("wood", corner + way * x, -b + 0.03, [(0.03, s + 5.7), (0.065, s + 5.77), (0.05, s + 5.87), (0.005, s + 5.94)], 8)
    for x in np.arange(0.12, L, 0.42):  # brackets, curving back to the wall
        t0, t1 = at(x - 0.055, x + 0.055)
        profile = Polygon([(0, 0), (b - 0.05, 0), (b - 0.05, -0.1), (b * 0.7, -0.16), (b * 0.45, -0.24), (0, -0.3)])
        for t, side in ((t0, -1), (t1, 1)):
            q = np.asarray(profile.exterior.coords)[:-1]
            m.add("wood", np.c_[np.full(len(q), t), s + 4.62 + q[:, 1], -q[:, 0]], np.tile([side, 0, 0], (len(q), 1)), q, [[0, k, k + 1] for k in range(1, len(q) - 1)])
        for (d0, u0), (d1, u1) in zip(((b - 0.05, 0), (b - 0.05, -0.1), (b * 0.7, -0.16), (b * 0.45, -0.24)), ((b - 0.05, -0.1), (b * 0.7, -0.16), (b * 0.45, -0.24), (0, -0.3))):
            m.quad("wood", [[t0, s + 4.62 + u0, -d0], [t1, s + 4.62 + u0, -d0], [t1, s + 4.62 + u1, -d1], [t0, s + 4.62 + u1, -d1]], np.array([0, -abs(d0 - d1), -abs(u0 - u1)]) / np.hypot(d0 - d1, u0 - u1), [[0, 0], [0.1, 0], [0.1, 0.3], [0, 0.3]])
    if way < 0:
        beam(m, (corner + b - 0.06, s + 4.62, -b + 0.06), (corner, s + 4.62, 0), 0.12, 0.16)


def _tower_roof(m, end, s):
    """The tower's own wide, flat hipped roof. Corner at t = end, d = 0; the streets lie at t > end and d < 0."""
    over, back = 1.5, 2.75
    t0, t1, d0, d1, low, high = end - back, end + over, -over, back, s + 7.85, s + 8.55
    square = [np.array(p, float) for p in ((t0, low, d0), (t1, low, d0), (t1, low, d1), (t0, low, d1))]
    peak = np.array([(t0 + t1) / 2, high, (d0 + d1) / 2])
    up, half = np.array([0, 0.11, 0]), (t1 - t0) / 2
    paint(m, wood=(78, 48, 34))
    for p, q in zip(square, square[1:] + square[:1]):
        n = np.cross(q - p, peak - p)
        n *= np.sign(n[1]) / np.linalg.norm(n)
        run = float(np.hypot(half, high - low))
        for material, lift, sign in (("roof", up, 1), ("wood", 0 * up, -1)):
            uv = [[0, 0], [2 * half, 0], [half, run]] if sign > 0 else [[0, 0], [0, 2 * half], [run, half]]
            m.add(material, [p + lift, q + lift, peak + lift], np.tile(n * sign, (3, 1)), uv, [[0, 1, 2]], None if sign < 0 else np.array([0.62, 0.5, 0.45]))
        # a row of barrel tiles along the edge
        way = (q - p) / (2 * half)
        out = np.cross(way, [0, 1, 0]) * (1 if np.cross(way, [0, 1, 0]) @ (p - peak) > 0 else -1)
        for k in range(round(2 * half / 0.2)):
            middle = p + way * (k * 0.2 + 0.1) + up
            shade = m.random.uniform(0.6, 1.0) * np.array([0.4, 0.2, 0.125])
            ring = [middle + way * 0.095 * np.cos(a) + [0, 0.085 * np.sin(a) - 0.03, 0] for a in np.linspace(0, np.pi, 5)]
            inside = -out * 0.4 + [0, 0.4 * (high - low) / half, 0]
            v = np.array([r + out * 0.05 for r in ring] + [r + inside for r in ring])
            n = np.array([way * np.cos(a) + [0, np.sin(a), 0] for a in np.linspace(0, np.pi, 5)] * 2)
            i = np.arange(4)
            m.add("tile", v, n, v[:, [0, 2]], np.concatenate([np.c_[i, i + 1, i + 6], np.c_[i, i + 6, i + 5]]), shade)
            m.add("tile", [*ring, middle], np.tile(out, (6, 1)), np.zeros((6, 2)), [[j, j + 1, 5] for j in range(4)], shade * 0.45)
    paint(m, wood=(50, 32, 24))
    rise = (high - low) / half
    deep = lambda x: low + (x + over) * rise - 0.015  # underside of the boards at a distance x inside the wall line
    for x in np.arange(0.18, back - 0.05, 0.6):
        beam(m, (end - x, deep(-over + 0.06), -over + 0.06), (end - x, deep(0), 0), 0.1, 0.13)
        beam(m, (end + over - 0.06, deep(-over + 0.06), x), (end, deep(0), x), 0.1, 0.13)
    beam(m, (end + over - 0.06, deep(-over + 0.06), -over + 0.06), (end, deep(0), 0), 0.12, 0.16)
    m.tint = {}
    paint(m, plaster=(236, 234, 228))
    m.quad("plaster", [[end - 2.5, s + 3.6, 0.0], [end - 2.5, s + 3.6, LANE], [end - 2.5, s + 8.1, LANE], [end - 2.5, s + 8.1, 0]], [-1, 0, 0], [[0, 0], [3.8, 0], [3.8, 4.3], [0, 4.3]])
    m.quad("plaster", [[end - 2.5, s + 3.6, LANE], [end, s + 3.6, LANE], [end, s + 8.1, LANE], [end - 2.5, s + 8.1, LANE]], [0, 0, 1], [[0, 0], [2.5, 0], [2.5, 4.3], [0, 4.3]])


def _herrajes_tower(m, f):
    """The balcony's side, and the lower roof over the rest of the tower."""
    s = f.street(0.0)
    _tower(m, 0.0, 1, s)
    a, b = 2.3, LANE + 0.45
    m.tiles(a, b, s + 7.62, s + 8.5, -0.55, 2.55)
    paint(m, wood=(78, 48, 34))
    m.quad("wood", [[a, s + 7.6, -0.53], [b, s + 7.6, -0.53], [b, s + 8.48, 2.55], [a, s + 8.48, 2.55]], [0, -1, 0.3], [[0, 0], [2, 0], [2, 3], [0, 3]])
    for t in np.arange(2.75, b, 0.42):
        beam(m, (t, s + 7.6, -0.5), (t, s + 7.76, 0.02), 0.09, 0.12)


HERRAJES = (104, 70, 48), (88, 60, 42)  # boards and rafters of its eaves


def _herrajes_wing(m, f):
    """The wing beside the tower is a little higher than the eaves on Hatunrumiyoc: its upper wall, eave and roof are added here.
    Photo 163 shows it up to the window and a little further; the rest of it is drawn as its continuation."""
    raised(m, f, 0, f.length, f.street(0) + 5.8, *HERRAJES, wall=WHITE, deep=2.5, reach=0.85, pitch=0.3, size=(0.12, 0.17))
    # the window with its own small roof, closed shutters and the balustrade in front of it
    t, u = 1.75, f.street(1.75)
    paint(m, wood=(58, 40, 32))
    for sign in (-1, 1):
        m.box("wood", t + sign * 0.3 - 0.27, t + sign * 0.3 + 0.27, u + 3.1, u + 4.35, 0.07, 0.1, "k")
        for v in (3.3, 3.95):
            carving(m, t + sign * 0.3, u + v + 0.1, 0.4, 0.42, 0.06)
    for low, high in ((2.36, 2.44), (3.02, 3.1)):
        m.box("wood", t - 0.68, t + 0.68, u + low, u + high, -0.06, 0.08, "k")
    m.box("wood", t - 0.62, t + 0.62, u + 2.44, u + 2.7, 0.02, 0.05, "k")
    m.box("wood", t - 0.64, t + 0.64, u + 2.68, u + 2.74, -0.03, 0.06, "k")
    for x in np.linspace(t - 0.58, t + 0.58, 11):
        m.turned("wood", x, 0.01, [(0.018, u + 2.74), (0.034, u + 2.83), (0.016, u + 2.9), (0.028, u + 2.96), (0.018, u + 3.02)], 5)
    paint(m, wood=(70, 62, 56))
    beam_ = [(x, u + 4.55, -0.55) for x in (t - 0.9, t, t + 0.9)]
    for x, h, d in beam_:
        beam(m, (x, h, d), (x, h + 0.2, 0), 0.09, 0.14)
    m.tiles(t - 1.05, t + 1.05, u + 4.55, u + 4.86, -0.62, 0.0)
    m.quad("wood", [[t - 1.05, u + 4.54, -0.6], [t + 1.05, u + 4.54, -0.6], [t + 1.05, u + 4.76, 0], [t - 1.05, u + 4.76, 0]], [0, -1, -0.3], [[0, 0], [2, 0], [2, 0.6], [0, 0.6]])


def _palace():
    def glazed(t):
        return ("grille", t, 0.72, HIGH(t + 16.5) + 0.1, HIGH(t + 16.5) + 1.27, BROWN, {"from": "street", "frame": "wood", "wide": 0.06, "tone": BROWN, "panes": (2, 4)})

    photos = ["Calle hatunrumiyoq, Cusco.jpg", "Calle Hatu Rumiyoq del Centro Histórico, Cusco 2026 01.jpg"]
    plain = {"boards": CREAM, "beams": DARK}
    poly = {"wall": WHITE, "base": "poly", "base_tone": (122, 112, 101), "joinery": BROWN}
    corner = GATE + 10.1
    return [
        {"name": "Archbishop's Palace, east end", "photos": photos[1:], "line": ends(EAST, WEST, 0, 16.5), "datum": (*NORTH, 0), "eaves": {"boards": CREAM, "beams": CREAM}, **poly, "high": 3.8, "draw": _patched,
         "flat": [(0, 6.5, 3.7, 7.5, (118, 114, 104)), (6.5, SMALL, 4.1, 7.5, (118, 114, 104))]},
        {"name": "Archbishop's Palace, windows", "photos": [*photos, "Cusco - Calle Hatunrumiyoc - panoramio.jpg", "Peru - Cusco 163 - Calle Hatunrumiyoc (8111165707).jpg"], "line": ends(EAST, WEST, 16.5, 53.0), "eave": 6.0, "eaves": plain, **poly, "high": 2.75,
         "openings": [glazed(t) for t in WINDOWS], "draw": _windows_wall},
        {"name": "Archbishop's Palace, portal", "photos": ["Portón en el Centro Histórico, Cusco 2026 04.jpg", "Balcón del Arzobispado de Cusco.jpg"], "line": ends(EAST, WEST, 53.0, 65.76), "eaves": None, **poly, "high": 1.9, "cuts": [box(GATE - 0.95, 0.3, GATE + 0.95, 4.4)],
         "openings": [("grille", 5.65, 1.12, 3.35, 4.7, (90, 66, 52), {"from": "street", "panes": (2, 4)}), ("grille", 5.65, 0.52, 1.85, 2.45, BLACK, {"from": "street", "panes": (1, 1)})],
         "draw": _arch_front,
         "flat": [(0.65, 4.75, -0.3, 5.2, PINK, 0.3), (GATE - 0.95, GATE + 0.95, 0.6, 4.0, (30, 26, 24), 0.32), (1.55, 3.85, 5.2, 6.9, PINK, 0.4), (4.8, 7.6, 4.0, 6.0, WHITE, 0.03), (7.6, 10.4, 4.0, 7.2, WHITE, 0.03),
                  (10.2, 12.76, 3.6, 8.1, WHITE, 0.04), (10.4, corner + 0.7, 4.75, 5.8, BLACK, 0.78), (10.0, corner + 1.4, 7.7, 8.0, (112, 74, 54), 1.4), (4.8, 11, 1.7, 3.7, (130, 110, 96), 0.06)]},
        {"name": "Archbishop's Palace, tower on Herrajes", "photos": ["Balcón del Arzobispado de Cusco.jpg"], "line": ends(WEST, CORNER, 0, LANE), "eaves": None, "wall": WHITE, "base": "rubble", "high": 1.5, "base_tone": (118, 104, 94), "draw": _herrajes_tower,
         "flat": [(0, 2.6, -0.6, 3.6, (122, 104, 94), 0.05), (0, LANE, 3.6, 8.1, WHITE, 0.04), (-0.7, 2.2, 4.75, 5.8, BLACK, 0.78), (-1.4, 2.7, 7.7, 8.0, (112, 74, 54), 1.4)]},
        {"name": "Archbishop's Palace, wing on Herrajes", "photos": ["Balcón del Arzobispado de Cusco.jpg", "Altstadt Cusco Peru 64.jpg"], "line": ends(WEST, YARDS, LANE, 22.735), "eaves": None, "wall": WHITE, "base": "rubble", "high": 1.5, "base_tone": (118, 104, 94),
         "openings": [("window", 1.75, 1.3, 2.35, 4.4, (74, 50, 38), {"from": "street", "panes": (2, 3), "frame": None})], "draw": _herrajes_wing,
         "flat": [(0, 18.885, 5.4, 6.5, WHITE, 0.03), (0, 18.885, 6.25, 6.45, (150, 104, 80), 0.6)]},
    ]


# ---------------------------------------------------------------- opposite the palace


def _coursed(m, f):
    """Even rows of small dark stones (photo 065), with the wooden box balcony's own roof above."""
    courses(m, 0, 19, lambda t: f.street(t) - 0.15, lambda t: f.street(t) + LEDGE(t), (0.6, 0.43), [*WARM, (116, 111, 110)], 51, step=0.12, ragged=0.35, make=pebble, gaps=[box(t - w / 2 - 0.05, -9 if u0 == 0 else f.street(t) + u0, t + w / 2 + 0.05, 30) for t, w, u0 in OPPOSITE])
    courses(m, 19, f.length, lambda t: f.street(t) - 0.15, lambda t: f.street(t) + LEDGE(t), (0.68, 0.44), [*WARM, (116, 111, 110)], 52, step=0.12, ragged=0.2, make=pebble)
    paint(m, wood=(150, 104, 58))
    a, b = 3.1, 7.4
    m.tiles(a - 0.2, b + 0.2, 6.72, 7.1, -1.12, 0.0)
    m.quad("wood", [[a - 0.2, 6.7, -1.1], [b + 0.2, 6.7, -1.1], [b + 0.2, 7.05, 0], [a - 0.2, 7.05, 0]], [0, -1, -0.3], [[0, 0], [4, 0], [4, 1], [0, 1]])


LEDGE = lambda t: float(np.interp(t, [0, 10, 20, 37], [3.3, 3.5, 3.7, 3.8]))
OPPOSITE = [(8.35, 0.62, 3.1), (13.6, 0.8, 3.25)]  # openings that cut into the masonry


def _opposite():
    lattice = {"from": "street", "panes": (2, 4), "frame": "wood", "wide": 0.07}
    red = (112, 70, 48)
    return {
        "name": "Corner house opposite the palace",
        "photos": ["Calle Hatun Rumiyoq, Cusco 2026 02.jpg", "Calle Hatun Rumiyoq del Centro Histórico, Cusco 2026 03.jpg"],
        "line": ((229.820, 19.638), (262.569, 37.333)), "eave": 7.6, "eaves": {"boards": (214, 210, 200), "beams": (150, 112, 74)}, "wall": WHITE, "joinery": red, "base": "inca", "high": 3.4, "base_tone": (112, 96, 90),
        "openings": [("window", 8.35, 0.6, 3.1, 4.5, red, lattice), ("window", 13.6, 0.78, 3.25, 5.0, red, lattice), ("window", 11.1, 0.75, 5.5, 7.05, red, lattice), ("window", 15.7, 0.75, 5.6, 7.1, red, lattice), ("window", 1.7, 0.5, 3.45, 4.3, red, lattice)],
        "balconies": [(3.1, 7.4, 4.1, 6.75, "glazed", (150, 104, 58))],
        "draw": _coursed,
        "flat": [(2.9, 7.6, 6.7, 6.95, (150, 104, 80), 1.0)],
    }


def _shop_house(m, f):
    """Hatunrumiyoc 451: a doorway of big Inca blocks with corbels under its lintel, then the yellow house."""
    s, c, half = f.street(GATE451), GATE451, 0.92
    hole = box(c - half, s - 1, c + half, s + 3.35)
    notch = [box(c + sign * half - 0.2, s + 3.0, c + sign * half + 0.2, s + 3.35) for sign in (-1, 1)]
    courses(m, 0, SPLIT, lambda t: f.street(t) - 0.15, lambda t: f.top - 0.24, (0.72, 0.52), [(132, 106, 90), (122, 98, 84), (140, 114, 98)], 61, step=0.1, slant=0.02, rise=0.035, gaps=[hole.difference(shapely.union_all(notch))])
    paint(m, pinksmooth=(134, 108, 92), wood=(80, 72, 98))
    m.slab("pinksmooth", box(c - half - 0.55, s + 3.35, c + half + 0.55, s + 3.95), -0.13, 0.0, back=False)
    m.slab("pinksmooth", shapely.union_all(notch), -0.13, 0.3, back=False)
    for t0, t1 in ((c - half - 0.12, c - half + 0.03), (c + half - 0.03, c + half + 0.12)):
        m.box("pinksmooth", t0, t1, s - 0.3, s + 3.35, -0.12, 0.3, "k")
    m.box("wood", c - half, c + half, s + 2.72, s + 2.84, 0.12, 0.24)
    m.box("pinksmooth", c - half - 0.1, c + half + 0.1, s - 0.3, s + 0.28, -0.2, 0.5, "k")
    courses(m, SPLIT, f.length, lambda t: f.street(t) - 0.15, lambda t: f.street(t) + 1.45, (0.52, 0.29), [(128, 110, 92), (118, 102, 88), (138, 120, 100)], 62, step=0.05, slant=0.02, rise=0.03, gaps=[box(t - 0.8, -9, t + 0.8, 9) for t in DOORS451])
    for t in DOORS451:
        u = max(f.street(t - 0.7), f.street(t + 0.7))
        jambs(m, f, t, 1.4, 2.1, (126, 110, 94))
        paint(m, wood=(82, 60, 46))
        m.box("wood", t - 1.0, t + 1.0, u + 2.1, u + 2.3, -0.09, 0.1, "k")
        for side in (-1, 1):  # clothes and blankets hung at the door posts
            for k in range(4):
                x = t + side * (0.68 + k * 0.12)
                paint(m, plaster=[(138, 74, 70), (196, 188, 172), (92, 106, 116), (70, 62, 74), (156, 130, 100), (208, 204, 196)][(k * 2 + side + round(t)) % 6])
                cloth = Polygon([(x - 0.05, u + 1.9), (x + 0.05, u + 1.9), (x + 0.1, u + 1.72), (x + 0.085, u + 0.55 + 0.13 * k), (x - 0.085, u + 0.6 + 0.13 * k), (x - 0.1, u + 1.72)])
                m.slab("plaster", cloth, -0.13 - 0.035 * (k % 2), -0.1 - 0.035 * (k % 2))
    paint(m, plaster=(178, 170, 156))
    m.box("plaster", c + 0.34, c + 0.84, s + 1.17, s + 2.52, 0.12, 0.14, "k")  # prints and paintings in the big doorway
    for x, u, w, h, tone in ((0.46, 2.28, 0.09, 0.2, (128, 92, 66)), (0.72, 2.28, 0.09, 0.2, (92, 90, 82)), (0.46, 1.8, 0.09, 0.22, (74, 82, 98)), (0.72, 1.8, 0.09, 0.22, (112, 72, 62)), (0.59, 1.32, 0.2, 0.12, (128, 106, 74)),
                             (-0.62, 2.05, 0.2, 0.5, (44, 56, 44)), (-0.15, 2.05, 0.2, 0.5, (64, 48, 36)), (-0.62, 1.0, 0.18, 0.34, (44, 64, 82)), (-0.15, 1.0, 0.2, 0.34, (72, 44, 40))):
        paint(m, plaster=tone)
        m.box("plaster", c + x - w, c + x + w, s + u - h, s + u + h, 0.09, 0.12, "k")


SPLIT, GATE451, DOORS451 = 4.3, 2.75, (7.45, 11.2)


def _number_451():
    inside = {"frame": None, "inside": 0}
    return {
        "name": "Hatunrumiyoc 451", "photos": ["Hatunrumiyoc N.451.jpg", "Hatunrumiyoc N.451 (Detalle 02).jpg"],
        "line": ((270.847, 41.819), (282.309, 47.396)), "eave": 4.5, "eaves": {"boards": (206, 192, 164), "beams": DARK}, "wall": (222, 196, 142), "joinery": (74, 52, 40), "base": "inca", "high": 1.3, "base_tone": (120, 104, 90),
        "openings": [("shop", GATE451, 1.84, 0.28, 3.35, (56, 48, 48), {"frame": None, "inside": 3}), *(("shop", t, 1.4, 0.1, 2.1, (74, 52, 40), inside) for t in DOORS451)],
        "draw": _shop_house, "flat": [(0, GATE451 - 0.95, -0.4, 4.3, (128, 104, 88), 0.06), (GATE451 + 0.95, SPLIT, -0.4, 4.3, (128, 104, 88), 0.06), (0, SPLIT, 3.7, 4.3, (128, 104, 88), 0.06)],
    }


# ---------------------------------------------------------------- where Hatunrumiyoc meets Choqechaka


# Photo 219 shows both corners, 218 the blue door. The garage stands on a slanting piece of wall there, which the map does not have:
# here it is the end of the long wall, and places further up the lane are only good to a metre or two.
LANE_N, LANE_S = ((293.3, 53.2), (320.7, 68.9)), ((324.2, 66.7), (305.7, 56.3))
SIDE_N, SIDE_S = ((320.7, 68.9), (313.2, 82.0)), ((342.8, 36.4), (324.2, 66.7))
GARAGE, BLUE = 3.5, 2.5  # middles of the garage and of the blue door in their fronts


def _garage(m, f):
    """A stone frame with rounded upper corners and small capitals around the garage."""
    c, half, s = GARAGE, 1.18, f.street(GARAGE + 1.18)
    paint(m, smooth=(126, 117, 106))
    hole = arch(c, half, s + 1.95, 0.25, s - 1)
    m.slab("smooth", box(c - half - 0.42, s - 0.3, c + half + 0.42, s + 2.62).difference(hole), -0.08, 0.06, back=False)
    for t in (c - half - 0.21, c + half + 0.21):
        m.box("smooth", t - 0.25, t + 0.25, s + 1.85, s + 2.0, -0.13, 0.0, "k")
    paint(m, wood=(112, 34, 32))
    m.box("wood", c - half, c + half, s + 0.02, s + 0.85, 0.05, 0.08, "k")  # its lower half is painted red


def _choqechaka_iron(m, f):
    cage(m, 4.5, 1.25, f.street(4.5) + 0.9, f.street(4.5) + 2.45, 0.14)
    s, a, b = f.street(6.75), 5.75, 6.75
    for x in np.linspace(a, b, 7):
        m.box("metal", x - 0.01, x + 0.01, s, s + 2.5, -0.05, -0.03, "ub")
    for u in (0.1, 1.0, 2.2, 2.48):
        m.box("metal", a, b, s + u, s + u + 0.03, -0.055, -0.03)


def _blue_door(m, f):
    """The blue window with a balustrade above the door of the same colour; the painted tiles between them without their pictures."""
    t, s = BLUE, f.street(BLUE + 0.7)
    paint(m, wood=(34, 48, 160), plaster=(222, 222, 206), smooth=(176, 106, 72))
    m.box("wood", t - 0.52, t + 0.52, s + 2.98, s + 3.34, -0.05, 0.0, "k")
    m.box("wood", t - 0.52, t + 0.52, s + 3.34, s + 3.95, 0.05, 0.08, "k")
    m.box("wood", t - 0.53, t + 0.53, s + 3.9, s + 3.98, -0.06, 0.05, "k")
    for x in np.linspace(t - 0.42, t + 0.42, 7):
        m.turned("wood", x, 0.0, [(0.03, s + 3.34), (0.03, s + 3.46), (0.018, s + 3.5), (0.034, s + 3.62), (0.018, s + 3.78), (0.03, s + 3.9)], 5)
    m.box("plaster", t - 0.92, t + 0.92, s + 2.42, s + 2.96, -0.03, 0.0, "k")
    for x in (t - 0.74, t + 0.74):
        m.box("smooth", x - 0.17, x + 0.17, s + 2.72, s + 3.36, -0.035, 0.0, "k")
    paint(m, wood=(118, 52, 40))
    m.box("wood", t - 0.94, t + 0.94, s + 2.3, s + 2.42, -0.07, 0.0, "k")
    for x in (t - 1.2, t + 1.0):
        m.stamp("lantern", m.lantern, x, s + 3.3)


def _shutters(m, f):
    """Blue shutters folded open beside the windows."""
    paint(m, wood=(34, 48, 150))
    for t, wide, low, high in SHUTTERS:
        for x in (t - wide / 2 - 0.24, t + wide / 2 + 0.24):
            m.box("wood", x - 0.22, x + 0.22, f.street(t) + low, f.street(t) + high, -0.07, 0.0, "k")


SHUTTERS = [(3.5, 0.8, 2.4, 4.1), (7.2, 0.7, 2.4, 3.7)]


def _choqechaka():
    yellow, brown, blue, grey = (234, 221, 176), (104, 50, 38), (34, 48, 160), (124, 116, 108)
    photo, tiles = "Altstadt Cusco Peru 61.jpg", "Altstadt Cusco Peru 62.jpg"
    rubble = {"base": "rubble", "high": 1.15, "base_tone": (112, 104, 98)}
    north = {"photos": [photo], **rubble, "datum": (321.0, 69.4, 0), "eave": 5.8, "eaves": {"boards": (112, 66, 48), "beams": (74, 46, 36)}}
    south = {"wall": yellow, **rubble, "datum": (324.5, 67.0, 0), "eave": 5.6, "eaves": {"boards": (222, 220, 212), "beams": (206, 204, 196)}, "joinery": blue}
    up = {"from": "street", "panes": (2, 3)}
    return [
        {"name": "Hatunrumiyoc, white house at the lower end", "line": ends(*LANE_N, 0, 26.25), **north, "wall": (234, 234, 230),
         "openings": [o for t in (22.1, 15.1, 4.7) for o in (("door", t, 0.9, 0.05, 2.1, (58, 44, 38), {"frame": None}), ("window", t, 0.72, 2.95, 4.35, (112, 66, 44), up))]},
        {"name": "Hatunrumiyoc, corner house with a garage", "line": ends(*LANE_N, 26.25, 31.58), **north, "wall": yellow,
         "openings": [("gate", GARAGE, 2.36, 0.02, 2.2, (112, 52, 36), {"frame": None}), ("door", 1.0, 0.85, 0.02, 2.1, (40, 40, 42), {"tone": grey})],
         "balconies": [(2.0, 4.75, 2.8, 5.3, "open", brown), (0.3, 1.65, 2.8, 5.3, "open", brown)], "draw": _garage,
         "flat": [(GARAGE - 1.6, GARAGE - 1.18, 0, 2.62, grey), (GARAGE + 1.18, GARAGE + 1.6, 0, 2.62, grey), (GARAGE - 1.6, GARAGE + 1.6, 2.2, 2.62, grey)]},
        {"name": "Choqechaka, corner house with a garage", "line": ends(*SIDE_N, 0, 8.0), **north, "wall": yellow,
         "openings": [("window", 1.6, 0.85, 3.95, 4.95, brown, {"panes": (2, 1)}), ("window", 4.5, 1.25, 0.95, 2.4, brown, {"from": "street", "panes": (2, 1)}), ("door", 6.25, 0.9, 0.05, 2.2, (96, 40, 32), {"tone": grey})],
         "balconies": [(3.7, 5.4, 2.8, 5.3, "open", brown)], "draw": _choqechaka_iron},
        {"name": "Choqechaka, house with a blue door", "photos": [tiles, photo], "line": ends(*SIDE_S, 30.95, 35.55), **south,
         "openings": [("door", BLUE, 1.35, 0.12, 2.3, blue, {"tone": grey, "wide": 0.26}), ("window", BLUE, 0.97, 3.98, 5.0, blue, {"from": "street", "panes": (2, 2)})], "draw": _blue_door,
         "flat": [(BLUE - 0.52, BLUE + 0.52, 2.98, 3.95, blue), (BLUE - 0.92, BLUE + 0.92, 2.42, 2.96, (222, 222, 206))]},
        {"name": "Hatunrumiyoc, house with blue shutters", "photos": [photo], "line": ends(*LANE_S, 0, 9.0), **south,
         "openings": [("door", 2.2, 1.05, 0.05, 2.1, (46, 38, 34), {"tone": grey, "wide": 0.24}), *(("window", t, w, a, b, blue, up) for t, w, a, b in SHUTTERS)], "draw": _shutters},
    ]


# ---------------------------------------------------------------- the wall of Inka Roq'a


INKA = (258.493, -21.420), (317.034, 12.038)
PUMA, NOOK = (305.274, 31.475), (294.387, 49.470)  # the wall goes on around two corners, facing east
SQUARE = (316.6, 10.0)  # heights of the whole southern half of the block are counted from the street at its corner
SECTIONS = [(0.0, 8.6, 5.95), (8.6, 14.4, 5.65), (14.4, 21.0, 5.35)]  # the eaves come down eastwards in steps (photos 199, 200); the last one, 4.9, is that of the building
CLEAN = SECTIONS[-1][1]  # from here on the wall is patched (photo img/040 looks along it from its west end)
PALE, RAFTERS = (232, 230, 224), (236, 234, 228)
# Roughly how high the large old stones reach along the whole wall: up to the eaves here and there, further east hardly at all (043).
OLD = lambda t: float(np.interp(t, [18, 22, 23.5, 25, 28, 31, 33, 35, 37, 39.5, 40.5, 43, 47, 50, 53, 60, 63, 67], [4.8, 4.2, 2.4, 3.3, 2.0, 4.4, 2.8, 3.4, 4.6, 4.4, 1.6, 2.4, 1.2, 1.8, 0.6, 0.6, 1.6, 1.0]))
# Photo 045: a group of old stones standing among the small ones, traced; 220 pixels to a metre, the street at 1370.
GROUP = [[(525, 797), (715, 797), (745, 822), (782, 985), (575, 1020), (532, 1010)], [(285, 880), (405, 870), (522, 890), (530, 1008), (280, 978)], [(420, 785), (525, 798), (522, 888), (408, 868)],
         [(750, 822), (905, 795), (912, 830), (963, 848), (958, 1003), (784, 985)], [(905, 665), (1020, 665), (1022, 740), (1002, 848), (914, 830)], [(740, 668), (900, 665), (905, 793), (718, 815)], [(680, 660), (738, 668), (718, 792), (668, 792)],
         [(520, 560), (642, 560), (652, 650), (672, 660), (664, 792), (410, 782), (404, 700), (430, 692), (450, 622), (485, 620)], [(652, 562), (735, 532), (840, 530), (845, 663), (740, 665), (655, 650)],
         [(402, 425), (470, 422), (480, 460), (522, 462), (518, 558), (482, 618), (415, 612), (392, 570)], [(525, 462), (558, 455), (575, 415), (640, 400), (725, 412), (738, 440), (735, 530), (650, 558), (525, 556)],
         [(358, 995), (572, 1022), (574, 1130), (548, 1182), (345, 1155)], [(578, 1022), (738, 1000), (736, 1105), (578, 1118)], [(740, 998), (990, 1008), (1006, 1095), (950, 1125), (740, 1108)], [(365, 1160), (543, 1185), (520, 1318), (322, 1300)],
         [(575, 1122), (735, 1108), (843, 1132), (822, 1290), (765, 1338), (525, 1325), (545, 1185)], [(846, 1132), (945, 1128), (985, 1325), (835, 1335), (824, 1290)], [(200, 480), (385, 472), (392, 560), (350, 620), (190, 615)]]


TONES = ((118, 111, 100), (139, 134, 124), (94, 88, 79), (132, 126, 115), (125, 119, 109), (105, 103, 95), (145, 142, 133))
# Stones traced on photographs: the west end of Inka Roq'a on photo 200 (its perspective undone with the mapped corner and street), the
# wall with the puma and its northern end on photos 216 and 214 (taken as 76 pixels to a metre, from the person in photo 042). Each stone: a tone, then its corners, centimetres along the wall and above the street.
TRACED = {
    "west":
    "2 31 79 94 87 129 81 182 75 188 -15 31 -15,1 94 153 130 152 128 81 92 87,3 131 152 188 145 186 77 179 75 130 81,5 188 144 243 141 254 113 "
    "271 111 288 -15 188 -15 183 75 188 79,2 272 111 327 108 332 8 325 -6 288 -6,4 347 150 404 160 450 149 475 71 481 30 350 35 332 38 329 106 "
    "344 108,0 333 37 404 32 406 -15 333 -15,5 406 31 469 28 475 10 498 4 498 -15 407 -15,3 90 192 141 194 140 152 90 158,1 142 194 183 200 183 "
    "215 242 206 243 142 142 152,4 244 206 292 208 333 205 345 175 346 110 271 111 255 114 244 142,0 335 206 362 212 404 215 415 169 347 151 "
    "346 175,3 52 271 77 273 80 298 153 297 152 196 65 191,1 155 296 194 291 182 201 154 197,4 195 290 250 288 271 272 273 208 242 206 184 "
    "217,0 272 272 321 277 346 274 361 215 333 208 275 208,2 348 275 404 284 413 225 404 219 362 213,1 81 346 152 349 158 342 155 298 82 299,3 "
    "158 342 196 356 248 347 250 288 160 297,0 251 347 313 344 319 277 271 272 258 279 252 292,1 315 344 325 371 367 370 380 360 394 285 348 "
    "275 320 277,4 381 360 419 372 433 362 456 296 396 285,5 117 367 133 380 183 378 196 367 190 356 167 351 125 352,3 217 367 233 374 258 371 "
    "268 358 265 348 219 352,1 406 284 469 291 477 283 498 231 494 223 462 218 415 219 412 227,4 475 295 529 299 538 246 531 229 502 220 498 "
    "233 477 283,0 533 292 617 283 630 242 629 226 538 227,3 621 283 675 280 698 242 696 232 634 227 631 244,2 685 279 717 277 750 262 753 208 "
    "727 203 698 244,1 478 342 483 360 504 358 527 344 532 304 500 298 477 298,0 529 348 571 355 590 325 592 294 533 299,3 572 355 610 362 627 "
    "354 644 312 644 285 594 290,4 633 351 675 352 698 312 699 283 647 285 642 317,1 679 352 721 350 754 304 756 267 704 283 699 310,0 406 217 "
    "488 215 494 173 421 158 415 173,2 488 215 510 224 602 225 629 160 623 153 550 147 508 150 496 173,3 606 225 633 223 658 167 656 158 630 "
    "153 625 175,4 635 224 702 230 727 198 738 196 741 169 654 173,5 729 199 800 202 815 167 810 152 744 167,2 451 148 451 160 494 169 506 150 "
    "529 146 547 79 544 72 478 71,0 531 146 556 142 583 75 581 62 558 60 548 83,4 558 142 602 147 627 88 625 75 600 60 587 65,5 604 148 658 156 "
    "660 171 750 160 775 100 771 88 717 80 638 84 627 92,2 482 69 549 71 558 60 602 58 617 12 612 4 475 9 482 29,0 604 58 627 79 642 81 660 25 "
    "660 4 621 3,4 646 79 742 77 744 8 694 12 662 6 662 27,1 752 160 817 150 844 108 842 100 779 92 775 102,3 748 258 767 290 792 290 829 267 "
    "848 221 844 212 804 203 755 217,0 748 354 767 358 842 358 896 304 900 288 821 273 779 300,2 746 75 804 94 842 50 842 -8 746 -8,1 571 379 "
    "612 398 635 392 629 362 583 369,3 644 371 667 379 694 375 695 356 648 354,0 698 383 762 390 767 362 704 354",
    "south":
    "1 384 372 429 356 477 360 484 372 480 399 388 403,6 512 344 542 339 563 344 554 397 513 398,6 565 353 626 357 624 395 559 398,6 630 372 719 360 737 "
    "363 739 385 631 396,3 740 366 802 358 811 363 810 379 743 389,6 350 381 341 373 354 372 353 339 425 337 426 357 383 369 380 396 359 398,4 235 349 298 "
    "347 313 359 313 371 307 380 284 389 237 367,3 27 370 26 300 35 297 37 290 68 289 83 349 80 367 73 374,1 73 292 173 292 175 343 133 358 85 348 78 "
    "342,1 178 287 191 282 274 279 276 338 228 347 183 346,3 280 289 315 286 314 341 305 347 280 338,6 353 339 342 348 326 346 319 339 320 286 374 285 374 "
    "334,3 412 285 414 333 376 335 377 288,6 428 278 537 276 540 338 480 348 474 360 435 358 428 334 415 328 415 285,6 563 343 544 338 544 281 600 273 665 "
    "288 690 284 693 360 632 366 627 355 569 350,6 709 324 743 325 746 358 697 358 695 329,3 747 323 766 319 797 322 801 356 760 365 750 360,3 718 266 730 "
    "266 772 288 766 317 696 321 692 282,1 774 296 795 293 794 321 770 317,1 809 292 816 298 867 288 880 297 908 291 912 371 812 381 811 362 803 356 798 "
    "298,0 25 245 32 228 71 226 80 286 50 288 56 282 38 276,3 77 229 127 227 139 287 83 285,4 132 231 176 228 187 283 172 291 144 289,4 186 226 242 225 "
    "262 277 190 281 178 235,0 245 160 380 162 382 200 375 205 366 282 322 283 312 276 268 276 258 268 243 221,3 375 207 387 200 408 202 405 281 381 285 "
    "370 280,4 411 202 487 198 483 274 410 280,3 488 201 493 195 545 192 551 196 556 273 487 273,3 554 195 589 194 598 200 604 271 559 270,3 649 206 659 "
    "198 668 202 657 272 608 270 598 208,4 626 279 626 274 659 274 665 214 723 211 719 265 696 278 675 277 675 284 667 287,3 726 209 835 205 838 231 831 "
    "285 774 285 725 261,3 838 229 870 227 868 286 834 289,0 1672 109 1673 70 1708 66 1707 112 1685 116,0 39 131 69 123 172 122 185 147 182 219 172 225 59 "
    "224,0 183 226 187 159 241 157 241 222,0 373 112 419 110 442 196 383 197 381 160 374 157,5 509 111 512 191 446 196 425 116,4 559 124 559 191 515 191 "
    "514 124,0 567 117 599 114 630 121 642 196 599 199 562 192 561 123,0 636 121 736 119 732 204 673 210 667 199 646 197 632 127,0 739 118 750 110 779 106 "
    "779 201 737 204,4 780 104 800 90 836 90 841 164 848 177 830 202 782 204,5 28 124 29 79 106 80 91 121 59 127,5 109 79 140 77 142 118 95 120 93 114,5 "
    "144 78 213 75 221 155 190 157 174 123 146 118,5 222 150 219 73 320 75 316 83 291 88 279 99 287 110 271 113 271 153 266 157,0 271 117 290 114 284 100 "
    "291 89 330 80 335 70 352 72 356 105 348 111 343 158 273 156,0 349 113 371 110 370 157 347 157,5 355 72 423 67 426 107 358 104,2 428 70 501 66 500 106 "
    "431 109,5 505 67 616 63 618 66 596 114 557 123 521 122 514 110 504 110,5 617 74 650 79 656 75 681 76 692 81 692 120 605 115,5 697 84 709 71 771 59 "
    "793 91 775 105 736 118 701 121,5 631 63 701 58 705 71 694 81,5 707 59 768 53 771 55 767 61 708 69,1 912 289 972 278 975 354 982 360 1009 354 1011 360 "
    "966 368 914 368,1 1003 266 1007 351 1003 357 984 359 975 353 973 271,1 1067 235 1091 239 1091 327 1068 337 1059 350 1012 350 1010 261,1 1103 327 1155 "
    "328 1159 346 1102 355 1098 337,1 1161 314 1246 308 1252 311 1254 339 1163 349,1 1257 309 1290 309 1297 315 1323 308 1329 337 1257 342,1 1331 316 1365 "
    "311 1367 327 1334 335,6 1095 253 1175 246 1174 310 1160 313 1155 323 1095 326,1 1181 241 1245 232 1245 307 1181 310,1 1368 328 1373 309 1378 326 1381 "
    "314 1493 310 1496 331 1354 338,1 1640 299 1671 293 1670 310 1642 314,1 872 232 927 222 929 282 880 295 871 283,3 931 184 1010 176 1007 256 974 262 "
    "967 277 933 279,3 1014 174 1060 162 1064 237 1012 254,1 1084 155 1153 151 1164 203 1152 210 1146 237 1097 245 1091 237 1070 234 1065 163,1 1156 213 "
    "1236 201 1243 222 1156 238,4 850 179 913 169 929 181 926 214 910 221 843 224 835 199,5 845 85 909 69 923 73 930 113 911 168 849 176 839 146 838 94,0 "
    "929 124 954 113 988 112 987 175 933 181 917 168,4 1000 104 1072 95 1081 115 1082 153 994 173 992 111,0 1162 135 1182 129 1239 139 1242 147 1234 194 "
    "1170 203 1156 143,0 1124 66 1175 66 1182 127 1162 134 1152 147 1086 153 1074 86,0 1181 65 1210 61 1223 68 1216 134 1185 130 1177 75,5 775 53 908 38 "
    "912 64 839 88 797 91 774 60,5 914 40 1033 26 1037 96 933 112 925 76 914 68,2 1038 28 1088 24 1088 74 1070 93 1038 94,5 1090 23 1123 20 1121 67 1089 "
    "73,5 1126 20 1219 11 1210 59 1128 66 1123 62,1 1251 307 1249 230 1281 227 1281 304,6 1284 306 1284 214 1309 211 1307 303,6 1312 304 1314 211 1364 203 "
    "1398 205 1390 285 1379 289 1369 302,6 1383 311 1385 289 1492 294 1490 307,6 1397 287 1401 209 1469 210 1465 287,1 1470 289 1472 225 1497 223 1493 "
    "288,6 1498 307 1502 232 1593 226 1588 299,1 1594 299 1597 228 1658 225 1653 292,1 1240 154 1310 150 1318 205 1286 210 1281 223 1249 224 1235 196,1 "
    "1323 205 1313 142 1355 136 1363 200,6 1368 201 1359 138 1421 137 1424 205,6 1429 205 1428 167 1484 167 1489 221 1473 221 1470 207,6 1496 230 1488 176 "
    "1563 177 1565 224,3 1570 224 1564 135 1594 118 1635 115 1630 188 1613 194 1610 222,1 1615 225 1615 195 1662 191 1659 221,1 1634 188 1638 116 1668 111 "
    "1670 184,4 1218 94 1228 69 1346 68 1347 132 1314 140 1310 147 1246 148 1237 136 1219 130,4 1351 133 1352 89 1417 86 1412 134,3 1417 136 1421 85 1555 "
    "78 1556 132 1536 138 1522 173 1488 174 1485 165 1428 165 1423 137,4 1528 174 1537 139 1562 136 1560 173,3 1560 132 1558 76 1644 67 1645 110 1594 "
    "118,0 1651 110 1648 75 1668 72 1669 108,5 1215 31 1227 9 1314 7 1324 19 1323 33 1297 66 1225 67 1213 58,5 1327 64 1303 62 1322 40,2 1332 66 1323 33 "
    "1328 25 1367 17 1413 17 1430 24 1432 81 1354 87 1349 67,0 1439 80 1438 49 1508 40 1506 75,0 1512 75 1512 39 1544 39 1542 74,5 1547 74 1553 34 1607 26 "
    "1624 37 1624 66,2 1631 74 1627 37 1669 30 1669 69,5 1439 46 1432 18 1436 10 1479 7 1497 15 1497 37,2 1502 25 1501 8 1517 5 1517 23,5 1521 28 1520 14 "
    "1528 4 1545 1 1553 12 1552 31 1529 35,5 1558 24 1556 11 1564 -3 1594 -5 1604 2 1601 24,2 1607 19 1608 9 1620 4 1668 2 1670 26 1624 32,5 1328 18 1328 "
    "5 1360 6 1358 16",
    "north": """
        0 492 370 500 358 490 351 493 338 547 332 561 351 578 331 600 334 594 380 495 381, 6 602 380 603 334 640 336 640 378, 2 660 376 690 364 731 365 739 375, 5 743 376 750 367 805 360 815 372 811 377,
        1 862 374 860 370 874 365 876 349 885 343 957 343 953 375, 0 892 340 946 332 1087 330 1093 339 1092 369 960 375 957 339 907 344, 4 1097 373 1098 337 1144 341 1194 331 1203 343 1192 371,
        3 1198 351 1204 344 1201 325 1246 315 1245 370 1199 371, 4 1247 314 1265 304 1281 312 1278 354 1249 355, 3 490 332 561 331 562 243 552 222 512 215 490 223,
        1 532 205 557 200 672 209 674 266 647 275 639 328 578 331 566 326 563 238 555 233 554 220 533 216, 1 639 330 649 279 696 276 687 364 660 374 644 373,
        3 695 365 693 312 702 266 798 253 890 283 896 332 876 348 873 365 843 376 823 376 821 368 832 364 832 354 825 351 766 364, 1 890 281 911 256 955 257 944 331 898 334,
        6 947 312 959 261 1036 261 1032 331 952 333, 1 1040 332 1040 256 1068 251 1172 253 1169 336 1115 341 1091 330, 3 1174 328 1174 306 1224 301 1222 316 1186 330,
        3 1174 298 1217 285 1209 252 1211 240 1207 219 1174 219, 1 1219 285 1209 252 1213 218 1275 204 1297 208 1303 200 1315 200 1315 268 1271 285 1268 300 1248 309 1229 311 1223 298,
        1 1270 298 1275 283 1320 272 1317 289 1275 302, 2 490 140 495 139 519 197 530 205 521 217 492 215, 0 521 199 595 198 603 145 620 135 622 85 599 78 584 60 523 53 490 53 490 121,
        3 604 197 611 143 670 139 684 145 672 200, 4 675 203 686 152 743 145 769 152 786 161 806 184 799 250 720 266 681 267, 3 804 256 810 186 902 177 909 256 889 277, 4 904 178 936 169 976 172 975 254 910 253,
        4 977 193 982 176 1030 174 1055 186 1059 249 981 253, 4 1057 197 1061 189 1083 187 1094 220 1095 250 1062 250, 1 1096 226 1104 221 1169 224 1173 244 1101 249,
        3 1085 195 1086 86 1178 79 1208 84 1224 138 1227 210 1187 219 1097 215, 4 1211 92 1215 88 1263 94 1276 181 1274 204 1229 211 1224 136, 3 1280 200 1270 113 1364 105 1368 113 1389 112 1397 185,
        0 495 49 584 56 613 56 620 34 495 30, 0 624 139 671 139 690 151 728 150 743 142 746 27 627 28 618 54 622 83, 0 749 148 750 29 836 27 850 83 855 178 808 185 783 157,
        3 850 85 929 73 936 138 933 170 861 177, 1 930 75 936 70 1016 68 1024 109 1020 167 939 169, 4 1024 169 1023 47 1030 41 1080 42 1082 177 1059 184, 5 1085 43 1154 38 1173 78 1088 84,
        5 1263 91 1291 72 1317 75 1324 108 1270 112, 5 1322 85 1326 78 1344 79 1359 87 1362 104 1326 107, 5 839 32 916 25 920 69 889 78 850 78, 0 919 62 921 25 989 26 972 62 924 67,
        5 980 60 994 24 1033 25 1019 58, 0 1039 34 1039 22 1150 21 1154 32 1084 38, 5 1158 40 1161 21 1287 19 1291 68 1260 90 1222 91 1211 84 1181 80, 2 1294 71 1294 20 1356 21 1356 59 1348 60 1341 77,
        0 1419 358 1414 282 1445 284 1492 273 1503 350, 3 1494 271 1500 265 1516 266 1523 333 1508 335 1501 328, 1 1517 266 1528 260 1626 255 1642 320 1528 327 1518 298, 6 1634 269 1705 259 1709 323 1642 327,
        6 1710 320 1705 266 1720 262 1724 322 1715 325, 6 1727 321 1726 265 1823 252 1825 312 1758 322 1753 327, 3 1766 341 1768 332 1786 331 1791 318 1846 313 1853 322 1848 351 1775 354,
        1 1856 331 1879 322 1894 322 1918 307 1923 337 1860 350, 1 1924 397 1956 389 1957 284 1923 298, 6 1957 388 1991 377 1992 266 1958 282, 1 2053 350 2099 340 2099 192 2059 214,
        6 1993 369 2052 351 2057 216 1997 260, 3 1315 213 1320 195 1377 191 1380 282 1322 283, 3 1383 279 1381 192 1454 185 1466 204 1464 278 1391 284, 1 1466 208 1515 199 1519 260 1487 272 1471 271,
        1 1527 260 1520 194 1613 188 1618 251, 6 1615 193 1619 186 1690 183 1692 258 1631 263 1619 252, 1 1699 258 1695 191 1781 185 1793 194 1791 207 1785 210 1790 256 1733 265 1721 257,
        1 1785 215 1791 208 1793 187 1860 181 1867 186 1865 236 1790 250, 1 1872 236 1870 196 1893 197 1919 189 1919 217, 4 1921 188 1928 161 1965 152 1968 174 1963 182 1969 199 1924 215,
        4 1969 198 2011 181 2011 136 1968 150, 6 1825 253 1840 244 1947 210 1952 258 1944 269 1950 271 1950 281 1925 294 1919 306 1894 322 1857 326 1852 314 1827 311, 1 1950 283 2005 254 2005 186 1949 211,
        3 2006 250 2027 236 2029 175 2006 186, 1 2029 233 2054 214 2058 146 2034 160, 3 2054 213 2082 197 2088 138 2060 153, 1 2084 196 2100 186 2100 133 2089 137, 0 1402 191 1400 155 1425 159 1440 182,
        0 1399 154 1395 110 1427 110 1420 117 1426 132 1437 136 1436 152, 3 1424 121 1443 108 1573 106 1570 188 1520 194 1493 204 1468 202 1451 182 1438 179 1427 167 1429 158 1437 155 1438 140 1425 129,
        3 1571 186 1581 104 1669 101 1666 182, 1 1671 182 1672 100 1767 90 1765 169 1779 175 1753 176 1746 186 1696 188 1690 181, 3 1768 170 1769 92 1846 87 1848 180 1788 187 1784 173,
        3 1847 94 1853 87 1895 88 1907 82 1921 83 1922 92 1939 96 1941 151 1926 162 1920 183 1871 192 1865 178 1852 176, 0 1940 157 1997 137 2006 68 1939 93, 5 1999 137 2011 135 2019 72 2008 69,
        0 2013 179 2029 171 2033 158 2052 145 2056 59 2022 72, 5 2054 145 2060 150 2089 136 2094 36 2058 44, 2 2091 135 2100 131 2100 36 2095 36,
        5 1346 79 1347 66 1356 60 1360 18 1472 19 1461 108 1373 111 1363 102 1361 88, 2 1469 107 1514 106 1528 93 1563 90 1572 64 1590 48 1591 5 1476 8, 0 1528 106 1529 93 1560 94 1556 106,
        5 1564 95 1572 70 1617 68 1616 100 1569 105, 4 1618 70 1645 65 1643 96 1621 97, 5 1647 88 1649 31 1676 23 1728 21 1723 90 1675 98, 0 1724 17 1725 5 1872 -1 1869 11 1876 78 1888 84 1728 90 1729 18,
        5 1880 81 1872 4 1904 -3 1923 0 1933 9 1967 9 1967 70 1939 79 1936 91 1930 94 1924 91 1926 82, 0 1936 91 1966 79 1966 70 1935 82, 2 1968 77 1989 68 1993 -8 1969 -8,
        2 1991 67 2035 63 2039 45 2045 41 2046 -8 1995 -2, 5 2037 62 2057 57 2058 41 2039 45, 2 2047 40 2060 41 2100 34 2100 -8 2048 -6, 2 1579 67 1577 63 1591 48 1591 32 1646 33 1644 63,
        2 1597 29 1651 29 1716 19 1719 -4 1597 -4""",
}


def _inka_clean(m, f):
    """Old stones as far as they reach, then rubble under a ledge, then white plaster, below eaves at three heights (photo 200)."""
    for t0, t1, top in SECTIONS:
        raised(m, f, t0, t1, top, PALE, RAFTERS, start=1.4 if t0 == 0 else t0, reach=0.75, size=(0.12, 0.14))
    known, above = traced(m, f, "west", MOSS), lambda u: lambda t: f.street(t) + u
    line = lambda t: f.street(t) + float(np.interp(t, [0.8, 2.5, 4.3, 7, 9.7, 14, 18, 21], [3.42, 3.5, 3.6, 3.6, 3.9, 4.0, 4.1, 4.4]))
    fitted(m, 6.0, f.length, above(-0.12), line, (0.36, 0.35), MOSS, 71, ragged=0.8, rise=0.11, gaps=[known])
    light = [(128, 119, 111), (122, 113, 106), (104, 100, 97), (131, 118, 109)]  # squared blocks at the corner
    courses(m, 0, 1.0, above(-0.12), above(2.55), (0.24, 0.2), light, 72, step=0.25, rise=0.04, back=(112, 100, 94), joint=0.012, gaps=[known], make=pebble)
    grey, red = [(136, 124, 116), (112, 104, 100), (146, 130, 118), (124, 112, 104)], [(152, 125, 110), (138, 113, 101), (152, 127, 111), (126, 104, 95)]
    lower, below = lambda t: line(t) - 0.55, between(5.8, f.length, above(-0.12), line)
    courses(m, 0.85, 2.45, lower, above(4.35), (0.26, 0.16), grey, 73, step=0.3, slant=0.05, d=-0.05, rise=0.04, back=(120, 104, 95), joint=0.01, gaps=[known, Polygon([(0.8, 3), (0.8, 5), (0.95, 4.2), (1.12, 3.75), (0.86, 3.45)])], make=pebble)
    ledge = SECTIONS[0][2] - 0.13
    courses(m, 2.45, SECTIONS[0][1], lower, lambda t: ledge, (0.32, 0.2), red, 74, step=0.3, slant=0.05, d=-0.05, rise=0.04, back=(124, 100, 88), joint=0.01, gaps=[known, below], make=pebble)
    paint(m, smooth=(66, 50, 45))
    m.box("smooth", 2.4, SECTIONS[0][1], ledge, ledge + 0.08, -0.16, 0.0)
    paint(m, smooth=(82, 78, 82))
    m.box("smooth", 0, 0.42, f.street(0) + 2.55, f.street(0) + 2.68, -0.12, 0.0)


def _patches(m, f, start, seed, group=()):
    """Large old stones with small ones laid in pink mortar around and above them, up to just below the white eaves."""
    random, mortar = np.random.default_rng(seed), (146, 116, 102)
    foot, top = lambda t: f.street(t) - 0.12, lambda t: f.top - 0.42
    taken = shapely.union_all(group).buffer(0.05)
    old = [q for q in polygons(random, 0, f.length, foot, top, (0.36, 0.33)) if q.centroid.y < f.street(q.centroid.x) + OLD(q.centroid.x + start) and not q.intersects(taken)]
    around = [q.buffer(0.02, join_style="mitre") for q in (*old, *group)]
    lay(m, [*old, *group], shapely.union_all(around).intersection(box(0, -9, f.length, 99)), MOSS, random, rise=0.11, back=mortar)
    lay(m, polygons(random, 0, f.length, foot, top, (0.29, 0.21), loose=0.22), between(0, f.length, foot, top), [*MOSS, (114, 119, 113), (130, 113, 102)], random, gaps=around, rise=0.035, back=mortar, joint=0.014, make=pebble)


def traced(m, f, which, tones=TONES, blue=None):
    """The stones traced on a photograph, set into the wall. Returns the ground they cover."""
    shapes = []
    for row in TRACED[which].split(","):
        tone, *v = map(int, row.split())
        t, u = np.array(v[::2]) / 100, np.array(v[1::2]) / 100
        shapes.append((Polygon(np.c_[t, u + [f.street(x) for x in t]]).buffer(0), tones[tone]))
    whole = [q.buffer(0.025, join_style="mitre") for q, _ in shapes]
    ground = shapely.union_all(whole).buffer(0.12).buffer(-0.12).simplify(0.03)
    ground = Polygon(max(getattr(ground, "geoms", [ground]), key=lambda g: g.area).exterior).intersection(box(0, -9, f.length, 99))
    lay(m, [], ground, MOSS, None, d=-0.06)
    for q, tone in shapes:
        if blue and q.contains(Point(*blue)):
            tone = (96, 100, 104)
        stone(m, q.buffer(0.018, join_style="mitre"), linear(*tone) / GRAIN, -0.07, 0.1)
    return ground


# The eaves of this long wall, too, lie at several heights (photos 213, 220): level with the south side at the corner, then a
# little lower, then higher (both counted from SQUARE), then low again, and only at the very end as high as on Hatunrumiyoc.
LOWER, HIGHER = (9.0, 17.7, 4.5), 5.2
NORTHERN = [(0.0, 1.8, 5.09), (1.8, 19.7, 4.7)]  # from the left end of the northern front, counted from NORTH
CORNERSTONES = (0.7, -0.1, 0.3), (1.05, 0.32, 1.5), (0.95, 1.52, 2.65), (0.85, 2.67, 3.7)  # the big ones of photo 220: width, foot, head


def _puma(m, f):
    """The wall in whose stones people see a puma and a snake (photos 213, 215, 216, 220), up to its northern third."""
    known, eave = traced(m, f, "south"), lambda t: f.top if t < LOWER[0] else LOWER[2] if t < LOWER[1] else HIGHER
    top = f.top - 0.38
    edge(m, 0, LOWER[0], f.top, PALE, RAFTERS, reach=0.75, mitre=(0.75, 0))
    lowered(m, f, *LOWER, PALE, RAFTERS, (f.top, f.top), reach=0.75)
    raised(m, f, LOWER[1], f.length, HIGHER, PALE, RAFTERS, reach=0.75)
    street, random = lambda t: f.street(t) - 0.12, np.random.default_rng(91)
    corner = box(0, f.street(0) - 0.12, 0.25, f.street(0) + 3.7)
    lay(m, [box(-0.1, u0 + f.street(0), 0.24, u1 + f.street(0)) for _, u0, u1 in CORNERSTONES], corner, MOSS, random, d=-0.07, rise=0.1)
    known = known.union(corner)
    plaster = Polygon([(0.5, top + 0.1), (2.6, top + 0.1), (2.3, top - 0.6), (1.7, top - 0.35), (0.9, top - 0.25)])
    split = 16.8
    lay(m, polygons(random, 0, split, street, lambda t: f.street(t) + 1.0, (0.34, 0.34)), between(0, split, street, lambda t: f.street(t) + 1.0), MOSS, random, gaps=[known], rise=0.1)
    rest = between(split, f.length, street, lambda t: f.street(t) + 3.5)
    fitted(m, split, f.length, street, lambda t: f.street(t) + 3.5, (0.36, 0.34), MOSS, 92, rise=0.11, gaps=[known])
    line = lambda t: f.street(t) + float(np.interp(t, [0, 3.6, 17], [3.45, 3.45, 3.15]))
    courses(m, 0, f.length, line, lambda t: eave(t) - 0.3, (0.46, 0.27), [(112, 104, 100), (124, 110, 102), (134, 114, 104), (120, 116, 106), (138, 122, 108)], 93, step=0.25, slant=0.05, rise=0.035, back=(136, 110, 98), joint=0.01, gaps=[known, rest, plaster], make=pebble)


def _puma_north(m, f):
    """The same wall as far as Hatunrumiyoc (photo 214): white above, but patched up to the eaves at both ends."""
    for part, ends_ in zip(NORTHERN, ((None, None), (NORTHERN[0][2], f.top))):
        lowered(m, f, *part, PALE, RAFTERS, ends_)
    edge(m, NORTHERN[-1][1], f.length, f.top, PALE, RAFTERS, mitre=(0, 0.62))
    known = traced(m, f, "north", blue=(10.2, f.street(10.2) + 2.1))
    street, line = lambda t: f.street(t) - 0.12, lambda t: f.street(t) + 3.5
    fitted(m, 0, 5.6, street, line, (0.36, 0.34), MOSS, 94, rise=0.11, gaps=[known])
    small = [(112, 104, 100), (124, 110, 102), (134, 114, 104), (120, 116, 106), (138, 122, 108)]
    done = shapely.union_all([known, between(0, 5.6, street, line)])
    for t0, t1, top, seed in ((0, 5.8, 4.4, 95), (17.6, 19.7, 4.4, 96), (19.7, f.length, f.top - 0.16, 97)):
        courses(m, t0, t1, line, lambda t: top, (0.46, 0.3), small, seed, step=0.25, slant=0.05, rise=0.035, back=(136, 110, 98), joint=0.01, gaps=[done], make=pebble)


def _set_back(m, f):
    """The end of the higher roof where the wall under it is set back over the lower eaves."""
    paint(m, plaster=(238, 236, 230))
    m.quad("plaster", [[2.4, 4.5, 0], [2.4, 4.5, 1], [2.4, f.top, 1], [2.4, f.top, 0]], [1, 0, 0], [[0, 0], [1, 0], [1, 3], [0, 3]])


def _herrajes_south(m, f):
    """Only the southern end of this wall is in a photo (200): white plaster on rough masonry, dark eaves, taken to be as high as around the corner."""
    top = SECTIONS[0][2] + 4.24 - 6.15
    raised(m, f, 0, f.length, top, *HERRAJES)


def _inka_patched(m, f):
    _patches(m, f, CLEAN, 74)


def _inka_east(m, f):
    street, end = f.street(24), f.length
    corner = [box(end - w, u0, end + 0.1, u1) for w, u0, u1 in CORNERSTONES]
    corner += [box(end - 1.9, 0.0, end - 1.07, 1.35), box(end - 1.75, 1.4, end - 0.97, 2.6)]
    group = [Polygon([(21.1 + x / 220, street + (1370 - y) / 220) for x, y in ring]) for ring in GROUP]
    _patches(m, f, 33.02, 76, [*group, *(shapely.affinity.translate(q, 0, f.street(end)) for q in corner)])


def _stone_door(m, f):
    """The wooden door in a frame of rough blocks, on the south side of the street."""
    t, half, s = ROCA, 0.83, max(f.street(ROCA - 0.83), f.street(ROCA + 0.83))
    blocks = [box(x, s - 0.4 if k == 0 else s + 0.5 * k, x + w, s + 0.5 * (k + 1)) for k in range(6) for w in ((0.34, 0.27)[k % 2],) for x in (t - half - w, t + half)]
    blocks += [box(a, s + 3.0, b, s + 3.38 + 0.05 * (k % 2)) for k, (a, b) in enumerate(zip(np.linspace(t - 1.2, t + 1.2, 9), np.linspace(t - 1.2, t + 1.2, 9)[1:]))]
    lay(m, blocks, shapely.union_all(blocks), [(112, 102, 92), (104, 96, 88), (120, 108, 96)], np.random.default_rng(76), rise=0.05)
    paint(m, smooth=(98, 90, 82), wood=(184, 118, 56))
    for x in (t - half, t + half - 0.02):  # stone all the way in
        m.box("smooth", x, x + 0.02, s, s + 3.0, -0.05, 0.2, "k")
    m.box("smooth", t - half, t + half, s + 2.98, s + 3.0, -0.05, 0.2, "k")
    m.box("wood", t - half, t + half, s + 0.05, s + 2.95, 0.17, 0.2, "k")
    m.tint["wood"] = m.tint["wood"] * 0.6
    for x in np.linspace(t - half, t + half, 8)[1:-1]:
        m.box("wood", x - 0.008, x + 0.008, s + 0.05, s + 2.38, 0.162, 0.17, "k")
    m.box("wood", t - half, t + half, s + 2.38, s + 2.46, 0.14, 0.17, "k")


def cage(m, t, wide, u0, u1, reach=0.36):
    """An iron basket in front of a window."""
    paint(m, metal=(34, 34, 36))
    a, b = t - wide / 2 - 0.06, t + wide / 2 + 0.06
    for x in np.linspace(a, b, round((b - a) / 0.15) + 1):
        m.box("metal", x - 0.008, x + 0.008, u0, u1, -reach - 0.008, -reach + 0.008, "ub")
    for x in (a, b):
        for d in np.linspace(-reach, -0.03, 4)[1:]:
            m.box("metal", x - 0.008, x + 0.008, u0, u1, d - 0.008, d + 0.008, "ub")
    for u in np.linspace(u0, u1, round((u1 - u0) / 0.27) + 1):
        m.box("metal", a, b, u - 0.01, u + 0.01, -reach - 0.012, -reach + 0.008)
        for x in (a, b):
            m.box("metal", x - 0.01, x + 0.01, u - 0.01, u + 0.01, -reach, 0.0)


def _blue_windows(m, f):
    for k, (t, wide, high) in enumerate(ROCA_DOORS):
        jambs(m, f, t, wide, high, (232, 230, 226), "plaster")
        if k > 1:  # iron gates, flush with the wall
            paint(m, metal=(30, 30, 32))
            a, b, s = t - wide / 2, t + wide / 2, max(f.street(t - wide / 2), f.street(t + wide / 2))
            m.box("metal", a, b, s + 0.05, s + high, -0.02, 0.0, "k")
            for x0, x1, u0, u1 in ((a, a + 0.05, 0.05, high), (b - 0.05, b, 0.05, high), (a, b, 0.05, 0.1), (a, b, 0.9, 0.96), (a, b, high - 0.05, high), (t - 0.02, t + 0.02, 0.05, high)):
                m.box("metal", x0, x1, s + u0, s + u1, -0.06, -0.02, "k")
    for t, wide, u0, u1, _ in ROCA_WINDOWS:
        cage(m, t, wide, f.street(t) + u0 - 0.05, f.street(t) + u1 + 0.05)
    a, b, s = 0.0, 6.9, f.street(3.4)  # the small roof over the ground floor's left part
    m.tiles(a, b, s + 4.98, s + 5.42, -0.85, 0.0)
    paint(m, wood=(84, 66, 54))
    m.quad("wood", [[a, s + 4.96, -0.83], [b, s + 4.96, -0.83], [b, s + 5.38, 0], [a, s + 5.38, 0]], [0, -1, -0.45], [[0, 0], [7, 0], [7, 1], [0, 1]])
    for t in np.arange(a + 0.15, b, 0.45):
        beam(m, (t, s + 4.95, -0.78), (t, s + 5.34, 0), 0.08, 0.11)


ROCA = 6.3  # the stone-framed door, from the left end of its house
ROCA_DOORS = [(10.2, 0.9, 2.5), (8.2, 0.8, 2.5), (6.0, 1.05, 2.45), (3.9, 1.05, 2.45), (1.7, 0.9, 2.45)]
ROCA_WINDOWS = [(9.75, 1.1, 3.5, 5.6, (44, 62, 108)), (7.8, 1.1, 3.55, 5.6, (44, 62, 108)), (5.8, 1.0, 3.4, 4.65, (52, 46, 44)), (3.4, 1.0, 3.35, 4.6, (52, 46, 44))]


def _inka():
    look = {"wall": (238, 236, 230), "base": "poly", "base_tone": (118, 122, 108)}
    south = {"datum": (*SQUARE, 0), "eave": 4.9, "eaves": {"reach": 0.75, "boards": PALE, "beams": RAFTERS}}
    old = (118, 122, 108)
    along = "Calle Inca Roca - Cusco - Peru.jpg"
    brown, iron = (122, 74, 48), (44, 42, 44)
    return [
        {"name": "Wall of Inka Roq'a, west", "photos": ["Calle Inca Roca 01.jpg", "Cusco DSCF1312.jpg", "Calle Inca Roca 02.jpg", along], "line": ends(*INKA, 0, CLEAN), **look, **south, "eaves": None, "high": 2.6, "draw": _inka_clean,
         "flat": [(0.8, 7, 3.2, 4.2, (118, 122, 108), 0.07), (7, 14, 3.1, 4.4, (118, 122, 108), 0.07), (14, 21, 3.1, 4.7, (118, 122, 108), 0.07), (2.45, 8.6, 4.2, 5.8, (140, 116, 104), 0.06), *((t0, t1, 4.9, top, (240, 238, 232), 0.03) for t0, t1, top in SECTIONS), *((t0, t1, top - 0.32, top - 0.15, (120, 82, 64), 0.75) for t0, t1, top in SECTIONS)]},
        {"name": "Wall of Inka Roq'a, middle", "photos": [along, "Cusco DSCF1312.jpg", "Calle Inca Roca 03.jpg"], "line": ends(*INKA, CLEAN, 33.02), **look, **south, "high": 4.2, "draw": _inka_patched},
        {"name": "Wall of Inka Roq'a, east", "photos": ["Calle Inca Roca 03.jpg", "Detail of a street in Cusco - Peru, 2023.jpg", "Calle Inca Roca 04.jpg"], "line": ends(*INKA, 33.02, 67.43), **look, **south, "high": 4.2, "draw": _inka_east,
         "flat": [(0, 34.4, 3.4, 4.6, old)]},
        {"name": "Inka Roq'a, wall with the puma", "photos": ["Puma e Serpente, Rua de Cusco, Peru. - panoramio.jpg", "Muro Inca palacio de Inca Roqa ciudad del Cusco.jpg", "Calle Inca Roca 04.jpg", "Calle Inca Roca 05.jpg"], "line": (INKA[1], PUMA), **look, **south, "eaves": None, "base_tone": (132, 120, 110), "high": 4.0,
         "cuts": [box(LOWER[0], LOWER[2], LOWER[1], 99)], "draw": _puma, "flat": [(2.6, 22.7, 3.4, 4.4, (122, 108, 100)), (0, 9, 4.6, 4.75, (120, 82, 64), 0.75), (9, 17.7, 4.2, 4.35, (120, 82, 64), 0.75), (17.7, 22.7, 4.9, 5.05, (120, 82, 64), 0.75)]},
        {"name": "Inka Roq'a, wall towards Hatunrumiyoc", "photos": ["Muro Inca palacio Inca Roqa.jpg", "Calle Hatun Rumiyoq, Cusco 2026.jpg"], "line": (PUMA, NOOK), "datum": (*NORTH, 0), "eaves": None, **look, "base_tone": (132, 120, 110), "high": 3.5, "draw": _puma_north,
         "cuts": [box(a - 0.5 if a == 0 else a, u, b, 99) for a, b, u in NORTHERN],
         "flat": [(0, 5.6, 3.4, 4.4, (122, 108, 100)), (19.7, 21, 3.4, 7.5, (122, 108, 100)), (0, 19.7, 4.4, 4.55, (120, 82, 64), 0.62)]},
        {"name": "Inka Roq'a, side of the higher roof", "photos": ["Calle Inca Roca 04.jpg"], "line": ((302.114, 29.563), PUMA), "datum": (*NORTH, 0), "eaves": None, "wall": (238, 236, 230), "high": 0, "cuts": [box(2.4, 4.5, 5, 99)], "draw": _set_back},
        {"name": "Archbishop's Palace, south end on Herrajes", "photos": ["Calle Inca Roca 01.jpg"], "line": (YARDS, INKA[0]), "datum": (247.5, -3.9, 0), "eaves": None, "wall": (238, 236, 230), "base": "rubble", "high": 2.6, "base_tone": (140, 126, 114), "draw": _herrajes_south,
         "flat": [(0, 21, 2.9, 4.7, (238, 236, 230), 0.03), (0, 21, 4.4, 4.6, (120, 82, 64), 0.62)]},
        {"name": "Inka Roq'a, old wall", "photos": ["Calle Inca Roca - Cusco - Peru.jpg"], "line": ((310.168, -0.748), (291.610, -10.929)), "eave": 3.3, "eaves": {"reach": 0.3, "boards": (120, 96, 80), "beams": None}, "wall": (206, 184, 166), "base": "rubble", "high": 0.5, "base_tone": (128, 112, 100)},
        {"name": "Inka Roq'a, old wall at the corner", "photos": ["Calle Inca Roca 04.jpg"], "line": ((322.885, 7.613), (310.168, -0.748)), "eave": 3.6, "eaves": {"reach": 0.45, "boards": (120, 96, 80), "beams": (84, 66, 54)}, "wall": (222, 214, 204), "base": "rubble", "high": 0.4, "base_tone": (128, 112, 100)},
        {"name": "Inka Roq'a, house with a stone-framed door", "photos": [along], "line": ((274.954, -18.828), (258.500, -27.367)), "eave": 5.6, "wall": (220, 212, 192), "base": "rubble", "high": 0.6, "base_tone": (112, 102, 92),
         "openings": [("gate", ROCA, 1.66, 0.05, 3.0, (184, 118, 56), {"frame": None})], "draw": _stone_door,
         "flat": [(ROCA - 1.15, ROCA - 0.83, 0, 3.4, (112, 102, 92)), (ROCA + 0.83, ROCA + 1.15, 0, 3.4, (112, 102, 92))]},
        {"name": "Inka Roq'a, white house with blue windows", "photos": [along], "line": ends((291.610, -10.929), (274.954, -18.828), 7.4, 18.43), "eave": 6.3, "eaves": {"boards": (206, 190, 176), "beams": (150, 130, 116)}, "wall": (238, 236, 232), "base": "rubble", "high": 1.2, "base_tone": (112, 104, 96),
         "openings": [*(("door", t, w, 0.05, h, brown if k < 2 else iron, {"frame": None}) for k, (t, w, h) in enumerate(ROCA_DOORS)), *(("window", t, w, u0, u1, c, {"from": "street", "frame": "wood", "wide": 0.06, "tone": c, "panes": (2, 3)}) for t, w, u0, u1, c in ROCA_WINDOWS)],
         "draw": _blue_windows, "flat": [(0, 6.9, 4.95, 5.35, (120, 84, 64), 0.8)]},
    ]


# ---------------------------------------------------------------- Calle Triunfo


def _hatunkancha(m, f):
    """Eight rows of the Inca wall, leaning back, each a little shorter than the one below (photo 012)."""
    low = min(f.street(0), f.street(f.length)) - 0.2
    for k in range(8):  # level, as in the photo: the lowest row takes up the slope of the street
        courses(m, 0.05 + 0.14 * k, f.length, lambda t, k=k: 0.36 * k if k else low, lambda t, k=k: 0.36 * (k + 1), (0.4, 0.36 if k else 1.2), [(124, 106, 98), (132, 112, 102), (116, 100, 94), (140, 118, 104)], 80 + k, slant=0.015, d=-0.17 + 0.012 * k, rise=0.035)
    c, u, half = 5.33, 3.62, 0.6
    paint(m, wood=(128, 38, 38))
    m.box("wood", c - 0.72, c + 0.72, u, u + 0.12, -0.55, 0.0)
    m.box("wood", c - half - 0.08, c + half + 0.08, u + 0.86, u + 0.93, -0.55, -0.45)
    m.box("wood", c - half - 0.05, c + half + 0.05, u + 0.5, u + 0.56, -0.52, -0.46)
    m.box("wood", c - half, c + half, u + 0.12, u + 0.5, -0.5, -0.47)
    for t in (c - 0.32, c + 0.32):
        m.box("wood", t - 0.24, t + 0.24, u + 0.18, u + 0.44, -0.52, -0.5, "k")
    for t in (c - half, c, c + half):
        m.box("wood", t - 0.035, t + 0.035, u + 0.12, u + 0.86, -0.53, -0.46)
    for t in np.linspace(c - half, c + half, 9)[1:-1]:
        m.box("wood", t - 0.015, t + 0.015, u + 0.56, u + 0.86, -0.505, -0.475)
    for t in (c - half - 0.03, c + half):
        m.box("wood", t, t + 0.03, u + 0.12, u + 0.5, -0.47, 0)
        m.box("wood", t, t + 0.04, u + 0.86, u + 0.93, -0.47, 0)


CORNER338 = (146.4, -30.6)  # the houses at 338 count their heights from the street at their lower corner
HONEY, MAROON = (168, 122, 66), (92, 40, 46)
FRENCH = [(2.85, 2.7, 4.75, MAROON), (6.35, 2.95, 5.1, HONEY), (10.0, 3.0, 5.2, HONEY), (13.95, 3.0, 5.25, HONEY)]  # from the left: middle, floor, head


def _number_338(m, f):
    """The arched red gate of 338 with its stone frame, the shop with two openings beside it, and four small balconies (photo 165)."""
    c, half = 6.7, 0.85
    s = max(f.street(c - half), f.street(c + half))
    hole = arch(c, half, s + 1.95, 0.32, s - 0.5)
    paint(m, smooth=(98, 82, 78))
    m.slab("smooth", box(c - half - 0.5, s - 0.5, c + half + 0.5, s + 2.62).difference(hole), -0.09, 0.2, back=False)
    m.box("smooth", c - half - 0.58, c + half + 0.58, s + 2.62, s + 2.74, -0.16, 0.0, "k")
    m.box("smooth", c - half, c + half, s - 0.5, s, -0.04, 0.3, "k")
    paint(m, wood=(66, 18, 24))
    m.slab("wood", hole.intersection(box(c - half, s, c + half, 99)), 0.17, 0.2, back=False)
    paint(m, wood=(108, 32, 36))
    for sign in (-1, 1):  # two leaves with turned roundels over tall panels (photo 167)
        t = c + sign * 0.42
        m.box("wood", t - 0.36, t + 0.36, s + 0.05, s + 0.12, 0.13, 0.17, "k")
        for u, r in ((1.72, 0.33), (1.14, 0.2)):
            for ring, d in ((r, 0.145), (r * 0.62, 0.125)):
                m.slab("wood", Point(t, s + u).buffer(ring, 5).difference(Point(t, s + u).buffer(ring * 0.72, 5)), d, 0.17, back=False)
            m.slab("wood", Point(t, s + u).buffer(r * 0.25, 3), 0.12, 0.17, back=False)
        for x in (-0.19, 0.19):
            m.slab("wood", arch(t + x, 0.13, s + 0.7, 0.13, s + 0.18), 0.135, 0.17, back=False)
    m.box("wood", c - 0.03, c + 0.03, s, s + 2.24, 0.12, 0.17, "k")
    jambs(m, f, 2.85, 1.15, 2.1, (110, 96, 92))
    # the shop: a black leaf folded back in the door
    paint(m, wood=(34, 28, 28), plaster=(238, 220, 186))
    a, b = 13.95 - 0.86, 13.95 + 0.86
    s = max(f.street(a), f.street(b))
    m.box("wood", a, a + 0.5, s + 0.05, s + 2.3, 0.0, 0.05, "k")
    for t, wide, low, high in ((9.97, 1.76, 0.12, 2.1), (13.95, 1.72, 0, 2.3)):  # smooth reveals, where the stone stops short
        s = max(f.street(t - wide / 2), f.street(t + wide / 2))
        m.slab("plaster", box(t - wide / 2 - 0.16, s - 0.3, t + wide / 2 + 0.16, s + high + 0.16).difference(box(t - wide / 2, s + low, t + wide / 2, s + high)), -0.055, 0.0, back=False)
    # slabs and hanging plants of the balconies
    for k, (t, floor, head, tone) in enumerate(FRENCH):
        paint(m, wood=tone)
        m.box("wood", t - 0.84, t + 0.84, floor - 0.2, floor - 0.08, -0.46, 0.0, "k")
        m.box("wood", t - 0.76, t + 0.76, floor - 0.3, floor - 0.2, -0.38, 0.0, "k")
        if k:
            random = np.random.default_rng(338 + k)
            for x in random.uniform(-0.65, 0.65, 16):
                u, d, r = floor + 0.92 - abs(random.normal(0, 0.28)), -0.5 + random.uniform(-0.04, 0.12), random.uniform(0.09, 0.15)
                m.quad("leaves", [[t + x - r, u - r, d], [t + x + r, u - r, d - 0.03], [t + x + r, u + r, d], [t + x - r, u + r, d + 0.03]], [0, 0.3, -1], [[0, 0], [0.6, 0], [0.6, 0.6], [0, 0.6]], np.array([0.75, 0.8, 0.7]) * random.uniform(0.7, 1.2))
            paint(m, wood=(96, 44, 40))
            for x in (-0.35, 0.3):
                m.box("wood", t + x - 0.14, t + x + 0.14, floor + 0.8, floor + 0.96, -0.5, -0.34)
            m.stamp("lantern", m.lantern, t - 0.75, head + 0.15)


def _end_wall(m, f):
    """A board about the Inca wall, without its text."""
    paint(m, wood=(92, 108, 84), plaster=(206, 204, 186))
    s = f.street(6.6)
    m.box("wood", 5.9, 7.5, s + 1.6, s + 2.95, -0.05, 0.0, "k")
    m.box("plaster", 5.97, 7.43, s + 1.67, s + 2.75, -0.06, -0.05, "k")


def _box_balcony(m, f):
    """The house between 338 and 352: two rolling shutters, deep white window reveals and a balcony like a wicker basket."""
    t0, t1, u = 1.15, 2.85, f.street(2.0) + 2.95
    paint(m, wood=(112, 78, 50))
    m.box("wood", t0, t1, u, u + 0.1, -0.52, 0.0)
    m.box("wood", t0 + 0.06, t1 - 0.06, u - 0.12, u, -0.44, 0.0, "k")
    m.box("wood", t0 + 0.02, t1 - 0.02, u + 0.1, u + 0.98, -0.47, -0.44)
    for t in (t0 + 0.02, t1 - 0.05):
        m.box("wood", t, t + 0.03, u + 0.1, u + 0.98, -0.44, 0.0)
    paint(m, wood=(140, 102, 68))
    for t in np.linspace(t0 + 0.05, t1 - 0.05, 8):
        m.box("wood", t - 0.025, t + 0.025, u + 0.1, u + 0.98, -0.5, -0.47, "k")
    for v in np.arange(0.2, 0.95, 0.17):
        m.box("wood", t0, t1, u + v, u + v + 0.04, -0.49, -0.47, "k")
    paint(m, wood=(130, 58, 48))
    m.box("wood", t0 - 0.03, t1 + 0.03, u + 0.98, u + 1.06, -0.54, 0.0)
    for t in (2.0, 4.15):  # slats of the shutters
        s = max(f.street(t - 0.5), f.street(t + 0.5))
        paint(m, wood=(112, 46, 50))
        for v in np.arange(0.1, 2.25, 0.12):
            m.box("wood", t - 0.5, t + 0.5, s + v, s + v + 0.09, 0.05, 0.08, "k")


GATE352 = 3.33


def _number_352(m, f):
    """The carved balcony of 352: two rows of panels with a row of turned balusters between them, on lion brackets."""
    for t, wide in ((0.95, 0.8), (GATE352, 2.46), (5.95, 0.8)):
        jambs(m, f, t, wide, 2.48, (118, 112, 110))
    c, u = GATE352, f.street(GATE352) + 3.15
    paint(m, wood=(112, 82, 58))
    a, b, d = c - 1.62, c + 1.62, -0.68
    m.box("wood", a - 0.04, b + 0.04, u, u + 0.17, d - 0.03, 0.0)
    m.box("wood", a, b, u + 0.17, u + 0.56, d + 0.05, d + 0.09)
    for low, high in ((0.56, 0.62), (0.88, 0.94), (1.17, 1.25)):
        m.box("wood", a - 0.03, b + 0.03, u + low, u + high, d - 0.03, d + 0.1)
    m.box("wood", a, b, u + 0.94, u + 1.17, d + 0.05, d + 0.09)
    for low, high, n in ((0.21, 0.52, 6), (0.97, 1.14, 9)):
        w = (b - a - 0.1) / n
        for k in range(n):
            carving(m, a + 0.05 + (k + 0.5) * w, u + (low + high) / 2, w * 0.86, high - low, d + 0.025)
    for t in np.linspace(a + 0.15, b - 0.15, 17):
        m.turned("wood", t, d + 0.05, [(0.02, u + 0.62), (0.036, u + 0.7), (0.016, u + 0.76), (0.034, u + 0.82), (0.02, u + 0.88)], 6)
    for t in np.linspace(a + 0.06, b - 0.06, 4):
        m.box("wood", t - 0.07, t + 0.07, u + 0.17, u + 1.2, d - 0.03, d + 0.1)
        for v, reach in ((-0.12, 0.62), (-0.24, 0.42), (-0.34, 0.22)):
            m.box("wood", t - 0.08, t + 0.08, u + v, u + v + 0.13, -reach, 0.0, "k")
    for t in (a, b - 0.05):
        m.box("wood", t, t + 0.05, u + 0.17, u + 0.56, d + 0.05, 0)
        m.box("wood", t, t + 0.05, u + 0.9, u + 1.25, d + 0.05, 0)
    # four leaves with iron straps between them
    s = max(f.street(c - 1.23), f.street(c + 1.23))
    paint(m, wood=(124, 94, 68), metal=(36, 36, 38))
    for k in range(4):
        t = c - 1.23 + (k + 0.5) * 0.615
        for v in range(4):
            m.box("wood", t - 0.21, t + 0.21, s + 0.18 + v * 0.57, s + 0.62 + v * 0.57, 0.165, 0.2, "k")
    for t in (c - 0.615, c, c + 0.615):
        m.box("metal", t - 0.03, t + 0.03, s, s + 2.42, 0.15, 0.2, "k")
    for t in (c - 1.55, c + 1.55):
        m.stamp("lantern", m.lantern, t, f.street(c) + 4.75)


def _triunfo():
    red, dark = (128, 38, 38), (60, 50, 48)
    t12 = lambda pixel: (pixel - 20) / 1250 * 7.7
    upper, middle, lower = (173.459, -16.651), (161.278, -22.745), (146.720, -31.250)
    ochre, stone, boards = (232, 214, 178), (94, 82, 80), (214, 212, 206)
    slits = [("window", GATE352 + x * 0.9, 0.13, 2.63, 3.06, (60, 46, 38), {"panes": (1, 1), "from": "street"}) for x in (-1.25, -0.88, -0.52, -0.05, 0.4, 0.8, 1.2)]
    oak = (124, 94, 68)
    along = {"datum": (*CORNER338, 0), "eave": 6.1, "eaves": {"reach": 0.9, "pitch": 0.3, "boards": boards, "beams": boards, "gap": 0.9}}
    return [
        {"name": "Hatunkancha wall", "photos": ["Muro litico de calle Triunfo, Cusco.jpg"], "line": ((133.606, -39.914), (126.569, -42.959)), "eave": 6.25, "eaves": {"boards": (212, 204, 184), "beams": (62, 52, 46)}, "wall": (232, 216, 170), "joinery": red, "base": "inca", "high": 2.4, "base_tone": (124, 106, 98),
         "openings": [("grille", t12(390), 1.1, 4.4, 5.35, red, {"frame": "wood", "wide": 0.05, "tone": red, "panes": (2, 2)}), ("window", t12(885), 0.86, 3.75, 5.42, red, {"panes": (2, 4)})],
         "draw": _hatunkancha, "flat": [(4.6, 6.05, 3.62, 4.5, red, 0.5)]},
        {"name": "Triunfo 338", "photos": ["Calle Triunfo N° 338, nucleo historico.jpg", "Calle Triunfo N° 338 (detalle 01), Núcleo Histórico.jpg", "Calle Triunfo N° 338 (detalle 02), Nucleo Historico.jpg", "Calle Triunfo - Cusco.jpg"],
         "line": (middle, lower), **along, "wall": ochre, "base": "smooth", "high": 1.08, "base_tone": stone,
         "openings": [("door", 2.85, 1.15, 0.03, 2.1, (54, 38, 46), {"frame": None}), ("window", 9.97, 1.76, 0.12, 2.1, (40, 34, 34), {"from": "street", "panes": (1, 1)}), ("shop", 13.95, 1.72, 0, 2.3, (40, 34, 34), {"frame": None, "inside": 0}),
                      *(("french", t, 1.1, u0, u1, tone, {"rail": "iron", "side": 0.25, "panes": (4, 4)}) for t, u0, u1, tone in FRENCH)],
         "cuts": [arch(6.7, 0.97, 2.4, 0.36, 0.0)], "bands": [(0, 5.4, 0.9, 6.05, 0.012, "plaster", (232, 232, 230))], "draw": _number_338,
         "flat": [(5.35, 8.05, 0.2, 3.1, (98, 82, 78), 0.1), (5.85, 7.55, 0.4, 2.6, (92, 26, 30), 0.13), *((t - 0.8, t + 0.8, u0 - 0.25, u0 - 0.05, tone, 0.46) for t, u0, _, tone in FRENCH)]},
        {"name": "Triunfo 338, end wall", "photos": ["Calle Triunfo N° 338, nucleo historico.jpg", "Calle Triunfo - Cusco.jpg"], "line": (lower, (150.481, -38.414)), **along, "wall": (230, 218, 192), "base": "inca", "high": 1.5, "base_tone": (112, 94, 90), "draw": _end_wall},
        {"name": "Triunfo, house with a box balcony", "photos": ["Calle Triunfo N° 338, nucleo historico.jpg"], "line": ends(upper, middle, 7.8, 13.62), "eaves": along["eaves"], "wall": (234, 234, 232), "base": "smooth", "high": 1.05, "base_tone": (104, 92, 86),
         "openings": [*(("door", t, 1.1, 0.03, 2.3, (92, 36, 42), {"frame": None}) for t in (2.0, 4.15)), *(("window", t, 1.05, 3.85, 5.15, (150, 100, 58), {"from": "street", "panes": (2, 2)}) for t in (2.0, 4.15))],
         "draw": _box_balcony, "flat": [(1.15, 2.85, 2.85, 4.0, (120, 84, 56), 0.5)]},
        {"name": "Triunfo 352", "photos": ["Portada y Balcón en Calle Triunfo Cusco Peru 65.jpg", "Calle Triunfo N° 338, nucleo historico.jpg"], "line": ends(upper, middle, 0.8, 7.8), "eave": 5.75, "eaves": {"boards": boards, "beams": (58, 48, 42)}, "wall": (234, 232, 226), "joinery": oak, "base": "smooth", "high": 2.6, "base_tone": (118, 112, 110),
         "openings": [("gate", GATE352, 2.46, 0.05, 2.48, oak, {"frame": None}), ("door", 0.95, 0.8, 0.05, 2.48, (70, 58, 52), {"frame": None}), ("door", 5.95, 0.8, 0.05, 2.48, (70, 58, 52), {"frame": None}), *slits,
                      ("window", GATE352, 2.5, 3.38, 5.25, oak, {"panes": (8, 3), "from": "street"}), ("window", 0.9, 0.68, 4.2, 5.2, oak, {"panes": (2, 2), "from": "street"}), ("window", 5.95, 0.68, 4.2, 5.2, oak, {"panes": (2, 2), "from": "street"})],
         "draw": _number_352, "flat": [(GATE352 - 1.62, GATE352 + 1.62, 3.15, 4.3, (104, 76, 54), 0.68)]},
        # The scan has the first 4 m of this house, up to a blue window; the photograph the row of beams, the slits beside the
        # church and the masonry. The openings beyond the pier are made up in the same manner.
        {"name": "Triunfo, white house after the church", "photos": ["Calle Triunfo - Cusco.jpg"], "line": ((153.65, -17.9), (171.682, -13.106)), "eave": 7.4, "eaves": {"boards": (196, 160, 118), "beams": (176, 124, 74), "gap": 0.55}, "wall": (228, 228, 222), "joinery": (40, 62, 122), "base": "inca", "high": 2.3, "base_tone": (98, 88, 86),
         "openings": [*(("window", t, 0.6, 2.75, 4.15, (40, 62, 122), {"from": "street", "panes": (1, 2)}) for t in (1.2, 3.3)), *(("window", t, 0.95, 5.0, 6.6, (40, 62, 122), {"from": "street", "panes": (2, 3)}) for t in (3.5, 8.6, 12.2, 15.8)),
                      *(("door", t, 1.15, 0.03, 2.45, (62, 50, 46), {"frame": None}) for t in (7.0, 10.6, 14.4))],
         "bands": [(5.0, 5.55, 2.3, 7.35, 0.1, "plaster", (228, 228, 222))]},
    ]


FRONTS = [*_palace(), _opposite(), _number_451(), *_choqechaka(), *_inka(), *_triunfo()]
