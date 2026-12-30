"""Stairs, terraces and retaining walls in the streets, drawn from photographs.

Feet follow the height grid, so to them a flight of steps is a ramp. Treads therefore cut that ramp: each lies at the height
the ramp has in the middle of it. Only the square below the Colegio San Francisco de Borja gets heights of its own, because
its terraces are flat (level()).
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from arcade import linear

STONE = linear(138, 122, 111)  # average of the "smooth" picture; tints are relative to it
STEP_STONE = linear(112, 98, 90) / STONE  # the brown andesite of steps and kerbs
DARK_STONE = linear(104, 94, 90) / STONE
PALE_STONE = linear(206, 190, 164) / STONE  # copings of the pools
RUBBLE = linear(126, 110, 98) / linear(134, 120, 104)
CRAZY = np.array([1.78, 1.76, 1.25])  # yellow stone in irregular pieces behind the pools
SLABS = np.array([0.92, 0.88, 0.86])

# ---------------------------------------------------------------- Flights that follow the streets
# line: where the steps run, uphill. off: distances from it between which they lie (negative = right of it, looking uphill).
# landing: so far along the line the treads lie as the ground does. rise: height of a step. tilt: how much of the slope the
# treads keep themselves. sidewalk: only what lies beside the road.
FLIGHTS = [
    {"name": "Balcón Turístico, down to Teqsicocha", "line": [(-122.6, 140.9), (-120.3, 143.0), (-107.9, 154.9)], "off": (-3.3, 3.3), "rise": 0.28, "tilt": 0.4, "tread": "cobble"},
    {"name": "Balcón Turístico, up to Resbalosa", "line": [(-102.4, 160.2), (-94.9, 167.4)], "off": (-3.3, 3.3), "rise": 0.185, "tilt": 0.0, "tread": "cobble"},
    {"name": "Cuesta del Almirante, west", "line": [(34.5, 25.5), (41.7, 36.1), (46.9, 44.5)], "off": (0.45, 4), "rise": 0.21, "tilt": 0.0, "tread": "flags"},
    {"name": "Cuesta del Almirante, east", "line": [(33.1, 23.4), (41.7, 36.1), (46.9, 44.5)], "off": (-4, -1.25), "rise": 0.19, "landing": 7.4, "tilt": 0.0, "tread": "flags"},
    {"name": "Arco Iris, east", "line": [(-23.2, 254.4), (-31.1, 273.0)], "off": (-4.6, -1.6), "rise": 0.18, "tilt": 0.0, "tread": "flags", "sidewalk": True},
    {"name": "Arco Iris, west", "line": [(-23.2, 254.4), (-29.9, 270.2)], "off": (1.6, 4.6), "rise": 0.18, "tilt": 0.0, "tread": "flags", "sidewalk": True},
    {"name": "Arco Iris, upper part, east", "line": [(-35.5, 283.5), (-55.4, 325.0)], "off": (-3.6, -1.6), "rise": 0.18, "tilt": 0.0, "tread": "flags", "sidewalk": True},
    {"name": "Pumacurco, west", "line": [(65.3, 316.0), (54.8, 335.6)], "off": (1.9, 4.9), "rise": 0.18, "tilt": 0.0, "tread": "flags", "sidewalk": True},
    {"name": "Pumacurco, east", "line": [(65.3, 316.0), (54.8, 335.6)], "off": (-4.9, -1.9), "rise": 0.18, "tilt": 0.0, "tread": "flags", "sidewalk": True},
]
# Single steps where the ground is almost flat: the paving sinks a little before a step and stands a little proud behind it.
# parts: (length, how far its front edge and its back edge lie above the ground), uphill. slabs: strips of slabs among the
# cobbles. even: how much of the unevenness across the street the steps smooth out.
SINGLE = [
    {"name": "Huaynapata", "line": [(-9.6, 198.3), (-1.4, 202.9), (4.0, 205.7)], "off": (-3.2, 5), "slabs": [(-3.4, -1.5), (2.6, 5.2)], "tread": "cobble", "parts": [(3.0, 0.0, -0.08), (2.6, 0.08, -0.07), (3.6, 0.09, 0.0)]},
    {"name": "Purgatorio", "line": [(114.1, 98.0), (110.9, 103.8)], "off": (-2.5, 2.5), "slabs": [(-0.62, 0.62)], "tread": "cobble", "parts": [(1.6, 0.0, -0.08), (0.95, 0.03, 0.02), (3.4, 0.1, 0.0)], "drain": 1},
    {"name": "Loreto", "line": [(84.2, -112.7), (78.1, -103.5)], "off": (-4.8, 5.2), "slabs": [(-1.4, -0.6), (0.6, 1.4)], "even": 0.3, "tread": "cobble", "parts": [(3.6, 0.0, -0.1), (0.4, 0.0, 0.0), (0.4, 0.05, 0.05), (3.4, 0.1, 0.0)]},
    {"name": "Colegio San Francisco de Borja, along the front", "line": [(22.2, 78.7), (21.0, 81.5)], "off": (-11.5, 11.5), "tread": "flags", "parts": [(1.2, 0.0, -0.08), (0.45, 0.02, -0.01), (1.35, 0.09, 0.0)]},
    {"name": "Palacio Nazarenas", "line": [(169.1, 128.8), (162.5, 141.2)], "off": (-5, -1.5), "tread": "flags", "sidewalk": True, "parts": [(4.6, 0.0, -0.1), (0.42, -0.04, -0.06), (0.42, 0.01, -0.01), (0.42, 0.06, 0.04), (4.6, 0.1, 0.0)]},
]
# Rough walls: line, thickness, height above the street, coping.
WALLS = [
    {"name": "Huaynapata, parapet of the lookout", "line": [(-6.7, 196.3), (0.1, 200.2), (14.3, 207.3)], "thick": 0.45, "high": 1.0, "coping": 0.09},
    {"name": "Arco Iris, retaining wall", "line": [(-44.0, 293.7), (-59.3, 325.7)], "thick": 0.6, "high": 2.7, "coping": 0},
]


def quads(m, material, a, b, low, high, normal, colour):
    """An upright face from a to b; low and high are pairs of heights."""
    size = np.hypot(*(b - a))
    if size > 1e-3 and max(high[0] - low[0], high[1] - low[1]) > 1e-3:
        m.quad(material, [[a[0], low[0], a[1]], [b[0], low[1], b[1]], [b[0], high[1], b[1]], [a[0], high[0], a[1]]], normal, [[0, low[0]], [size, low[1]], [size, high[1]], [0, high[0]]], colour)


def surface(m, material, shape, z, colour, turn=0.0, cell=None):
    """A walkable face: z gives its heights. cell: cut into pieces of this size, so it can follow the ground."""
    c, s = np.cos(turn), np.sin(turn)
    pieces = [shape]
    if cell:
        x0, n0, x1, n1 = shape.bounds
        x, n = np.meshgrid(np.arange(x0, x1, cell), np.arange(n0, n1, cell))
        pieces = shapely.intersection(shape, shapely.box(x.ravel(), n.ravel(), x.ravel() + cell, n.ravel() + cell))
    for part in shapely.get_parts(pieces):
        if part.geom_type != "Polygon" or part.area < 1e-3:
            continue
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(part if cell else part.segmentize(0.5))):
            p = np.asarray(t.exterior.coords)[:3, :2]
            m.add(material, np.column_stack([p[:, 0], z(p), p[:, 1]]), np.tile([0, 1, 0], (3, 1)), p @ np.array([[c, -s], [s, c]]), [[0, 1, 2]], colour)


def frame_at(line, s):
    """Point on a line and the direction there (s may lie a little outside)."""
    p = np.array(line.interpolate(np.clip(s, 0, line.length)).coords[0][:2])
    a, b = (np.array(line.interpolate(np.clip(s + e, 0, line.length)).coords[0][:2]) for e in (-0.6, 0.6))
    ahead = (b - a) / np.hypot(*(b - a))
    return p, ahead


class Band:
    """The ground between two risers. share() says how far between them a point lies: 0 at the lower one, 1 at the upper."""

    def __init__(self, line, s0, s1, off):
        self.depth = s1 - s0
        (self.p, self.a), (self.q, self.b) = frame_at(line, s0), frame_at(line, s1)
        left = lambda d: np.array([-d[1], d[0]])
        corner = [self.p + left(self.a) * off[0], self.q + left(self.b) * off[0], self.q + left(self.b) * off[1], self.p + left(self.a) * off[1]]
        self.area = Polygon(corner).buffer(0)

    def share(self, p):
        d0, d1 = (p - self.p) @ self.a, (self.q - p) @ self.b
        return np.clip(d0 / np.where(np.abs(d0 + d1) < 1e-9, 1, d0 + d1), 0, 1)

    def shifted(self, p, share):
        """The point at another share of the same tread, straight up or down the climb."""
        return p + (self.a + self.b) / 2 * ((share - self.share(p)) * self.depth)[:, None]


def flight(m, area, bands, tops, height, tread, turn=0.0, nose=0.3, colour=STEP_STONE, shade=None, drain=None, slab=None):
    """Treads with a stone edge, risers, and the faces at their sides. tops: one function per band, from points to heights."""
    for k, (band, top) in enumerate(zip(bands, tops)):
        near = shapely.intersection(area, band.area)
        near = shapely.union_all([p for p in shapely.get_parts(near) if p.geom_type == "Polygon" and p.area > 0.01])
        if near.is_empty:
            continue
        near = near.segmentize(0.5)  # edge stones and risers share their corners, so no gap opens between them
        tone = colour * np.random.default_rng(k).uniform(0.88, 1.06)
        left = np.array([-band.a[1], band.a[0]])
        edge = Polygon([band.p - left * 20 - band.a, band.p + left * 20 - band.a, band.p + left * 20 + band.a * nose, band.p - left * 20 + band.a * nose])
        # The tread reaches a little under its edge stone, and cobbles under slabs, so no light shows through the joints.
        lip, rest = near.intersection(edge), near.difference(shapely.transform(edge, lambda q: q - band.a * 0.04))
        under = lambda depth: lambda p: top(p) - depth
        surface(m, "smooth", lip, top, tone, turn)
        if slab is not None:
            surface(m, "flags", rest.intersection(slab), under(0.006), shade, turn)
            rest = rest.difference(slab.buffer(-0.03))
        surface(m, tread, rest, under(0.012), shade, turn)
        if drain == k:  # bars of iron over a gutter
            for s in np.arange(0.28, 0.72, 0.055):
                w = band.a * 0.016
                cut = LineString([band.p + band.a * s * band.depth - left * 1.05, band.p + band.a * s * band.depth + left * 1.05]).buffer(0.4).intersection(near)
                if cut.is_empty:
                    continue
                a, b = band.p + band.a * s * band.depth - left * 1.0, band.p + band.a * s * band.depth + left * 1.0
                z = top(np.array([a, b])) + 0.012
                m.quad("smooth", [[*(a - w)[:1], z[0], (a - w)[1]], [(b - w)[0], z[1], (b - w)[1]], [(b + w)[0], z[1], (b + w)[1]], [(a + w)[0], z[0], (a + w)[1]]], [0, 1, 0], [[0, 0], [2, 0], [2, 0.03], [0, 0.03]], np.full(3, 0.16))
        for part in shapely.get_parts(near):
            for ring in [orient(part).exterior, *orient(part).interiors]:
                p = np.asarray(ring.segmentize(0.5).coords)[:, :2]
                share, z, ground = band.share(p), top(p), height(p[:, 0], p[:, 1])
                for i in range(len(p) - 1):
                    a, b = p[i], p[i + 1]
                    if np.hypot(*(b - a)) < 1e-3:
                        continue
                    out = np.array([b[1] - a[1], 0, a[0] - b[0]]) / np.hypot(*(b - a))
                    here, beyond = z[i:i + 2], ground[i:i + 2]
                    at_front, at_back = share[i:i + 2].max() < 0.02, share[i:i + 2].min() > 0.98
                    if not (at_front and k or at_back and k + 1 < len(bands)):  # closes the joint with the paving around it
                        for way in (out, -out):
                            quads(m, "smooth", a, b, np.minimum(here, beyond) - 0.14, np.minimum(here, beyond) - 0.01, way, tone * 0.86)
                    if at_back:
                        if k + 1 == len(bands):  # up to the paving that goes on above
                            quads(m, "smooth", a, b, z[i:i + 2] - 0.02, ground[i:i + 2], -out, tone * 0.86)
                    elif at_front:
                        low = tops[k - 1](p[i:i + 2]) if k else ground[i:i + 2]
                        quads(m, "smooth", a, b, np.minimum(low, z[i:i + 2]) - 0.03, z[i:i + 2], out, tone * 0.86)
                    else:
                        quads(m, "smooth", a, b, np.minimum(ground[i:i + 2], z[i:i + 2]) - 0.14, z[i:i + 2], out, tone * 0.9)
                        if (ground[i:i + 2] > z[i:i + 2] + 0.005).any():  # the paving beside it lies higher
                            quads(m, "smooth", a, b, z[i:i + 2] - 0.02, np.maximum(ground[i:i + 2], z[i:i + 2]), -out, tone * 0.9)


def marks(line, height, rise, off):
    """Where the risers stand: one for every equal share of the climb."""
    s = np.linspace(0, line.length, 200)
    middle = np.mean(np.clip(off, -2.5, 2.5))
    p = np.array([(q := frame_at(line, v))[0] + np.array([-q[1][1], q[1][0]]) * middle for v in s])
    z = np.maximum.accumulate(height(p[:, 0], p[:, 1]) + s * 1e-6)
    count = max(int(round((z[-1] - z[0]) / rise)), 1)
    return np.interp(np.linspace(z[0], z[-1], count + 1), z, s)


def evened(line, height, off, part):
    """Heights with less of the unevenness across the street; at both ends of the line they join the ground as it is."""
    at_line = np.linspace(0, line.length, 25)
    across = np.linspace(*np.clip(off, -4, 4), 9)
    rows = [(q := frame_at(line, v))[0] + np.outer(across, [-q[1][1], q[1][0]]) for v in at_line]
    mean = np.array([height(p[:, 0], p[:, 1]).mean() for p in rows])

    def heights(x, n):
        z, s = height(x, n), shapely.line_locate_point(line, shapely.points(x, n))
        return z + part * np.clip(np.minimum(s, line.length - s), 0, 1) * (np.interp(s, at_line, mean) - z)
    return heights


def planned(height, open_space):
    """Every flight in the streets: [(spec, area, bands, tops)]. Sidewalks are cut to shape later, when the road is known."""
    out = []
    for f in FLIGHTS + SINGLE:
        line = LineString(f["line"])
        if "parts" in f:
            s = np.concatenate([[0], np.cumsum([q[0] for q in f["parts"]])])
        else:
            s = marks(line, height, f["rise"], f["off"])
        bands = [Band(line, a, b, f["off"]) for a, b in zip(s, s[1:])]
        ground, tops = evened(line, height, f["off"], f["even"]) if "even" in f else height, []
        for k, band in enumerate(bands):
            if "parts" in f:
                _, a, b = f["parts"][k]
                tops.append(lambda p, band=band, a=a, b=b, ground=ground: ground(p[:, 0], p[:, 1]) + a + (b - a) * band.share(p))
            else:
                def top(p, band=band, tilt=f["tilt"] if s[k] >= f.get("landing", 0) else 1):
                    middle = band.shifted(p, 0.5)
                    z = height(middle[:, 0], middle[:, 1])
                    return z + tilt * (height(p[:, 0], p[:, 1]) - z)
                tops.append(top)
        area = shapely.union_all([b.area for b in bands]).buffer(0.001)
        reach = shapely.union_all([part for part in shapely.get_parts(area.intersection(open_space.buffer(0.25))) if part.distance(line) < 5])
        if "slabs" in f:
            f = {**f, "slab": shapely.union_all([Band(line, a, b, side).area for side in f["slabs"] for a, b in zip(s, s[1:])]).buffer(0.001)}
        out.append((f, reach, bands, tops))
    return out


def wall(m, line, thick, low, high, material, colour, coping=0.0, cap=None, piece=1.5, grain=1.0):
    """A thick wall along a line; low and high give heights from points. Returns its outline."""
    p = np.asarray(line.segmentize(piece).coords)[:, :2]
    ahead = np.gradient(p, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    side = np.column_stack([-ahead[:, 1], ahead[:, 0]])
    u0, u1 = np.broadcast_to(low(p), len(p)), np.broadcast_to(high(p), len(p))
    cap = colour if cap is None else cap
    run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])  # grain: larger for smaller stones

    def strip(name, a, b, ua, ub, normal, v0, v1, tone):
        for k in range(len(p) - 1):
            m.quad(name, [[*a[k][:1], ua[k], a[k][1]], [a[k + 1][0], ua[k + 1], a[k + 1][1]], [b[k + 1][0], ub[k + 1], b[k + 1][1]], [b[k][0], ub[k], b[k][1]]], normal[k], np.array([[run[k], v0[k]], [run[k + 1], v0[k + 1]], [run[k + 1], v1[k + 1]], [run[k], v1[k]]]) * grain, tone)

    up = np.tile([0.0, 1.0, 0.0], (len(p), 1))
    flat = lambda n: np.column_stack([n[:, 0], np.zeros(len(n)), n[:, 1]])
    for sign in (1, -1):
        face = p + side * sign * thick / 2
        strip(material, face, face, u0, u1 - coping, flat(side * sign), u0, u1 - coping, colour)
        if coping:
            lip = p + side * sign * (thick / 2 + 0.04)
            strip("smooth", lip, lip, u1 - coping, u1, flat(side * sign), u1 - coping, u1, cap)
    half = thick / 2 + (0.04 if coping else 0)
    strip("smooth" if coping else material, p - side * half, p + side * half, u1, u1, up, np.zeros(len(p)), np.full(len(p), 2 * half), cap)
    for k, sign in ((0, -1), (-1, 1)):
        a, b = p[k] - side[k] * half, p[k] + side[k] * half
        quads(m, material, a, b, (u0[k], u0[k]), (u1[k], u1[k]), np.array([ahead[k][0], 0, ahead[k][1]]) * sign, colour)
    return LineString(p).buffer(thick / 2, cap_style="flat")


# ---------------------------------------------------------------- The square below the Colegio San Francisco de Borja
# Its own frame: S runs down the row of three pools, T across it towards Calle Ataúd. The cameras of two photographs, solved
# against the mapped pools and house corners, give terraces 1.2 m apart; nine risers in each flight are counted.
DOWN, ACROSS = np.array([0.7302, -0.6832]), np.array([0.6832, 0.7302])
LOW, MIDDLE, HIGH = 10.85, 12.0, 13.2
UPPER, LOWER = (-27.4, -23.4), (-19.9, -15.9)  # top and foot of the two flights at each end of the retaining walls
RISERS = 9
POOLS = {"upper": (-28.3, -23.8, 67.35, 74.75, HIGH), "middle": (-22.95, -16.5, 67.4, 74.65, MIDDLE), "lower": (-15.65, -11.2, 67.5, 74.4, LOW)}
EAST = {"upper": (76.3, 79.9), "lower": (76.3, 78.4)}  # the flights towards Calle Ataúd, in T
TOP, BOTTOM = -31.5, -8.0  # between these the square is drawn here
PARAPET = (-36.5, -11.5)  # it ends below the stairs; further down the paving runs on to the houses
RIM = 0.4  # rim of a pool above its terrace
HOUSES = LineString([(12.8, 70.1), (46.2, 45.9)])  # wall on the south-west side
SCHOOL = LineString([(2.4, 75.5), (32.8, 88.6)])
SCHOOL_WALK = LineString([(0.9, 73.4), (35.6, 87.0)])
ATAUD = LineString([(26.4, 104.8), (35.6, 87.0), (51.2, 62.7), (51.1, 51.5)])


def at(s, t):
    """Place on the map from a place in the square's frame."""
    return np.asarray(s, float)[..., None] * DOWN + np.asarray(t, float)[..., None] * ACROSS


def houses(s):
    return 59.8 + (np.asarray(s, float) + 38.5) * 0.1333  # T of the wall on the south-west side


def west(s):
    """Inner face of the parapet beside the stairs: as far from the houses as their own ground reaches."""
    return houses(s) + np.interp(s, [-22, -17], [3.2, 2.35])


def edge(s):
    return 87.8 - (np.asarray(s, float) + 33.4) * 0.2536 - 3.6  # where the pavement of Calle Ataúd begins


def terrace(s):
    """Level of the square at S; a ramp where the flights are."""
    return np.interp(s, [*UPPER, *LOWER], [HIGH, MIDDLE, MIDDLE, LOW])


def zone(s0, s1, t0, t1):
    """A piece of the square. The sides may be functions of S."""
    s = np.array([s0, *(q for q in (-22, -17) if s0 < q < s1), s1])
    side = lambda t: t(s) if callable(t) else np.full(len(s), float(t))
    return Polygon(np.concatenate([at(s, side(t0)), at(s, side(t1))[::-1]]))


STEPS_WIDE = 0.8
beside = lambda s: edge(s) - STEPS_WIDE
LEDGES = [zone(*UPPER, 74.75, EAST["upper"][0]), zone(*LOWER, 74.65, EAST["lower"][0])]  # tops of the retaining walls, with a bench each
PLANTERS = [zone(*UPPER, EAST["upper"][1] + 0.3, edge), zone(*LOWER, EAST["lower"][1] + 0.3, edge)]
STEPS_SIDE = [(TOP, UPPER[0], HIGH, 2), (UPPER[1], LOWER[0], MIDDLE, 2), (-10.4, BOTTOM, LOW, 3)]  # short flights to the pavement of Calle Ataúd
STAIRS = [zone(*UPPER, west, 66.7), zone(*UPPER, *EAST["upper"]), zone(*LOWER, west, 67.1), zone(*LOWER, *EAST["lower"])]
SQUARE = zone(TOP, BOTTOM, west, edge)


def blocks():
    """What nobody can walk through: pools with their borders, ledges, planters, walls."""
    out = [zone(UPPER[1] - 5.0, UPPER[1] + 0.45, 66.75, 74.8), zone(-23.0, LOWER[1] + 0.3, 67.15, 74.7), zone(LOWER[1], -10.3, 66.6, 74.5)]
    out += LEDGES + PLANTERS
    for s, side in ((UPPER, "upper"), (LOWER, "lower")):
        out += [zone(*s, EAST[side][0] - 0.25, EAST[side][0]), zone(*s, EAST[side][1], EAST[side][1] + 0.3)]
    return [*out, zone(LOWER[1], -10.6, lambda s: edge(s) - 0.3, edge), zone(*PARAPET, lambda s: west(s) - 0.25, west)]


def free(place):
    """Whether furniture mapped at this place can stay: not in a flight of the square, nor on its walls and pools."""
    return shapely.union_all(blocks() + STAIRS + [zone(a, b, beside, edge) for a, b, *_ in STEPS_SIDE]).distance(Point(place[:2])) > 0.6


def level(grid, half, step):
    """Terraces for the square: heights between which feet find flat ground and ramps under the flights. Changes the grid in
    place, but nothing within 2 m of a wall, of Calle Ataúd or of the walk along the Colegio."""
    axis = np.arange(grid.shape[0]) * step - half
    x, n = np.meshgrid(axis, axis)
    s, t = x * DOWN[0] + n * DOWN[1], x * ACROSS[0] + n * ACROSS[1]
    away = lambda line: shapely.distance(line, shapely.points(x, n))
    free = (t > houses(s) + 2) & (s < -4.5) & (s > -33.5) & (t < edge(s) + 2)
    for line in (HOUSES, SCHOOL, SCHOOL_WALK, ATAUD):
        free &= away(line) >= 2
    number = np.full(grid.shape, -1)
    number[free] = np.arange(free.sum())
    natural = grid.copy()

    def corners(p):
        """The three grid points under each place, with their shares; same triangles as heightAt."""
        fx, fn = (p[:, 0] + half) / step, (p[:, 1] + half) / step
        i, j = fx.astype(int), fn.astype(int)
        u, v = fx - i, fn - j
        low = u + v <= 1
        return [(np.where(low, j, j + 1), np.where(low, i, i + 1), np.where(low, 1 - u - v, u + v - 1)), (np.where(low, j, j + 1), np.where(low, i + 1, i), np.where(low, u, 1 - u)), (np.where(low, j + 1, j), np.where(low, i, i + 1), np.where(low, v, 1 - v))]

    read = lambda values, p: sum(values[j, i] * w for j, i, w in corners(p))
    a, b = (q.ravel() for q in np.meshgrid(np.arange(-33, -5, 0.3), np.arange(62, 85.5, 0.3)))
    p = at(a, b)
    solid = shapely.union_all(blocks()).buffer(0.25)
    use = ~shapely.contains_xy(solid, p[:, 0], p[:, 1]) & (b > west(a) + 0.25) & (b < edge(a) + 1.4)
    a, b, p = a[use], b[use], p[use]
    ground, want = read(natural, p), terrace(a)
    side = read(natural, at(a, edge(a)))  # the pavement of Calle Ataúd keeps its height; short flights lead to it
    want = np.where(b > edge(a), ground, np.where(b > beside(a), want + (side - want) * (b - beside(a)) / STEPS_WIDE, want))
    want = np.where(a < TOP, ground + (want - ground) * np.clip((a + 33) / 1.5, 0, 1), want)
    want = np.where(a > BOTTOM, ground + (want - ground) * np.clip((-5 - a) / 3, 0, 1), want)
    matrix, rest = np.zeros((len(p), free.sum())), want.copy()
    for j, i, w in corners(p):
        k, inner = number[j, i], free[j, i]
        matrix[np.flatnonzero(inner), k[inner]] += w[inner]
        rest -= np.where(inner, 0, w * natural[j, i])
    weight = np.where(shapely.contains_xy(shapely.union_all(STAIRS), p[:, 0], p[:, 1]), 2.0, 1.0)
    for _ in range(12):  # again and again with more weight on what fits worst
        full = np.concatenate([matrix * weight[:, None], np.eye(free.sum()) * 0.05])
        z = np.linalg.lstsq(full, np.concatenate([rest * weight, natural[free] * 0.05]), rcond=None)[0]
        weight *= np.sqrt(1 + np.abs(matrix @ z - rest) / 0.08)
        weight /= weight.mean()
    grid[free] = np.round(z, 3)
    miss = np.abs(matrix @ z - rest)
    print(f"square below the Colegio: feet {np.median(miss):.2f} m from the terraces, 90% under {np.percentile(miss, 90):.2f} m, worst {miss.max():.2f} m")


def soft(gap, most=0.2):
    """Paving follows small unevenness of the grid, so feet stay on it, but not the ramps the grid has under a wall."""
    return gap * np.exp(-((gap / most) ** 2))


def standing(x, n, z):
    """Heights for what stands on ledges and in planters, where the grid only has a ramp."""
    p = shapely.points(np.asarray(x, float), np.asarray(n, float))
    for shape, top in zip(LEDGES + PLANTERS, (HIGH, MIDDLE, HIGH + 0.02, MIDDLE + 0.22)):
        z = np.where(shapely.contains(shape, p), top, z)
    return z


def facing(s, t, towards):
    """Place and turn of a bench that looks along a direction of the square's frame."""
    look = np.asarray(towards, float) @ np.array([DOWN, ACROSS])
    return (*at(s, t), float(np.arctan2(look[1], look[0]) + np.pi / 2), 1.0)


BENCHES = [facing(-25.0, 75.5, (1, 0)), facing(-17.4, 75.45, (1, 0)), facing(-29.6, 76.5, (1, 0))]
TREES = [(*at(-25.6, 81.2), 1.0, 0.55), (*at(-17.6, 79.6), 2.5, 0.55)]


def square(m, basin, height, pools):
    """Floors, flights, walls, planters and pools of the square. Returns wall outlines."""
    turn = float(np.arctan2(DOWN[1], DOWN[0]))
    solid = shapely.union_all([*(zone(*p[:4]) for p in POOLS.values()), *STAIRS, *PLANTERS, zone(UPPER[0] - 0.9, UPPER[1], 66.6, 67.5), zone(LOWER[0], LOWER[1], 67.0, 67.5), *(zone(a, b, beside, edge) for a, b, *_ in STEPS_SIDE)])
    grid, flights = lambda p: height(p[:, 0], p[:, 1]), shapely.union_all(STAIRS)
    for s0, s1, floor in ((TOP, UPPER[1], HIGH), (UPPER[1], LOWER[1], MIDDLE), (LOWER[1], BOTTOM, LOW)):
        shape = zone(s0, s1, west, edge).difference(solid)
        def paved(p, floor=floor):
            s, t = p @ DOWN, p @ ACROSS
            ends = np.minimum(s - TOP, BOTTOM - s)  # at both ends it joins the street, and beside the houses past the parapet
            inside = np.clip(np.minimum(ends, np.where(s > PARAPET[1], t - west(s), 9)) / 0.8, 0, 1)
            calm = np.clip(shapely.distance(flights, shapely.points(p)) / 0.6, 0, 1)  # level where a flight begins
            return grid(p) + inside * (floor + calm * soft(grid(p) - floor) - grid(p))
        surface(m, "flags", shape, paved, SLABS, turn, 0.9)
    # A strip under the joint with the paving of the street, so no light shows through.
    joint = SQUARE.exterior.buffer(0.08).difference(shapely.union_all([solid, *blocks()]))
    surface(m, "flags", joint, lambda p: grid(p) - 0.02, SLABS, turn, 0.9)
    # The four big flights.
    for shape, (top, foot), low, high in ((STAIRS[0], UPPER, MIDDLE, HIGH), (STAIRS[1], UPPER, MIDDLE, HIGH), (STAIRS[2], LOWER, LOW, MIDDLE), (STAIRS[3], LOWER, LOW, MIDDLE)):
        line = LineString(at([foot, top], [70.0, 70.0]))
        s = np.linspace(0, foot - top, RISERS)
        bands = [Band(line, a, b, (-12, 12)) for a, b in zip(s, s[1:])]
        rise = (high - low) / RISERS
        tops = [lambda p, z=low + rise * (k + 1): np.full(len(p), z) for k in range(len(bands))]
        flight(m, shape, bands, tops, lambda x, n, low=low: np.full(len(x), low), "flags", turn, shade=SLABS)
        a, b = shape.intersection(LineString(at([top + 0.001] * 2, [60, 85]))).coords  # the last riser, up to the terrace
        quads(m, "smooth", np.array(a), np.array(b), (high - rise - 0.02,) * 2, (high,) * 2, np.array([DOWN[0], 0, DOWN[1]]), STEP_STONE * 0.86)
    # Short flights between the terraces and the pavement of Calle Ataúd, which climbs past them.
    for s0, s1, floor, count in STEPS_SIDE:
        shape = zone(s0, s1, beside, edge)
        def ramp(x, n, floor=floor):
            s = x * DOWN[0] + n * DOWN[1]
            t = x * ACROSS[0] + n * ACROSS[1]
            q = at(s, edge(s))
            return floor + (height(q[:, 0], q[:, 1]) - floor) * np.clip((t - beside(s)) / STEPS_WIDE, 0, 1)
        across = LineString(shape.exterior.coords[:2])
        out = np.array(across.coords)[1] - np.array(across.coords)[0]
        out = np.array([-out[1], out[0]]) / np.hypot(*out)
        start = np.array(across.centroid.coords[0])
        line = LineString([start, start + out * STEPS_WIDE * 0.97])
        s = np.linspace(0, line.length, count)
        bands = [Band(line, a, b, (-6, 6)) for a, b in zip(s, s[1:])]
        tops = [lambda p, f=(k + 1) / count, floor=floor: floor + (ramp(at(p @ DOWN, 0 * p[:, 0] + edge(p @ DOWN))[:, 0], at(p @ DOWN, edge(p @ DOWN))[:, 1]) - floor) * f for k in range(len(bands))]
        flight(m, shape, bands, tops, ramp, "smooth", turn, nose=2.0)
    walls = []
    side = lambda p: height(*at(p @ DOWN, edge(p @ DOWN) + 0.1).T)
    along = lambda s0, s1, t: LineString([at(s, t(s) if callable(t) else t) for s in (s0, *(q for q in (-22, -17) if s0 < q < s1 and t is not None and callable(t)), s1)])
    # Retaining walls: dark stone beside the pools, with a ledge for a bench on top.
    for (_, foot), name, low, high in ((UPPER, "upper", MIDDLE, HIGH), (LOWER, "lower", LOW, MIDDLE)):
        t0, t1 = POOLS["upper" if name == "upper" else "middle"][3], EAST[name][0]
        walls.append(wall(m, LineString(at([foot - 0.125] * 2, [t0, t1])), 0.25, lambda p, u=low: u - 0.2, lambda p, u=high: u + 0.03, "poly", DARK_STONE, 0.12, DARK_STONE, grain=1.5))
    # Low walls beside the flights, falling with them; planters behind the outer ones.
    for (top, foot), name, low, high, tree_box in ((UPPER, "upper", MIDDLE, HIGH, 0), (LOWER, "lower", LOW, MIDDLE, 1)):
        rail = lambda p, a=top, b=foot, low=low, high=high: np.interp(p @ DOWN, [a, b], [high, low])
        t0, t1 = EAST[name]
        walls.append(wall(m, along(top, foot, t0 - 0.125), 0.25, lambda p, u=low: u - 0.2, lambda p, u=high: u + 0.03, "poly", DARK_STONE, 0.12, DARK_STONE, grain=1.5))
        walls.append(wall(m, along(top, foot, t1 + 0.15), 0.3, lambda p, u=low: u - 0.2, lambda p, r=rail: r(p) + 0.3, "smooth", STEP_STONE, 0.1, STEP_STONE * 1.1))
        box = PLANTERS[tree_box]
        brim = high + 0.3 if name == "lower" else high + 0.1
        ring = LineString(box.buffer(-0.12, join_style="mitre").exterior.coords)
        wall(m, ring, 0.24, lambda p, u=low: u - 0.3, lambda p, u=brim: u, "poly", DARK_STONE, 0.1, STEP_STONE, grain=1.5)
        surface(m, "soil", box.buffer(-0.2), lambda p, u=brim: np.full(len(p), u - 0.08), None)
        walls.append(box)
    # The pavement of Calle Ataúd stands above the lowest terrace.
    walls.append(wall(m, along(LOWER[1], -10.4, lambda s: edge(s) - 0.15), 0.3, lambda p: LOW - 0.3, lambda p: side(p) + 0.1, "poly", DARK_STONE, 0.1, STEP_STONE, grain=1.5))
    # Parapet beside the western stairs, with a sloping coping.
    walls.append(wall(m, along(*PARAPET, lambda s: west(s) - 0.125), 0.25, lambda p: np.minimum(terrace(p @ DOWN), grid(p)) - 0.4, lambda p: np.maximum(terrace(p @ DOWN), grid(p)) + 0.75, "rubble", RUBBLE * 0.9, 0.1, STEP_STONE, 1.0))
    # Pools. The two upper ones end in high walls of yellow stone, over which the pool below begins.
    for name, (s0, s1, t0, t1, floor) in POOLS.items():
        shape = pools[name]
        flat = lambda x, n, u=floor: np.full(np.shape(x), u)
        basin(m, shape, flat, RIM, 0.42, 0.2, 0.14, False, (0.62, 0.54, 0.5), (1.35, 1.27, 1.14), linear(196, 168, 104) / linear(130, 118, 105), (0.5, 0.98, 1.0))
    for (a, b), (t0, t1), low, high in (((-23.8, -22.55), (67.35, 74.75), MIDDLE, HIGH), ((-16.5, -15.25), (67.4, 74.6), LOW, MIDDLE)):
        middle = LineString(at([(a + b) / 2] * 2, [t0, t1]))
        walls.append(wall(m, middle, b - a - 0.08, lambda p, u=low: u - 0.2, lambda p, u=high: u + RIM - 0.06, "poly", CRAZY, 0.13, PALE_STONE, grain=1.7))
        for t in (t0 + 0.16, t1 - 0.16):
            wall(m, LineString(at([a + 0.1, b + 0.05], [t, t])), 0.36, lambda p, u=low: u - 0.2, lambda p, u=high: u + RIM + 0.03, "smooth", PALE_STONE)
    for (s0, s1), t, low, high in (((-28.3, -23.4), 67.27, MIDDLE, HIGH), ((-22.9, -15.9), 67.23, LOW, MIDDLE)):  # their sides beside the stairs
        wall(m, along(s0, s1, t), 0.3 if low == LOW else 0.14, lambda p, u=low: u - 0.2, lambda p, u=high: u + RIM - 0.15, "smooth", STEP_STONE)
    # Borders of river stones between a stone edge and the pool.
    for s0, s1, t0, t1, u, line in ((UPPER[0] - 0.9, UPPER[1], 66.75, 67.4, HIGH, None), (LOWER[1] + 0.05, -10.3, 66.65, 67.5, LOW, None), (-11.2, -10.3, 67.5, 74.5, LOW, None)):
        shape = zone(s0, s1, t0, t1)
        ground = lambda p, u=u, s0=s0: np.maximum(terrace(p @ DOWN), LOW) + 0.2 if u == HIGH else np.full(len(p), u + 0.2)
        surface(m, "cobble", shape, ground, None, turn, 0.8)
        if u == HIGH:  # its lower end, at the foot of the stairs
            quads(m, "smooth", at(s1, t0 - 0.08), at(s1, t1), (MIDDLE - 0.05,) * 2, (MIDDLE + 0.24,) * 2, np.array([DOWN[0], 0, DOWN[1]]), STEP_STONE)
    for pts, u in (([(LOWER[1] + 0.05, 66.65), (-10.3, 66.65), (-10.3, 74.5), (-11.2, 74.5)], LOW),):
        wall(m, LineString([at(*q) for q in pts]), 0.2, lambda p, u=u: u - 0.1, lambda p, u=u: u + 0.24, "smooth", STEP_STONE)
    wall(m, along(UPPER[0] - 0.9, UPPER[1], 66.75), 0.16, lambda p: terrace(p @ DOWN) - 0.3, lambda p: terrace(p @ DOWN) + 0.24, "smooth", STEP_STONE)
    return walls + blocks()


def rough_walls(m, height):
    """Walls of field stones: the lookout and the hillside. Returns their outlines."""
    grid = lambda p: height(p[:, 0], p[:, 1])
    return [wall(m, LineString(w["line"]), w["thick"], lambda p: grid(p) - 0.6, lambda p, w=w: grid(p) + w["high"], "rubble", RUBBLE, w["coping"], STEP_STONE) for w in WALLS]
