"""Fronts of the three small churches near the edge of the walk, measured from photographs.

Outlines come from OpenStreetMap. The heights and positions in Santa Teresa and San Antonio Abad were worked out from
two to four photographs of each front together (the mapped width gives the scale), so they should be good to about
20 cm; those of San Cristóbal come from one distant photograph and are rougher.
u is metres above the church floor, t runs along the front and d behind it, as in arcade.py.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from arcade import WOOD, arch, door, linear
from church import STONE, WHITE, Stone, graft
from city import EAVE, PITCH, PLASTER, STONES
from fronts import loreto
from ground import Local

FACE = -0.1  # the drawn fronts replace the mapped wall and stand this far before it
AVERAGE = {**STONES, "pink": STONE, "pinksmooth": STONE, "metal": WHITE, "wood": WOOD, "plaster": PLASTER, "paving": linear(98, 94, 90)}
LAP = 0.04  # and reach this far past the side walls, whose ends would show otherwise
# building: (function, a point the front faces, where its floor meets the street as t and metres in front, step up from there)
FRONTS = {
    584936271: ("san_antonio", (157, 124), (6.8, 1.2), 0.18),
    446991884: ("santa_teresa", (-270, 50), (7.2, 7.2), 0.85),
    76344171: ("san_cristobal", (-110, 325), (15.6, 1.2), 0.0),
}
# Santa Teresa's railed forecourt, for the list of places nobody can walk into.
FORECOURT = Polygon([(-298.0, 77.7), (-294.0, 72.2), (-282.1, 80.7), (-286.3, 86.1)])


class Church(Stone):
    def __init__(self, **tones):
        super().__init__()
        self.fine = {"smooth": 1.7, "pink": 1.35}  # smaller blocks than in the plaza's portals
        self.tone(**tones)

    def tone(self, **tones):
        """Set colours as they look on screen, 0-255."""
        for material, rgb in tones.items():
            self.tint[material] = linear(*rgb) / AVERAGE[material]

    def add(self, material, v, n, uv, faces, colour=None):
        super().add(material, v, n, np.asarray(uv, float) * self.fine.get(material, 1), faces, colour)

    def band(self, line, thick, d, out, back=0.5, material="pinksmooth", soot=0.7):
        """A stepped moulding whose top edge follows a line of (t, u), blackened by rain, most of all above."""
        line, before = np.array(line, float), self.tint.get(material)
        for k, reach in enumerate((0.2, 0.45, 0.65, 1.0)):
            low, high = line - [0, thick * (1 - k / 4)], line - [0, thick * (1 - (k + 1) / 4)]
            self.tint[material] = before * soot * (0.55 if k == 3 else 1)
            self.slab(material, Polygon([*low, *high[::-1]]).buffer(0), d - out * reach, d + back)
        self.tint[material] = before

    def cobbles(self, shape, d, size, tones, seed, out=0.06, rough=0.26, blunt=0.62):
        """Rounded field stones in rough courses, standing proud of the mortar; they fill a shape in (t, u).

        rough: how unevenly the corners are knocked off; blunt: 1 gives eight-sided stones, less gives squarer ones.
        Above 5 m, where nobody comes near, six sides do.
        """
        random = np.random.default_rng(seed)
        t0, u0, t1, u1 = shape.bounds
        inside = shape.buffer(-0.015)
        shapely.prepare(inside)
        corners = {}
        for sides in (6, 8):
            angle = (np.arange(sides) + 0.5) * 2 * np.pi / sides
            corners[sides] = np.column_stack([np.cos(angle), np.sin(angle)])
            corners[sides] = np.sign(corners[sides]) * np.abs(corners[sides]) ** blunt
        u, tones, before = u0, np.array(tones, float), self.tint.get("pinksmooth")
        while u < u1:
            high, corner = size * random.uniform(0.75, 1.15), corners[8 if u < 5 else 6]
            t = t0 - random.uniform(0, size)
            while t < t1:
                wide = high * random.uniform(0.85, 1.75)
                middle = np.array([t + wide / 2, u + high / 2 + 0.22 * size * np.sin(t * 1.7 + u * 0.9) + random.uniform(-0.05, 0.05) * size])
                t += wide
                stone = Polygon(middle + corner * [wide / 2, high / 2] * random.uniform(1.08 - rough, 1.08, (len(corner), 1)))
                if not inside.contains(stone):
                    whole, stone = stone.area, stone.intersection(inside)
                    if stone.geom_type != "Polygon" or stone.area < 0.3 * whole:
                        continue
                    stone = stone.convex_hull if stone.convex_hull.area < stone.area * 1.02 else stone.simplify(0.02)
                ring = np.asarray(shapely.geometry.polygon.orient(stone).exterior.coords)[:-1]
                count, centre = len(ring), ring.mean(0)
                away = (ring - centre) / np.hypot(*(ring - centre).T)[:, None]
                proud, k = out * random.uniform(0.5, 1.1), np.arange(count)
                v = np.vstack([np.c_[ring, np.full(count, d)], np.c_[centre + (ring - centre) * 0.66, np.full(count, d - proud)]])
                n = np.vstack([np.c_[away * 0.85, np.full(count, -0.55)], np.c_[away * 0.3, np.full(count, -0.95)]])
                after = (k + 1) % count
                faces = np.concatenate([np.c_[k, after, after + count], np.c_[k, after + count, k + count], np.c_[np.full(count - 2, count), k[1:-1] + count, k[2:] + count]])
                self.tone(pinksmooth=tones[int(random.integers(len(tones)))] * random.uniform(0.9, 1.08))
                self.add("pinksmooth", v, n, v[:, :2] + random.uniform(0, 3, 2), faces)
            u += high
        self.tint["pinksmooth"] = before

    def pier(self, t, d, half, u0, u1, tones, seed):
        """A square post built of blocks of different stones."""
        random, before = np.random.default_rng(seed), self.tint.get("smooth")
        count = max(1, round((u1 - u0) / 0.34))
        for k in range(count):
            a, b, cut = u0 + (u1 - u0) * k / count, u0 + (u1 - u0) * (k + 1) / count, t + half * random.uniform(0.15, 0.4) * (-1) ** k
            for x0, x1 in ((t - half, cut - 0.005), (cut + 0.005, t + half)):
                self.tone(smooth=np.array(tones[int(random.integers(len(tones)))]) * random.uniform(0.92, 1.08))
                self.box("smooth", x0, x1, a + 0.005, b - 0.005, d - half, d + half, "bu")
        self.tone(smooth=(96, 86, 80))
        self.box("smooth", t - half + 0.015, t + half - 0.015, u0, u1, d - half + 0.015, d + half - 0.015, "bu")
        self.tint["smooth"] = before

    def splay(self, material, outer, inner, d0, d1):
        """The slanting sides of a recess between two outlines with equally many corners."""
        outer, inner = (np.asarray(p.exterior.coords)[:-1] for p in (outer, inner))
        middle = inner.mean(0)
        for a, b, c, e in zip(outer, np.roll(outer, -1, 0), np.roll(inner, -1, 0), inner):
            v = np.array([[*a, d0], [*b, d0], [*c, d1], [*e, d1]])
            n = np.cross(v[1] - v[0], v[3] - v[0])
            n *= np.sign(n @ [*(middle - (a + b) / 2), 0]) / (np.linalg.norm(n) + 1e-9)
            size = np.hypot(*(b - a))
            self.quad(material, v, n, [[0, 0], [size, 0], [size, d1 - d0], [0, d1 - d0]])

    def ball(self, t, d, u, r, material="pinksmooth"):
        a = np.linspace(-np.pi / 2, np.pi / 2, 8)
        self.turned(material, t, d, np.column_stack([r * np.cos(a) + 0.002, u + r + r * np.sin(a)]), 12)

    def post(self, t, d, u, size=1.0, tall=1.0, material="pinksmooth"):
        """A small block with a tapered shaft and a ball, as on every corner of the belfries."""
        s, h = size, size * tall
        self.box(material, t - 0.2 * s, t + 0.2 * s, u, u + 0.28 * h, d - 0.2 * s, d + 0.2 * s, "b")
        self.box(material, t - 0.25 * s, t + 0.25 * s, u + 0.28 * h, u + 0.28 * h + 0.08 * s, d - 0.25 * s, d + 0.25 * s)
        neck = u + 0.7 * h
        self.turned(material, t, d, [(0.17 * s, u + 0.28 * h + 0.08 * s), (0.11 * s, neck - 0.02 * s), (0.16 * s, neck), (0.02 * s, neck + 0.06 * s)], 4)
        self.ball(t, d, neck + 0.02 * s, 0.12 * s, material)

    def studs(self, shape, d, across, up, r, material="metal"):
        """Rows of round-headed nails on a door."""
        a = np.linspace(0, 2 * np.pi, 7)[:-1]
        ring = np.column_stack([np.cos(a), np.sin(a)])
        inside = shape.buffer(-r * 1.4)
        k = np.arange(6)
        for t in across:
            for u in up:
                if inside.covers(Point(t, u)):
                    v = np.vstack([np.c_[ring * r + [t, u], np.full(6, d)], [t, u, d - r * 0.8]])
                    n = np.vstack([np.c_[ring * 0.8, np.full(6, -0.6)], [0, 0, -1]])
                    self.add(material, v, n, v[:, :2], np.c_[k, (k + 1) % 6, np.full(6, 6)])

    def quoins(self, t, side, u0, u1, d, tones, seed, high=0.43):
        """Long and short dressed stones up a corner."""
        random, before = np.random.default_rng(seed), self.tint.get("pinksmooth")
        for k, u in enumerate(np.arange(u0, u1 - high / 2, high)):
            wide = (0.42, 0.72)[k % 2] * random.uniform(0.85, 1.2)
            self.tone(pinksmooth=np.array(tones[int(random.integers(len(tones)))]) * random.uniform(0.92, 1.06))
            self.box("pinksmooth", *sorted((t - side * (LAP + 0.03), t + side * wide)), u + 0.012, min(u + high - 0.012, u1), d - 0.07, d + 0.5, "k")
        self.tint["pinksmooth"] = before

    def bell(self, t, d, u, r):
        """Hung from u."""
        before = self.tint.get("metal")
        self.tone(metal=(78, 74, 64))
        self.turned("metal", t, d, [(r, u - 2.2 * r), (r * 0.97, u - 2.1 * r), (r * 0.72, u - 1.6 * r), (r * 0.58, u - 0.8 * r), (r * 0.42, u - 0.4 * r), (0.02, u - 0.3 * r)], 14)
        self.box("metal", t - r * 1.2, t + r * 1.2, u - 0.4 * r, u, d - 0.06, d + 0.06)
        self.tint["metal"] = before

    def fence(self, p, q, foot, top, gap=0.135, high=None):
        """Upright iron bars with spear points between two places (t, d). high(share) bends the upper edge."""
        p, q = np.array(p, float), np.array(q, float)
        length = np.hypot(*(q - p))
        (t0, d0), (t1, d1) = np.minimum(p, q) - 0.018, np.maximum(p, q) + 0.018
        for u in (foot + 0.12, top - 0.42):
            self.box("metal", t0, t1, u - 0.02, u + 0.02, d0, d1)
        count = max(2, round(length / gap))
        flat, across = (q - p) / length, np.array([q[1] - p[1], p[0] - q[0]]) / length
        for s in (np.arange(count) + 0.5) / count:
            (t, d), u = p + (q - p) * s, top if high is None else high(s)
            self.box("metal", t - 0.011, t + 0.011, foot, u - 0.13, d - 0.011, d + 0.011, "bu")
            ring = np.array([[t - 0.03, u - 0.13, d], [t, u - 0.13, d - 0.03], [t + 0.03, u - 0.13, d], [t, u - 0.13, d + 0.03], [t, u, d]])
            self.add("metal", ring, [[-1, 0.2, 0], [0, 0.2, -1], [1, 0.2, 0], [0, 0.2, 1], [0, 1, 0]], np.zeros((5, 2)), [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
            for v in (foot + 0.24, top - 0.54):  # the scrolls between the bars, as small plates seen from both sides
                ends = [(t + flat[0] * x, v + y, d + flat[1] * x) for x, y in ((-0.05, 0), (0, -0.03), (0.05, 0), (0, 0.03))]
                for side in (-1, 1):
                    self.quad("metal", np.array(ends) + [across[0] * side * 0.004, 0, across[1] * side * 0.004], [across[0] * side, 0, across[1] * side], np.zeros((4, 2)))


def belfry(m, t, u, d, wide=3.95, apart=0.82, half=0.47, deep=1.3):
    """An open bell gable of dressed stone: two arches, and a smaller one under a round gable. d = its face.

    apart and half: how far the middle of each arch is from the axis, and half its width.
    """
    side, back, plain = wide / 2, d + deep, {k: m.tint[k] for k in ("smooth", "pinksmooth")}

    def shade(share):
        for k, tint in plain.items():
            m.tint[k] = tint * share

    def lining(hole, d0, d1):
        """The inside of an opening gets little light."""
        shade(0.25)
        m.slab("smooth", hole.difference(hole.buffer(-0.035)), d0 + 0.02, d1 + 0.003)
        shade(1)

    m.box("smooth", t - side - 0.12, t + side + 0.12, u, u + 0.42, d - 0.12, back + 0.12, "b")
    wall = box(t - side, u + 0.42, t + side, u + 3.6)
    for x in (-apart, apart):
        hole, ring = arch(t + x, half, u + 2.4, half, u + 0.42), half + 0.22
        wall = wall.difference(hole)
        lining(hole, d, back)
        m.slab("pinksmooth", arch(t + x, ring, u + 2.4, ring, u + 2.4).difference(arch(t + x, half, u + 2.4, half, u + 2.3)), d - 0.02, d, back=False)
        m.bell(t + x, d + deep / 2, u + 2.35, 0.33 if x < 0 else 0.38)
    m.slab("smooth", wall, d, back)
    for a, b in ((-side, -apart - half), (half - apart, apart - half), (apart + half, side)):  # imposts
        m.box("pinksmooth", t + a - 0.05, t + b + 0.05, u + 2.28, u + 2.42, d - 0.06, back + 0.06)
    m.box("pinksmooth", t - side - 0.05, t + side + 0.05, u + 3.16, u + 3.28, d - 0.06, back + 0.06)
    shade(0.7)
    m.cornice(t - side, t + side, u + 3.6, u + 4.15, d, 0.3, back=deep + 0.3)
    shade(1)
    top, inner, rear = u + 4.15, d + 0.08, back - 0.08
    small, spring, cap = arch(t, 0.33, top + 1.65, 0.33, top + 0.12), top + 1.72, top + 1.4
    m.slab("smooth", arch(t, 0.57, spring, 0.57, top).difference(small), inner, rear)
    lining(small, inner, rear)
    shade(0.6)
    m.slab("pinksmooth", arch(t, 0.72, spring, 0.72, spring).difference(arch(t, 0.55, spring, 0.55, spring - 0.04)), inner - 0.1, rear + 0.1)
    shade(1)
    m.turned("pinksmooth", t, inner + 0.12, [(0.2, spring + 0.68), (0.2, spring + 0.8), (0.1, spring + 0.86), (0.08, spring + 0.98)], 8)
    m.ball(t, inner + 0.12, spring + 0.96, 0.13)
    for s in (-1, 1):
        m.box("smooth", *sorted((t + s * 0.57, t + s * 0.86)), top, cap, inner + 0.05, rear - 0.05, "b")
        m.box("pinksmooth", *sorted((t + s * 0.54, t + s * 1.0)), cap, cap + 0.16, inner - 0.08, rear + 0.08)
        curve = [(t + s * (0.86 + 0.6 * (1 - np.sin(a))), top + 1.0 * (1 - np.cos(a))) for a in np.linspace(0, np.pi / 2, 7)]
        m.slab("pinksmooth", Polygon([(t + s * 0.86, top), *curve]).buffer(0), inner + 0.12, rear - 0.12)
        for e in (inner + 0.12, rear - 0.12):
            m.post(t + s * 0.82, e, cap + 0.16, 0.62)
            m.post(t + s * (side - 0.2), e, top, 1.1, 1.55)


def santa_teresa(m, wide, top, street):
    """Field stone between grey corner stones, with a railed forecourt a few steps above the street."""
    m.tone(smooth=(152, 128, 113), pinksmooth=(142, 118, 105), wood=(66, 44, 37), metal=(150, 128, 92), paving=(124, 116, 108))
    c, high, apex, f = wide / 2, 14.15, 16.65, FACE
    rake = [(-0.3, high), (3.85, high), (c, apex), (wide - 3.85, high), (wide + 0.3, high)]
    way = arch(c, 1.55, 3.62, 1.55, -0.3)
    recess, light = arch(c, 1.25, 11.98, 1.25, 9.6), arch(c, 0.5, 11.66, 0.5, 10.06)
    wall = Polygon([(-LAP, -2.5), (wide + LAP, -2.5), (wide + LAP, high - 0.1), *[(t, u - 0.1) for t, u in rake[3:0:-1]], (-LAP, high - 0.1)])
    wall = wall.difference(way).difference(recess)
    m.tone(pinksmooth=(146, 122, 109))
    m.slab("pinksmooth", wall, f, 0.5)
    front = wall.intersection(box(0.5, -0.35, wide - 0.5, 20)).difference(arch(c, 1.5, 11.98, 1.5, 9.34)).difference(box(c - 3.0, -1, c + 3.0, 5.75)).difference(Polygon([(c - 3, 5.7), (c + 3, 5.7), (c, 7.2)]))
    m.cobbles(front, f, 0.27, [(178, 147, 130), (168, 137, 121), (156, 124, 111), (180, 153, 133), (146, 131, 125), (164, 134, 120), (134, 121, 116)], 11)
    m.tone(pinksmooth=(142, 118, 105))
    m.quoins(0, 1, 0, high - 0.5, f, [(122, 114, 110), (112, 106, 104), (138, 118, 106)], 1)
    m.quoins(wide, -1, 0, high - 0.5, f, [(150, 122, 108), (138, 116, 106)], 2)
    m.band(rake, 0.42, f, 0.32, back=1.1, soot=0.5)
    m.tone(metal=(84, 72, 64))
    m.box("pinksmooth", c - 0.2, c + 0.2, apex - 0.1, apex + 0.3, f - 0.2, f + 0.2)
    m.cross(c, f, apex + 0.3, 0.72)
    # The window at the back of a deep arched recess.
    m.slab("pinksmooth", arch(c, 1.52, 11.98, 1.52, 9.34).difference(recess), f - 0.05, f + 0.02, back=False)
    m.tone(pinksmooth=(112, 93, 84))  # shaded
    m.splay("pinksmooth", recess, light, f, 0.4)
    m.tone(pinksmooth=(142, 118, 105))
    m.slab("glass", light, 0.4, 0.42, back=False)
    m.tone(metal=(70, 78, 80))
    for t in np.linspace(c - 0.5, c + 0.5, 8):
        m.box("metal", t - 0.012, t + 0.012, 10.06, 11.66 + 0.5 * np.sqrt(max(0, 1 - ((t - c) / 0.5) ** 2)), 0.34, 0.36, "bu")
    for u in np.arange(10.06, 12.1, 0.2):
        reach = 0.5 if u < 11.66 else 0.5 * np.sqrt(max(0, 1 - ((u - 11.66) / 0.5) ** 2))
        m.box("metal", c - reach, c + reach, u - 0.012, u + 0.012, 0.33, 0.35)
    for t in (2.3, wide - 2.3):  # rain spouts
        m.box("pinksmooth", t - 0.13, t + 0.13, high - 0.72, high - 0.46, f - 0.55, f)
    for t in (2.2, wide - 2.2):
        belfry(m, t, high, f + 0.05)

    # Doorway: columns on pedestals carrying a triangular gable with the arms of the order.
    m.tone(pinksmooth=(140, 117, 106), smooth=(104, 87, 80))
    m.slab("smooth", box(c - 3.05, -0.3, c + 3.05, 5.8).difference(way), f - 0.12, f, back=False)
    for half, out in ((2.1, 0.17), (1.92, 0.22), (1.74, 0.26)):
        m.slab("pinksmooth", arch(c, half, 3.62, half, 3.62).difference(arch(c, 1.55, 3.62, 1.55, 3.5)), f - out, f, back=False)
    for s in (-1, 1):
        a = lambda x0, x1, s=s: sorted((c + s * x0, c + s * x1))
        m.tone(pinksmooth=(140, 117, 106), smooth=(134, 113, 103))
        m.box("pinksmooth", *a(1.55, 2.08), -0.3, 3.5, f - 0.2, f + 0.3, "k")
        m.box("pinksmooth", *a(1.5, 2.14), 3.46, 3.64, f - 0.28, f + 0.3, "k")
        m.box("pinksmooth", *a(1.5, 2.14), -0.3, 0.05, f - 0.26, f + 0.3, "k")
        x = c + s * 2.58
        m.box("smooth", x - 0.36, x + 0.36, -0.3, 1.4, f - 0.86, f, "k")
        m.box("pinksmooth", x - 0.43, x + 0.43, -0.3, 0.02, f - 0.93, f, "k")
        m.cornice(x - 0.34, x + 0.34, 1.32, 1.55, f - 0.84, 0.12, back=0.84)
        m.tone(pinksmooth=(148, 125, 113))
        m.column(x, 1.55, 4.75, f - 0.48, 0.19)
        m.tone(pinksmooth=(98, 83, 77))  # in the shade of the column
        m.pilaster(x, 1.55, 4.75, f - 0.12, 0.62, 0.1)
        m.tone(pinksmooth=(106, 90, 83))
        m.box("pinksmooth", x - 0.3, x + 0.3, 4.75, 5.3, f - 0.78, f, "k")
        m.cornice(x - 0.34, x + 0.34, 5.3, 5.86, f - 0.8, 0.4, back=0.8)
        m.post(c + s * 2.6, f - 0.5, 6.3, 0.95)
    m.box("pinksmooth", c - 2.3, c + 2.3, 5.68, 5.88, f - 0.3, f, "k")
    m.tone(smooth=(132, 104, 95))
    m.slab("smooth", Polygon([(c - 2.9, 5.86), (c + 2.9, 5.86), (c, 7.3)]), f - 0.2, f, back=False)
    m.band([(c - 3.25, 5.95), (c, 7.5), (c + 3.25, 5.95)], 0.3, f, 0.62, back=0)
    m.box("pinksmooth", c - 0.26, c + 0.26, 7.42, 7.68, f - 0.5, f, "k")
    m.tone(pinksmooth=(144, 121, 109))
    shield = shapely.affinity.scale(Point(c, 6.36).buffer(0.3, 12), 0.95, 1.1)
    m.slab("pinksmooth", shield, f - 0.32, f - 0.2, back=False)
    m.slab("pinksmooth", shield.buffer(0.07).difference(shield), f - 0.36, f - 0.2, back=False)
    for s in (-1, 1):
        for u, r in ((6.54, 0.15), (6.34, 0.12), (6.13, 0.16)):
            m.scroll(c + s * 0.44, u, f - 0.2, r, s)
    for x in np.linspace(-0.22, 0.22, 5):  # crown
        m.slab("pinksmooth", Polygon([(c + x * 0.8 - 0.045, 6.76), (c + x * 0.8 + 0.045, 6.76), (c + x * 1.25, 7.0 - abs(x) * 0.35)]), f - 0.3, f - 0.2, back=False)
    m.box("pinksmooth", c - 0.24, c + 0.24, 6.71, 6.78, f - 0.3, f - 0.2, "k")
    door(m, c, 1.55, -0.15, 5.17, 0.18, 6, 8)
    m.box("wood", c - 0.05, c + 0.05, -0.15, 5.1, 0.25, 0.35, "k")
    m.tone(metal=(146, 122, 92))
    across = np.concatenate([c + s * np.array([0.12, 0.52, 0.62, 1.03, 1.13, 1.48]) for s in (-1, 1)])
    m.studs(way, 0.293, across, [q for k in range(9) for q in (-0.15 + k * 0.665 - 0.09, -0.15 + k * 0.665 + 0.09)], 0.036)

    # Forecourt, its low wall, stone posts and green railings.
    edge, low, floor = -6.5 + f / 2, 0.07, -0.3
    m.tone(smooth=(146, 126, 111), pinksmooth=(142, 122, 108))
    blocks = [(156, 130, 114), (146, 124, 112), (122, 114, 110), (164, 142, 116), (138, 114, 102), (150, 132, 118)]
    m.quad("paving", [[0, floor, edge], [14.75, floor, edge], [14.75, floor, f], [0, floor, f]], [0, 1, 0], [[0, 0], [14.75, 0], [14.75, 6], [0, 6]])
    m.box("pinksmooth", c - 2.2, c + 2.2, floor, -0.13, f - 0.95, 0.45, "b")
    posts = (0.41, 5.1, 9.32, 14.5)
    for a, b in zip(posts[::2], posts[1::2]):
        m.box("smooth", a, b, street(a) - 1.2, low - 0.1, edge - 0.17, edge + 0.17, "b")
        m.box("pinksmooth", a, b, low - 0.1, low, edge - 0.21, edge + 0.21)
    m.box("smooth", 0.24, 0.58, -2.2, low - 0.1, edge, f, "b")
    m.box("pinksmooth", 0.2, 0.62, low - 0.1, low, edge, f)
    for t, d in (*((t, edge) for t in posts), (0.41, (edge + f) / 2)):
        m.pier(t, d, 0.4, low, 2.5, blocks, int(t * 10 - d * 7))
        m.box("smooth", t - 0.48, t + 0.48, min(street(t) - 0.6, -1.0), low, d - 0.48, d + 0.48, "b")
        m.box("pinksmooth", t - 0.53, t + 0.53, 2.5, 2.66, d - 0.53, d + 0.53)
        m.box("pinksmooth", t - 0.36, t + 0.36, 2.66, 2.78, d - 0.36, d + 0.36, "b")
        m.ball(t, d, 2.78, 0.18)
    # The lowest step runs on along the falling street, as far as it still shows.
    rise = max(0.14, (floor - street(7.2)) / 3)
    for k, (reach, more) in enumerate(((0.34, 0.0), (0.68, 0.0), (1.02, 0.9))):
        m.box("pinksmooth", posts[1] + 0.45, posts[2] - 0.45 + more, -2.2, floor - k * rise, edge - reach, edge + 0.3, "b")
    m.tone(metal=(30, 82, 62))
    for a, b in zip(posts[::2], posts[1::2]):
        m.fence((a + 0.42, edge), (b - 0.42, edge), low, 2.3)
    m.fence((0.41, edge + 0.42), (0.41, (edge + f) / 2 - 0.42), low, 2.3)
    m.fence((0.41, (edge + f) / 2 + 0.42), (0.41, f), low, 2.3)
    a, b = posts[1] + 0.42, posts[2] - 0.42
    middle, plate = (a + b) / 2, 0.62
    for s, side in ((a, 1), (b, -1)):
        half = abs(middle - s) - 0.03
        m.fence((s, edge), (s + side * half, edge), plate, 2.15, 0.12, lambda q: 2.1 + 1.05 * q ** 2.2)
        x0, x1 = sorted((s, s + side * half))
        m.box("metal", x0, x1, floor + 0.04, plate, edge - 0.02, edge + 0.02)
        for x in (x0, x1):
            m.box("metal", x - 0.03, x + 0.03, floor + 0.04, 3.1 if abs(x - middle) < 0.2 else 2.2, edge - 0.03, edge + 0.03)
        m.tone(metal=(18, 54, 40))
        panel = box(x0 + 0.12, floor + 0.16, x1 - 0.12, plate - 0.1)
        m.slab("metal", panel.difference(panel.buffer(-0.035)), edge - 0.04, edge - 0.02, back=False)
        x, u = (x0 + x1) / 2, (floor + plate) / 2 + 0.03
        leaves = shapely.union_all([Point(x + i * 0.17, u + j * 0.17).buffer(0.13, 6) for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))] + [Point(x, u).buffer(0.12)])
        m.slab("metal", leaves.difference(leaves.buffer(-0.035)), edge - 0.045, edge - 0.02, back=False)
        m.studs(Point(x, u).buffer(0.2), edge - 0.02, [x], [u], 0.06)
        m.tone(metal=(30, 82, 62))


def san_antonio(m, wide, top, street):
    """Rough pale stone, a steep little gable over a round window, and a tall carved doorway."""
    m.tone(smooth=(156, 130, 115), pink=(158, 128, 113), pinksmooth=(140, 115, 103), wood=(156, 110, 58), metal=(60, 52, 46))
    c, high, apex, f = wide / 2, 11.6, 14.1, FACE
    rake = [(-0.35, high), (4.25, high), (c, apex), (wide - 4.25, high), (wide + 0.35, high)]
    way = arch(c, 1.62, 3.42, 1.62, -1)
    eye, glass = Point(c, 10.2).buffer(1.5, 12), Point(c, 10.14).buffer(0.7, 12)
    wall = Polygon([(-LAP, -2), (wide + LAP, -2), (wide + LAP, high - 0.1), *[(t, u - 0.1) for t, u in rake[3:0:-1]], (-LAP, high - 0.1)]).difference(way).difference(eye)
    holes = shapely.union_all([box(t, u, t + 0.24, u + 0.24) for t, u in ((1.35, 10.15), (4.15, 9.95), (3.9, 8.5), (wide - 4.0, 8.65))])  # left by the scaffolding
    # Dressed stone fills the gable and reaches down beside the doorway's upper storey.
    dressed = Polygon([(3.1, 8.0), (3.1, 9.4), (3.9, 9.4), (3.9, high), (c, apex), (wide - 3.9, high), (wide - 3.9, 10.6), (wide - 2.6, 10.6), (wide - 2.6, 9.0), (wide - 3.2, 9.0), (wide - 3.2, 7.9), (c, 7.0)])
    m.tone(pinksmooth=(172, 154, 136))
    m.slab("pinksmooth", wall.difference(dressed), f, 0.5)
    m.cobbles(wall.difference(dressed).intersection(box(0.02, -2, wide - 0.02, high - 0.6)).difference(box(c - 3.0, -3, c + 3.0, 5.75)).difference(box(c - 2.3, 5, c + 2.3, 8)).difference(holes.buffer(0.06)), f, 0.31, [(190, 169, 150), (180, 158, 140), (186, 166, 148), (174, 152, 137), (180, 155, 140), (170, 150, 136), (154, 137, 126)], 12, 0.05, 0.42, 0.5)
    m.tone(pinksmooth=(140, 115, 103))
    m.slab("pink", wall.intersection(dressed), f, 0.5)
    m.quoins(0, 1, 2.0, high - 0.7, f, [(168, 148, 132), (150, 132, 120), (134, 120, 112), (176, 154, 138)], 3, 0.24)
    m.band(rake, 0.72, f, 0.42, back=1.1)
    m.slab("dark", holes, f - 0.01, f, back=False)
    # Round window.
    m.slab("pinksmooth", eye.buffer(0.2).difference(eye), f - 0.16, f, back=False)
    m.slab("pinksmooth", eye.buffer(0.09).difference(eye), f - 0.22, f, back=False)
    m.tone(pinksmooth=(158, 130, 115))
    m.splay("pinksmooth", eye, glass, f, 0.45)
    m.slab("glass", glass, 0.45, 0.47, back=False)
    m.tone(metal=(36, 74, 64))
    for q in np.linspace(-0.6, 0.6, 7):
        reach = np.sqrt(0.49 - q * q)
        m.box("metal", c + q - 0.013, c + q + 0.013, 10.14 - reach, 10.14 + reach, 0.39, 0.41, "bu")
        m.box("metal", c - reach, c + reach, 10.14 + q - 0.013, 10.14 + q + 0.013, 0.38, 0.4)
    for t in (2.75, wide - 2.75):
        belfry(m, t, high, f + 0.05, 4.1, 0.88, 0.52)

    # Doorway, lower storey.
    m.tone(pinksmooth=(144, 121, 109), smooth=(112, 93, 85))
    m.slab("smooth", box(c - 3.05, -1, c + 3.05, 5.2).difference(way), f - 0.12, f, back=False)
    for half, out in ((2.12, 0.18), (1.95, 0.23), (1.78, 0.28)):
        m.slab("pinksmooth", arch(c, half, 3.42, half, 3.42).difference(arch(c, 1.62, 3.42, 1.62, 3.3)), f - out, f, back=False)
    for s in (-1, 1):
        a = lambda x0, x1, s=s: sorted((c + s * x0, c + s * x1))
        m.box("pinksmooth", *a(1.62, 2.1), -1, 3.3, f - 0.2, f + 0.3, "k")
        m.box("pinksmooth", *a(1.72, 2.0), 0.4, 3.1, f - 0.24, f, "k")
        m.box("pinksmooth", *a(1.56, 2.16), 3.24, 3.42, f - 0.3, f + 0.3, "k")
        m.box("pinksmooth", *a(1.56, 2.16), -1, 0.28, f - 0.27, f + 0.3, "k")
        x = c + s * 2.52
        m.tone(smooth=(112, 98, 92))
        m.box("smooth", x - 0.42, x + 0.42, -1, 1.1, f - 0.8, f, "k")
        m.box("pinksmooth", x - 0.5, x + 0.5, -1, 0.24, f - 0.88, f, "k")
        m.cornice(x - 0.42, x + 0.42, 1.0, 1.27, f - 0.78, 0.1, back=0.78)
        m.tone(pinksmooth=(154, 130, 117))
        m.column(x, 1.27, 5.0, f - 0.46, 0.23)
        m.tone(pinksmooth=(92, 76, 70))  # in the shade of the column
        m.pilaster(x, 1.27, 5.0, f - 0.12, 0.95, 0.12)
        m.box("pinksmooth", x - 0.3, x + 0.3, 1.4, 4.7, f - 0.26, f - 0.1, "k")
        m.tone(pinksmooth=(144, 121, 109))
        m.box("pinksmooth", x - 0.33, x + 0.33, 5.0, 5.36, f - 0.82, f, "k")
        m.tone(pinksmooth=(92, 77, 71))
        m.cornice(x - 0.38, x + 0.38, 5.3, 5.72, f - 0.84, 0.36, back=0.84)
        m.tone(pinksmooth=(144, 121, 109))
    m.box("pinksmooth", c - 3.0, c + 3.0, 5.14, 5.34, f - 0.24, f, "k")
    m.cornice(c - 2.9, c + 2.9, 5.32, 5.7, f - 0.1, 0.38, back=0.1)
    # Upper storey: a niche between two carved coats of arms, scrolls, and a gable broken by the window.
    m.tone(pinksmooth=(112, 92, 84))
    m.slab("pinksmooth", box(c - 3.0, 5.6, c + 3.0, 6.3), f - 0.06, f, back=False)
    m.tone(pinksmooth=(144, 121, 109))
    m.box("pinksmooth", c - 1.7, c + 1.7, 5.7, 5.86, f - 0.36, f, "k")
    m.box("pinksmooth", c - 1.62, c + 1.62, 5.86, 6.16, f - 0.44, f, "k")
    m.box("pinksmooth", c - 1.7, c + 1.7, 6.16, 6.26, f - 0.36, f, "k")
    niche = arch(c, 0.44, 7.0, 0.44, 6.26)
    m.tone(pinksmooth=(108, 88, 80))
    m.slab("pinksmooth", box(c - 1.95, 6.2, c + 1.95, 7.4).difference(niche), f - 0.2, f, back=False)
    m.tone(pinksmooth=(170, 144, 128))
    m.slab("pinksmooth", niche, f - 0.005, f, back=False)
    m.tone(pinksmooth=(138, 110, 100))
    m.slab("pinksmooth", arch(c, 0.58, 7.0, 0.58, 6.26).difference(niche), f - 0.3, f, back=False)
    for s in (-1, 1):
        a = lambda x0, x1, s=s: sorted((c + s * x0, c + s * x1))
        x0, x1 = a(0.66, 1.62)
        m.slab("pinksmooth", box(x0, 6.32, x1, 7.3).difference(box(x0 + 0.07, 6.39, x1 - 0.07, 7.23)), f - 0.3, f - 0.2, back=False)
        m.tone(pinksmooth=(164, 138, 124))
        m.carving(x0 + 0.07, x1 - 0.07, 6.39, 7.23, f - 0.2, 7)
        m.box("pinksmooth", *a(1.7, 1.92), 6.26, 7.36, f - 0.3, f, "k")
        m.scroll(c + s * 2.2, 6.95, f - 0.04, 0.32, -s)
        m.scroll(c + s * 2.62, 6.5, f - 0.04, 0.42, s)
        m.tone(pinksmooth=(104, 85, 78))
        m.slab("pinksmooth", Point(c + s * 2.62, 6.5).buffer(0.43, 8), f - 0.05, f, back=False)
        m.slab("pinksmooth", Polygon([(c + s * 1.95, 6.0), (c + s * 3.05, 6.0), (c + s * 2.95, 6.55), (c + s * 2.5, 6.8), (c + s * 2.3, 7.25), (c + s * 1.95, 7.35)]), f - 0.06, f, back=False)
        m.tone(pinksmooth=(138, 110, 100))
        m.box("pinksmooth", *a(2.25, 2.8), 5.72, 6.1, f - 0.72, f - 0.1, "b")
        m.cornice(c + s * 1.5 - 0.88, c + s * 1.5 + 0.88, 7.34, 7.7, f - 0.18, 0.3, sides=(s < 0, s > 0), back=0.18)
        steep = np.array([(c + s * 2.42, 7.7), (c + s * 0.85, 9.02)])
        m.tone(pinksmooth=(104, 85, 78))
        m.slab("pinksmooth", Polygon([(c + s * 2.3, 7.7), (c + s * 0.4, 7.7), (c + s * 0.4, 8.75), (c + s * 0.85, 8.85)]).difference(eye.buffer(0.15)), f - 0.1, f, back=False)
        m.tone(pinksmooth=(138, 110, 100))
        for out, shift in ((0.24, -0.16), (0.36, 0.0)):
            rail = Polygon([*(steep + [0, shift]), *(steep[::-1] + [0, shift - 0.17])]).difference(eye.buffer(0.18))
            m.slab("pinksmooth", rail, f - out, f, back=False)
    for half, out in ((0.86, 0.42), (0.72, 0.48)):
        m.slab("pinksmooth", arch(c, half, 7.06, half, 7.06).difference(arch(c, 0.58, 7.06, 0.58, 7.0)), f - out, f, back=False)
    # Two tall leaves of worn timber with studded bands.
    m.slab("wood", way, 0.32, 0.4, back=False)
    random = np.random.default_rng(5)
    for k in range(10):
        m.tone(wood=np.array((142, 103, 60)) * random.uniform(0.82, 1.1))
        t = c - 1.62 + (k + 0.5) * 0.324
        m.slab("wood", box(t - 0.15, 0, t + 0.15, 5.1).intersection(way), 0.29, 0.32, back=False)
    m.tone(wood=(92, 64, 40), metal=(52, 42, 36))
    rows = np.linspace(0.42, 4.55, 9)
    bands = shapely.union_all([box(c - 1.62, u - 0.06, c + 1.62, u + 0.06) for u in rows] + [box(c - 0.12, 0, c - 0.02, 5.04), box(c + 0.02, 0, c + 0.12, 5.04), box(c - 1.62, 0, c - 1.52, 3.5), box(c + 1.52, 0, c + 1.62, 3.5)])
    m.slab("wood", bands.intersection(way), 0.25, 0.32, back=False)
    m.studs(way, 0.25, c + np.linspace(-1.5, 1.5, 14), rows, 0.045)
    m.studs(way, 0.25, [c - 0.07, c + 0.07], np.arange(0.2, 5, 0.25), 0.04)
    # The street falls across the front: one step on the left, two on the right.
    m.tone(pinksmooth=(104, 95, 90))
    m.box("pinksmooth", c - 1.7, c + 1.7, -1, 0.02, f - 0.35, 0.1, "b")
    m.box("pinksmooth", c - 1.7, c + 1.95, -1.4, -0.16, f - 0.78, f, "b")


def san_cristobal(m, wide, top, street):
    """The long side towards the square: whitewash over dressed stone, buttresses, and the bell tower at its south end."""
    m.tone(pink=(132, 106, 92), pinksmooth=(122, 95, 83), smooth=(132, 102, 88), plaster=(226, 222, 214), wood=(48, 92, 118), metal=(58, 54, 48))
    f, c, k = FACE, 15.6, top / 9.5  # the plain volume behind is a little lower than the church
    way, light = arch(c, 1.5, 3.7 * k, 1.5 * k, -5), arch(c, 0.75, 8.0 * k, 0.75 * k, 7.15 * k)
    near = street(1.9)
    small, lamp = arch(1.9, 1.0, near + 2.3, 1.0, near - 1), arch(1.9, 0.5, 7.2 * k, 0.5 * k, 5.6 * k)
    face = box(0, -6, wide, top).difference(way).difference(light).difference(small).difference(lamp)
    stone = shapely.union_all([box(0, -6, wide, 3.95 * k), box(12.4, -6, 18.8, top)])
    m.slab("pink", face.intersection(stone), f, 0.3)
    m.slab("plaster", face.difference(stone), f + 0.03, 0.3)
    m.slab("glass", light, 0.2, 0.22, back=False)
    m.slab("glass", lamp, 0.2, 0.22, back=False)
    m.slab("dark", small, 0.27, 0.29, back=False)
    for t0, t1 in ((4.6, 6.1), (11.2, 12.6), (18.7, 20.2)):
        m.box("pink", t0, t1, -6, top - 0.1, f - 0.45, f, "k")
    for hole, wider in ((light, arch(c, 0.98, 8.0 * k, 0.98 * k, 7.05 * k)), (lamp, arch(1.9, 0.75, 7.2 * k, 0.75 * k, 5.45 * k)), (small, arch(1.9, 1.3, near + 2.3, 1.3, near - 1))):
        m.slab("pinksmooth", wider.difference(hole), f - 0.06, f, back=False)
    for half, out in ((2.0, 0.12), (1.75, 0.18)):
        m.slab("pinksmooth", arch(c, half, 3.7 * k, half * k, -1).difference(way), f - out, f, back=False)
    for s in (-1, 1):
        m.column(c + s * 2.35, -0.2, 5.1 * k, f - 0.25, 0.17)
        m.pilaster(c + s * 2.35, 5.5 * k, 7.0 * k, f, 0.32, 0.12)
        m.post(c + s * 2.35, f - 0.12, 7.0 * k, 0.8)
    m.cornice(c - 2.6, c + 2.6, 5.15 * k, 5.5 * k, f, 0.3)
    m.cornice(c - 2.5, c + 2.5, 6.75 * k, 7.0 * k, f, 0.18)
    door(m, c, 1.5, -1, 5.2 * k, 0.1, 2, 7)
    m.studs(way, 0.21, c + np.linspace(-1.35, 1.35, 8), np.arange(0.35, 5, 0.42), 0.05)

    # Eaves reaching out over the buttresses, on rafters.
    low = top - EAVE * PITCH
    m.tone(wood=(120, 84, 58))
    m.quad("wood", [[0, low - 0.03, -EAVE], [wide, low - 0.03, -EAVE], [wide, top - 0.03, 0], [0, top - 0.03, 0]], [0, -1, -0.4], [[0, 0], [wide, 0], [wide, 0.6], [0, 0.6]])
    m.tone(wood=(98, 66, 46))
    for t in np.arange(0.3, wide, 0.62):
        m.slab("wood", Polygon([(t - 0.05, low - 0.14), (t + 0.05, low - 0.14), (t + 0.05, low - 0.03), (t - 0.05, low - 0.03)]), -EAVE + 0.06, f)
    m.tiles(0, wide, low, top, -EAVE - 0.05, 0.05)

    # The tower stands forward on the mapped corner. Its heights are told from the eaves, which it overtops.
    t, d, half, deep = -3.0, -2.55, 2.98, 2.7
    at = lambda u: top + (u - 9.5)
    m.box("pink", t - half, t + half, -8.5, at(6.75), d - deep, d + deep, "b")
    m.box("pinksmooth", t - half - 0.06, t + half + 0.06, at(6.2), at(6.32), d - deep - 0.06, d + deep + 0.06)
    m.cornice(t - half, t + half, at(6.75), at(7.26), d - deep, 0.42, back=2 * deep + 0.42)
    m.box("dark", t - 1.9, t - 1.7, at(3.0), at(4.0), d - deep - 0.01, d, "k")
    for turn in range(4):
        w, reach = (half - 0.12, deep - 0.12) if turn % 2 == 0 else (deep - 0.12, half - 0.12)
        side = Church()
        side.fine, side.tint = {}, dict(m.tint)
        x = w * 0.43
        holes = [arch(s * x, 0.6, at(10.55), 0.6, at(8.35)) for s in (-1, 1)]
        side.slab("pink", box(-w, at(7.2), w, at(11.7)).difference(holes[0]).difference(holes[1]), -reach, -reach + 0.65)
        for hole, s in zip(holes, (-1, 1)):
            side.slab("pinksmooth", arch(s * x, 0.78, at(10.55), 0.78, at(8.35)).difference(hole), -reach - 0.06, -reach, back=False)
        side.box("pinksmooth", -w - 0.1, w + 0.1, at(8.1), at(8.35), -reach - 0.12, -reach + 0.3, "k")
        for p in (-w + 0.17, 0, w - 0.17):
            side.pilaster(p, at(7.26), at(11.7), -reach, 0.32, 0.14)
        side.box("pinksmooth", -w - 0.08, w + 0.08, at(11.5), at(11.62), -reach - 0.18, -reach, "k")
        side.cornice(-w, w, at(12.05), at(12.6), -reach, 0.42)
        side.box("pink", -w, w, at(11.6), at(12.1), -reach, -reach + 0.65)
        side.box("pinksmooth", -w - 0.05, w + 0.05, at(12.6), at(13.35), -reach - 0.05, -reach + 0.4, "b")
        for p in (-w + 0.3, 0):
            side.box("pinksmooth", p - 0.3, p + 0.3, at(12.6), at(14.3), -reach - 0.08, -reach + 0.5, "b")
            side.box("pinksmooth", p - 0.42, p + 0.42, at(14.3), at(14.48), -reach - 0.2, -reach + 0.62)
            side.pinnacle(p, -reach + 0.21, at(14.48), 0.72)
        graft(m, side, t, d, turn * np.pi / 2)
    for s in (-1, 1):
        m.bell(t + s * 1.2, d, at(10.6), 0.45)
    m.box("dark", t - half + 0.7, t + half - 0.7, at(7.3), at(7.4), d - deep + 0.7, d + deep - 0.7)
    m.box("pinksmooth", t - half + 0.2, t + half - 0.2, at(12.3), at(12.6), d - deep + 0.2, d + deep - 0.2)
    m.turned("pinksmooth", t, d, [(2.15, at(12.6)), (2.15, at(13.7)), (2.3, at(13.75)), (2.3, at(13.9)), (2.1, at(13.95))], 24)
    m.tone(pinksmooth=(98, 88, 80))
    m.dome(t, d, at(13.9), 2.08, 2.45, 8, sides=24)
    m.tone(pinksmooth=(122, 95, 83))
    m.turned("pinksmooth", t, d, [(0.4, at(16.25)), (0.27, at(16.45)), (0.25, at(17.15)), (0.48, at(17.25)), (0.4, at(17.4)), (0.2, at(17.75)), (0.14, at(18.15)), (0.02, at(18.25))], 10)
    m.cross(t, d, at(18.25), 1.15)


def gable(m, left, right, low, peak, back):
    """A whitewashed gable over a wall, with a little roof that runs back into the hipped one behind the mapped wall."""
    middle = (left + right) / 2
    m.slab("plaster", Polygon([(left, low), (right, low), (middle, peak)]), -0.1, 0.3, back=False)
    for t, s in ((left - 0.3, -1), (right + 0.3, 1)):
        foot = low - 0.6 * (peak - low) / (right - left)
        length = np.hypot(t - middle, peak - foot)
        for lift, normal in ((0.13, 1), (0.05, -1)):
            m.quad("roof" if normal > 0 else "wood", [[t, foot + lift, -0.65], [middle, peak + lift, -0.65], [middle, peak + lift, back], [t, foot + lift, back]], [s * 0.36 * normal, 0.93 * normal, 0], [[0, 0], [0, length], [back, length], [back, 0]])
        m.slab("wood", Polygon([(t, foot - 0.02), (middle, peak - 0.02), (middle, peak + 0.13), (t, foot + 0.13)]), -0.66, -0.58)


AISLE = 6.1 / 17.0  # share of San Cristóbal's end wall that belongs to the low aisle
AISLE_LONG = 17.4  # how far the mapped outline goes back beside it


def south_end(w, top, height, textures):
    """San Cristóbal's end wall above the town, from a photograph taken in the Plaza de Armas: whitewash between
    pilasters on a high foot of field stone, a gable over the nave with two arched windows, and on the left an aisle
    under a lean-to roof with a third. The length of the aisle is the map's; no photograph shows its long side."""
    m, wide = Church(), w["length"]
    m.tone(pink=(132, 106, 92), pinksmooth=(122, 95, 83), plaster=(226, 222, 214))
    m.tone(wood=(112, 78, 54))
    m.tint["rubble"] = linear(116, 96, 84) / STONES["rubble"]
    out = np.array([w["along"][1], -w["along"][0]])
    foot = min(float(height(*(w["a"] + w["along"] * t + out * 0.4)[:, None])[0]) for t in (0, wide / 2, wide)) - 0.6
    base, scale, left = top - 9.2, wide / 17.0, AISLE * wide
    lights = [arch(t * scale, half, top - u, half, top - u - tall) for t, half, u, tall in ((3.1, 0.42, 6.75, 1.05), (9.2, 0.5, 2.65, 1.15), (14.1, 0.5, 2.65, 1.15))]
    low, high = top - 5.3, top - 3.0  # the aisle's roof
    face = Polygon([(-LAP, base), (wide + LAP, base), (wide + LAP, top), (left, top), (left, high), (-LAP, low)])
    for hole in lights:
        face = face.difference(hole)
        t, u = hole.centroid.x, hole.bounds[1]
        m.slab("pinksmooth", hole.buffer(0.24, join_style="mitre").difference(hole), -0.16, -0.08, back=False)
        m.slab("glass", hole, 0.2, 0.22, back=False)
        m.box("pinksmooth", t - 0.85, t + 0.85, u - 0.32, u - 0.14, -0.26, -0.08, "k")
    m.slab("plaster", face, -0.1, 0.3, back=False)
    m.box("rubble", -LAP, wide + LAP, foot, base, -0.35, 0.3, "bk")
    m.box("pink", -LAP, wide + LAP, base, base + 0.55, -0.14, 0, "bk")
    for t in (6.65, 12.0):
        m.box("pink", t * scale - 0.52, t * scale + 0.52, base, top - 0.35, -0.42, 0, "bk")
        m.box("pinksmooth", t * scale - 0.6, t * scale + 0.6, top - 0.35, top - 0.05, -0.5, 0, "k")
    # The aisle: its long outer wall, the nave wall that rises behind its roof, and the roof.
    m.box("plaster", -LAP, 0.3, base, low, 0.3, AISLE_LONG, "bufkr")
    m.box("rubble", -LAP - 0.03, 0.3, foot, base, 0.3, AISLE_LONG, "bfkr")
    m.box("plaster", left, left + 0.3, high - 0.3, top, 0.3, AISLE_LONG, "bufkr")
    m.box("plaster", 0, left, base, top, AISLE_LONG, AISLE_LONG + 0.02, "bukrl")
    slope = (high - low) / left
    t0, u0, t1, u1 = -0.45, low - 0.45 * slope, left, high
    length = np.hypot(t1 - t0, u1 - u0)
    for lift, side in ((0.13, 1), (0.0, -1)):
        m.quad("roof" if side > 0 else "wood", [[t0, u0 + lift, -0.5], [t1, u1 + lift, -0.5], [t1, u1 + lift, AISLE_LONG], [t0, u0 + lift, AISLE_LONG]], [-0.35 * side, 0.93 * side, 0], [[0, 0], [0, length], [AISLE_LONG + 0.5, length], [AISLE_LONG + 0.5, 0]])
    m.slab("wood", Polygon([(t0, u0), (t1, u1), (t1, u1 + 0.13), (t0, u0 + 0.13)]), -0.52, -0.44)
    m.box("wood", t0 - 0.03, t0, u0, u0 + 0.13, -0.5, AISLE_LONG, "r")
    gable(m, left, wide, top - 0.02, top + 2.1, 2.1 / PITCH + 1.5)
    return m.meshes("southend", Local(*w["a"], np.arctan2(w["along"][1], w["along"][0])), textures)


def annexe(w, top, height, textures):
    """The white gabled annexe that stands out from San Cristóbal towards its square: a blank wall on a stone foot."""
    m, wide = Church(), w["length"]
    m.tone(plaster=(226, 222, 214), pink=(132, 106, 92), wood=(112, 78, 54))
    out = np.array([w["along"][1], -w["along"][0]])
    ground = [float(height(*(w["a"] + w["along"] * t + out * 0.4)[:, None])[0]) for t in np.linspace(0, wide, 5)]
    m.slab("pink", Polygon([(-LAP, min(ground) - 0.8), (wide + LAP, min(ground) - 0.8), (wide + LAP, ground[-1] + 1.2), (-LAP, ground[0] + 1.2)]), -0.14, 0, back=False)
    m.slab("plaster", box(-LAP, min(ground) - 0.8, wide + LAP, top), -0.1, 0.3, back=False)
    gable(m, 0, wide, top - 0.02, top + 1.6, 1.6 / PITCH + 1.5)
    return m.meshes("annexe", Local(*w["a"], np.arctan2(w["along"][1], w["along"][0])), textures)


def catalina_steps(height, textures):
    """Stone steps up to the two doors of Santa Catalina, which stand in the front that pipeline/fronts/loreto.py draws."""
    a, b = (np.array(p) for p in loreto.MONASTERY)
    along = (b - a) / np.hypot(*(b - a))
    out = np.array([along[1], -along[0]])
    m = Church()
    m.tone(pinksmooth=(108, 94, 88))
    for c in loreto.PORTALS:
        # The falling street hides part of the lowest step on the uphill side.
        low = float(height(*(a + along * c + out)[:, None])[0])
        for k, reach in enumerate((0.95, 0.62, 0.3)):
            half = 1.2 if k == 2 else 1.35
            m.box("pinksmooth", c - half, c + half, low - 0.8, low + 0.17 * (k + 1), -0.42 - reach if k < 2 else -0.44, 0.22, "bk")
    return m.meshes("catalina", Local(*a, np.arctan2(along[1], along[0])), textures)


def flank(height, textures):
    """The side of the scanned chapel along Cuesta del Almirante, which the scan shows only as a smear.

    Its height and the step in it follow the scan; the masonry, door and window are by eye.
    """
    a, b = np.array([39.0, 28.0]), np.array([28.35, 12.95])
    size = np.hypot(*(b - a))
    along = (b - a) / size
    m, low, tall, eaves = Stone(), 11.65, 15.75, 10.0  # the tall part is the house with the gable
    ground = lambda t: float(height(*(a + along * t + [along[1], -along[0]])[:, None])[0])
    foot = min(ground(t) for t in np.linspace(0, size, 9)) - 1
    c = 6.6
    sill = ground(c) + 0.05
    way, light = box(c - 0.65, foot, c + 0.65, sill + 2.3), box(8.0, sill + 3.6, 8.8, sill + 4.8)
    base = sill + 1.5
    m.tint = {"stone": linear(120, 108, 98) / STONE}
    m.slab("rubble", box(0, foot, eaves, base).difference(way), 0, 0.4)
    m.slab("plaster", box(0, base, eaves, tall).difference(way).difference(light), 0.02, 0.4)
    m.slab("rubble", box(eaves, foot, size, low), 0, 0.4)
    m.slab("glass", light, 0.25, 0.27, back=False)
    m.box("pinksmooth", c - 0.85, c + 0.85, sill + 2.3, sill + 2.55, -0.04, 0.3)
    m.box("pinksmooth", c - 0.8, c + 0.8, foot, sill, -0.12, 0.3, "b")
    m.tint["wood"] = linear(128, 48, 40) / linear(170, 165, 160)
    door(m, c, 0.65, sill, sill + 2.3, 0.05, 2, 4)
    m.tint["wood"] = linear(96, 70, 52) / linear(170, 165, 160)
    m.box("wood", -0.2, eaves + 0.3, tall, tall + 0.12, -0.5, 1.4)
    m.box("rubble", eaves, size + 0.05, low, low + 0.2, -0.12, 1.2)
    # Where the wall meets the scanned front.
    m.box("rubble", size - 0.5, size - 0.12, foot, low, 0.0, 2.7, "b")
    return m.meshes("chapelside", Local(*a, np.arctan2(along[1], along[0])), textures)


def annexe_foot(height, textures):
    """The dark lower courses and the eaves of the stone house behind the Triunfo church: the scan has only the wall between."""
    a = np.array([147.63, -21.44])
    b = np.array([153.66, -18.0])
    size, along = np.hypot(*(b - a)), (b - a) / np.hypot(*(b - a))
    foot = min(float(height(*(a + along * t + np.array([along[1], -along[0]]) * 0.5)[:, None])[0]) for t in (0, size)) - 0.5
    m = Church()
    m.tint = {"inca": linear(100, 90, 86) / STONES["inca"], "wood": linear(74, 62, 56) / linear(170, 165, 160)}
    m.slab("inca", box(0, foot, size + 0.08, 7.15), -0.09, 0.4)
    # Dressed stones at the corner towards the next house, over the cut edge of the scan.
    tones = [(118, 98, 88), (108, 93, 85), (124, 105, 94), (112, 98, 91)]
    beds = np.linspace(7.15, 11.72, 14)
    m.tint["smooth"] = linear(84, 74, 68) / STONES["smooth"]
    m.box("smooth", size - 0.4, size + 0.08, 7.15, 11.72, -0.07, 0.3, "b")  # the joints
    for k, (u0, u1) in enumerate(zip(beds, beds[1:])):
        m.tint["pinksmooth"] = linear(*tones[k * 7 % 4]) / STONE
        m.box("pinksmooth", size - (0.62, 0.4)[k % 2], size + 0.08, u0 + 0.008, u1 - 0.008, -0.085, 0.3, "b")
    m.box("wood", -0.05, size + 0.05, 11.72, 11.82, -0.75, 0.3)
    m.tint["tile"] = linear(150, 104, 82) / linear(200, 200, 200)
    m.tiles(-0.05, size + 0.05, 11.82, 12.5, -0.8, 0.7)
    return m.meshes("annexefoot", Local(*a, np.arctan2(along[1], along[0])), textures)


def front_of(b):
    """The wall of a building in FRONTS that looks towards its square, or None."""
    target = np.array(FRONTS[b["number"]][1])

    def facing(w):
        way = target - w["a"] - w["along"] * w["length"] / 2
        return way @ [w["along"][1], -w["along"][0]] / np.hypot(*way) - 0.012 * np.hypot(*way)

    return max((w for w in b["walls"] if w["length"] > 9 and w["kind"] != "party"), key=facing, default=None)


def correct(drawn):
    """What the photographs say about the plain volumes behind the fronts, which map and satellite missed.

    Changes the descriptions in place, before the houses are drawn, and takes the front walls out of them.
    Returns those as [(building, "south end" or "annexe", wall, eaves)].
    """
    found = []
    for b in drawn:
        if b["number"] not in FRONTS:
            continue
        if front := front_of(b):
            found.append((b["number"], front, b["top"]))
            b["walls"] = [w for w in b["walls"] if w is not front]
        if b["number"] == 584936271:
            # The nave stands nearly as high as the shoulders of its front, not at 7 m.
            rise = 3.6
            b["top"] += rise
            found[-1] = (*found[-1][:2], b["top"])
            for w in b["walls"]:
                w["holes"] = [(kind, s, half, *(u + rise * (u0 > w["ground"].min() + 3) for u in (u0, u1)), *rest) for kind, s, half, u0, u1, *rest in w["holes"]]
        elif b["number"] == 446991884:
            for w in b["walls"]:  # no photograph shows its sides, but the church is not red
                w["wall"] = linear(176, 156, 138) / PLASTER
        else:
            # The outline includes the tower, which is drawn here.
            tower = Polygon([(-137.6, 295.1), (-132.8, 297.4), (-135.4, 302.7), (-140.1, 300.5)]).buffer(0.3)
            rest = b["piece"].difference(tower)
            b["piece"] = shapely.geometry.polygon.orient(max(getattr(rest, "geoms", [rest]), key=lambda p: p.area))
            middle = lambda w: Point(w["a"] + w["along"] * w["length"] / 2)
            b["walls"] = [w for w in b["walls"] if not tower.contains(middle(w))]
            end = min(b["walls"], key=lambda w: middle(w).distance(Point(-146.9, 294.3)))
            found.append(("south end", end, b["top"]))
            b["walls"] = [w for w in b["walls"] if w is not end]
            # The aisle beside the nave is lower than the rest: drawn with the end wall.
            wide, back = end["along"] * end["length"] * AISLE, np.array([-end["along"][1], end["along"][0]])
            aisle = Polygon([end["a"] - wide * 0.2 - back, end["a"] + wide - back, end["a"] + wide + back * AISLE_LONG, end["a"] - wide * 0.2 + back * AISLE_LONG])
            rest = b["piece"].difference(aisle)
            b["piece"] = shapely.geometry.polygon.orient(max(getattr(rest, "geoms", [rest]), key=lambda p: p.area))
            b["walls"] = [w for w in b["walls"] if middle(w).distance(Point(-158.5, 298.35)) > 1]
            front = min(b["walls"], key=lambda w: middle(w).distance(Point(-143.35, 329.85)))
            found.append(("annexe", front, b["top"]))
            b["walls"] = [w for w in b["walls"] if w is not front]
            for w in b["walls"]:
                w["wall"] = linear(226, 222, 214) / PLASTER  # as white as its front
                if LineString([(-150.4, 321.6), (-141.3, 325.2), (-145.4, 334.5)]).distance(middle(w)) < 0.5:
                    w["holes"] = []  # the white annexe has no windows towards the square
    return found


def build(drawn, height, textures):
    """drawn: descriptions of the buildings, to find each front wall and its eaves."""
    meshes = flank(height, textures) | annexe_foot(height, textures) | catalina_steps(height, textures)
    fronts = correct(drawn)
    for kind, w, top in [f for f in fronts if f[0] not in FRONTS]:
        meshes |= (south_end if kind == "south end" else annexe)(w, top, height, textures)
    fronts = [f for f in fronts if f[0] in FRONTS]
    if sorted(number for number, *_ in fronts) != sorted(FRONTS):
        raise ValueError("a church has no front wall, or more than one")
    for number, w, top in fronts:
        name, _, (t, before), step = FRONTS[number]
        out = np.array([w["along"][1], -w["along"][0]])
        level = lambda t, before, w=w, out=out: float(height(*(w["a"] + w["along"] * t + out * before)[:, None])[0])
        m = Church()
        m.lift = level(t, before) + step
        globals()[name](m, w["length"], top - m.lift, lambda t, m=m, level=level, before=before: level(t, before) - m.lift)
        meshes |= m.meshes(f"chapel{number}", Local(*w["a"], np.arctan2(w["along"][1], w["along"][0])), textures)
        middle = w["a"] + w["along"] * w["length"] / 2
        print(f"church {number} {name}: front {w['length']:.1f} m wide at {middle.round(1).tolist()}, eaves behind it {top - m.lift:.1f} m, {sum(len(f) for q in m.parts.values() for f in q['f'])} triangles")
    return meshes
