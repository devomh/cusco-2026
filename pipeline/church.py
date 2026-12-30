"""The Compañía de Jesús, its side chapels and the Paraninfo.

Heights come from the municipal survey (pp. 8, 43, 44), proportions from its drawings, the footprint from
OpenStreetMap, and the parts no drawing shows (nave, dome) from photographs.
t and d are facade coordinates of the survey's sector 4; u is metres above the street in front.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from shapely import constrained_delaunay_triangles, unary_union
from shapely.geometry import Point, Polygon, box

from arcade import Model, arch, balusters, linear
from survey import SECTORS

FRONT = -4.5  # the church stands forward of its neighbours
T0, T1 = 6.6, 28.5  # the church is described at this width, then widened to the surveyed one
WIDE, CENTRE = 1.15, 21.8
LEFT, RIGHT = 9.2, 34.4  # its place in the row
TOWER = 5.85
AXIS = (T0 + T1) / 2
STONE = linear(172, 137, 120)  # average of the carved-stone texture; tints are relative to it
WHITE = linear(235, 235, 235)
DOOR = linear(38, 72, 56) / linear(170, 165, 160)
STUD = linear(30, 34, 30) / linear(170, 165, 160)
PALE = linear(214, 208, 196) / STONE


class Stone(Model):
    """Adds the repeated parts of a baroque front to the arcade toolbox."""

    def add(self, material, v, n, uv, faces, colour=None):
        # A tint can only darken a texture, so anything paler than the stone uses the white one.
        wanted = self.tint.get(material) if colour is None else colour
        if material == "pinksmooth" and wanted is not None and np.ndim(wanted) == 1 and np.max(wanted) > 1.01:
            material, colour = "metal", np.asarray(wanted) * STONE / WHITE
        super().add(material, v, n, uv, faces, colour)

    def cornice(self, t0, t1, u0, u1, d, out, sides=(True, True), back=0.4, brackets=False, material="pinksmooth"):
        """Stepped moulding growing outwards with height."""
        steps = 4
        for k in range(steps):
            a, b = u0 + (u1 - u0) * k / steps, u0 + (u1 - u0) * (k + 1) / steps
            e = out * (0.18, 0.42, 0.62, 1.0)[k]
            before = self.tint.get(material)
            if k == steps - 1 and out > 0.25:  # rain has blackened the top ledges
                self.tint[material] = np.array([0.5, 0.52, 0.55]) if before is None else before * 0.6
            self.box(material, t0 - e * sides[0], t1 + e * sides[1], a, b, d - e, d + back)
            self.tint[material] = before
        if brackets:
            n = max(2, round((t1 - t0) / 0.85))
            for t in np.linspace(t0 + 0.15, t1 - 0.15, n):
                self.box(material, t - 0.13, t + 0.13, u0 + (u1 - u0) * 0.3, u0 + (u1 - u0) * 0.76, d - out * 0.86, d, "k")

    def column(self, t, u0, u1, d, r=0.24, material="pinksmooth"):
        """Free-standing column on a pedestal, with rings and a leafy capital."""
        h = u1 - u0
        self.box(material, t - r * 1.45, t + r * 1.45, u0, u0 + h * 0.03, d - r * 1.45, d + r * 1.45, "b")
        self.turned(material, t, d, [(r * 1.35, u0 + h * 0.03), (r * 1.4, u0 + h * 0.05), (r * 1.05, u0 + h * 0.07), (r, u0 + h * 0.09), (r, u0 + h * 0.3), (r * 1.18, u0 + h * 0.31), (r * 1.18, u0 + h * 0.34), (r, u0 + h * 0.35), (r * 0.92, u0 + h * 0.6), (r * 1.1, u0 + h * 0.61), (r * 1.1, u0 + h * 0.63), (r * 0.9, u0 + h * 0.64), (r * 0.84, u0 + h * 0.87), (r * 1.05, u0 + h * 0.88), (r * 0.95, u0 + h * 0.9), (r * 1.45, u0 + h * 0.97)], 12)
        self.box(material, t - r * 1.5, t + r * 1.5, u0 + h * 0.97, u1, d - r * 1.5, d + r * 1.5, "u")

    def pilaster(self, t, u0, u1, d, w=0.55, out=0.14, material="pinksmooth"):
        self.box(material, t - w / 2, t + w / 2, u0, u1, d - out, d, "k")
        self.box(material, t - w / 2 - 0.06, t + w / 2 + 0.06, u0, u0 + 0.22, d - out - 0.06, d, "k")
        self.box(material, t - w / 2 - 0.08, t + w / 2 + 0.08, u1 - 0.3, u1, d - out - 0.08, d, "k")

    def pinnacle(self, t, d, u, size=1.0, material="pinksmooth"):
        s = size
        self.box(material, t - 0.2 * s, t + 0.2 * s, u, u + 0.4 * s, d - 0.2 * s, d + 0.2 * s, "b")
        self.turned(material, t, d, [(0.24 * s, u + 0.4 * s), (0.24 * s, u + 0.47 * s), (0.1 * s, u + 0.55 * s), (0.2 * s, u + 0.8 * s), (0.17 * s, u + 1.0 * s), (0.07 * s, u + 1.25 * s), (0.13 * s, u + 1.36 * s), (0.02 * s, u + 1.52 * s)], 8)

    def niche(self, c, half, u0, u1, d, deep=0.35, frame=True, back="pinksmooth"):
        """Framed recess with a round head; cut the wall with the shape this returns."""
        spring = u1 - half
        hole = arch(c, half, spring, half, u0)
        self.slab(back, hole, d + deep, d + deep + 0.02, back=False)
        if frame:
            ring = arch(c, half + 0.17, spring, half + 0.17, u0 - 0.12).difference(hole)
            self.slab("pinksmooth", ring, d - 0.1, d + 0.02, back=False)
            self.box("pinksmooth", c - half - 0.25, c + half + 0.25, u0 - 0.24, u0 - 0.08, d - 0.2, d, "k")
        return hole

    def scroll(self, c, u, d, r=0.45, side=1):
        """Flat carved volute."""
        a = np.linspace(0, 3.6 * np.pi, 34)
        rr = r * (1 - a / (4.2 * np.pi))
        x, y = c + side * rr * np.cos(a), u + rr * np.sin(a)
        for k in range(len(a) - 1):
            p, q = np.array([x[k], y[k]]), np.array([x[k + 1], y[k + 1]])
            n = np.array([-(q - p)[1], (q - p)[0]])
            n = n / (np.hypot(*n) + 1e-9) * 0.05 * (1.2 - k / len(a))
            self.slab("pinksmooth", Polygon([p - n, q - n, q + n, p + n]).buffer(0), d - 0.09, d, back=False)

    def shell(self, c, u, d, r, side):
        """Fan of ribs with a rolled centre, as in the corners of the great arch."""
        for w in np.linspace(0.12, np.pi * 0.62, 9):
            p, n = np.array([side * np.cos(w), np.sin(w)]), np.array([-np.sin(w) * side, np.cos(w)])
            rib = [p * r * 0.25 - n * 0.03, p * r - n * 0.1 * r, p * r * 1.06, p * r + n * 0.1 * r, p * r * 0.25 + n * 0.03]
            self.slab("pinksmooth", Polygon([(c + x, u + y) for x, y in rib]).buffer(0), d - 0.13, d, back=False)
        self.slab("pinksmooth", Point(c, u).buffer(r * 0.27, 10), d - 0.2, d, back=False)

    def diamonds(self, t, u0, u1, d, size=0.17):
        """Upright row of pointed bosses."""
        for u in np.arange(u0 + size, u1 - size / 2, size * 2.3):
            points = [[t - size, u, d], [t, u - size, d], [t + size, u, d], [t, u + size, d]]
            tip = [t, u, d - size * 0.75]
            for p, q, (x, y) in zip(points, points[1:] + points[:1], ((-1, -1), (1, -1), (1, 1), (-1, 1))):
                n = np.array([x, y, -1.3]) / np.linalg.norm([x, y, -1.3])
                self.add("pinksmooth", [p, q, tip], np.tile(n, (3, 1)), [[0, 0], [size, 0], [0, size]], [[0, 1, 2]])

    def carving(self, t0, t1, u0, u1, d, seed):
        """Low relief: a frame filled with small leaves and bosses."""
        random = np.random.default_rng(seed)
        self.quad("pinksmooth", [[t0, u0, d - 0.02], [t1, u0, d - 0.02], [t1, u1, d - 0.02], [t0, u1, d - 0.02]], [0, 0, -1], [[t0, u0], [t1, u0], [t1, u1], [t0, u1]], np.array([0.5, 0.47, 0.45]))
        w, h = t1 - t0, u1 - u0
        for k in range(int(w * h * 11)):
            c, u = random.uniform(0.08, 0.5), random.uniform(0.06, 0.94)
            size, a = random.uniform(0.09, 0.17), random.uniform(0, np.pi)
            for s in (-1, 1):  # symmetrical, like the original panels
                x, y = (t0 + t1) / 2 + s * (0.5 - c) * w, u0 + u * h
                leaf = np.array([[size, 0], [0, size * 0.42], [-size, 0], [0, -size * 0.42]])
                turn = np.array([[np.cos(a * s), np.sin(a * s)], [-np.sin(a * s), np.cos(a * s)]])
                self.slab("pinksmooth", Polygon(leaf @ turn + [x, y]), d - 0.11, d - 0.02, back=False)

    def dome(self, t, d, u, r, high, ribs=8, material="pinksmooth", sides=32):
        a = np.linspace(0, np.pi / 2, 9)
        self.turned(material, t, d, np.column_stack([r * np.cos(a) + 0.001, u + high * np.sin(a)]), sides)
        for k in range(ribs):
            w = 2 * np.pi * (k + 0.5) / ribs
            for p, q in zip(a, a[1:]):
                x, y = (r + 0.05) * np.cos([p, q]), u + high * np.sin([p, q]) + 0.03
                side = np.array([-np.sin(w), np.cos(w)]) * 0.09
                v = [[t + x[i] * np.cos(w) + s * side[0], y[i], d + x[i] * np.sin(w) + s * side[1]] for i in (0, 1) for s in (-1, 1)]
                self.add(material, v, np.tile([np.cos(w) * np.cos(p), np.sin(p) + 0.2, np.sin(w) * np.cos(p)], (4, 1)), [[0, 0], [0.2, 0], [0, 1], [0.2, 1]], [[0, 1, 3], [0, 3, 2]])

    def cross(self, t, d, u, size=1.0, material="metal"):
        self.box(material, t - 0.035 * size, t + 0.035 * size, u, u + 1.5 * size, d - 0.035 * size, d + 0.035 * size)
        self.box(material, t - 0.45 * size, t + 0.45 * size, u + 0.95 * size, u + 1.02 * size, d - 0.035 * size, d + 0.035 * size)


def put(m, part, wide, old, new, deep=1.0, front=FRONT):
    """Add a model widened about its axis and moved along the front."""
    from arcade import SCALE

    for material, q in part.parts.items():
        start = 0
        for v, n, uv, f, colour in zip(q["v"], q["n"], q["uv"], q["f"], q["c"]):
            v = np.column_stack([new + (v[:, 0] - old) * wide, v[:, 1], front + (v[:, 2] - front) * deep])
            n = n / [wide, 1, deep]
            m.add(material, v, n / np.linalg.norm(n, axis=1, keepdims=True), uv * SCALE[material], f - start, colour)
            start += len(v)


def oval(c, u, w, h):
    a = np.linspace(0, 2 * np.pi, 33)[:-1]
    return Polygon(np.column_stack([c + w * np.cos(a), u + h * np.sin(a)]))


def tower(m, c, d0, outer):
    """c = centre along the front, d0 = front plane; outer = side facing away from the axis (-1 or 1)."""
    h = TOWER / 2
    a, b, d1 = c - h, c + h, d0 + TOWER
    m.box("pinksmooth", a - 0.18, b + 0.18, -1.5, 0.75, d0 - 0.18, d1)
    m.box("pinksmooth", a - 0.1, b + 0.1, 0.75, 0.95, d0 - 0.1, d1)
    # Shaft, with openings cut in the front.
    window_hole = arch(c, 0.85, 12.6, 0.8, 11.0)
    wall = box(a, 0.9, b, 20.4).difference(window_hole)
    m.slab("pink", wall, d0, d0 + 0.6, back=False)
    m.slab("dark", window_hole, d0 + 0.9, d0 + 0.92, back=False)
    for t, normal in ((a, -1), (b, 1)):
        m.quad("pink", [[t, 0.9, d0], [t, 0.9, d1], [t, 20.4, d1], [t, 20.4, d0]], [normal, 0, 0], [[d0, 0.9], [d1, 0.9], [d1, 20.4], [d0, 20.4]])
    m.quad("pink", [[a, 15, d1], [b, 15, d1], [b, 20.4, d1], [a, 20.4, d1]], [0, 0, 1], [[a, 15], [b, 15], [b, 20.4], [a, 20.4]])
    # Balcony cornice under the arched window.
    m.box("pinksmooth", a - 0.08, b + 0.08, 8.3, 8.55, d0 - 0.08, d0 + 0.3)
    m.cornice(a, b, 9.2, 10.15, d0, 0.75, brackets=True, back=TOWER)
    m.box("pinksmooth", a - 0.85, b + 0.85, 10.15, 10.27, d0 - 0.85, d1)
    m.tint = {"wood": DOOR}
    balusters(m, c - 0.85, c + 0.85, 11.0, 11.7, d0 + 0.1, 0.13, 0.025)
    m.box("wood", c - 0.85, c + 0.85, 11.68, 11.76, d0 + 0.06, d0 + 0.14)
    m.tint = {}
    m.slab("pinksmooth", arch(c, 1.12, 12.6, 1.07, 10.9).difference(window_hole), d0 - 0.13, d0, back=False)
    for t in (a + 0.35, c - 1.55, c + 1.55, b - 0.35):
        m.pilaster(t, 10.27, 14.0, d0, 0.5)
    for t in (c - 2.1, c + 2.1):
        m.slab("pinksmooth", arch(t, 0.42, 11.7, 0.4, 10.8).difference(arch(t, 0.32, 11.7, 0.3, 10.9)), d0 - 0.07, d0, back=False)
    m.cornice(a, b, 13.95, 14.35, d0, 0.28, back=TOWER)
    # Clock between scrolls and a broken pediment.
    dial = Point(c, 16.6).buffer(0.78, 24)
    m.slab("dark", dial, d0 - 0.1, d0, back=False)
    m.slab("pinksmooth", Point(c, 16.6).buffer(0.98, 24).difference(dial), d0 - 0.16, d0, back=False)
    m.tint = {"pinksmooth": PALE}
    for k in range(12):
        w = k * np.pi / 6
        m.box("pinksmooth", c + 0.63 * np.cos(w) - 0.03, c + 0.63 * np.cos(w) + 0.03, 16.6 + 0.63 * np.sin(w) - 0.06, 16.6 + 0.63 * np.sin(w) + 0.06, d0 - 0.12, d0 - 0.1, "k")
    m.box("pinksmooth", c - 0.025, c + 0.025, 16.6, 17.1, d0 - 0.13, d0 - 0.1, "k")
    m.box("pinksmooth", c, c + 0.36, 16.575, 16.625, d0 - 0.13, d0 - 0.1, "k")
    m.tint = {}
    for s in (-1, 1):
        m.scroll(c + s * 1.65, 15.2, d0, 0.55, s)
        m.scroll(c + s * 1.35, 16.1, d0, 0.35, s)
        m.slab("pinksmooth", Polygon([(c + s * 0.35, 17.95), (c + s * 1.5, 17.45), (c + s * 1.5, 17.7), (c + s * 0.35, 18.2)]), d0 - 0.2, d0, back=False)
        m.pinnacle(c + s * 2.45, d0 - 0.1, 14.35, 0.6)
    for t in (a + 0.45, c - 1.6, c + 1.6, b - 0.45):  # putlog holes, black dots in every photo
        for u in (15.6, 17.9):
            m.box("dark", t - 0.09, t + 0.09, u, u + 0.2, d0 - 0.01, d0, "k")
    m.cornice(a, b, 18.55, 20.35, d0, 1.05, brackets=True, back=TOWER)
    m.box("pinksmooth", a - 1.15, b + 1.15, 20.35, 20.5, d0 - 1.15, d1 + 0.3)

    # Belfry: four faces, each with an oval opening.
    e = h - 0.15
    dc = d0 + h
    hole = oval(0, 24.0, 1.12, 1.55)
    for turn in range(4):
        face = Stone()
        face.lift = 0.0
        wall = box(-e, 20.5, e, 27.3).difference(hole)
        face.slab("pink", wall, -e, -e + 0.7)
        face.slab("dark", box(-e + 0.7, 20.5, e - 0.7, 27.3).difference(hole), -e + 0.71, -e + 0.73)
        face.slab("pinksmooth", oval(0, 24.0, 1.38, 1.82).difference(hole), -e - 0.14, -e, back=False)
        face.box("pinksmooth", -e - 0.1, e + 0.1, 20.5, 21.3, -e - 0.12, -e, "k")
        for t in (-e + 0.28, -e + 0.95, e - 0.95, e - 0.28):
            face.pilaster(t, 21.3, 26.7, -e, 0.46)
        for s in (-1, 1):
            face.scroll(s * 1.35, 25.85, -e, 0.28, s)
            face.scroll(s * 1.35, 22.1, -e, 0.28, s)
        face.cornice(-e, e, 26.6, 27.55, -e, 0.55, brackets=True)
        graft(m, face, c, dc, turn * np.pi / 2)
    m.box("dark", c - e + 0.7, c + e - 0.7, 20.5, 20.55, dc - e + 0.7, dc + e - 0.7)
    m.box("dark", c - e + 0.7, c + e - 0.7, 27.2, 27.3, dc - e + 0.7, dc + e - 0.7)
    m.box("pinksmooth", c - e - 0.5, c + e + 0.5, 27.4, 27.6, dc - e - 0.5, dc + e + 0.5)
    m.tint = {"metal": linear(92, 98, 84) / linear(235, 235, 235)}  # bell and its beam
    m.turned("metal", c, dc, [(0.6, 23.42), (0.62, 23.45), (0.42, 23.9), (0.34, 24.45), (0.24, 24.72), (0.02, 24.75)], 18)
    m.tint = {}
    m.box("dark", c - e + 0.6, c + e - 0.6, 24.75, 25.0, dc - 0.13, dc + 0.13)
    # Octagonal drum with round windows, corner turrets, dome and lantern.
    angle = np.linspace(0, 2 * np.pi, 9) + np.pi / 8
    for p, q in zip(angle, angle[1:]):
        face, mid = Stone(), (p + q) / 2
        width = 2.05 * np.tan(np.pi / 8)
        opening = arch(0, 0.42, 29.1, 0.42, 28.3)
        face.slab("pink", box(-width, 27.6, width, 30.45).difference(opening), -2.05, -1.65)
        face.slab("pinksmooth", arch(0, 0.56, 29.1, 0.56, 28.2).difference(opening), -2.13, -2.05, back=False)
        face.cornice(-width, width, 30.3, 30.9, -2.05, 0.32, sides=(False, False))
        graft(m, face, c, dc, mid + np.pi / 2)
    for st in (-1, 1):
        for sd in (-1, 1):
            x, y = c + st * (e - 0.55), dc + sd * (e - 0.55)
            for k in range(4):
                w = k * np.pi / 2 + np.pi / 4
                m.box("pinksmooth", x + 0.42 * np.cos(w) - 0.14, x + 0.42 * np.cos(w) + 0.14, 27.6, 29.35, y + 0.42 * np.sin(w) - 0.14, y + 0.42 * np.sin(w) + 0.14)
            m.box("dark", x - 0.25, x + 0.25, 27.6, 29.3, y - 0.25, y + 0.25)
            m.cornice(x - 0.48, x + 0.48, 29.3, 29.75, y - 0.48, 0.18, back=1.14)
            m.pinnacle(x, y, 29.75, 0.85)
    for k in range(8):
        w = angle[k]
        m.pinnacle(c + 2.05 * np.cos(w), dc + 2.05 * np.sin(w), 30.85, 0.55)
    m.tint = {"pinksmooth": linear(196, 184, 172) / STONE}
    m.dome(c, dc, 30.85, 2.05, 2.35)
    m.tint = {}
    m.turned("pinksmooth", c, dc, [(0.62, 33.0), (0.62, 33.2), (0.42, 33.3), (0.42, 33.75), (0.62, 33.85), (0.55, 34.0), (0.3, 34.2), (0.1, 34.3)], 12)
    m.tint = {"metal": linear(60, 56, 50) / linear(235, 235, 235)}
    m.cross(c, dc, 34.25, 1.3)
    m.tint = {}


def graft(m, part, t, d, turn):
    """Copy a small model into m, turned about its own upright axis."""
    c, s = np.cos(turn), np.sin(turn)
    spin = lambda p: np.column_stack([p[:, 0] * c - p[:, 2] * s, p[:, 1], p[:, 0] * s + p[:, 2] * c])
    for material, q in part.parts.items():
        for v, n, uv, f, colour, start in zip(q["v"], q["n"], q["uv"], q["f"], q["c"], np.cumsum([0] + [len(x) for x in q["v"]])):
            from arcade import SCALE
            m.add(material, spin(v) + [t, 0, d], spin(n), uv * SCALE[material], f - start, colour)


def centre(m):
    """The carved front between the towers: three storeys under one great arch."""
    a, b, d = T0 + TOWER, T1 - TOWER, FRONT + 0.9
    c = AXIS
    door = arch(c, 1.75, 5.0, 1.55, 0.0)
    middle = arch(c, 0.95, 14.0, 0.85, 11.4)
    sides = [arch(c + s * 3.45, 0.62, 13.6, 0.55, 12.2) for s in (-1, 1)]
    statue = m.niche(c, 0.55, 8.2, 10.35, d - 0.35, 0.5)
    crown = []
    wall = box(a, -1, b, 20.4).union(Point(c, 18.6).buffer(5.05, 40).intersection(box(a, 18, b, 30)))
    for hole in (door, middle, statue, *sides):
        wall = wall.difference(hole)
    m.slab("pink", wall, d, d + 0.8, back=True)
    m.slab("glass", middle, d + 0.35, d + 0.37, back=False)
    for hole in sides:
        m.slab("glass", hole, d + 0.35, d + 0.37, back=False)
    m.tint = {"pinksmooth": linear(120, 124, 112) / STONE}
    for t in np.linspace(c - 0.95, c + 0.95, 4):
        m.box("pinksmooth", t - 0.03, t + 0.03, 11.4, 14.8, d + 0.28, d + 0.34, "k")
    for u in np.linspace(11.4, 14.0, 5):
        m.box("pinksmooth", c - 0.95, c + 0.95, u - 0.03, u + 0.03, d + 0.28, d + 0.34, "k")
    m.tint = {}
    # Door: green, studded, in two leaves.
    m.tint = {"wood": DOOR}
    m.slab("wood", door, d + 0.45, d + 0.5, back=False)
    for t in (c - 1.7, c - 0.07, c + 0.07, c + 1.7):
        m.box("wood", t - 0.06, t + 0.06, 0, 5.6, d + 0.38, d + 0.45, "k")
    for u in (0.05, 1.9, 3.4, 4.9):
        m.box("wood", c - 1.75, c + 1.75, u, u + 0.14, d + 0.38, d + 0.45, "k")
    m.tint = {"wood": STUD}
    for t in np.linspace(c - 1.45, c + 1.45, 8):
        for u in np.linspace(0.5, 5.6, 9):
            m.box("wood", t - 0.05, t + 0.05, u - 0.05, u + 0.05, d + 0.4, d + 0.45, "k")
    m.tint = {}
    m.slab("pinksmooth", arch(c, 2.2, 5.0, 2.0, 0.0).difference(door), d - 0.18, d + 0.02, back=False)
    for r in (2.35,):
        m.slab("pinksmooth", arch(c, r + 0.12, 5.0, 2.27, 0).difference(arch(c, r, 5.0, 2.15, 0)), d - 0.24, d, back=False)
    # Steps.
    for k in range(3):
        m.box("pinksmooth", a - 0.2, b + 0.2, -0.8, 0.45 - k * 0.15, FRONT - 0.4 - 0.4 * k, d + 0.9, "b")

    front = d - 0.55  # plane of the free columns
    lower, upper = (1.7, 7.5), (9.3, 14.3)
    m.box("pinksmooth", a, c - 2.55, 0, 1.7, front - 0.35, d, "bk")
    m.box("pinksmooth", c + 2.55, b, 0, 1.7, front - 0.35, d, "bk")
    for s in (-1, 1):
        for x in (2.62, 3.05, 4.62):
            m.column(c + s * x, *lower, front, 0.22)
        for x in (2.45, 2.88, 4.4, 4.78):
            m.column(c + s * x, *upper, front + 0.12, 0.17)
        x0, x1 = sorted((c + s * 3.35, c + s * 4.3))
        # White cross panels beside the door.
        m.carving(x0, x1, 1.9, 7.2, d, 5 + s)
        m.tint = {"pinksmooth": PALE}
        m.box("pinksmooth", x0 + 0.05, x1 - 0.05, 1.95, 2.1, d - 0.25, d - 0.05, "k")
        for x in (x0 + 0.1, x1 - 0.1):
            m.turned("pinksmooth", x, d - 0.16, [(0.07, 2.1), (0.06, 2.3), (0.055, 4.4), (0.09, 4.6)], 8)
        m.box("pinksmooth", x0 + 0.42, x1 - 0.42, 2.2, 5.0, d - 0.2, d - 0.05, "k")
        m.box("pinksmooth", x0 + 0.2, x1 - 0.2, 4.0, 4.16, d - 0.2, d - 0.05, "k")
        for inset, low, high in ((0.02, 4.6, 4.75), (0.16, 4.75, 5.0), (0.3, 5.0, 5.3)):  # stepped frame
            m.slab("pinksmooth", box(x0 + inset, low, x1 - inset, high).difference(box(x0 + inset + 0.09, low - 1, x1 - inset - 0.09, high - 0.09)), d - 0.22, d - 0.05, back=False)
        m.tint = {}
        # Entablatures break forward over the columns.
        for (u0, u1), out in (((7.5, 8.15), 0.3), ((14.3, 14.95), 0.28)):
            q0, q1 = sorted((c + s * 2.3, c + s * 5.05))
            m.cornice(q0, q1, u0, u1, front - 0.1, out, back=0.9)
        q0, q1 = sorted((c + s * 2.2, c + s * 5.05))
        m.box("pinksmooth", q0, q1, 8.15, 9.3, front - 0.1, d, "k")
        m.carving(q0 + 0.1, q1 - 0.1, 8.35, 9.15, front - 0.1, 20 + s)
        # Window, niche and relief of the second storey.
        m.slab("pinksmooth", arch(c + s * 3.62 - s * 0.17, 0.78, 13.6, 0.72, 12.05).difference(sides[(s + 1) // 2]), d - 0.12, d, back=False)
        m.niche(c + s * 3.55, 0.5, 9.6, 11.2, d - 0.02, 0.02)
        m.slab("pinksmooth", Polygon([(c + s * 3.55 - 0.75, 11.45), (c + s * 3.55 + 0.75, 11.45), (c + s * 3.55, 11.95)]), d - 0.2, d, back=False)
        p0, p1 = sorted((c + s * 1.2, c + s * 2.15))
        m.carving(p0, p1, 11.2, 14.0, d, 40 + s)
        # Broken arch that springs over the door.
        w = np.linspace(0.18, 1.08, 9)
        curve = [np.column_stack([c + s * r * np.cos(w), 7.55 + (r * 1.15) * np.sin(w)]) for r in (2.05, 2.55)]
        m.slab("pinksmooth", Polygon(np.concatenate([curve[0], curve[1][::-1]])), front - 0.35, d, back=False)
        # Third storey: pilasters and scrolls inside the great arch.
        m.pilaster(c + s * 2.35, 14.95, 18.9, d, 0.5, 0.3)
        m.column(c + s * 1.0, 15.6, 18.6, d - 0.25, 0.13)
        m.column(c + s * 1.45, 15.6, 18.6, d - 0.2, 0.13)
        m.shell(c + s * 2.95, 15.35, d, 1.35, s)
        m.pinnacle(c + s * 1.95, d - 0.3, 15.0, 0.95)  # urns
        m.pinnacle(c + s * 3.9, d - 0.3, 15.0, 0.8)
        m.carving(*sorted((c + s * 2.55, c + s * 4.9)), 10.95, 11.6, d, 70 + s)
        m.carving(*sorted((c + s * 2.7, c + s * 4.5)), 7.0, 7.45, d - 0.02, 80 + s)
        m.scroll(c + s * 3.2, 17.0, d, 0.42, -s)
        r0, r1 = sorted((c + s * 1.65, c + s * 2.05))
        m.carving(r0, r1, 15.2, 18.6, d, 60 + s)
    m.slab("pinksmooth", arch(c, 1.3, 14.0, 1.2, 11.2).difference(middle), d - 0.22, d, back=False)
    m.cornice(c - 1.5, c + 1.5, 10.75, 11.2, d, 0.3)
    m.cornice(c - 1.0, c + 1.0, 7.6, 8.1, d - 0.35, 0.3)
    m.slab("pinksmooth", box(c - 1.05, 8.1, c + 1.05, 10.7).difference(statue), d - 0.35, d, back=False)
    m.tint = {"pinksmooth": PALE}  # the white statue
    m.turned("pinksmooth", c, d - 0.08, [(0.24, 8.25), (0.22, 8.9), (0.15, 9.3), (0.2, 9.6), (0.08, 9.72), (0.11, 9.85), (0.02, 10.0)], 10)
    m.tint = {}
    m.niche(c, 0.6, 15.5, 17.9, d - 0.04, 0.03)
    m.cornice(c - 1.7, c + 1.7, 18.6, 18.95, d, 0.35)
    m.carving(c - 1.2, c + 1.2, 19.0, 20.6, d, 77)
    # The great arch, carrying the tower cornice up and over: three bands and brackets.
    angle = np.linspace(0, np.pi, 41)
    band = lambda r0, r1, u, lift: Polygon(np.concatenate([np.column_stack([c + r0 * np.cos(angle), u + r0 * lift * np.sin(angle)]), np.column_stack([c + r1 * np.cos(angle), u + r1 * lift * np.sin(angle)])[::-1]]))
    inside = box(a - 0.05, 14.5, b + 0.05, 27)
    m.slab("pinksmooth", band(4.1, 4.45, 16.4, 0.98).intersection(inside), d - 0.4, d, back=False)
    m.slab("pinksmooth", band(3.55, 3.75, 16.7, 1.0).intersection(inside), d - 0.25, d, back=False)
    for r0, r1, out in ((4.3, 4.6, 0.45), (4.6, 4.85, 0.8), (4.85, 5.1, 1.5), (5.1, 5.25, 1.75)):
        m.slab("pinksmooth", band(r0, r1, 18.55, 0.98).intersection(box(a - 0.05, 18.4, b + 0.05, 30)), d - out, d + 0.8, back=False)
    for w in np.linspace(0.32, np.pi - 0.32, 13):
        p, q = np.array([np.cos(w), 0.98 * np.sin(w)]), np.array([-np.sin(w), np.cos(w)]) * 0.14
        ring = [np.array([c, 18.55]) + p * 4.45 - q, np.array([c, 18.55]) + p * 4.45 + q, np.array([c, 18.55]) + p * 4.85 + q, np.array([c, 18.55]) + p * 4.85 - q]
        m.slab("pinksmooth", Polygon(ring), d - 1.25, d - 0.4, back=False)
    # Crest and cross on top; 23.69 m is the surveyed height of the arch.
    m.slab("pinksmooth", arch(c, 1.35, 23.9, 1.15, 23.6), d - 0.5, d + 0.4)
    m.slab("pinksmooth", Point(c, 24.3).buffer(0.5, 12), d - 0.62, d - 0.5, back=False)
    for s in (-1, 1):
        m.scroll(c + s * 1.35, 24.0, d - 0.5, 0.35, s)
    m.tint = {"pinksmooth": np.array([0.35, 0.33, 0.33])}
    m.cross(c, d - 0.05, 25.0, 1.5, "pinksmooth")
    m.tint = {}
    for s in (-1, 1):  # turrets between arch and towers
        x, y = c + s * 4.35, d + 1.6
        m.box("pink", x - 0.75, x + 0.75, 19, 22.6, y - 0.75, y + 0.75)
        m.cornice(x - 0.75, x + 0.75, 22.6, 22.95, y - 0.75, 0.18, back=1.7)
        for k in range(4):
            w = k * np.pi / 2 + np.pi / 4
            m.box("pinksmooth", x + 0.62 * np.cos(w) - 0.18, x + 0.62 * np.cos(w) + 0.18, 22.95, 25.0, y + 0.62 * np.sin(w) - 0.18, y + 0.62 * np.sin(w) + 0.18)
        m.cornice(x - 0.65, x + 0.65, 25.0, 25.5, y - 0.65, 0.25, back=1.55)
        m.pinnacle(x, y, 25.5, 1.15)
    return crown


def body(m):
    """Nave, transept and dome: footprint mapped, heights from the satellite median and photos."""
    a, b = T0 - 0.2, T1 - 0.9
    nave = [("pink", a, b, FRONT + TOWER, 34.0, 16.6), ("pink", 0.2, 6.6, 0.3, 34.0, 9.2)]
    for material, t0, t1, d0, d1, top in nave:
        for t, s in ((t0, -1), (t1, 1)):
            m.quad(material, [[t, -1.5, d0], [t, -1.5, d1], [t, top, d1], [t, top, d0]], [s, 0, 0], [[d0, 0], [d1, 0], [d1, top], [d0, top]])
        m.quad(material, [[t0, -1.5, d1], [t1, -1.5, d1], [t1, top, d1], [t0, top, d1]], [0, 0, 1], [[t0, 0], [t1, 0], [t1, top], [t0, top]])
    for t, s in ((a, -1), (b, 1)):  # buttresses with pinnacles
        for d in np.arange(6, 34, 6.5):
            m.box("pink", *sorted((t, t + s * 0.9)), -1.5, 14.2, d, d + 1.3, "b")
            m.pinnacle(t + s * 0.4, d + 0.65, 14.2, 1.1)
    m.cornice(a, b, 16.1, 16.7, FRONT + TOWER + 0.1, 0.35, back=34 - FRONT - TOWER)
    c, half = (a + b) / 2, (b - a) / 2
    vault = np.linspace(0, np.pi, 17)
    x, y = c - half * np.cos(vault), 16.7 + 2.6 * np.sin(vault)
    d0, d1 = FRONT + 1.6, 34.0
    v = np.concatenate([np.c_[x, y, np.full(17, d)] for d in (d0, d1)])
    n = np.tile(np.c_[-np.cos(vault) * 2.6, np.sin(vault) * half, np.zeros(17)] / half, (2, 1))
    k = np.arange(16)
    m.tint = {"pinksmooth": np.array([0.95, 0.95, 0.95])}
    m.add("pinksmooth", v, n / np.linalg.norm(n, axis=1, keepdims=True), v[:, [0, 2]], np.concatenate([np.c_[k, k + 1, k + 18], np.c_[k, k + 18, k + 17]]))
    # Transept, drum, ribbed dome and lantern.
    dc, r = 27.5, 6.1
    m.box("pink", c - 9.6, c + 9.6, -1.5, 17.6, dc - 7, dc + 7, "b")
    m.tint = {}
    m.turned("pink", c, dc, [(r, 17), (r, 21.2)], 32)
    m.turned("pinksmooth", c, dc, [(r, 21.0), (r + 0.25, 21.15), (r + 0.25, 21.35), (r + 0.55, 21.6), (r + 0.55, 21.8), (r, 21.85)], 32)
    for k in range(8):
        w = k * np.pi / 4
        part = Stone()
        part.slab("dark", arch(0, 0.6, 19.9, 0.6, 18.6), -r - 0.04, -r, back=False)
        part.slab("pinksmooth", arch(0, 0.85, 19.9, 0.85, 18.4).difference(arch(0, 0.6, 19.9, 0.6, 18.6)), -r - 0.12, -r + 0.1, back=False)
        graft(m, part, c, dc, w)
    m.tint = {"pinksmooth": linear(192, 184, 166) / STONE}
    m.dome(c, dc, 21.8, r, 5.4, 16)
    m.tint = {}
    m.turned("pinksmooth", c, dc, [(1.3, 27.0), (1.3, 27.3), (0.95, 27.35), (0.95, 28.9), (1.25, 29.05), (1.2, 29.2), (0.8, 29.8), (0.2, 30.2), (0.25, 30.4), (0.02, 30.7)], 16)
    for k in range(8):
        w = k * np.pi / 4
        m.box("dark", c + 0.93 * np.cos(w) - 0.17, c + 0.93 * np.cos(w) + 0.17, 27.5, 28.7, dc + 0.93 * np.sin(w) - 0.17, dc + 0.93 * np.sin(w) + 0.17)


def portal(m, c, d, half=1.25, top=8.6):
    """Side chapel doorway: door between columns, small storey with niches and an arched window above."""
    door = arch(c, half, 3.0, half, 0.0)
    light = arch(c, 0.62, top - 1.3, 0.62, top - 2.9)
    m.tint = {"wood": DOOR}
    m.slab("wood", door, d + 0.3, d + 0.34, back=False)
    m.tint = {"wood": STUD}
    for t in np.linspace(c - half + 0.2, c + half - 0.2, 6):
        for u in np.linspace(0.3, 3.8, 7):
            if door.contains(Point(t, u)):
                m.box("wood", t - 0.045, t + 0.045, u - 0.045, u + 0.045, d + 0.25, d + 0.3, "k")
    m.tint = {"wood": DOOR}
    m.box("wood", c - 0.04, c + 0.04, 0, 3 + half, d + 0.24, d + 0.3, "k")
    m.tint = {}
    m.slab("glass", light, d + 0.3, d + 0.32, back=False)
    m.slab("pinksmooth", arch(c, half + 0.25, 3.0, half + 0.25, 0).difference(door), d - 0.14, d + 0.02, back=False)
    m.slab("pinksmooth", arch(c, 0.85, top - 1.3, 0.85, top - 3.0).difference(light), d - 0.18, d, back=False)
    for s in (-1, 1):
        m.box("pinksmooth", c + s * (half + 0.55) - 0.27, c + s * (half + 0.55) + 0.27, 0, 1.1, d - 0.6, d, "k")
        m.column(c + s * (half + 0.55), 1.1, 4.5, d - 0.35, 0.17)
        m.niche(c + s * (half + 0.15), 0.27, 5.4, 6.7, d - 0.02, 0.02)
        for x in (half - 0.3, half + 0.6):
            m.column(c + s * x, 5.15, 7.2, d - 0.2, 0.1)
        m.pinnacle(c + s * (half + 0.6), d - 0.2, 7.5, 0.6)
    m.cornice(c - half - 0.85, c + half + 0.85, 4.5, 5.1, d - 0.3, 0.35, back=0.5)
    m.cornice(c - half - 0.75, c + half + 0.75, 7.2, 7.5, d - 0.15, 0.22, back=0.3)
    return [door, light]


def loreto(m):
    """4.01: chapel on the left, rubble corner and curved gable."""
    d, t = 0.0, np.linspace(0, LEFT, 33)
    top = np.where(t < 3.7, 9.29 + t * 0.27, 10.29 + 1.2 * np.sin(np.clip((t - 3.7) / 7.4, 0, 1) * np.pi))
    wall = Polygon([(LEFT, -1.5), *np.column_stack([t, top])[::-1], (0, -1.5)])
    for hole in portal(m, 6.6, d, 1.5, 9.2):
        wall = wall.difference(hole)
    m.slab("pink", wall, d, d + 0.6, back=False)
    for k in range(len(t) - 1):
        m.slab("pinksmooth", Polygon([(t[k], top[k]), (t[k + 1], top[k + 1]), (t[k + 1], top[k + 1] + 0.35), (t[k], top[k] + 0.35)]), d - 0.4, d + 0.8, back=False)


def san_ignacio(m):
    """4.03: chapel on the right, plain ashlar wall 12.8 m high."""
    d, a, b = FRONT + 1.2, RIGHT, 42.9
    wall = box(a, -1.5, b, 12.45)
    for hole in portal(m, a + 3.2, d, 1.25, 9.2):
        wall = wall.difference(hole)
    m.slab("pink", wall, d, d + 0.6, back=False)
    m.cornice(a, b, 12.3, 12.78, d, 0.3, sides=(False, True), back=14)
    m.pilaster(b - 0.5, 0, 10.4, d, 1.0, 0.5, "pink")
    m.pinnacle(b - 0.5, d - 0.25, 10.4, 1.0)
    m.quad("pink", [[b, -1.5, d], [b, -1.5, d + 14], [b, 12.4, d + 14], [b, 12.4, d]], [1, 0, 0], [[0, 0], [14, 0], [14, 12], [0, 12]])
    m.quad("pinksmooth", [[a, 12.7, d], [b, 12.7, d], [b, 12.7, d + 14], [a, 12.7, d + 14]], [0, 1, 0], [[0, 0], [8, 0], [8, 14], [0, 14]])
    # Whitewashed dome with a lantern, seen in photographs above the chapel; size and place by eye.
    m.tint = {"pinksmooth": linear(226, 222, 214) / STONE}
    x, y = a + 5.2, d + 9.0
    m.turned("pinksmooth", x, y, [(2.9, 12.6), (2.9, 13.7), (3.05, 13.8), (3.05, 14.0), (2.8, 14.02)], 28)
    m.dome(x, y, 14.0, 2.8, 2.2, 8)
    m.turned("pinksmooth", x, y, [(0.7, 16.0), (0.7, 16.2), (0.5, 16.25), (0.5, 17.3), (0.72, 17.4), (0.6, 17.6), (0.25, 17.95), (0.08, 18.1), (0.1, 18.4), (0.01, 18.5)], 12)
    m.tint = {}


def paraninfo(m):
    """4.04: the old university front, two storeys of columns under a curved gable (15 m)."""
    d, a, b = FRONT + 0.9, 38.0, 51.2
    c = (a + b) / 2
    door = arch(c, 1.45, 3.2, 1.35, 0.0)
    low = [arch(c + s * 4.7, 0.62, 3.3, 0.55, 2.0) for s in (-1, 1)]
    high = [arch(c + s * 4.7, 0.62, 9.3, 0.6, 8.2) for s in (-1, 1)]
    main = arch(c, 0.85, 9.1, 0.85, 7.7)
    gable = [(b, 11.3), (c + 3.0, 11.3), (c + 2.9, 12.8), (c + 1.9, 13.0), (c + 1.5, 14.2), (c + 0.8, 14.8), (c, 15.0)]
    outline = Polygon([(a, -1.5), (b, -1.5), *gable, *[(2 * c - x, y) for x, y in gable[::-1]]])
    wall = outline
    for hole in (door, main, *low, *high):
        wall = wall.difference(hole)
    m.slab("pink", wall, d, d + 0.7)
    for hole in (*high, main):
        m.slab("pinksmooth", hole, d + 0.3, d + 0.32, back=False)
    for hole in low:
        m.slab("dark", hole, d + 0.3, d + 0.32, back=False)
        x = hole.centroid.x
        for t in np.linspace(x - 0.5, x + 0.5, 5):
            m.box("wood", t - 0.015, t + 0.015, 2.0, 3.8, d + 0.02, d + 0.05)
        for u in np.linspace(2.1, 3.7, 6):
            m.box("wood", x - 0.6, x + 0.6, u - 0.015, u + 0.015, d + 0.02, d + 0.05)
    m.tint = {"wood": DOOR}
    m.slab("wood", door, d + 0.35, d + 0.4, back=False)
    for t in (c - 1.38, c - 0.05, c + 0.05, c + 1.38):
        m.box("wood", t - 0.05, t + 0.05, 0, 4.0, d + 0.28, d + 0.35, "k")
    for u in (0.05, 1.3, 2.5, 3.6):
        m.box("wood", c - 1.45, c + 1.45, u, u + 0.12, d + 0.28, d + 0.35, "k")
    m.tint = {}
    m.slab("pinksmooth", arch(c, 1.85, 3.2, 1.75, 0).difference(door), d - 0.2, d, back=False)
    for t0, t1 in ((a, c - 2.0), (c + 2.0, b)):
        m.box("pinksmooth", t0, t1, -1.5, 1.35, d - 0.55, d, "bk")
    for s in (-1, 1):
        for x in (2.35, 3.05, 3.55, 5.9, 6.3):
            m.column(c + s * x, 1.35, 5.75, d - 0.3, 0.17)
            m.column(c + s * x, 7.1, 10.3, d - 0.25, 0.15)
            m.pinnacle(c + s * x, d - 0.15, 11.5, 0.62)
        q0, q1 = sorted((c + s * 2.05, c + s * 6.6))
        m.cornice(q0, q1, 5.75, 6.35, d - 0.25, 0.32, back=0.5)
        m.box("pinksmooth", q0, q1, 6.35, 7.1, d - 0.4, d, "k")
        m.carving(q0 + 0.1, q1 - 0.1, 6.45, 7.0, d - 0.4, 90 + s)
        m.cornice(q0, q1, 10.3, 11.4, d - 0.2, 0.35, back=0.6)
        x = c + s * 4.7  # curved gable over each side bay
        m.slab("pink", arch(x, 1.3, 11.4, 1.15, 11.3), d - 0.05, d + 0.6)
        m.slab("pinksmooth", arch(x, 1.45, 11.4, 1.32, 11.4).difference(arch(x, 1.15, 11.4, 1.0, 11.0)), d - 0.35, d + 0.65)
        m.shell(x - s * 0.02, 11.45, d - 0.05, 0.62, 1)
        m.shell(x + s * 0.02, 11.45, d - 0.05, 0.62, -1)
        m.pinnacle(x, d - 0.05, 12.7, 0.85)
        for x in (2.7, 4.0, 5.45):
            m.diamonds(c + s * x, 1.5, 5.6, d)
            m.diamonds(c + s * x, 7.3, 10.2, d, 0.15)
        for hole, base in ((low[(s + 1) // 2], 2.0), (high[(s + 1) // 2], 8.2)):
            x = c + s * 4.7
            m.slab("pinksmooth", hole.buffer(0.18, join_style="mitre").difference(hole), d - 0.12, d, back=False)
            m.box("pinksmooth", x - 0.9, x + 0.9, base - 0.35, base - 0.15, d - 0.25, d, "k")
            if base < 5:
                m.slab("pinksmooth", Polygon([(x - 0.95, 4.35), (x + 0.95, 4.35), (x, 5.2)]).difference(Polygon([(x - 0.65, 4.45), (x + 0.65, 4.45), (x, 5.0)])), d - 0.2, d, back=False)
            else:
                m.slab("pinksmooth", arch(x, 1.05, 10.9, 0.9, 10.8).difference(arch(x, 0.75, 10.9, 0.62, 10.7)), d - 0.35, d + 0.3, back=False)
        w = np.linspace(0.1, 1.1, 9)
        curve = [np.column_stack([c + s * r * np.cos(w), 5.7 + r * 1.05 * np.sin(w)]) for r in (1.75, 2.15)]
        m.slab("pinksmooth", Polygon(np.concatenate([curve[0], curve[1][::-1]])), d - 0.5, d, back=False)
        m.column(c + s * 1.35, 7.4, 10.4, d - 0.2, 0.13)
        g0, g1 = sorted((c + s * 1.0, c + s * 2.2))
        m.carving(g0, g1, 11.3, 12.7, d, 95 + s)
        edge = [(c + s * abs(x - c), y) for x, y in gable[1:]]
        for p, q in zip(edge, edge[1:]):
            m.slab("pinksmooth", Polygon([p, q, (q[0], q[1] + 0.28), (p[0], p[1] + 0.28)]).buffer(0.02), d - 0.35, d + 0.75, back=False)
        for x, u, size in ((2.95, 13.05, 0.85), (1.85, 13.3, 0.75), (1.2, 14.7, 0.6)):
            m.pinnacle(c + s * x, d + 0.1, u, size)
    m.carving(c - 0.8, c + 0.8, 5.4, 7.2, d - 0.15, 99)
    m.slab("pinksmooth", main.buffer(0.2, join_style="mitre").difference(main), d - 0.15, d, back=False)
    m.niche(c, 0.6, 11.4, 13.2, d - 0.02, 0.02)
    m.pinnacle(c, d + 0.1, 15.2, 1.1)
    for t, s in ((a, -1), (b, 1)):
        m.quad("pink", [[t, -1.5, d], [t, -1.5, d + 16], [t, 9.5, d + 16], [t, 9.5, d]], [s, 0, 0], [[0, 0], [16, 0], [16, 11], [0, 11]])
    m.box("pink", b, b + 1.9, -1.5, 9.8, d - 0.3, d + 3)
    m.pinnacle(b + 0.7, d + 0.2, 9.8, 0.9)
    m.tiles(a, b, 9.4, 11.0, d + 0.7, d + 8, coarse=2)
    m.tiles(a, b, 9.4, 11.0, d + 15.4, d + 8, coarse=2)


def split_edges(v, faces, extra, limit):
    """Halve long edges until none exceeds limit. Shared edges split alike, so no cracks open."""
    for _ in range(9):
        a, b = faces, np.roll(faces, -1, 1)
        long = np.linalg.norm(v[a] - v[b], axis=2) > limit
        if not long.any():
            break
        middle = np.full(faces.shape, -1)
        middle[long] = len(v) + np.arange(long.sum())
        v, extra = np.concatenate([v, (v[a[long]] + v[b[long]]) / 2]), np.concatenate([extra, (extra[a[long]] + extra[b[long]]) / 2])
        out = [faces[~long.any(1)]]
        for first in range(3):  # turn each face so that its split edges come first
            f, w, s = np.roll(faces, -first, 1), np.roll(middle, -first, 1), np.roll(long, -first, 1)
            one = s[:, 0] & ~s[:, 1] & ~s[:, 2]
            out += [np.column_stack([f[one, 0], w[one, 0], f[one, 2]]), np.column_stack([w[one, 0], f[one, 1], f[one, 2]])]
            two = s[:, 0] & s[:, 1] & ~s[:, 2]
            out += [np.column_stack([w[two, 0], f[two, 1], w[two, 1]]), np.column_stack([f[two, 0], w[two, 0], w[two, 1]]), np.column_stack([f[two, 0], w[two, 1], f[two, 2]])]
        k = long.all(1)
        f, w = faces[k], middle[k]
        out += [np.column_stack([f[:, 0], w[:, 0], w[:, 2]]), np.column_stack([w[:, 0], f[:, 1], w[:, 1]]), np.column_stack([w[:, 1], f[:, 2], w[:, 2]]), w]
        faces = np.concatenate(out)
    return v, faces, extra


def shade_recesses(m, step=0.1):
    """Darken what lies deeper than its surroundings, from a depth picture of the whole front.

    The front stands in shade under the scan's sun, so without this its carving would hardly show.
    """
    merged = {}
    for name, q in m.parts.items():
        merged[name] = [np.concatenate(q[k]) for k in ("v", "f", "n", "uv", "c")]
    random = np.random.default_rng(0)
    deepest = FRONT + 6.0
    depth = np.full((int(60 / step), int(40 / step)), deepest)
    for name, (v, f, *_) in merged.items():
        tri = v[f] - [0, m.lift, 0]
        tri = tri[tri[:, :, 2].min(1) < deepest]
        area = np.linalg.norm(np.cross((tri[:, 1] - tri[:, 0]) * [1, 1, 0], (tri[:, 2] - tri[:, 0]) * [1, 1, 0]), axis=1) / 2
        k = np.repeat(np.arange(len(tri)), (area / step**2 * 6).astype(int) + 3)
        a, b = random.random((2, len(k)))
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        p = tri[k, 0] + (tri[k, 1] - tri[k, 0]) * a[:, None] + (tri[k, 2] - tri[k, 0]) * b[:, None]
        i, j = (p[:, 0] / step).astype(int), (p[:, 1] / step).astype(int)
        ok = (p[:, 0] >= 0) & (i < depth.shape[0]) & (p[:, 1] >= 0) & (j < depth.shape[1])
        np.minimum.at(depth, (i[ok], j[ok]), p[ok, 2])
    around = [(gaussian_filter(np.minimum(depth, deepest), r / step), r) for r in (0.25, 0.7, 1.8)]
    # Ledges above also keep light out: look at the depth a little higher up.
    above = np.minimum.reduce([np.roll(depth, -k, 1) for k in range(3, 14)])
    for name in ("pink", "pinksmooth"):
        v, f, n, uv, c = merged[name]
        front = (v[f][:, :, 2].min(1) < FRONT + 4) & (n[f][:, :, 2].mean(1) < -0.3)
        extra = np.column_stack([n, uv, c])
        v2, f2, extra2 = split_edges(v, f[front], extra, 0.5)
        i, j = np.clip((v2[:, 0] / step).astype(int), 0, depth.shape[0] - 1), np.clip(((v2[:, 1] - m.lift) / step).astype(int), 0, depth.shape[1] - 1)
        hidden = sum(np.clip((v2[:, 2] - blur[i, j]) / (r * 0.9), 0, 1) * w for (blur, r), w in zip(around, (0.4, 0.42, 0.28)))
        hidden += np.clip((v2[:, 2] - above[i, j]) / 0.7, 0, 1) * 0.35
        used = np.zeros(len(v2), bool)
        used[f2] = True
        light = np.where(used, 1 - 0.8 * np.clip(hidden, 0, 0.95), 1.0)
        # Faces that are not part of the front keep their own, unshaded copies of the corners.
        rest = f[~front]
        v3, extra3 = np.concatenate([v2, v]), np.concatenate([extra2, extra])
        light = np.concatenate([light, np.ones(len(v))])
        faces = np.concatenate([f2, rest + len(v2)])
        m.parts[name] = {"v": [v3], "f": [faces], "n": [extra3[:, :3]], "uv": [extra3[:, 3:5]], "c": [extra3[:, 5:] * light[:, None]], "count": len(v3)}


MERCED = (-54.7, -187.2), (-0.792, -0.610), 66.2  # corner of the tower, way along the wall and its length
TRANSEPT = [(32.2, 14.85), (36.1, 14.95), (36.6, 15.25), (37.3, 15.68), (38.0, 16.02), (38.8, 16.3), (39.7, 16.48), (40.7, 16.55), (41.7, 16.48), (42.6, 16.3), (43.4, 16.02), (44.1, 15.68), (44.8, 15.2), (45.25, 15.0), (66.2, 15.1)]


def merced(textures, height):
    """La Merced: bell tower, side portal and long field-stone wall towards Plazoleta Espinar.

    Shapes were worked out from six photographs together (they agree to a few centimetres); the scale came from people at
    the wall and from what stands behind in the pictures, good to about 5 %. The photographs also show that the wall runs
    some 6 degrees off the mapped outline, in line with the south side of Calle Mantas. The wall beyond the second
    buttress and everything behind the wall are plain guesses.
    t runs along the wall from the tower, u is metres above the sill of the portal, d behind the wall.
    """
    from chapels import Church
    from ground import Local

    corner, along, length = np.array(MERCED[0]), np.array(MERCED[1]), MERCED[2]
    frame = Local(*corner, np.arctan2(along[1], along[0]))
    level = lambda t, d: float(height(*frame.at([float(t)], [float(d)]).T)[0])
    m, c = Church(), 16.7
    m.fine = {"pink": 1.35, "smooth": 1.5, "field": 1.0}
    m.lift = level(c, -0.6) + 0.12
    foot = level(0, -0.5) - m.lift - 1.0
    red, dark, field = (164, 132, 115), (86, 70, 65), (160, 133, 117)
    m.tone(pink=red, pinksmooth=red, smooth=(150, 126, 112), wood=(14, 104, 82))
    rubble = lambda *rgb: m.tint.__setitem__("field", linear(*rgb) / linear(181, 153, 136))
    rubble(*field)
    merced_tower(m, foot, red)

    # The long wall, a little higher towards the transept, whose gable swells in the middle.
    door, light = arch(c, 1.79, 4.1, 1.75, -0.2), arch(c, 1.29, 10.86, 1.29, 8.5)
    small, square = arch(9.85, 0.45, 3.75, 0.45, 3.0), box(9.5, 6.8, 10.2, 7.8)
    spouts = [(11.35, 9.35), (22.3, 9.4), (25.5, 9.6), (28.4, 10.0), (31.0, 10.2)]
    holes = unary_union([box(t - 0.16, u - 0.2, t + 0.16, u + 0.2) for t, u in spouts])
    wall = Polygon([(7.6, foot), (length, foot), *TRANSEPT[::-1], (32.2, 12.85), (7.6, 12.25)])
    stone = box(c - 4.0, foot, c + 4.0, 12.4)  # dressed stone behind the portal
    masonry(m, wall.difference(unary_union([small.buffer(0.02), square, stone, holes])), foot)
    edges = unary_union([holes.buffer(0.02).difference(holes), box(length - 0.02, foot, length, 15.1), box(32.2, 12.8, 32.22, 14.85)])
    m.slab("field", edges, 0.005, 0.9, back=False)
    m.slab("dark", holes, 0.35, 0.37, back=False)
    for t, u in spouts:
        m.tone(pinksmooth=dark)
        m.box("pinksmooth", t - 0.14, t + 0.14, u - 0.34, u - 0.14, -0.75, 0.3)
    m.tone(pinksmooth=dark)
    m.slab("pinksmooth", Polygon([(7.6, 12.22), (32.2, 12.82), (32.2, 13.02), (7.6, 12.42)]).difference(box(c - 3.2, 0, c + 3.2, 20)), -0.16, 1.0)
    top = np.array(TRANSEPT)
    m.slab("pinksmooth", Polygon([*top, *(top[::-1] + [0, 0.16])]), -0.12, 1.0)
    m.tone(pinksmooth=(140, 114, 101), wood=(40, 62, 56))
    for hole, frame_ in ((small, small.buffer(0.2, join_style="mitre")), (square, box(9.25, 6.6, 10.45, 8.05))):
        m.slab("pinksmooth", frame_.difference(hole), -0.03, 0.3, back=False)
        m.slab("dark" if hole is small else "plaster", hole, 0.28, 0.3, back=False)
        a, b, e, f = hole.bounds
        for t in np.linspace(a, e, 6)[1:-1]:
            m.box("wood", t - 0.012, t + 0.012, b, f - (0.03 if hole is square else 0.2), 0.16, 0.18, "bu")
        for u in np.linspace(b, f, 7)[1:-1]:
            m.box("wood", a, e, u - 0.012, u + 0.012, 0.15, 0.17)
    # Two buttresses with sloping slabs on top, and a pilaster of dressed stone. The front of the first is of pale,
    # rounded stones; no photograph shows the second from near.
    for t0, t1 in ((31.1, 34.3), (43.4, 46.7)):
        out, low, high = 2.1, 8.3, 9.85
        rubble(163, 144, 126)
        m.slab("field", box(t0, foot, t1, low), -out, 0, back=False)
        for t, s in ((t0, -1), (t1, 1)):
            m.add("field", [[t, low, -out], [t, low, 0], [t, high, 0]], np.tile([s, 0, 0], (3, 1)), [[-out, low], [0, low], [0, high]], [[0, 1, 2]])
        m.tone(pinksmooth=(142, 112, 96))
        a, b = t0 - 0.12, t1 + 0.12
        front, rear = np.array([low - 0.1, -out - 0.15]), np.array([high, 0.0])
        m.quad("pinksmooth", [[a, front[0] + 0.12, front[1]], [b, front[0] + 0.12, front[1]], [b, rear[0] + 0.12, 0], [a, rear[0] + 0.12, 0]], [0, 0.8, -0.6], [[0, 0], [b - a, 0], [b - a, 2.7], [0, 2.7]])
        m.quad("pinksmooth", [[a, front[0], front[1]], [b, front[0], front[1]], [b, front[0] + 0.12, front[1]], [a, front[0] + 0.12, front[1]]], [0, 0, -1], [[0, 0], [b - a, 0], [b - a, 0.12], [0, 0.12]])
        for t, s in ((a, -1), (b, 1)):
            m.quad("pinksmooth", [[t, front[0], front[1]], [t, front[0] + 0.12, front[1]], [t, rear[0] + 0.12, 0], [t, rear[0], 0]], [s, 0, 0], [[0, 0], [0, 0.12], [2.7, 0.12], [2.7, 0]])
        random, near = np.random.default_rng(int(t0)), level(t0, -out) - m.lift
        if t0 < 40:
            pale = [(182, 170, 154), (166, 150, 136), (190, 172, 150), (150, 138, 128), (176, 156, 138), (118, 106, 98)]
            m.cobbles(box(t0 + 0.6, near + 0.35, t1 - 0.6, low - 0.5), -out, 0.3, pale, 9, 0.07, 0.3, 0.6)
            m.tone(pinksmooth=(140, 114, 98))
            m.box("pinksmooth", t1, t1 + 0.12, 5.2, 8.7, -1.15, -0.95, "l")  # rain pipe
        for k, u in enumerate(np.arange(near + 0.55, low - 0.3, 0.44)):  # corner stones
            for t, s in ((t0, 1), (t1, -1)):
                wide = (0.42, 0.7)[(k + (s > 0)) % 2]
                m.tone(pinksmooth=np.array([(150, 122, 106), (136, 116, 104), (122, 108, 100)][int(random.integers(3))]) * random.uniform(0.92, 1.06))
                m.box("pinksmooth", *sorted((t - s * 0.025, t + s * wide)), u + 0.01, u + 0.43, -out - 0.025, -out + (1.12 - wide), "k")
        m.tone(pinksmooth=(140, 118, 103))
        m.box("pinksmooth", t0 - 0.2, t1 + 0.2, foot, near + 0.35, -out - 0.22, 0, "bk")
        rubble(*field)
    m.tone(pink=(140, 112, 98))
    m.box("pink", 46.1, 46.8, foot, 15.15, -0.14, 0.2, "bk")
    m.tone(pink=red)
    merced_portal(m, c, door, light, stone, red, dark)

    # Nave: whitewashed end wall with a curved top and one arched window, vault behind; the parts between are plain.
    a, b, deep = 8.0, 22.6, 24.5
    curve = np.linspace(0, np.pi, 17)
    head = np.column_stack([(a + b) / 2 + (b - a) / 2 * np.cos(curve), 12.6 + 3.9 * np.sin(curve)])
    side, hole = Church(), arch(-13.7, 1.0, 12.4, 1.0, 10.0)  # seen from the plaza, so turned a quarter
    side.tone(plaster=(228, 224, 214), pinksmooth=(150, 120, 104))
    side.slab("plaster", Polygon([(-a, foot), (-b, foot), *(head * [-1, 1])]).difference(hole), 0.3, 1.0, back=False)
    side.slab("glass", hole, 0.7, 0.72, back=False)
    side.slab("pinksmooth", arch(-13.7, 1.6, 12.4, 1.6, 9.6).difference(hole), 0.22, 0.3, back=False)
    graft(m, side, 0, 0, -np.pi / 2)
    v = np.concatenate([np.column_stack([np.full(17, t), head[:, 1] - 0.05, head[:, 0]]) for t in (0.6, length)])
    n = np.tile(np.column_stack([np.zeros(17), np.sin(curve) * 7.3, np.cos(curve) * 3.9]) / 7.3, (2, 1))
    k = np.arange(16)
    m.add("tile", v, n / np.linalg.norm(n, axis=1, keepdims=True), v[:, [0, 2]], np.concatenate([np.c_[k, k + 1, k + 18], np.c_[k, k + 18, k + 17]]), linear(176, 122, 96))
    m.box("pink", 0.3, length, foot, 12.2, 0.9, deep, "bf")
    m.box("pink", 32.4, length, 12.2, 14.8, 0.9, a, "bf")
    m.tint["tile"] = linear(176, 122, 96)
    m.slab("tile", Polygon([(t, u - 0.1) for t, u in TRANSEPT[1:-1]]), 0.9, a)
    solid = [frame.at(*np.transpose(p)) for p in ([(0, 0), (length, 0), (length, deep), (0, deep)], *([(t0, -out), (t1, -out), (t1, 0.5), (t0, 0.5)] for t0, t1, out in ((31.0, 34.4, 2.2), (43.3, 46.8, 2.2), (c - 5.25, c - 1.95, 1.05), (c + 1.95, c + 5.25, 1.05))))]
    outline = Polygon([(-111.4, -221.1), (-96.2, -244.7), (-40.5, -207.2), (-54.7, -187.2)]).buffer(1.5, join_style="mitre")
    return m.meshes("merced", frame, textures), outline, unary_union([Polygon(p) for p in solid])


def field_stone(size=768, courses=14):
    """Picture and relief of La Merced's long wall: small, roughly squared stones in uneven courses, in pale mortar."""
    random = np.random.default_rng(1535)
    y, x = np.mgrid[0:size, 0:size] / size
    noise = lambda wide: (lambda q: q / q.std())(gaussian_filter(random.normal(size=(size, size)), wide, mode="wrap"))
    y, x = (y + 0.006 * noise(28) + 0.0012 * noise(6)) % 1, (x + 0.005 * noise(28) + 0.0012 * noise(6)) % 1
    joints = lambda count, uneven: np.concatenate([[0], np.cumsum(q := random.uniform(1 - uneven, 1 + uneven, count)) / q.sum()])
    level = joints(courses, 0.3)
    colour, face = np.zeros((size, size, 3)), np.zeros((size, size))
    tones = np.array([(178, 147, 130), (166, 135, 119), (184, 157, 138), (158, 130, 116), (172, 145, 124), (146, 126, 117), (132, 116, 110)], float)
    for k in range(courses):
        row = (y >= level[k]) & (y < level[k + 1])
        ends, high = joints(random.integers(8, 12), 0.4), level[k + 1] - level[k]
        along = (x[row] + random.uniform()) % 1
        i = np.clip(np.searchsorted(ends, along, "right") - 1, 0, len(ends) - 2)
        wide = (ends[i + 1] - ends[i]) / 2
        # Distance to the edge of a rectangle with round corners.
        out = np.stack([np.abs(along - ends[i] - wide) - wide, np.abs(y[row] - level[k] - high / 2) - high / 2]) + 0.021
        edge = 0.021 - np.hypot(*np.maximum(out, 0)) - np.minimum(out.max(0), 0)
        face[row] = np.clip((edge - 0.0035) / 0.012, 0, 1)
        stone = tones[random.choice(len(tones), len(ends), p=(0.2, 0.2, 0.15, 0.15, 0.14, 0.11, 0.05))] * random.normal(1, 0.05, (len(ends), 1))
        colour[row] = stone[i]
    grain = noise(3)
    colour *= (0.84 + 0.16 * np.sqrt(face) + 0.045 * grain + 0.03 * random.normal(size=(size, size)))[..., None]
    solid = np.clip(face * 5, 0, 1)[..., None]
    colour = colour * solid + np.array([160, 137, 121]) * (0.94 + 0.03 * grain[..., None]) * (1 - solid)
    height = np.sqrt(face) * 6 + 0.5 * grain
    down, right = (np.roll(height, -1, k) - np.roll(height, 1, k) for k in (0, 1))
    n = np.dstack([-right * 0.25, down * 0.25, np.ones((size, size))])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return (Image.fromarray(q.clip(0, 255).astype(np.uint8)) for q in (colour * 1.15, (n + 1) * 127.5))


def masonry(m, wall, foot, cell=2.0):
    """The long wall in small roughly squared stones, cut into cells whose corners differ in tone: this hides that the
    picture repeats, and draws the pale and sooty stretches that the photographs show."""
    t0, _, t1, u1 = wall.bounds
    base = m.tint["field"]
    ts, us = np.arange(t0, t1 + cell, cell), np.arange(foot, u1 + cell, cell)
    grid = 1 + 0.17 * np.random.default_rng(7).uniform(-1, 1, (len(ts), len(us)))
    for i, t in enumerate(ts[:-1]):
        for j, u in enumerate(us[:-1]):
            part = wall.intersection(box(t, u, t + cell, u + cell))
            for p in constrained_delaunay_triangles(part).geoms:
                q = np.asarray(p.exterior.coords)[:3]
                x, y = np.clip((q - [t, u]) / cell, 0, 1).T
                tone = grid[i, j] * (1 - x) * (1 - y) + grid[i + 1, j] * x * (1 - y) + grid[i, j + 1] * (1 - x) * y + grid[i + 1, j + 1] * x * y
                m.add("field", np.c_[q, np.zeros(3)], np.tile([0, 0, -1], (3, 1)), q, [[0, 1, 2]], base * tone[:, None])


def merced_tower(m, foot, red):
    """Four square storeys of the bell tower: plain shaft, belfry with two arches on each side, drum with turrets, dome."""
    half, soot = 3.82, (84, 69, 63)
    slit, low = arch(3.85, 0.3, 11.35, 0.3, 10.15), arch(3.6, 0.32, 3.5, 0.32, 2.75)
    m.slab("pink", box(0, foot, 2 * half, 12.4).difference(slit).difference(low), 0, 0.9, back=False)
    for hole in (slit, low):
        m.slab("dark", hole, 0.4, 0.42, back=False)
        m.slab("pinksmooth", hole.buffer(0.2, join_style="mitre").difference(hole), -0.015, 0.05, back=False)
    m.box("pink", 0, 2 * half, foot, 12.4, 0, 2 * half, "buf")
    m.tone(pinksmooth=(136, 110, 98))
    base = foot + 1.0
    m.box("pinksmooth", -0.22, 2 * half + 0.05, foot, base + 0.3, -0.22, 2 * half + 0.1, "b")
    m.box("pinksmooth", -0.1, 2 * half + 0.02, foot, base + 0.6, -0.1, 2 * half + 0.1, "b")
    m.box("dark", -0.01, 0.1, 9.0, 9.7, 4.6, 5.2, "r")
    m.tone(pinksmooth=red)
    for u0, u1, out in ((12.3, 12.45, 0.1), (12.45, 12.62, 0.2), (12.62, 13.45, 0.04), (13.45, 13.6, 0.14)):
        m.box("pinksmooth", -out, 2 * half + out, u0, u1, -out, 2 * half + out)
    face = Stone()
    face.tint = m.tint
    for t in np.linspace(-half + 0.2, half - 0.2, 10):  # brackets
        face.box("pinksmooth", t - 0.13, t + 0.13, 13.6, 14.1, -half - 0.62, -half, "ku")
    for turn in range(4):
        graft(m, face, half, half, turn * np.pi / 2)
    m.tone(pinksmooth=(140, 112, 99))
    m.box("pinksmooth", -0.04, 2 * half + 0.04, 13.6, 14.1, -0.04, 2 * half + 0.04)
    m.box("pinksmooth", -0.7, 2 * half + 0.7, 14.1, 14.32, -0.7, 2 * half + 0.7)
    m.tone(pinksmooth=soot)
    m.box("pinksmooth", -0.95, 2 * half + 0.95, 14.32, 14.6, -0.95, 2 * half + 0.95)

    # Belfry: groups of columns on pedestals at the corners, a pair between the arches.
    e, face = 3.45, Stone()
    red = (150, 118, 102)
    m.tone(pinksmooth=red, metal=(110, 100, 78))
    face.tint = m.tint
    holes = [arch(x, 0.78, 18.15, 0.78, 15.85) for x in (-1.47, 1.47)]
    m.tone(pinksmooth=(126, 99, 87))
    face.slab("pinksmooth", box(-e, 14.6, e, 19.3).difference(holes[0]).difference(holes[1]), -e, -e + 0.85)
    face.slab("dark", box(-e + 0.85, 14.6, e - 0.85, 19.3).difference(holes[0]).difference(holes[1]), -e + 0.855, -e + 0.87)
    m.tone(pinksmooth=red)
    for hole in holes:
        x = hole.centroid.x
        face.slab("pinksmooth", arch(x, 0.95, 18.15, 0.95, 18.15).difference(hole), -e - 0.08, -e, back=False)
        for s in (-1, 1):
            face.box("pinksmooth", *sorted((x + s * 0.78, x + s * 0.98)), 17.98, 18.15, -e - 0.1, -e + 0.85, "k")
            for u in np.arange(16.15, 17.9, 0.42):  # the blocks of the jambs stand out one by one
                face.box("pinksmooth", *sorted((x + s * 0.72, x + s * 0.8)), u, u + 0.24, -e, -e + 0.8, "k" + "rl"[s < 0])
        face.turned("metal", x, -e + 1.1, [(0.4, 16.95), (0.38, 17.0), (0.25, 17.4), (0.19, 17.7), (0.02, 17.8)], 10)
        face.box("dark", x - 0.8, x + 0.8, 17.8, 17.95, -e + 1.02, -e + 1.18, "k")
    groups = [(-2.85, 0.68), (0, 0.42), (2.85, 0.68)]
    for x, w in groups:
        face.box("pinksmooth", x - w, x + w, 14.6, 15.72, -e - 0.32, -e, "bk")
        face.box("pinksmooth", x - w - 0.05, x + w + 0.05, 15.72, 15.88, -e - 0.38, -e, "k")
        face.box("pinksmooth", x - w, x + w, 19.02, 19.3, -e - 0.32, -e, "k")
    m.tone(pinksmooth=(162, 129, 112))
    for x in (-3.32, -2.85, -2.4, -0.21, 0.21, 2.4, 2.85, 3.32):
        face.turned("pinksmooth", x, -e - 0.14, [(0.21, 15.88), (0.21, 15.98), (0.17, 16.02), (0.17, 16.9), (0.2, 16.93), (0.16, 16.98), (0.145, 18.65), (0.18, 18.7), (0.23, 19.02)], 8)
    for turn in range(4):
        graft(m, face, half, half, turn * np.pi / 2)
    box_ = lambda w, u0, u1: m.box("pinksmooth", half - w, half + w, u0, u1, half - w, half + w)
    for u in (14.6, 19.2):
        m.box("dark", half - e + 0.84, half + e - 0.84, u, u + 0.1, half - e + 0.84, half + e - 0.84)
    for w, u0, u1 in ((e + 0.36, 19.3, 19.42), (e + 0.12, 19.42, 19.62)):
        box_(w, u0, u1)
    face = Stone()
    face.tint = m.tint
    for t in np.linspace(-e, e, 13):
        face.box("pinksmooth", t - 0.08, t + 0.08, 19.45, 19.62, -e - 0.36, -e, "ku")
    for turn in range(4):
        graft(m, face, half, half, turn * np.pi / 2)
    m.tone(pinksmooth=(140, 112, 99))
    box_(e + 0.5, 19.62, 19.76)
    m.tone(pinksmooth=soot)
    box_(e + 0.72, 19.76, 20.0)

    # Drum with round windows; four piers against it and a turret on every corner, all crowned.
    r = 2.62
    m.tone(pinksmooth=red)
    m.turned("pinksmooth", half, half, [(r, 20.0), (r, 23.35)], 24)
    m.tone(pinksmooth=(150, 120, 105))
    m.turned("pinksmooth", half, half, [(r + 0.22, 20.0), (r + 0.22, 20.55), (r, 20.62)], 24)
    m.turned("pinksmooth", half, half, [(r, 23.2), (r + 0.12, 23.3), (r + 0.14, 23.5), (r + 0.4, 23.72)], 24)
    m.tone(pinksmooth=soot)
    m.turned("pinksmooth", half, half, [(r + 0.4, 23.72), (r + 0.42, 23.92), (r + 0.1, 24.02), (r + 0.05, 24.35)], 24)

    def turret(x, y, wide, u, high):
        """A little square house with an arched opening on each side, a curved roof and a ball."""
        m.tone(pinksmooth=(150, 120, 105))
        for turn in range(4):
            q = Stone()
            q.tint = m.tint
            gap = arch(0, wide * 0.36, u + high * 0.66, wide * 0.36, u + high * 0.24)
            q.slab("pinksmooth", box(-wide, u, wide, u + high).difference(gap), -wide, -wide + 0.12, back=False)
            q.slab("dark", gap, -wide + 0.12, -wide + 0.13, back=False)
            graft(m, q, x, y, turn * np.pi / 2)
        m.box("pinksmooth", x - wide - 0.07, x + wide + 0.07, u, u + 0.3, y - wide - 0.07, y + wide + 0.07, "b")
        m.tone(pinksmooth=soot)
        m.box("pinksmooth", x - wide - 0.18, x + wide + 0.18, u + high, u + high + 0.2, y - wide - 0.18, y + wide + 0.18)

    for k in range(4):
        w = k * np.pi / 2
        x, y = half + (r + 0.12) * np.sin(w), half - (r + 0.12) * np.cos(w)
        turret(x, y, 0.42, 20.3, 2.75)
        m.turned("pinksmooth", x, y, [(0.42, 23.9), (0.3, 24.2), (0.13, 24.5), (0.17, 24.62), (0.03, 25.0)], 6)
        x, y = half + (e - 0.42) * np.sign(np.cos(w + 0.7)), half + (e - 0.42) * np.sign(np.sin(w + 0.7))
        turret(x, y, 0.58, 20.0, 2.0)
        m.turned("pinksmooth", x, y, [(0.6, 22.2), (0.56, 22.45), (0.4, 22.75), (0.16, 22.95), (0.13, 23.2), (0.2, 23.28), (0.12, 23.5), (0.13, 23.62), (0.02, 23.8)], 8)
        for s in (0.36, 1.21):  # round windows between the piers, and small pinnacles on the ledge
            window = Stone()
            window.tint = m.tint
            window.slab("dark", Point(0, 21.75).buffer(0.42, 5), -r - 0.05, -r + 0.05, back=False)
            m.tone(pinksmooth=(150, 120, 105))
            window.slab("pinksmooth", Point(0, 21.75).buffer(0.6, 5).difference(Point(0, 21.75).buffer(0.42, 5)), -r - 0.16, -r + 0.1, back=False)
            graft(m, window, half, half, w + s)
            m.tone(pinksmooth=soot)
        w += np.pi / 4
        m.turned("pinksmooth", half + (r + 0.3) * np.sin(w), half - (r + 0.3) * np.cos(w), [(0.2, 23.9), (0.12, 24.3), (0.15, 24.4), (0.02, 24.85)], 6)
    m.tone(pinksmooth=(112, 98, 88))
    m.dome(half, half, 24.35, r + 0.02, 2.85, 16, sides=24)
    m.tone(pinksmooth=(118, 98, 88))
    m.turned("pinksmooth", half, half, [(0.62, 27.0), (0.62, 27.2), (0.4, 27.25), (0.36, 27.9), (0.72, 28.0), (0.62, 28.12), (0.28, 28.35), (0.1, 28.7)], 10)
    m.tone(metal=(60, 56, 50))
    m.cross(half, half, 28.7, 1.15)


def merced_portal(m, c, door, light, stone, red, dark):
    """Two storeys of columns under a great arch: a broken curved gable carries the balcony of the middle window."""
    grey = (112, 95, 89)
    m.tone(pink=(142, 112, 99), pinksmooth=red)
    niches = [(arch(c + s * 3.4, 0.56, 4.15, 0.56, 1.95), arch(c + s * 3.38, 0.5, 10.5, 0.5, 8.1)) for s in (-1, 1)]
    cut = unary_union([door, light, *[q for pair in niches for q in pair]])
    great = arch(c, 3.3, 12.4, 3.15, 12.0)
    m.slab("pink", stone.union(great).difference(cut), -0.06, 0.9)
    # Barrel over the great arch, running back over the wall.
    m.slab("pinksmooth", arch(c, 3.42, 12.4, 3.27, 12.4).difference(arch(c, 3.05, 12.4, 2.9, 12.3)), -0.3, 0.95)
    m.tone(pinksmooth=(122, 97, 87))
    m.slab("pinksmooth", unary_union([q for pair in niches for q in pair]), 0.28, 0.3, back=False)
    # Door: two green leaves with gilt nails.
    m.tone(wood=(10, 98, 76), metal=(206, 156, 78))
    m.slab("wood", door, 0.42, 0.44, back=False)
    rails = [0.12, 0.75, 1.35, 1.97, 2.13, 2.9, 3.65, 4.36, 5.05]
    posts = [(0.14, 0, 6), (0.33, 0, 2.05), (1.24, 0, 2.05), (1.42, 0, 5.2), (0.72, 2.9, 5.6)]
    m.tone(wood=(8, 82, 64))
    m.slab("wood", unary_union([box(c - 1.8, u - 0.06, c + 1.8, u + 0.06) for u in rails] + [box(c + s * x - 0.05, low, c + s * x + 0.05, high) for s in (-1, 1) for x, low, high in posts]).intersection(door), 0.36, 0.42, back=False)
    sides = lambda xs: [c + s * x for s in (-1, 1) for x in xs]
    m.studs(door, 0.36, sides((0.14, 0.42, 0.72, 1.02, 1.32, 1.62)), rails[4:], 0.06)
    m.studs(door, 0.36, sides((0.14, 0.33, 0.63, 0.94, 1.24, 1.42, 1.68)), rails[:4], 0.06)
    m.studs(door, 0.36, sides((0.14, 0.33, 1.24, 1.42)), (0.43, 1.05, 1.66), 0.06)  # between the rails
    m.studs(door, 0.36, sides((0.14, 0.72, 1.32)), (2.5, 4.0), 0.06)
    m.studs(door, 0.36, sides((0.14, 1.02)), (3.27, 4.7, 5.4), 0.06)
    for s in (-1, 1):
        m.slab("metal", Point(c + s * 1.02, 3.72).buffer(0.13, 4).union(Point(c + s * 1.02, 3.5).buffer(0.09, 3)), 0.28, 0.42, back=False)
    m.box("pinksmooth", c - 2.0, c + 2.0, -1.2, 0.0, -0.45, 0.5, "b")
    # Arch of the door: rough and smooth blocks in turn.
    m.tone(pinksmooth=red)
    m.tone(pinksmooth=(132, 105, 93))
    m.slab("pinksmooth", arch(c, 2.28, 4.1, 2.24, 4.1).difference(door), -0.16, 0, back=False)
    m.tone(pinksmooth=(186, 150, 131))
    for w in np.linspace(0.09, np.pi - 0.09, 19):
        p, q = np.array([np.cos(w), np.sin(w)]), np.array([-np.sin(w), np.cos(w)]) * 0.085
        m.slab("pinksmooth", Polygon([[c, 4.1] + p * 1.86 - q, [c, 4.1] + p * 2.2 - q * 1.2, [c, 4.1] + p * 2.2 + q * 1.2, [c, 4.1] + p * 1.86 + q]), -0.25, -0.16, back=False)
    m.box("pinksmooth", c - 0.18, c + 0.18, 5.85, 6.45, -0.36, 0, "k")
    m.tone(pinksmooth=(150, 122, 108))
    m.box("pinksmooth", c - 2.5, c + 2.5, 6.45, 6.55, -0.2, 0, "k")
    m.tone(pinksmooth=grey)
    m.box("pinksmooth", c - 2.3, c + 2.3, 6.62, 6.95, -0.12, 0, "k")
    for s in (-1, 1):
        a = lambda x0, x1, s=s: sorted((c + s * x0, c + s * x1))
        x = lambda q, s=s: c + s * q
        m.tone(pinksmooth=red)
        m.box("pinksmooth", *a(1.79, 2.2), -0.3, 3.95, -0.18, 0.45, "k")
        m.box("pinksmooth", *a(1.74, 2.28), 3.95, 4.1, -0.26, 0.45, "k")
        # Pedestal with a panel of nested frames.
        m.tone(pinksmooth=(124, 99, 88))
        m.box("pinksmooth", *a(2.05, 5.12), -1.2, 1.66, -0.92, 0, "bk")
        m.tone(pinksmooth=red)
        m.box("pinksmooth", *a(1.98, 5.24), -1.2, 0.22, -1.04, 0, "bk")
        m.tone(pinksmooth=(146, 118, 104))
        m.box("pinksmooth", *a(1.95, 5.24), 1.66, 1.84, -1.05, 0, "k")
        m.tone(pinksmooth=(160, 128, 112))
        middle, mid = x(3.58), 0.95
        frame = lambda w, h, b: box(middle - w, mid - h, middle + w, mid + h).difference(box(middle - w + b, mid - h + b, middle + w - b, mid + h - b))
        for w, h, out in ((0.88, 0.58, 0.05), (0.5, 0.32, 0.08)):
            m.slab("pinksmooth", frame(w, h, 0.13), -0.92 - out, -0.9, back=False)
        m.box("pinksmooth", middle - 0.2, middle + 0.2, mid - 0.1, mid + 0.1, -1.0, -0.9, "k")
        for q in (2.36, 4.8):
            m.slab("pinksmooth", box(x(q) - 0.2, 0.37, x(q) + 0.2, 1.53).difference(box(x(q) - 0.1, 0.47, x(q) + 0.1, 1.43)), -0.96, -0.9, back=False)
        # Lower columns, entablature breaking forward over each.
        for q in (2.56, 4.65):
            m.tone(pinksmooth=(188, 144, 125) if q > 3 else (182, 156, 140))
            m.column(x(q), 1.84, 6.32, -0.62, 0.2)
            m.tone(pinksmooth=(98, 78, 71))  # in the shade of the column
            m.box("pinksmooth", x(q) - 0.3, x(q) + 0.3, 1.84, 6.32, -0.2, 0, "k")
            m.tone(pinksmooth=(148, 120, 106))
            m.box("pinksmooth", x(q) - 0.24, x(q) + 0.24, 6.32, 6.88, -0.88, 0, "k")
            m.tone(pinksmooth=dark)
            m.cornice(x(q) - 0.26, x(q) + 0.26, 6.88, 7.3, -0.9, 0.32, back=0.9)
        m.tone(pinksmooth=dark)
        m.cornice(*a(2.3, 5.0), 6.88, 7.28, -0.3, 0.28, back=0.3)
        m.box("pinksmooth", *a(4.3, 5.0), 7.28, 7.62, -0.82, 0, "k")
        m.box("pinksmooth", *a(4.36, 4.92), 7.62, 7.98, -0.7, 0, "k")
        # Niche, holy-water bowl and the little shrine above it.
        n = x(3.4)
        m.tone(pinksmooth=(146, 118, 104))
        m.slab("pinksmooth", arch(n, 0.68, 4.15, 0.68, 4.0).difference(arch(n, 0.56, 4.15, 0.56, 3.9)), -0.14, 0, back=False)
        m.turned("pinksmooth", n, -0.42, [(0.14, 1.84), (0.12, 2.05), (0.3, 2.15), (0.42, 2.4), (0.46, 2.55), (0.4, 2.55), (0.3, 2.4), (0.01, 2.35)], 10)
        m.box("pinksmooth", n - 0.62, n + 0.62, 4.86, 4.98, -0.24, 0, "k")
        m.slab("pinksmooth", box(n - 0.32, 4.98, n + 0.32, 5.5).difference(box(n - 0.2, 5.08, n + 0.2, 5.42)), -0.16, 0, back=False)
        m.box("pinksmooth", n - 0.45, n + 0.45, 5.5, 5.58, -0.22, 0, "k")
        m.slab("pinksmooth", Polygon([(n - 0.45, 5.58), (n + 0.45, 5.58), (n + 0.14, 5.88), (n - 0.14, 5.88)]), -0.17, 0, back=False)
        m.turned("pinksmooth", n, -0.1, [(0.05, 5.88), (0.1, 6.0), (0.02, 6.2)], 6)
        for i in (-1, 1):
            m.slab("pinksmooth", Polygon([(n + i * 0.32, 4.98), (n + i * 0.58, 4.98), (n + i * 0.52, 5.12), (n + i * 0.38, 5.3), (n + i * 0.32, 5.45)]), -0.12, 0, back=False)
        # Curved gable halves over the inner columns, ending in volutes beside the balcony.
        w = np.linspace(0, 1.28, 8)
        curve = np.column_stack([x(1.95) + s * 1.15 * np.cos(w), 7.3 + 0.98 * np.sin(w)])
        inner = np.column_stack([x(1.95) + s * 0.87 * np.cos(w), 7.3 + 0.72 * np.sin(w)])
        m.tone(pinksmooth=dark)
        m.slab("pinksmooth", Polygon([*curve, *inner[::-1]]).buffer(0), -1.1, 0, back=False)
        m.tone(pinksmooth=(120, 98, 88))
        m.slab("pinksmooth", Polygon([*inner, (x(1.95), 7.3)]).buffer(0), -0.6, 0, back=False)
        m.slab("pinksmooth", Point(x(2.02), 8.02).buffer(0.22, 5), -1.14, -0.4, back=False)
        # Upper columns, niches and their crowns.
        for q, base in ((2.56, 8.3), (4.6, 7.98)):
            m.tone(pinksmooth=(172, 146, 131))
            m.column(x(q), base, 10.44, -0.42, 0.15)
            m.tone(pinksmooth=(98, 78, 71))
            m.box("pinksmooth", x(q) - 0.24, x(q) + 0.24, 7.6, 10.44, -0.16, 0, "k")
            m.tone(pinksmooth=dark)
            m.cornice(x(q) - 0.2, x(q) + 0.2, 10.44, 10.95, -0.62, 0.26, back=0.62)
            m.box("pinksmooth", x(q) - 0.2, x(q) + 0.2, 10.95, 11.5, -0.6, 0, "k")
            m.box("pinksmooth", x(q) - 0.3, x(q) + 0.3, 11.5, 11.72, -0.7, 0, "k")
        n = x(3.38)
        m.tone(pinksmooth=(140, 112, 99))
        m.slab("pinksmooth", arch(n, 0.64, 10.5, 0.64, 7.6).difference(niches[(s + 1) // 2][1]), -0.13, 0, back=False)
        m.tone(pinksmooth=dark)
        m.slab("pinksmooth", Polygon([(n - 0.95, 11.0), (n - 0.62, 11.0), (n - 0.42, 11.28), (n + 0.42, 11.28), (n + 0.62, 11.0), (n + 0.95, 11.0), (n + 0.95, 11.18), (n + 0.7, 11.2), (n + 0.48, 11.5), (n - 0.48, 11.5), (n - 0.7, 11.2), (n - 0.95, 11.18)]), -0.4, 0, back=False)
        m.box("pinksmooth", n - 0.4, n + 0.4, 11.5, 11.95, -0.42, 0, "k")
        m.box("pinksmooth", n - 0.5, n + 0.5, 11.95, 12.12, -0.52, 0, "k")
        m.box("pinksmooth", n - 0.34, n + 0.34, 12.12, 12.35, -0.38, 0, "k")
        m.tone(pinksmooth=(146, 118, 104))
        m.box("pinksmooth", *a(1.29, 2.3), 8.2, 10.3, -0.12, 0, "k")
        m.tone(pinksmooth=dark)
        m.cornice(*a(1.29, 2.3), 10.3, 10.62, -0.12, 0.22, back=0.12)
        m.tone(pinksmooth=(146, 118, 104))
        m.box("pinksmooth", *a(1.62, 2.0), 10.62, 12.45, -0.26, 0, "k")
        m.slab("pinksmooth", Polygon([(x(2.0), 10.62), (x(2.4), 10.62), (x(2.32), 11.2), (x(2.1), 11.6), (x(2.0), 12.3)]), -0.16, 0, back=False)
        # Gable: a broken curve on each side of the arms.
        w = np.linspace(0.12, 1.02, 7)
        curve = np.column_stack([c + s * 2.42 * np.cos(w), 12.95 + 1.62 * np.sin(w)])
        inner = np.column_stack([c + s * 2.14 * np.cos(w), 12.95 + 1.36 * np.sin(w)])
        m.tone(pinksmooth=(124, 100, 90))
        m.slab("pinksmooth", Polygon([*curve, *inner[::-1]]).buffer(0), -0.62, 0, back=False)
        m.tone(pinksmooth=(156, 124, 108))
        for u, r, side in ((13.75, 0.22, s), (13.42, 0.19, -s)):
            m.scroll(x(0.78), u, -0.2, r, side)
        m.tone(pinksmooth=dark)
        m.cornice(*a(1.15, 2.2), 12.6, 13.05, -0.3, 0.32, back=0.3)
    # Balcony on brackets, and the green window with its fan.
    m.tone(pinksmooth=(136, 110, 98))
    m.box("pinksmooth", c - 1.8, c + 1.8, 7.3, 8.05, -0.5, 0, "k")
    for t in np.linspace(c - 1.35, c + 1.35, 5):
        m.box("pinksmooth", t - 0.11, t + 0.11, 7.42, 7.9, -0.82, -0.5, "k")
    m.box("pinksmooth", c - 1.85, c + 1.85, 7.9, 8.08, -0.95, 0, "k")
    m.tone(pinksmooth=dark)
    m.box("pinksmooth", c - 1.95, c + 1.95, 8.08, 8.3, -1.08, 0, "k")
    m.box("pinksmooth", c - 1.29, c + 1.29, 8.3, 8.5, -0.6, 0.5, "k")
    m.tone(pinksmooth=(136, 110, 98))
    m.slab("pinksmooth", arch(c, 1.66, 10.86, 1.66, 10.86).difference(light), -0.18, 0, back=False)
    for w in np.linspace(0.1, np.pi - 0.1, 13):
        p, q = np.array([np.cos(w), np.sin(w)]), np.array([-np.sin(w), np.cos(w)]) * 0.07
        m.tone(pinksmooth=grey)
        m.slab("pinksmooth", Polygon([[c, 10.86] + p * 1.32 - q, [c, 10.86] + p * 1.64 - q, [c, 10.86] + p * 1.64 + q, [c, 10.86] + p * 1.32 + q]), -0.22, -0.18, back=False)
    m.slab("dark", light, 0.55, 0.57, back=False)
    m.tone(plaster=(168, 172, 164), wood=(16, 120, 100))
    m.slab("plaster", box(c - 0.42, 8.55, c + 0.42, 10.4), 0.48, 0.5, back=False)  # the statue's pane
    ray = lambda w, r0, r1, b: Polygon([[c + r * np.cos(w) + i * b * np.sin(w), 10.86 + r * np.sin(w) - i * b * np.cos(w)] for r, i in ((r0, -1), (r1, -1), (r1, 1), (r0, 1))])
    ring = lambda r, b: Point(c, 10.86).buffer(r, 10).difference(Point(c, 10.86).buffer(r - b, 10)).intersection(box(c - 3, 10.86, c + 3, 14))
    bars = [box(c + x - 0.035, 8.5, c + x + 0.035, 10.86) for x in (-1.25, -0.48, 0.48, 1.25)] + [box(c + x - 0.02, 8.9, c + x + 0.02, 10.86) for x in (-1.0, -0.74, 0.74, 1.0)]
    bars += [box(c - 1.29, u, c - 0.45, u + 0.04) for u in (8.9, 9.35, 9.8, 10.3)] + [box(c + 0.45, u, c + 1.29, u + 0.04) for u in (8.9, 9.35, 9.8, 10.3)]
    bars += [box(c - 1.29, 8.5, c - 0.45, 8.9), box(c + 0.45, 8.5, c + 1.29, 8.9), box(c - 1.29, 10.42, c + 1.29, 10.52), box(c - 1.29, 10.8, c + 1.29, 10.92), ring(1.29, 0.07), ring(0.72, 0.05), ring(0.34, 0.34)]
    bars += [ray(w, 0.34, 1.26, 0.016) for w in np.linspace(0.14, np.pi - 0.14, 13)]
    m.slab("wood", unary_union(bars), 0.38, 0.43, back=False)
    # Entablature under the gable, the arms, and the cross.
    m.tone(pinksmooth=(146, 118, 104))
    m.box("pinksmooth", c - 1.2, c + 1.2, 12.5, 12.85, -0.24, 0, "k")
    m.cornice(c - 1.2, c + 1.2, 12.75, 13.0, -0.15, 0.22, back=0.15)
    m.tone(pinksmooth=(168, 134, 116))
    shield = Polygon([(c - 0.36, 14.1), (c + 0.36, 14.1), (c + 0.36, 13.55), (c, 13.22), (c - 0.36, 13.55)])
    m.slab("pinksmooth", shield.buffer(0.1), -0.2, 0, back=False)
    m.slab("pinksmooth", shield, -0.28, 0, back=False)
    for t in (-0.2, 0, 0.2):
        m.box("pinksmooth", c + t - 0.04, c + t + 0.04, 13.4, 13.75, -0.31, -0.28, "k")
    m.tone(pinksmooth=dark)
    m.cornice(c - 0.85, c + 0.85, 14.3, 14.72, -0.2, 0.32, back=0.2)
    m.box("pinksmooth", c - 0.62, c + 0.62, 15.5, 15.78, -0.4, 0.5)
    m.dome(c, 0.05, 15.78, 0.5, 0.3, 0, sides=10)
    m.box("pinksmooth", c - 0.07, c + 0.07, 16.0, 17.4, -0.02, 0.12)
    m.box("pinksmooth", c - 0.42, c + 0.42, 16.85, 16.99, -0.02, 0.12)
    m.tone(metal=(210, 208, 200))
    m.turned("metal", c + 0.05, 0.75, [(0.035, 15.4), (0.03, 21.5)], 5)  # flagpole


def build(textures, height):
    """Returns (meshes, wall outlines, the plot where mapped buildings are left out)."""
    from arcade import SCALE, SURFACES
    import trimesh

    picture, relief = field_stone()
    SCALE["field"] = 3.0
    SURFACES["field"] = trimesh.visual.material.PBRMaterial(name="field", baseColorTexture=picture, normalTexture=relief, metallicFactor=0.0, roughnessFactor=0.9)
    SURFACES["dark"] = trimesh.visual.material.PBRMaterial(name="dark", baseColorFactor=[7, 6, 6, 255], metallicFactor=0.0, roughnessFactor=1.0)
    sector = next(s for s in SECTORS if s.name == "Compañía de Jesús")
    m = Stone()
    spot = sector.at([CENTRE], [FRONT - 1.5])
    m.lift = float(height(spot[:, 0], spot[:, 1])[0])
    temple, hall = Stone(), Stone()
    tower(temple, T0 + TOWER / 2, FRONT, -1)
    tower(temple, T1 - TOWER / 2, FRONT, 1)
    centre(temple)
    body(temple)
    paraninfo(hall)
    put(m, temple, WIDE, AXIS, CENTRE, WIDE)
    put(m, hall, 1.106, 44.6, 50.4)
    loreto(m)
    san_ignacio(m)
    walls = [sector.slab(LEFT, RIGHT, FRONT, 39), sector.slab(0, LEFT, 0, 39), sector.slab(RIGHT, 42.9, FRONT + 1.2, 12), sector.slab(42.9, 59.7, FRONT + 0.4, 12)]
    walls += [sector.slab(16, 27.6, FRONT - 0.1, FRONT + 1)]
    plot = [sector.slab(0, 59.7, -9, 12), sector.slab(0, RIGHT, 0, 39)]  # the mapped outlines reach a little into the street
    shade_recesses(m)
    meshes = m.meshes("compania", sector, textures)
    others, ground, outline = merced(textures, height)
    meshes |= others
    # The viewer keeps the last material of a name that has no picture, and only one file carries the glass: under the
    # name "glass" this file's empty copy could win, and turn every window of the town white.
    pane = trimesh.visual.material.PBRMaterial(name="pane", baseColorFactor=[5, 7, 9, 255], metallicFactor=0.0, roughnessFactor=0.08)
    for mesh in meshes.values():
        if mesh.visual.material.name == "glass":
            mesh.visual.material = pane
    return meshes, [*walls, outline], [*plot, ground]
