"""The Cathedral's front between its two towers, drawn afresh: in the scan it is a blur. The towers are in towers.py.

Places and depths come from the drone scan, shapes from openly licensed photographs on Wikimedia Commons, above all
"Cusco. Peru - Laslovarga (14).jpg" (straightened and laid over the scan; wall stones agree to 3 cm, the portal to about
10 cm), "Catedral, Plaza de Armas, Cusco, Perú, 2015-07-31, DD 73.JPG" and "... DD 76.JPG", "Catedral del Cusco 02.jpg"
to "05.jpg" and "Interesting part of the city center of Cusco 26.jpg". Each stone of the plain walls takes the tone the
scan shows there. Simplified by eye: leaves, scrolls and figures, the pattern of the strapwork, the two statues.

t runs along the front from the left tower to the right one, u is the height in the scene, d metres behind the plain wall.
The left half is drawn and mirrored about AXIS.
"""
from pathlib import Path

import numpy as np
from mapbox_earcut import triangulate_float64
from shapely import affinity, unary_union
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient

from arcade import SCALE, WOOD, linear
from church import STONE, Stone, split_edges

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
ORIGIN, TURN = np.array([42.6073, -2.4991]), np.arctan2(-0.76073984, 0.64905693)  # a plane fitted to the scan's wall
AXIS = 23.6
LEFT, RIGHT = 10.15, 37.05  # inner corners of the towers
SINK = 0.0105  # the building stands this much lower per metre towards the right
BACK = 0.97  # here the scan goes on: back of the parapet and roofs
LIGHT = np.array([0.93, 0.88, 0.905])  # what a white wall facing the plaza gives back in the viewer (it never gets sun), measured

SALMON, GREY, DARK, SOOT = (155, 128, 113), (124, 118, 111), (86, 82, 78), (68, 66, 63)
MORTAR = (164, 142, 124)
GREEN, PALEGREEN, BRONZE = (52, 78, 62), (84, 108, 90), (52, 48, 43)


def frame():
    from ground import Local

    return Local(*ORIGIN, TURN)


PALE = linear(205, 205, 205)  # average of the andesite picture
SCALE["andesite"] = 1.3


def tint(rgb, average=PALE):
    return np.minimum(linear(*rgb) / LIGHT / average, 1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def bow(c, u, r, high, a0, a1, n=16):
    """Points on an ellipse, angles in degrees from the right, anticlockwise."""
    a = np.radians(np.linspace(a0, a1, n))
    return np.column_stack([c + r * np.cos(a), u + high * np.sin(a)])


def spline(points, n=8):
    """Smooth line through the points."""
    p = np.asarray(points, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    s = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s**2 + (3 * b - a - 3 * c + d) * s**3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.vstack([*out, p[-1:]])


def curl(c, u, r, start, turns, side=1, n=26, tight=0.16):
    """A volute winding inwards from radius r; start is the angle in degrees where it begins, side the way it winds."""
    s = np.linspace(0, 1, n)
    a, rr = np.radians(start) + side * s * turns * 2 * np.pi, r * (1 - s * (1 - tight))
    return np.column_stack([c + rr * np.cos(a), u + rr * np.sin(a)])


def post(t, d, h):
    """Plan of a square pier."""
    return [(t - h, d + h), (t - h, d - h), (t + h, d - h), (t + h, d + h), (t - h, d + h)]


def thick(line, w):
    return LineString(line).buffer(w / 2, cap_style="flat", join_style="mitre")


class Front(Stone):
    """The parts of a carved front: mouldings that run around corners, ribs that follow a curve, capitals, stones."""

    colour = SALMON

    def tone(self, rgb):
        self.colour = rgb
        self.tint = {"andesite": tint(rgb), "pink": tint(rgb, STONE)}

    def add(self, material, v, n, uv, faces, colour=None):
        super().add("andesite" if material == "pinksmooth" else material, v, n, uv, faces, colour)

    def rear(self, shape, d, material="andesite"):
        """An upright surface that faces away from the plaza, towards the roofs."""
        flat = np.asarray(orient(shape).exterior.coords)[:-1]
        tri = triangulate_float64(flat, np.array([len(flat)], np.uint32)).reshape(-1, 3)
        self.add(material, np.column_stack([flat, np.full(len(flat), d)]), np.tile([0, 0, 1], (len(flat), 1)), flat, tri)

    # -- mouldings ---------------------------------------------------------------------------------------------------
    def ledge(self, plan, profile, material="andesite", top=True, under=True):
        """A moulding that follows a line in plan [(t, d)], left to right as seen; profile = [(metres out, height)], upwards."""
        p, prof = np.asarray(plan, float), np.asarray(profile, float)
        long = [max(1, int(np.ceil(x / 0.8))) for x in np.hypot(*np.diff(p, axis=0).T)]  # even pieces, for the shading
        p = np.vstack([*[a + (b - a) * np.arange(k)[:, None] / k for a, b, k in zip(p, p[1:], long)], p[-1:]])
        ahead = unit(np.diff(p, axis=0))
        out = np.column_stack([ahead[:, 1], -ahead[:, 0]])
        closed = np.hypot(*(p[0] - p[-1])) < 1e-6
        mitre = np.vstack([out[:1], (out[:-1] + out[1:]) / np.maximum(1 + (out[:-1] * out[1:]).sum(1, keepdims=True), 0.3), out[-1:]])
        if closed:
            mitre[[0, -1]] = (out[-1] + out[0]) / max(1 + out[-1] @ out[0], 0.3)
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        rows = [np.column_stack([(p + mitre * o)[:, 0], np.full(len(p), h), (p + mitre * o)[:, 1]]) for o, h in prof]
        climb = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]) + prof[0, 1]
        for k in range(len(prof) - 1):
            do, dh = prof[k + 1] - prof[k]
            if abs(do) + abs(dh) < 1e-6:
                continue
            for i in range(len(p) - 1):
                n = unit(np.array([out[i, 0] * dh, -do, out[i, 1] * dh]))
                self.quad(material, [rows[k][i], rows[k][i + 1], rows[k + 1][i + 1], rows[k + 1][i]], n, [[run[i], climb[k]], [run[i + 1], climb[k]], [run[i + 1], climb[k + 1]], [run[i], climb[k + 1]]], None)
        for wanted, k, up in ((top, -1, 1), (under and prof[0, 1] > FLOOR, 0, -1)):
            if wanted:
                edge = p + mitre * prof[k, 0]
                self.plate(edge if closed else [*edge, (edge[-1, 0], 0.2), (edge[0, 0], 0.2)], prof[k, 1], material, up)

    def plate(self, outline, u, material="andesite", up=1):
        """A level surface, drawn in plan (t, d)."""
        shape = Polygon(outline).buffer(0)
        for poly in getattr(shape, "geoms", [shape]):
            flat = np.asarray(orient(poly).exterior.coords)[:-1]
            if poly.area > 1e-4:
                tri = triangulate_float64(flat, np.array([len(flat)], np.uint32)).reshape(-1, 3)
                self.add(material, np.column_stack([flat[:, 0], np.full(len(flat), u), flat[:, 1]]), np.tile([0, up, 0], (len(flat), 1)), flat, tri)

    def rib(self, line, profile, material="andesite", closed=False, ends=True):
        """A moulding that follows a line in elevation [(t, u)]; profile = [(metres to the left of the way, depth)]."""
        p, prof = np.asarray(line, float), np.asarray(profile, float)
        if prof[0, 0] > prof[-1, 0]:
            prof = prof[::-1]
        if closed:
            p = np.vstack([p, p[:1]]) if np.hypot(*(p[0] - p[-1])) > 1e-6 else p
        ahead = unit(np.diff(p, axis=0))
        side = np.column_stack([-ahead[:, 1], ahead[:, 0]])
        before, after = np.vstack([side[-1:] if closed else side[:1], side]), np.vstack([side, side[:1] if closed else side[-1:]])
        turn = (before * after).sum(1, keepdims=True)
        mitre = (before + after) / np.maximum(1 + turn, 0.35)
        soft = turn[:, 0] > 0.8
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        rows = [np.column_stack([p + mitre * o, np.full(len(p), d)]) for o, d in prof]
        across = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
        for k in range(len(prof) - 1):
            do, dd = prof[k + 1] - prof[k]
            if abs(do) + abs(dd) < 1e-6:
                continue
            for i in range(len(p) - 1):
                n = []
                for j in (i, i + 1):
                    s = unit(before[j] + after[j]) if soft[j] else side[i]
                    n.append(unit(np.array([s[0] * dd, s[1] * dd, -do])))
                self.add(material, [rows[k][i], rows[k][i + 1], rows[k + 1][i + 1], rows[k + 1][i]], [n[0], n[1], n[1], n[0]], [[run[i], across[k]], [run[i + 1], across[k]], [run[i + 1], across[k + 1]], [run[i], across[k + 1]]], [[0, 1, 2], [0, 2, 3]])
        if ends and not closed:
            for j, way in ((0, -1), (-1, 1)):
                edge = np.array([[o, d] for o, d in prof])
                deep = edge[:, 1].max()
                flat = np.vstack([edge, [edge[-1, 0], deep], [edge[0, 0], deep]])
                flat = flat[np.r_[True, np.hypot(*np.diff(flat, axis=0).T) > 1e-6]]
                shape = Polygon(flat).buffer(0)
                for poly in getattr(shape, "geoms", [shape]):
                    if poly.area < 1e-5:
                        continue
                    q = np.asarray(orient(poly).exterior.coords)[:-1]
                    v = np.column_stack([p[j] + np.outer(q[:, 0], mitre[j]), q[:, 1]])
                    normal = np.array([*(ahead[j] * way), 0])
                    self.add(material, v, np.tile(normal, (len(v), 1)), q, triangulate_float64(q, np.array([len(q)], np.uint32)).reshape(-1, 3))

    def band(self, line, w, d, out, material="andesite", closed=False):
        """A rounded rib of the given width, standing out from the plane at depth d."""
        a = np.linspace(0, np.pi, 6)
        self.rib(line, np.column_stack([-w / 2 * np.cos(a), d - out * np.sin(a)]), material, closed)

    def cut(self, shape, d, out, bevel=0.012, material="andesite"):
        """Flat relief with a slightly sloping edge."""
        for poly in getattr(shape, "geoms", [shape]):
            if poly.geom_type == "Polygon" and poly.area > 2e-4:
                self.slab(material, poly.simplify(0.003), d - out, d, back=False)

    # -- stones ------------------------------------------------------------------------------------------------------
    def stone(self, corners, d, out, bevel, colour, material="andesite"):
        """A dressed stone with sloping edges; corners anticlockwise in (t, u), convex."""
        p = np.asarray(corners, float)
        way = unit(np.roll(p, -1, 0) - p)
        inward = np.column_stack([-way[:, 1], way[:, 0]])
        q = p + (inward + np.roll(inward, 1, 0)) / np.maximum(1 + (inward * np.roll(inward, 1, 0)).sum(1, keepdims=True), 0.3) * bevel
        k = np.arange(1, len(p) - 1)
        shift = self.random.random(2) * 3
        self.add(material, np.column_stack([q, np.full(len(q), d - out)]), np.tile([0, 0, -1], (len(q), 1)), q + shift, np.column_stack([np.zeros_like(k), k, k + 1]), colour)
        for i in range(len(p)):
            j = (i + 1) % len(p)
            n = unit(np.array([-inward[i, 0] * out, -inward[i, 1] * out, -bevel]))
            self.add(material, [[*p[i], d], [*p[j], d], [*q[j], d - out], [*q[i], d - out]], np.tile(n, (4, 1)), np.array([p[i], p[j], q[j], q[i]]) + shift, [[0, 1, 2], [0, 2, 3]], colour)

    def ashlar(self, region, d, look, course=0.31, length=(0.38, 0.78), joint=0.014, out=0.014, bevel=0.012, mortar=MORTAR):
        """A wall of squared stones, each in the tone that look(t, u, w, h) finds in the scan."""
        self.slab("andesite", region, d + out, d + out + 0.02, back=False) if mortar is None else self.slab_in(mortar, region, d + out)
        t0, u0, t1, u1 = region.bounds
        rows = max(1, round((u1 - u0) / course))
        edges = np.linspace(u0, u1, rows + 1)
        edges[1:-1] += self.random.uniform(-0.05, 0.05, rows - 1) * course * 2
        for a, b in zip(edges, edges[1:]):
            t = t0 - self.random.uniform(0, length[0])
            while t < t1:
                w = self.random.uniform(*length)
                cell = box(t + joint / 2, a + joint / 2, t + w - joint / 2, b - joint / 2)
                part = cell.intersection(region)
                if part.area > 0.004:
                    colour = look(*part.centroid.coords[0], w, b - a)
                    if part.area > cell.area * 0.999:
                        self.stone([(t + joint / 2, a + joint / 2), (t + w - joint / 2, a + joint / 2), (t + w - joint / 2, b - joint / 2), (t + joint / 2, b - joint / 2)], d + out, out, bevel, colour)
                    else:
                        keep, self.tint = self.tint, {"andesite": colour}
                        self.slab("andesite", cell.intersection(region.buffer(-joint / 2)), d, d + out, back=False)
                        self.tint = keep
                t += w

    def coursed(self, plan, u0, u1, look, course=0.31, length=(0.3, 0.6)):
        """The same along a line in plan, left to right as seen: each stretch is a wall of its own."""
        for a, b in zip(np.asarray(plan, float)[:-1], np.asarray(plan, float)[1:]):
            size = np.hypot(*(b - a))
            if size < 0.02:
                continue
            way = (b - a) / size
            self.wall(a, b, box(0, u0, size, u1), lambda t, u, w, h: look(*(a + way * t)[:1], u, w, h), course, length)

    def wall(self, a, b, region, look, course=0.31, length=(0.38, 0.78)):
        """Squared stones on the upright plane through a and b in plan; region and look measure along it from a."""
        flat = Front()
        flat.random = self.random
        flat.ashlar(region, 0, look, course, length)
        self.onto(flat, a, b)

    def onto(self, flat, a, b):
        """Stand a flat drawing on the plane through a and b, its left edge at a."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        way = unit(b - a)
        out = np.array([way[1], -way[0]])
        turn = lambda p: np.column_stack([p[:, 0] * way[0] - p[:, 2] * out[0], p[:, 1], p[:, 0] * way[1] - p[:, 2] * out[1]])
        for material, q in flat.parts.items():
            start = 0
            for v, n, uv, f, colour in zip(q["v"], q["n"], q["uv"], q["f"], q["c"]):
                self.add(material, turn(v) + [a[0], 0, a[1]], turn(n), uv * SCALE[material], f - start, colour)
                start += len(v)

    def slab_in(self, rgb, region, d):
        keep, self.tint = self.tint, {"andesite": tint(rgb)}
        self.slab("andesite", region, d, d + 0.02, back=False)
        self.tint = keep

    # -- round things ------------------------------------------------------------------------------------------------
    def bent(self, flat, t, d, r):
        """Copy a flat relief (its t measured along the shaft's skin, its d from the skin) onto a round shaft."""
        for material, q in flat.parts.items():
            start = 0
            for v, n, uv, f, colour in zip(q["v"], q["n"], q["uv"], q["f"], q["c"]):
                v, n = v - [0, flat.lift, 0], n
                a, rr = v[:, 0] / r, r - v[:, 2]
                s, c = np.sin(a), np.cos(a)
                self.add(material, np.column_stack([t + rr * s, v[:, 1], d - rr * c]), np.column_stack([n[:, 0] * c - n[:, 2] * s, n[:, 1], n[:, 0] * s + n[:, 2] * c]), uv * SCALE[material], f - start, colour)
                start += len(v)

    def ball(self, t, u, d, r, sides=12, material="andesite", squash=1.0):
        a = np.linspace(-np.pi / 2, np.pi / 2, max(5, sides // 2 + 1))
        self.turned(material, t, d, np.column_stack([r * np.cos(a) + 1e-4, u + r * squash * np.sin(a)]), sides)

    def leaf(self, t, d, w, foot, high, r0, r1, wide, lean=1.0):
        """An acanthus leaf on the bell of a capital: grows up along it and curls out at the tip. w = its direction."""
        s = np.linspace(0, 1, 8)
        u = foot + high * np.where(s < 0.8, s / 0.8, 1 - (s - 0.8) * 0.9)
        r = r0 + (r1 - r0) * s**1.6 + lean * 0.35 * wide * np.clip((s - 0.55) / 0.45, 0, 1) ** 1.6
        half = wide / 2 * np.array([0.75, 0.86, 0.98, 1.05, 1.0, 0.85, 0.6, 0.22])
        half *= 1 + 0.2 * np.array([0, 1, -1, 1, -1, 1, -0.5, 0])  # lobes
        ways = np.array([-1, -0.5, 0, 0.5, 1])
        lift = np.array([-0.035, 0.018, 0.0, 0.018, -0.035]) * wide / 0.12  # raised between the midrib and the edge
        radial, tangent = np.array([np.cos(w), 0, np.sin(w)]), np.array([-np.sin(w), 0, np.cos(w)])
        v = np.array([[np.array([t, u[i], d]) + radial * (r[i] + lift[j] * 0.6 + 0.004) + tangent * half[i] * ways[j] for j in range(5)] for i in range(8)])
        du, dv = np.gradient(v, axis=0), np.gradient(v, axis=1)
        n = unit(np.cross(dv, du))
        n *= np.sign((n * radial).sum(2, keepdims=True) + (n[..., 1:2] * 0.3) + 1e-9)
        i, j = np.meshgrid(np.arange(7), np.arange(4), indexing="ij")
        k = (i * 5 + j).ravel()
        faces = np.concatenate([np.c_[k, k + 1, k + 6], np.c_[k, k + 6, k + 5]])
        uv = np.stack([ways[None] * half[:, None], np.repeat(u[:, None], 5, 1)], 2).reshape(-1, 2)
        self.add("andesite", v.reshape(-1, 3), n.reshape(-1, 3), uv, faces)
        # The curled tip is seen from below as well.
        self.add("andesite", v[4:].reshape(-1, 3) - radial * 0.006, -n[4:].reshape(-1, 3), uv[20:], np.concatenate([np.c_[k[:12], k[:12] + 1, k[:12] + 6], np.c_[k[:12], k[:12] + 6, k[:12] + 5]]))

    def capital(self, t, d, u0, u1, r):
        """Corinthian: ring, two rows of leaves on a bell, volutes under a hollow-sided slab with a flower on each side."""
        h = u1 - u0
        self.turned("andesite", t, d, [(r, u0 - 0.02), (r * 1.14, u0), (r * 1.14, u0 + 0.03), (r * 0.98, u0 + 0.045)], 20)
        keep, self.tint = self.tint, {"andesite": self.tint["andesite"] * 0.4}  # the bell lies in the shade of its leaves
        self.turned("andesite", t, d, [(r * 0.9, u0 + 0.03), (r * 0.88, u0 + h * 0.5), (r * 1.0, u0 + h * 0.75), (r * 1.25, u0 + h * 0.87)], 16)
        self.tint = keep
        for k in range(8):
            self.leaf(t, d, np.pi / 4 * k, u0 + 0.05, h * 0.63, r * 0.93, r * 1.12, r * 0.74, 1.5)
            self.leaf(t, d, np.pi / 4 * (k + 0.5), u0 + 0.03, h * 0.36, r * 1.03, r * 1.16, r * 0.76, 1.3)
        for k in range(8):  # small curls between the upper leaves
            w = np.pi / 4 * (k + 0.5)
            self.ball(t + np.cos(w) * r * 1.13, u0 + h * 0.76, d + np.sin(w) * r * 1.13, r * 0.15, 8)
        reach = r * 1.62
        for k in range(4):  # volutes at the corners
            w = np.pi / 4 + k * np.pi / 2
            c, s = np.cos(w), np.sin(w)
            part = Front()
            part.tint = self.tint
            part.lift = 0.0
            line = np.vstack([spline([(r * 0.95, u0 + h * 0.5), (r * 1.12, u0 + h * 0.72), (reach * 0.93, u0 + h * 0.885)], 4)[:-1], curl(reach * 0.93, u0 + h * 0.885 - r * 0.24, r * 0.24, 90, 1.4, -1, 16)])
            part.rib(line, [(-0.012, 0.055), (-0.012, -0.055), (0.012, -0.055), (0.012, 0.055)])
            for material, q in part.parts.items():
                start = 0
                for v, n, uv, f, colour in zip(q["v"], q["n"], q["uv"], q["f"], q["c"]):
                    x = lambda p: np.column_stack([p[:, 0] * c - p[:, 2] * s, p[:, 1], p[:, 0] * s + p[:, 2] * c])
                    self.add(material, x(v) + [t, 0, d], x(n), uv * SCALE[material], f - start, colour)
                    start += len(v)
        a = np.linspace(-1, 1, 7)
        rim = np.vstack([np.column_stack([a * reach * 0.74, -(reach * 0.74 - (1 - a**2) * r * 0.3)]) @ np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]]) for w in np.arange(4) * np.pi / 2]) + [t, d]
        self.ledge(np.vstack([rim, rim[:1]]), [(-0.03, u0 + h * 0.88), (0, u0 + h * 0.91), (0, u0 + h * 0.95), (0.03, u0 + h * 0.96), (0.03, u1)], top=False)
        self.plate(rim, u1)
        self.plate(rim, u0 + h * 0.885, up=-1)
        for w in (-np.pi / 2, 0, np.pi):  # flowers
            self.ball(t + np.cos(w) * reach * 0.6, u0 + h * 0.93, d + np.sin(w) * reach * 0.6, r * 0.17, 8)

    def shaft(self, t, d, r, u0, u1, ring, carved=None, swag=False):
        """Base, shaft with a ring at the given height, and what decorates it."""
        b = 0.24
        self.turned("andesite", t, d, [(r * 1.4, u0), (r * 1.48, u0 + b * 0.12), (r * 1.48, u0 + b * 0.24), (r * 1.38, u0 + b * 0.38), (r * 1.2, u0 + b * 0.44), (r * 1.14, u0 + b * 0.56), (r * 1.2, u0 + b * 0.64), (r * 1.26, u0 + b * 0.74), (r * 1.24, u0 + b * 0.86), (r * 1.08, u0 + b * 0.95), (r * 1.03, u0 + b)], 24)
        self.turned("andesite", t, d, [(r, u0 + b), (r, ring - 0.05)], 24)
        self.turned("andesite", t, d, [(r, ring - 0.05), (r * 1.1, ring - 0.035), (r * 1.12, ring), (r * 1.1, ring + 0.035), (r * 0.99, ring + 0.05)], 24)
        s = np.linspace(0, 1, 7)
        self.turned("andesite", t, d, np.column_stack([r * (0.99 - 0.13 * s**1.6), ring + 0.05 + (u1 - ring - 0.05) * s]), 24)
        if carved:
            flat = Front()
            flat.tint = self.tint
            strapwork_round(flat, r, u0 + b + 0.04, ring - 0.09, carved)
            keep, self.tint = self.tint, {"andesite": self.tint["andesite"] * 0.72}  # dirt between the straps
            self.turned("andesite", t, d, [(r * 1.004, u0 + b + 0.02), (r * 1.004, ring - 0.06)], 24)
            self.tint = keep
            self.bent(flat, t, d, r)
        if swag:
            flat = Front()
            flat.tint = self.tint
            for k in range(3):  # three swags of cloth around it, each with fruit
                x = (k - 1) * 2 * np.pi * r / 3
                w = np.pi * r / 3
                low = np.column_stack([np.linspace(-1, 1, 15) * w, ring - 0.17 - 0.12 * (1 - np.linspace(-1, 1, 15) ** 2)])
                scallop = low + np.column_stack([np.zeros(15), -0.035 * np.abs(np.sin(np.linspace(0, 5 * np.pi, 15)))])
                flat.cut(Polygon(np.vstack([[(-w, ring - 0.1), (0, ring - 0.17), (w, ring - 0.1)], scallop[::-1]]) + [x, 0]).buffer(0), 0, 0.02)
                flat.cut(thick(np.array([(-w, ring - 0.12), (0, ring - 0.21), (w, ring - 0.12)]) + [x, 0], 0.02), 0, 0.032)
                for y, n in ((ring - 0.1, 4), (ring - 0.145, 3)):
                    for q in np.arange(n) - (n - 1) / 2:
                        flat.cut(Point(x + q * 0.052, y).buffer(0.024, 3), 0, 0.034)
                flat.cut(Polygon([(x - 0.028, ring - 0.31), (x + 0.028, ring - 0.31), (x + 0.04, ring - 0.37), (x, ring - 0.44), (x - 0.04, ring - 0.37)]), 0, 0.024)
            self.bent(flat, t, d, r * 0.995)


def strapwork_round(m, r, u0, u1, letters):
    """Cut bands around the foot of a shaft, with a monogram in front."""
    mid, lines = (u0 + u1) / 2, []
    step = 2 * np.pi * r / 8
    for k in range(-4, 4):
        x = k * step
        for j, y in enumerate(np.linspace(u0 + 0.12, u1 - 0.12, 5)):
            if k == 0 and j == 2:
                continue  # room for the letters
            if (k + j) % 2:  # an eight-sided ring with arms
                a = np.radians(np.arange(9) * 45 + 22.5)
                lines += [np.column_stack([x + 0.062 * np.cos(a), y + 0.075 * np.sin(a)]), [(x - 0.13, y), (x - 0.06, y)], [(x + 0.06, y), (x + 0.13, y)]]
            else:  # an upright strap that forks
                lines += [[(x, y - 0.09), (x, y + 0.09)], [(x - 0.06, y + 0.13), (x, y + 0.07), (x + 0.06, y + 0.13)], [(x - 0.06, y - 0.13), (x, y - 0.07), (x + 0.06, y - 0.13)]]
    lines += [bow(0, mid, 0.13, 0.15, 25, 155, 7), bow(0, mid, 0.13, 0.15, 205, 335, 7)]
    m.cut(unary_union([thick(p, 0.032) for p in lines]), 0, 0.02)
    m.cut(unary_union([thick(np.asarray(p) * [0.055, 0.075] + [x, mid], 0.02) for x, p in letters_of(letters, 0.075)]), 0, 0.022)


GLYPHS = {  # strokes in a box from -1 to 1
    "B": [[(-0.6, 0), (-0.6, 1), (0.3, 1), (0.6, 0.55), (0.25, 0.08), (0.75, -0.45), (0.3, -1), (-0.6, -1), (-0.6, 0), (0.2, 0.05)]], "L": [[(-0.6, 1), (-0.6, -1), (0.7, -1)]], "X": [[(-0.8, -1), (0.8, 1)], [(-0.8, 1), (0.8, -1)]],
    "C": [[(0.8, 0.6), (0.3, 1), (-0.4, 0.9), (-0.8, 0.3), (-0.8, -0.3), (-0.4, -0.9), (0.3, -1), (0.8, -0.6)]], "D": [[(-0.6, 0), (-0.6, 1), (0.2, 1), (0.8, 0.45), (0.8, -0.45), (0.2, -1), (-0.6, -1), (-0.6, 0)]],
    "A": [[(-1, -1), (0, 1), (1, -1)], [(-0.55, -0.2), (0.55, -0.2)]], "S": [[(0.85, 0.7), (0.3, 1), (-0.5, 0.9), (-0.8, 0.45), (-0.3, 0.1), (0.4, -0.1), (0.85, -0.5), (0.4, -0.95), (-0.4, -1), (-0.9, -0.7)]],
    "V": [[(-1, 1), (0, -1), (1, 1)]], "M": [[(-1, -1), (-0.8, 1), (0, -0.3), (0.8, 1), (1, -1)]], "P": [[(-0.6, -1), (-0.6, 1), (0.3, 1), (0.75, 0.6), (0.3, 0.1), (-0.6, 0.1)]],
    "T": [[(-0.9, 1), (0.9, 1)], [(0, 1), (0, -1)]], "E": [[(0.7, 1), (-0.6, 1), (-0.6, -1), (0.7, -1)], [(-0.6, 0), (0.4, 0)]], "R": [[(-0.6, -1), (-0.6, 1), (0.3, 1), (0.75, 0.6), (0.3, 0.1), (-0.6, 0.1)], [(0, 0.1), (0.8, -1)]],
    "I": [[(0, -1), (0, 1)]], "H": [[(-0.7, -1), (-0.7, 1)], [(0.7, -1), (0.7, 1)], [(-0.7, 0), (0.7, 0)]],
}


def letters_of(word, step):
    return [((k - (len(word) - 1) / 2) * step * 1.6, stroke) for k, c in enumerate(word) if c in GLYPHS for stroke in GLYPHS[c]]


def strapwork_panel(m, t, u0, u1, d, half):
    """The pierced pattern on a pedestal: a long shield amid straps that meet at angles."""
    mid, h = (u0 + u1) / 2, (u1 - u0) / 2
    w = 0.062
    shield = LineString([(t, mid - h * 0.36), (t, mid + h * 0.36)]).buffer(half * 0.2, 6)
    parts = [box(t - half, u0, t + half, u1).difference(box(t - half + w, u0 + w, t + half - w, u1 - w)), shield, shield.buffer(0.07).difference(shield.buffer(0.022))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            at = lambda x, y: (t + sx * half * x, mid + sy * h * y)
            parts += [thick(p, w) for p in ([at(0.95, 0.95), at(0.45, 0.68), at(0.12, 0.68), at(0, 0.5)], [at(0.45, 0.68), at(0.62, 0.45), at(0.95, 0.38)], [at(0.34, 0.2), at(0.62, 0.2), at(0.95, 0.38)], [at(0.62, 0.2), at(0.66, -0.02)], [at(0, 0.68), at(0, 0.95)])]
    m.cut(unary_union(parts).intersection(box(t - half, u0, t + half, u1)), d, 0.028)


def tablet(m):
    """The inscription over the great door."""
    t, u, d = AXIS, 12.62, -1.62
    m.tone(SALMON)
    m.slab("andesite", box(t - 0.98, 12.2, t + 0.98, 13.02), d, d + 0.2, back=False)
    field = LineString([(t - 0.42, u), (t + 0.42, u)]).buffer(0.17, 8)
    m.rib(np.asarray(field.exterior.coords)[::-1], [(-0.0, d), (-0.0, d - 0.035), (0.03, d - 0.05), (0.06, d - 0.03), (0.06, d)], closed=True)
    m.tone((112, 94, 84))
    m.cut(unary_union([thick(np.asarray(p) * [0.028, 0.062] + [t + x, u], 0.016) for x, p in letters_of("ASSVMPTA EST MR", 0.0355)]), d, 0.008)
    m.tone(SALMON)
    for s in (-1, 1):
        for a in np.linspace(-65, 65, 9):  # the row of leaves around both ends
            p = np.array([t + s * (0.44 + 0.3 * np.cos(np.radians(a))), u + 0.3 * np.sin(np.radians(a))])
            m.cut(affinity.rotate(Polygon([(p[0] - 0.045, p[1]), (p[0], p[1] - 0.026), (p[0] + 0.05, p[1]), (p[0], p[1] + 0.026)]), s * a), d, 0.04)
        for k in range(4):
            m.cut(Point(t + s * (0.09 + k * 0.1), u + 0.27 + 0.03 * (k % 2)).buffer(0.045, 5), d, 0.04)
        m.band(curl(t + s * 0.78, u - 0.24, 0.13, 90, 1.3, -s), 0.05, d, 0.06)
        m.band(curl(t + s * 0.8, u + 0.12, 0.12, 180 if s > 0 else 0, 0.8, s), 0.045, d, 0.05)
        m.band(curl(t + s * 0.24, u - 0.3, 0.07, 90, 1.2, s), 0.03, d, 0.04)


# ---------------------------------------------------------------------------------------------------------------------
# The great portal. Everything from here to mirror() is the left half.
P1, P2, P3 = (17.38, -1.06, 0.215), (19.72, -1.16, 0.235), (20.38, -1.81, 0.26)  # the lower columns: place, depth, radius
U1, U2, U3, U4 = (17.36, -1.03, 0.178), (19.67, -1.1, 0.178), (20.33, -1.77, 0.18), (21.9, -1.84, 0.18)
FLOOR = 3.2


def around(pieces, start, stop):
    """Plan of a wall with things standing before it: pieces = [(from, to, depth)]; the last word is stop's depth."""
    line, depth = [(start[0], 0.0), (start[0], start[1])], start[1]
    for a, b, d, then in pieces:
        line += [(a, depth), (a, d), (b, d), (b, then)]
        depth = then
    line += [(stop, depth)]
    keep = [line[0]]
    for p in line[1:]:
        if np.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) > 1e-6:
            keep.append(p)
    return keep


def halves(line, a, b):
    """A line in plan without its stretch between a and b."""
    line = [tuple(map(float, q)) for q in line]
    depth = next(p[1] for p, q in zip(line, line[1:]) if p[0] <= a <= q[0] and p[1] == q[1])
    return [q for q in line if q[0] <= a] + [(a, depth)], [(b, depth)] + [q for q in line if q[0] >= b]


def pedestals(m):
    half = 0.385
    line = around([(P1[0] - half, P1[0] + half, -1.45, -0.62), (P2[0] - half, P3[0] - half, -1.55, -1.55), (P3[0] - half, P3[0] + half, -2.2, -1.75)], (16.72, -0.35), 21.2) + [(21.2, -1.5), (21.47, -1.5), (21.47, -0.8)]
    foot = [(0.17, FLOOR), (0.17, 4.05), (0.15, 4.07), (0.15, 4.1), (0.12, 4.12), (0.14, 4.16), (0.12, 4.21), (0.07, 4.23), (0.075, 4.28), (0.03, 4.34), (0.0, 4.38)]
    m.tone(SALMON)
    m.ledge(line, foot, top=False)
    m.tone(DARK)
    m.ledge(line, [(0, 4.38), (0, 5.0)], top=False)
    m.tone(GREY)
    m.ledge(line, [(0, 5.0), (0, 5.36), (0.03, 5.38), (0.035, 5.42), (0.0, 5.45)], top=False)
    m.tone(SALMON)
    m.ledge(line, [(0, 5.45), (0, 5.54), (0.03, 5.56), (0.05, 5.61), (0.09, 5.66), (0.09, 5.68), (0.14, 5.69)], top=False)
    m.tone(SOOT)
    m.ledge(line, [(0.14, 5.69), (0.16, 5.71), (0.16, 5.84), (0.14, 5.86)])
    m.tone((112, 104, 97))
    for t, d in ((P1[0], -1.45), (P2[0] - 0.02, -1.55), (P3[0], -2.2)):
        strapwork_panel(m, t, 4.42, 5.34, d, 0.33 if t != P2[0] - 0.02 else 0.29)
    # The round shield between them.
    t, u, d = 18.55, 4.87, -0.62
    m.tone(DARK)
    m.rib(bow(t, u, 0.34, 0.34, 0, 360, 25)[:-1], [(-0.03, d), (-0.03, d - 0.03), (0.03, d - 0.03), (0.03, d)], closed=True)
    m.cut(Point(t, u).buffer(0.24, 8), d, 0.02)
    m.cut(unary_union([thick(p, 0.05) for s in (-1, 1) for p in ([(t + s * 0.36, u), (t + s * 0.6, u)], [(t + s * 0.26, u + 0.25), (t + s * 0.5, u + 0.42)], [(t + s * 0.26, u - 0.25), (t + s * 0.5, u - 0.42)])]), d, 0.025)


def lower_wall(m, look):
    """Behind the lower columns: strips of wall stepping forward to the door, and the niche."""
    line = around([(17.03, 17.86, -0.62, -0.5), (19.3, 20.0, -1.0, -1.35)], (16.88, -0.34), 20.74) + [(20.74, -1.5)]
    m.tone(SALMON)
    m.coursed(line, 5.8, 11.0, look)
    m.ledge(line, [(0, 5.84), (0.06, 5.85), (0.06, 5.95), (0.02, 6.0), (0, 6.02)], top=False)
    for part in halves(line, 17.88, 19.28):
        m.ledge(part, [(0, 9.5), (0.02, 9.52), (0.02, 9.56), (0.05, 9.6), (0.09, 9.63), (0.09, 9.72), (0, 9.74)], top=False)
        m.ledge(part, [(0, 9.12), (0.025, 9.14), (0.025, 9.19), (0, 9.21)], top=False)
    for k, t in enumerate((17.1, 17.24, 17.62, 17.76)):  # upright mouldings on the strip beside the outer column
        m.box("andesite", t - 0.025, t + 0.025, 6.02, 9.12, -0.655, -0.62, "k")
    niche(m, look)


def niche(m, look):
    """The empty niche between the columns: shelf, moulded head, broken curved gable and a lobed crown above it."""
    c, d = 18.58, -0.5
    half = 0.38
    hole = Polygon([(c - half, 7.86), (c + half, 7.86), *bow(c, 9.32, half, 0.36, 0, 180, 13)])
    m.ashlar(hole, d - 0.02, look, 0.36, (0.3, 0.55), mortar=MORTAR)
    m.tone(SALMON)
    ring = np.vstack([[(c - half - 0.05, 7.86)], bow(c, 9.32, half + 0.05, 0.41, 180, 0, 15), [(c + half + 0.05, 7.86)]])
    m.rib(ring, [(0.05, d), (0.05, d - 0.1), (0.02, d - 0.13), (-0.02, d - 0.12), (-0.05, d - 0.07), (-0.05, d)])
    for s in (-1, 1):
        x = c + s * 0.56
        m.box("andesite", x - 0.07, x + 0.07, 8.5, 9.5, d - 0.1, d, "k")
        # The hanging console: a fluted scroll with drops.
        for k in range(4):
            m.box("andesite", x - 0.085 + k * 0.046, x - 0.085 + k * 0.046 + 0.032, 8.86, 9.22, d - 0.25, d - 0.1, "k")
        m.turned_across(x, 9.16, d - 0.17, 0.09, 0.2)
        m.turned_across(x, 8.86, d - 0.14, 0.06, 0.2)
        m.box("andesite", x - 0.12, x + 0.12, 9.24, 9.3, d - 0.28, d, "k")
        for y in (8.64, 8.72):
            m.box("andesite", x - 0.1, x + 0.1, y, y + 0.04, d - 0.17, d, "k")
        m.box("andesite", x - 0.09, x + 0.09, 9.3, 9.52, d - 0.2, d, "k")
        # Half of the broken gable: level at the outside, then curving up and over the niche.
        low = spline([(c + s * 0.8, 9.58), (c + s * 0.6, 9.6), (c + s * 0.47, 9.82), (c + s * 0.28, 10.05), (c + s * 0.2, 10.08)], 5)
        side = -s
        m.tone((132, 110, 98))
        m.rib(low, [(side * 0.0, d), (side * 0.0, d - 0.16), (side * 0.05, d - 0.2), (side * 0.07, d - 0.28), (side * 0.12, d - 0.31), (side * 0.12, d)][:: 1 if side > 0 else -1])
        m.tone(SALMON)
        # The hook that rises through the break and carries the crown.
        m.band(spline([(c + s * 0.36, 9.84), (c + s * 0.28, 9.66), (c + s * 0.17, 9.74), (c + s * 0.17, 10.0), (c + s * 0.2, 10.32), (c + s * 0.17, 10.46)], 5), 0.09, d, 0.14)
        m.band(curl(c + s * 0.4, 10.3, 0.13, -90, 1.1, s), 0.055, d, 0.09)
        m.band(curl(c + s * 0.62, 9.98, 0.1, -90, 1.1, s), 0.045, d, 0.08)
        m.pinnacle(c + s * 0.73, d - 0.1, 9.74, 0.3)
    crown = np.vstack([[(c - 0.52, 10.45), (c - 0.4, 10.47)], bow(c, 10.42, 0.31, 0.2, 165, 15, 11), [(c + 0.4, 10.47), (c + 0.52, 10.45)]])
    m.tone((128, 110, 98))
    m.rib(crown, [(0.12, d), (0.12, d - 0.27), (0.08, d - 0.29), (0.05, d - 0.22), (0.0, d - 0.17), (0.0, d)])
    m.tone(SALMON)
    # Shelf for a statue, its fluted bowl and the relief below.
    shelf(m, c, 7.5, 0.5, 0.42, d, plinth=0.28)
    m.tone((150, 122, 106))
    lines = [bow(c, 6.42, 0.17, 0.24, 0, 360, 17)]
    for s in (-1, 1):
        lines += [[(c + s * 0.17, 6.42), (c + s * 0.27, 6.42), (c + s * 0.27, 6.6)], [(c + s * 0.27, 6.42), (c + s * 0.27, 6.22)], [(c + s * 0.36, 6.05), (c + s * 0.36, 6.8), (c + s * 0.22, 6.8)], [(c + s * 0.1, 6.64), (c + s * 0.25, 6.74), (c + s * 0.36, 6.68)], [(c + s * 0.1, 6.2), (c + s * 0.2, 6.08), (c + s * 0.36, 6.12)], [(c + s * 0.3, 6.95), (c + s * 0.18, 6.88), (c + s * 0.12, 6.98)], [(c + s * 0.0, 6.88), (c + s * 0.12, 6.8)]]
    m.cut(unary_union([thick(p, 0.034) for p in lines]), d, 0.022)


def shelf(m, c, u, half, out, d, plinth=0.0, bowl=0.3):
    """A bracket for a statue: moulded slab on a fluted half bowl with a drop."""
    m.tone((138, 114, 100))
    line = [(c - half, d), (c - half, d - out), (c + half, d - out), (c + half, d)]
    m.ledge([(t + (0.08 if t < c else -0.08), min(d, q + 0.08)) for t, q in line], [(-0.05, u), (0, u + 0.02), (0.02, u + 0.1), (0.05, u + 0.14), (0.08, u + 0.16), (0.08, u + 0.24)], top=True)
    m.tone(SALMON)
    inner = half * 0.62
    m.box("andesite", c - inner, c + inner, u - 0.09, u, d - out * 0.72, d, "k")
    a = np.linspace(0, np.pi / 2, 7)
    m.turned("andesite", c, d - 0.02, np.column_stack([0.05 + inner * 0.95 * np.sin(a), u - 0.09 - bowl * np.cos(a)]), 26)
    for w in np.linspace(np.pi * 1.05, np.pi * 1.95, 11):  # flutes
        for p, q in zip(a[1:], a[2:]):
            r0, r1 = 0.06 + inner * 0.95 * np.sin(p), 0.06 + inner * 0.95 * np.sin(q)
            u0, u1 = u - 0.09 - bowl * np.cos(p), u - 0.09 - bowl * np.cos(q)
            side = np.array([-np.sin(w), np.cos(w)]) * 0.012
            v = [[c + r * np.cos(w) + k * side[0], y - 0.004, d - 0.02 + r * np.sin(w) + k * side[1]] for r, y in ((r0, u0), (r1, u1)) for k in (-1, 1)]
            m.add("andesite", v, np.tile(unit(np.array([np.cos(w), -0.5, np.sin(w)])), (4, 1)), [[0, 0], [0.02, 0], [0, 0.1], [0.02, 0.1]], [[0, 1, 3], [0, 3, 2]])
    m.turned("andesite", c, d - 0.03, [(0.01, u - bowl - 0.32), (0.035, u - bowl - 0.28), (0.02, u - bowl - 0.22), (0.07, u - bowl - 0.17), (0.05, u - bowl - 0.12), (0.09, u - bowl - 0.07)], 10)
    if plinth:
        m.box("andesite", c - plinth, c + plinth, u + 0.24, u + 0.52, d - 0.24, d, "k")
        m.box("andesite", c - plinth - 0.03, c + plinth + 0.03, u + 0.5, u + 0.55, d - 0.27, d, "k")


def jamb(m):
    """The stepped pier beside the great door, with its carved strip, and the arch it carries."""
    line = [(20.72, -1.3), (20.72, -1.52), (20.8, -1.52), (20.8, -1.7), (21.08, -1.7), (21.08, -1.52), (21.28, -1.52), (21.28, -1.62), (21.47, -1.62), (21.47, -0.7)]
    m.tone(SALMON)
    m.ledge(line, [(0, 5.8), (0, 9.7)], top=False)
    m.ledge(line, [(0, 5.84), (0.03, 5.86), (0.03, 5.96), (0, 5.98)], top=False)
    m.ledge(line, [(0, 9.28), (0.02, 9.3), (0.045, 9.32), (0.045, 9.37), (0, 9.39)], top=False)
    m.ledge(line, [(0, 9.64), (0.03, 9.66), (0.05, 9.7), (0.1, 9.74), (0.13, 9.75), (0.13, 9.85), (0.1, 9.87)])
    c = 20.94
    m.cut(box(c - 0.1, 9.42, c + 0.1, 9.62).difference(box(c - 0.06, 9.46, c + 0.06, 9.58)), -1.7, 0.02)
    for x in (c - 0.105, c + 0.105):
        m.box("andesite", x - 0.014, x + 0.014, 6.0, 9.26, -1.725, -1.7, "k")
    for k, u in enumerate(np.arange(6.06, 9.2, 0.115)):  # a chain of scales
        m.cut(Polygon(np.vstack([[(c - 0.075, u + 0.1)], bow(c, u + 0.06, 0.075, 0.06, 180, 360, 7), [(c + 0.075, u + 0.1)]])), -1.7, 0.018 + 0.008 * (k % 2))
    for x in (21.33, 21.42):
        m.box("andesite", x - 0.012, x + 0.012, 6.0, 9.26, -1.64, -1.62, "k")


def door_arch(m):
    """Half of the archivolt over the great door, its rope moulding and the wall it is set in."""
    c, u, r, high = AXIS, 9.86, 2.13, 2.0
    line = bow(c, u, r, high, 180, 89, 22)
    m.tone(SALMON)
    m.rib(line, [(0, -0.7), (0, -1.6), (0.05, -1.63), (0.14, -1.63), (0.15, -1.66), (0.24, -1.68), (0.25, -1.71), (0.33, -1.71), (0.34, -1.6), (0.36, -1.5)], ends=False)
    rope = bow(c, u, r + 0.43, high + 0.43, 180, 89.3, 40)
    m.tone((138, 114, 100))
    m.band(rope, 0.13, -1.55, 0.18)
    for p, q in zip(rope[:-1:1], rope[1::1]):  # the twist
        mid, way = (p + q) / 2, unit(q - p)
        side = np.array([-way[1], way[0]])
        m.band([mid - side * 0.07 - way * 0.03, mid - way * 0.0, mid + side * 0.07 + way * 0.03], 0.035, -1.72, 0.035)
    # Wall over the arch, up to the string below the window.
    outer = Polygon(np.vstack([[(AXIS, 13.1), (21.3, 13.1), (21.05, 12.3), (21.02, 9.86)], bow(c, u, r + 0.36, high + 0.36, 180, 90, 22)]))
    m.tone(SALMON)
    m.slab("andesite", outer, -1.52, -1.3, back=False)
    m.slab("andesite", box(20.72, 9.86, 21.05, 11.9), -1.42, -1.3, back=False)
    # Rope strips and the bent moulding that carries the scroll consoles.
    m.band([(20.86, 9.88), (20.86, 11.85)], 0.09, -1.42, 0.16)
    for y in np.arange(9.95, 11.8, 0.085):
        m.band([(20.83, y), (20.89, y + 0.05)], 0.045, -1.56, 0.03)
    bent = [(21.12, 9.9), (21.12, 11.5), (21.3, 11.5), (21.3, 12.35), (21.42, 12.55)]
    m.rib(bent, [(-0.04, -1.52), (-0.04, -1.6), (0.0, -1.63), (0.04, -1.6), (0.04, -1.52)])
    m.band([(21.72, 11.84), (22.0, 12.0), (22.3, 12.14), (22.38, 12.22), (22.38, 13.0)], 0.1, -1.52, 0.12)
    m.rib([(21.62, 11.75), (21.62, 12.95)], [(-0.03, -1.52), (-0.03, -1.59), (0.03, -1.59), (0.03, -1.52)])
    # A small bracket in the corner between string and rope strip.
    for k in range(3):
        m.box("andesite", 22.46 + k * 0.05, 22.49 + k * 0.05, 12.45, 12.7, -1.72, -1.52, "k")
    m.box("andesite", 22.43, 22.62, 12.7, 12.76, -1.75, -1.52, "k")
    m.box("andesite", 22.43, 22.62, 12.22, 12.42, -1.62, -1.52, "k")


def entablature(m):
    """The cornice over the lower columns. Over the inner pair it stands a little higher and carries the broken arch."""
    outer = around([(P1[0] - 0.3, P1[0] + 0.3, P1[1] - 0.31, -0.6), (18.2, 18.95, -0.72, -0.72), (18.95, P2[0] - 0.3, -0.9, -0.9), (P2[0] - 0.3, P2[0] + 0.3, P2[1] - 0.31, -1.35)], (16.82, -0.4), 20.1)
    inner = [(P3[0] - 0.34, -0.9), (P3[0] - 0.34, P3[1] - 0.32), (P3[0] + 0.34, P3[1] - 0.32), (P3[0] + 0.34, -1.3)]
    for line, up in ((outer, 0.0), (inner, 0.1)):
        m.tone(SALMON)
        m.ledge(line, [(-0.02, 10.86 + up), (-0.02, 10.92 + up), (0, 10.94 + up), (0, 11.06 + up), (0.025, 11.07 + up), (0.025, 11.18 + up), (0.05, 11.2 + up), (0.06, 11.26 + up), (0.0, 11.28 + up)], top=False)
        m.tone((104, 100, 95))
        m.ledge(line, [(0, 11.28 + up), (0, 11.6 + up)], top=False)
        m.tone(SALMON)
        m.ledge(line, [(0, 11.6 + up), (0.04, 11.62 + up), (0.05, 11.68 + up), (0.1, 11.7 + up), (0.1, 11.73 + up)], top=False)
        m.tone((92, 84, 78))
        m.ledge(line, [(0.1, 11.73 + up), (0.13, 11.76 + up), (0.17, 11.82 + up), (0.24, 11.87 + up), (0.24, 11.9 + up), (0.33, 11.92 + up)], top=False)
        m.tone(SOOT)
        m.ledge(line, [(0.33, 11.92 + up), (0.35, 11.94 + up), (0.35, 12.06 + up), (0.38, 12.08 + up), (0.38, 12.16 + up), (0.36, 12.17 + up)])
    m.tone((96, 94, 91))
    for t, d, w in ((P1[0], P1[1] - 0.31, 0.2), (P2[0], P2[1] - 0.31, 0.2), (P3[0], P3[1] - 0.32, 0.23)):
        up = 0.1 if t == P3[0] else 0
        m.cut(box(t - w, 11.33 + up, t + w, 11.56 + up).difference(box(t - w + 0.035, 11.365 + up, t + w - 0.035, 11.525 + up)), d, 0.018)
    # The broken arch: a heavy moulding that leaves the cornice and stops short of the inner column.
    line = spline([(20.72, 11.9), (20.75, 12.35), (20.86, 12.9), (21.06, 13.42), (21.33, 13.9), (21.58, 14.18)], 6)
    m.tone((130, 108, 96))
    m.rib(line, [(-0.42, -1.3), (-0.42, -1.75), (-0.36, -1.8), (-0.3, -1.8), (-0.29, -1.92), (-0.2, -1.95), (-0.12, -2.02), (-0.1, -2.12), (-0.04, -2.2), (0.04, -2.32)], ends=False)
    m.tone(SOOT)
    m.rib(line, [(0.04, -2.32), (0.12, -2.4), (0.2, -2.4), (0.2, -1.3)], ends=False)
    m.tone((118, 98, 88))
    whole = [(-0.42, -1.3), (-0.42, -1.75), (-0.3, -1.8), (-0.2, -1.95), (-0.1, -2.1), (0.04, -2.32), (0.12, -2.4), (0.2, -2.4), (0.2, -1.3)]
    way = unit(line[-1] - line[-2])
    side = np.array([-way[1], way[0]])
    v = np.array([[*(line[-1] + side * o), d] for o, d in whole])
    q = np.array(whole)
    m.add("andesite", v, np.tile([*way, 0], (len(v), 1)), q, triangulate_float64(q, np.array([len(q)], np.uint32)).reshape(-1, 3))
    m.tone(SALMON)
    for a, b in zip(line[4::4], line[6::4]):  # leaves on its inner face
        m.band([a + [0.33, -0.2], b + [0.33, -0.2]], 0.12, -1.78, 0.06)


def upper_wall(m, look):
    """Second storey: pedestals, wall strips, the blind arch and the two small niches."""
    line = around([(U1[0] - 0.29, U1[0] + 0.29, -1.32, -0.55), (U2[0] - 0.3, U3[0] - 0.3, -1.4, -1.4), (U3[0] - 0.3, U3[0] + 0.3, -2.07, -1.35)], (16.82, -0.34), 20.75)
    m.tone(GREY)
    m.ledge(line, [(0.06, 12.1), (0.06, 12.3), (0.02, 12.35), (0, 12.38)], top=False)
    m.tone((146, 122, 107))
    m.ledge(line, [(0, 12.38), (0, 13.0), (0.03, 13.02), (0.03, 13.07), (0.06, 13.12), (0.09, 13.15)], top=False)
    m.tone(DARK)
    m.ledge(line, [(0.09, 13.15), (0.12, 13.17), (0.12, 13.29), (0.1, 13.31)])
    m.tone((150, 124, 108))
    for t, d in ((U1[0], -1.32), (U2[0], -1.4), (U3[0], -2.07)):
        m.cut(box(t - 0.22, 12.45, t + 0.22, 12.95).difference(box(t - 0.18, 12.49, t + 0.18, 12.91)), d, 0.014)
    wall = around([(17.05, 17.72, -0.6, -0.42), (19.3, 20.0, -0.95, -1.3)], (16.9, -0.3), 21.6) + [(21.6, -1.58), (22.36, -1.58), (22.36, -1.5)]
    m.tone(SALMON)
    m.coursed(wall, 12.1, 18.1, look)
    for u, part in [(u, part) for u in (14.46, 15.82, 16.08) for part in halves(wall, 17.98, 19.2)]:
        m.ledge(part if part[-1][0] < 20 else [q for q in part if q[0] < 20.7] + [(20.72, -1.3)], [(0, u), (0.03, u + 0.02), (0.05, u + 0.05), (0.05, u + 0.1), (0, u + 0.11)], top=False)
    # Blind arch, filled with dark stones.
    c, d = 18.6, -0.42
    hole = Polygon([(c - 0.42, 14.42), (c + 0.42, 14.42), *bow(c, 16.02, 0.42, 0.4, 0, 180, 13)])
    m.ashlar(hole, d - 0.02, look, 0.24, (0.24, 0.42), mortar=(150, 124, 108))
    m.tone((132, 112, 100))
    m.rib(np.vstack([[(c - 0.47, 14.42)], bow(c, 16.02, 0.47, 0.45, 180, 0, 17), [(c + 0.47, 14.42)]]), [(0.06, d), (0.06, d - 0.08), (0.03, d - 0.1), (-0.01, d - 0.12), (-0.05, d - 0.14), (-0.05, d)])
    for s in (-1, 1):
        m.box("andesite", c + s * 0.52 - 0.09, c + s * 0.52 + 0.09, 15.98, 16.06, d - 0.18, d, "k")
        m.box("andesite", c + s * 0.52 - 0.07, c + s * 0.52 + 0.07, 15.78, 15.83, d - 0.15, d, "k")
    shelf(m, c, 14.2, 0.48, 0.4, d, bowl=0.2)
    m.ledge([(17.72, d), (19.3, d)], [(0, 12.98), (0.04, 13.0), (0.08, 13.05), (0.08, 13.12), (0, 13.14)], top=False)
    m.ledge([(17.72, d), (19.3, d)], [(0, 16.95), (0.04, 16.98), (0.1, 17.05), (0.12, 17.07), (0.12, 17.15), (0, 17.17)], top=False)
    # Between the inner columns: a small niche, and a smaller one above it.
    c, d = 21.14, -1.3
    hole = Polygon([(c - 0.27, 14.66), (c + 0.27, 14.66), *bow(c, 15.68, 0.27, 0.26, 0, 180, 11)])
    m.tone((166, 134, 116))
    m.slab("andesite", hole, d - 0.015, d, back=False)
    m.tone(SALMON)
    m.rib(np.vstack([bow(c, 15.68, 0.32, 0.31, 180, 0, 13)]), [(0.05, d), (0.05, d - 0.06), (0.01, d - 0.09), (-0.05, d - 0.1), (-0.05, d)])
    for s in (-1, 1):
        x = c + s * 0.34
        m.box("andesite", x - 0.065, x + 0.065, 14.66, 15.56, d - 0.07, d, "k")
        m.box("andesite", x - 0.095, x + 0.095, 15.56, 15.68, d - 0.12, d, "k")
        x = c + s * 0.27
        m.box("andesite", x - 0.06, x + 0.06, 16.46, 17.1, d - 0.09, d, "k")
        m.box("andesite", x - 0.09, x + 0.09, 17.1, 17.18, d - 0.14, d, "k")
    a = np.linspace(0, np.pi / 2, 6)
    m.turned("andesite", c, d, np.column_stack([0.03 + 0.17 * np.sin(a), 14.62 - 0.22 * np.cos(a)]), 16)
    m.turned("andesite", c, d, [(0.21, 14.6), (0.22, 14.66), (0.01, 14.67)], 16)
    m.tone(DARK)
    m.slab("andesite", Polygon([(c - 0.2, 16.46), (c + 0.2, 16.46), *bow(c, 17.12, 0.2, 0.2, 0, 180, 9)]), d - 0.015, d, back=False)
    m.rib(bow(c, 17.14, 0.3, 0.3, 180, 0, 13), [(0.08, d), (0.08, d - 0.2), (0.03, d - 0.22), (-0.02, d - 0.14), (-0.07, d - 0.1), (-0.07, d)])
    m.ledge([(c - 0.33, d), (c - 0.33, d - 0.18), (c + 0.33, d - 0.18), (c + 0.33, d)], [(-0.05, 16.26), (0, 16.3), (0.02, 16.36), (0.06, 16.39), (0.06, 16.46)])
    m.tone(SALMON)
    m.ball(c, 16.02, d - 0.05, 0.05, 8)
    # Ears of scrollwork that lean against the wall outside the outer column.
    for u, r, s in ((17.05, 0.27, 1), (15.2, 0.24, 1), (13.4, 0.3, 1)):
        m.tone((128, 116, 105))
        for k in range(4 if u < 14 else 3):
            m.band(bow(16.92, u, (r + 0.12) * (1 - k * 0.24), (r + 0.16) * (1 - k * 0.24), 100, 260 if u > 14 else 190, 12), 0.05, 0, 0.09 + 0.02 * k)
        m.ball(16.72, u, -0.02, 0.05, 8)
    for u in (14.5, 14.75, 15.75, 16.0, 16.3):
        m.ball(16.85, u, -0.02, 0.05, 6)


def scroll_console(m):
    """The upright scroll under the innermost column, and the column's pedestal on it."""
    t, d = U4[0], -1.55
    m.tone(SALMON)
    for k in range(5):  # flutes of the scroll
        x = t - 0.2 + k * 0.1
        m.rib([(x - 0.036, 12.62), (x - 0.036, 12.95)], [(0, d), (0, d - 0.42), (-0.036, d - 0.45), (-0.072, d - 0.42), (-0.072, d)])
    m.turned_across(t, 12.9, d - 0.33, 0.14, 0.52)
    m.turned_across(t, 12.62, d - 0.26, 0.1, 0.52)
    m.box("andesite", t - 0.23, t + 0.23, 12.52, 12.58, d - 0.4, d, "k")
    for k in range(5):
        m.box("andesite", t - 0.21 + k * 0.088, t - 0.21 + k * 0.088 + 0.06, 12.26, 12.5, d - 0.26, d, "k")
    m.box("andesite", t - 0.25, t + 0.25, 12.18, 12.26, d - 0.3, d, "k")
    line = [(t - 0.29, d + 0.1), (t - 0.29, -2.12), (t + 0.29, -2.12), (t + 0.29, d + 0.1)]
    m.ledge(line, [(-0.06, 12.96), (0.0, 13.0), (0, 13.08), (0.03, 13.12), (0.03, 13.18), (0.08, 13.22)], top=False)
    m.plate(line, 13.0, up=-1)
    m.tone(DARK)
    m.ledge(line, [(0.08, 13.22), (0.11, 13.24), (0.11, 13.35), (0.09, 13.36)])


def turned_across(self, t, u, d, r, wide, sides=12, material="andesite"):
    """A roll lying along the front, with closed ends."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.column_stack([np.zeros(sides + 1), u + r * np.sin(a), d + r * np.cos(a)])
    n = np.column_stack([np.zeros(sides + 1), np.sin(a), np.cos(a)])
    v = np.vstack([ring + [t - wide / 2, 0, 0], ring + [t + wide / 2, 0, 0]])
    k = np.arange(sides)
    self.add(material, v, np.vstack([n, n]), np.column_stack([v[:, 0], np.tile(a * r, 2)]), np.concatenate([np.c_[k, k + 1, k + sides + 2], np.c_[k, k + sides + 2, k + sides + 1]]))
    for s in (-1, 1):
        self.add(material, ring + [t + s * wide / 2, 0, 0], np.tile([s, 0, 0], (sides + 1, 1)), ring[:, 1:], np.c_[np.zeros(sides - 2, int), np.arange(1, sides - 1), np.arange(2, sides)])


Front.turned_across = turned_across


def upper_cornice(m):
    """The deep cornice over the upper columns with its scrolls, curved gables and balls."""
    outer = around([(U1[0] - 0.24, U1[0] + 0.24, U1[1] - 0.24, -0.7), (U2[0] - 0.24, U2[0] + 0.24, U2[1] - 0.24, -1.2)], (16.86, -0.3), 20.05)
    inner = [(U3[0] - 0.3, -1.0), (U3[0] - 0.3, -2.0), (U4[0] + 0.36, -2.0), (U4[0] + 0.36, -1.5)]
    for line, u in ((outer, 17.16), (inner, 17.42)):
        h = (18.33 if u < 17.3 else 18.55) - u
        at = lambda *q: [(o, u + k * h) for o, k in q]
        m.tone((150, 122, 106))
        if u < 17.3:
            m.ledge(line, at((0, 0), (0, 0.5), (0.03, 0.52), (0.05, 0.58)), top=False)
        else:  # over the inner pair the columns carry blocks, and the wall between lies back
            m.ledge([(U3[0] - 0.3, -1.0), (U3[0] - 0.3, -1.3), (U4[0] + 0.36, -1.3)], at((0, 0.3), (0, 0.58)), top=False)
            for t in (U3[0], U4[0]):
                m.ledge([(t - 0.2, -1.2), (t - 0.2, -2.0), (t + 0.2, -2.0), (t + 0.2, -1.2)], at((0, 0), (0, 0.56), (0.05, 0.6)), top=False)
                m.cut(box(t - 0.13, u + 0.14, t + 0.13, u + h * 0.5).difference(box(t - 0.09, u + 0.18, t + 0.09, u + h * 0.5 - 0.04)), -2.0, 0.015)
        m.tone((104, 90, 81))
        m.ledge(line, at((0.0 if u > 17.3 else 0.05, 0.58), (0.08, 0.64), (0.12, 0.7), (0.19, 0.76), (0.27, 0.8), (0.3, 0.81)), top=False)
        if u > 17.3:
            m.plate([(U3[0] - 0.3, -1.0), (U3[0] - 0.3, -2.0), (U4[0] + 0.36, -2.0), (U4[0] + 0.36, -1.0)], u + 0.58 * h, up=-1)
        m.tone(SOOT)
        m.ledge(line, at((0.3, 0.81), (0.33, 0.83), (0.33, 0.97), (0.31, 1.0)))
        for t, w in (((U1[0], 0.3), (U2[0], 0.3)) if u < 17.3 else ((U3[0], 0.29), (U4[0], 0.29))):  # slabs over the capitals
            q = (U1[1] if u < 17.3 else -1.8)
            m.ledge([(t - w + 0.06, q + 0.3), (t - w + 0.06, q - 0.27), (t + w - 0.06, q - 0.27), (t + w - 0.06, q + 0.3)], [(-0.02, u + 0.04), (0.03, u + 0.07), (0.06, u + 0.09), (0.06, u + 0.15), (0, u + 0.17)], top=False)
    d = -1.2
    # A gable of two swinging arms over the outer bay, open in the middle.
    m.tone((100, 95, 90))
    arm = [(-0.1, -0.35), (-0.1, d - 0.12), (-0.04, d - 0.18), (0.02, d - 0.26), (0.05, d - 0.34), (0.1, d - 0.34), (0.1, -0.35)]
    m.rib(spline([(17.3, 18.4), (17.6, 18.46), (17.85, 18.7), (18.1, 18.95)], 5), arm)
    m.rib(spline([(18.86, 18.92), (19.08, 18.68), (19.3, 18.46), (19.6, 18.4)], 5), arm)
    m.rib(bow(18.55, 18.5, 0.36, 0.36, 180, 0, 13), [(0.05, -0.3), (0.05, -0.8), (0, -0.86), (-0.05, -0.8), (-0.05, -0.3)])
    m.slab("andesite", Polygon(np.vstack([bow(18.55, 18.36, 0.34, 0.45, 0, 180, 11)])), -0.45, -0.3, back=False)
    for s in (-1, 1):  # the lyre on top
        m.band(np.vstack([spline([(18.5 + s * 0.12, 18.84), (18.5 + s * 0.1, 19.0), (18.5 + s * 0.06, 19.12), (18.5 + s * 0.12, 19.26)], 4), curl(18.5 + s * 0.17, 19.26, 0.1, 180 if s > 0 else 0, 1.0, -s)]), 0.06, -0.62, 0.14)
        m.band(curl(18.5 + s * 0.36, 18.94, 0.12, 0 if s < 0 else 180, 1.1, s), 0.05, -0.62, 0.12)
    m.tone((140, 116, 102))
    m.ball(18.5, 19.44, -0.68, 0.17, 14)
    for t, q in ((17.3, -0.95), (19.6, -0.98)):  # balls on posts
        m.tone(GREY)
        m.ledge(post(t, q, 0.13), [(0.02, 18.33), (0.02, 18.45), (0, 18.48), (0, 18.78), (0.04, 18.81), (0.04, 18.88), (-0.03, 18.93), (-0.06, 19.08), (-0.02, 19.12)])
        m.tone((140, 118, 104))
        m.ball(t, 19.26, q, 0.165, 14)
    # Pair of scrolls over the inner bay.
    m.tone((106, 98, 91))
    arm = [(-0.08, -1.3), (-0.08, -1.95), (-0.03, -2.05), (0.03, -2.12), (0.08, -2.12), (0.08, -1.3)]
    m.rib(np.vstack([spline([(19.98, 18.6), (20.2, 18.7), (20.36, 18.98), (20.5, 19.26), (20.68, 19.38)], 5)[:-1], curl(20.68, 19.23, 0.15, 90, 1.5, -1, 22)]), arm)
    m.rib(np.vstack([curl(21.42, 19.23, 0.15, 90, 1.5, 1, 22)[::-1][:-1], spline([(21.42, 19.38), (21.6, 19.26), (21.76, 18.96), (21.94, 18.7), (22.2, 18.6)], 5)]), arm)


def window_bay(m):
    """Half of the deep window over the door, its frame, and the hood that arches over it."""
    c = AXIS
    r, spring, sill = 1.03, 17.35, 14.72
    m.tone(SALMON)
    front = Polygon(np.vstack([[(c, 18.75), (22.3, 18.75), (22.3, 13.2), (c, 13.2), (c, sill), (c - r, sill)], bow(c, spring, r, 1.05, 180, 90, 18)]))
    m.slab("andesite", front, -1.6, -1.45, back=False)
    # The splayed tunnel behind it.
    near = np.vstack([[(c - r, sill)], bow(c, spring, r, 1.05, 180, 90, 18)])
    far = np.vstack([[(c - 0.86, sill)], bow(c, 16.62, 0.86, 0.86, 180, 90, 18)])
    m.tone((128, 104, 92))
    v = np.vstack([np.c_[near, np.full(len(near), -1.6)], np.c_[far, np.full(len(far), 0.32)]])
    inward = unit(np.array([c, 16.0]) - near)
    k, n = np.arange(len(near) - 1), len(near)
    m.add("andesite", v, np.vstack([np.c_[inward, np.zeros(n)]] * 2), np.vstack([np.c_[np.zeros(n), np.arange(n) * 0.17], np.c_[np.full(n, 1.9), np.arange(n) * 0.17]]), np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]]))
    m.plate([(c, -1.6), (c - r, -1.6), (c - 0.86, 0.32), (c, 0.32)], sill)
    m.tone(SALMON)
    m.rib(np.vstack([[(c - r, 14.75)], bow(c, spring, r, 1.05, 180, 89, 18)]), [(0.0, -1.58), (0.0, -1.66), (0.04, -1.7), (0.09, -1.7), (0.1, -1.6)], ends=False)
    # Rope strips on both sides.
    m.rib([(22.4, 12.2), (22.4, 17.4)], [(-0.09, -1.5), (-0.09, -1.66), (-0.05, -1.68), (0.05, -1.68), (0.09, -1.66), (0.09, -1.5)])
    for y in np.arange(12.75, 17.3, 0.1):
        m.band([(22.35, y), (22.45, y + 0.05)], 0.05, -1.68, 0.03)
    m.box("andesite", 22.28, 22.55, 17.4, 17.5, -1.75, -1.5, "k")
    m.tone((100, 88, 80))
    hood = bow(c, 18.42, 1.3, 0.72, 176, 89, 16)
    m.rib(hood, [(-0.36, -1.45), (-0.36, -1.72), (-0.28, -1.8), (-0.2, -1.95), (-0.12, -2.08), (-0.06, -2.22)], ends=False)
    m.tone(SOOT)
    m.rib(hood, [(-0.06, -2.22), (-0.04, -2.28), (0.09, -2.28), (0.1, -2.24), (0.1, -1.3)], ends=False)
    m.tone((130, 108, 95))
    m.rib(bow(c, 17.45, 1.14, 1.1, 172, 89, 18), [(0, -1.6), (0, -1.72), (0.05, -1.76), (0.1, -1.72), (0.1, -1.6)], ends=False)
    # String below the panel, and the panel's edge.
    m.tone(SALMON)
    m.ledge([(22.5, -1.6), (c, -1.6)], [(0, 13.02), (0.04, 13.04), (0.06, 13.1), (0.12, 13.14), (0.12, 13.24), (0, 13.26)], top=False)
    m.ledge([(22.57, -1.6), (c, -1.6)], [(0, 14.6), (0.02, 14.62), (0.05, 14.66), (0.05, 14.73), (0, 14.74)], top=False)


def attic(m, look):
    """Third storey: the framed medallion, its curved gable, and half of the middle with its column."""
    d = -1.28
    m.tone(SALMON)
    m.coursed([(20.02, -0.45), (20.02, d), (22.0, d)], 18.5, 20.8, look)
    for t in (20.24, 21.82):
        m.box("andesite", t - 0.12, t + 0.12, 19.5, 20.66, d - 0.08, d, "k")
        m.cut(box(t - 0.08, 19.6, t + 0.08, 19.92).difference(box(t - 0.05, 19.63, t + 0.05, 19.89)), d - 0.08, 0.02)
        m.turned_across(t, 20.52, d - 0.17, 0.09, 0.2)
        m.turned_across(t, 20.34, d - 0.12, 0.05, 0.2)
    m.ledge([(20.02, d), (22.0, d)], [(0, 19.36), (0.04, 19.38), (0.1, 19.42), (0.1, 19.5), (0, 19.52)], top=False)
    m.ledge([(20.75, d), (20.75, d - 0.1), (21.35, d - 0.1), (21.35, d)], [(-0.04, 20.4), (0, 20.42), (0.05, 20.5), (0.05, 20.56), (0, 20.57)])
    medallion(m, 21.05, 19.93, d, "MA")
    m.tone(DARK)
    m.ledge([(20.02, -0.45), (20.02, d), (22.05, d)], [(0, 20.62), (0.05, 20.65), (0.1, 20.7), (0.14, 20.72), (0.14, 20.82), (0.1, 20.84)])
    # Curved half gable with a scroll at its inner end, a garland on its back and a ball on a spike.
    c, u, r = 21.42, 20.84, 1.42
    m.tone(SALMON)
    m.slab("andesite", Polygon(np.vstack([[(c + 0.3, u), (c - r, u)], bow(c, u, r, 0.9, 176, 78, 16)])), d + 0.25, d + 0.4, back=False)
    m.tone((112, 100, 92))
    m.rib(bow(c, u, r, 0.93, 178, 84, 18), [(-0.12, d + 0.25), (-0.12, d - 0.02), (-0.06, d - 0.08), (0, d - 0.16), (0.07, d - 0.16), (0.07, d + 0.4)])
    m.tone((142, 118, 104))
    m.band(np.vstack([spline([(21.6, 21.72), (21.86, 21.68), (22.02, 21.5)], 5), curl(21.86, 21.36, 0.17, 30, 1.6, -1, 24)]), 0.09, d + 0.1, 0.24)
    m.box("andesite", 21.7, 22.02, 20.84, 21.14, d - 0.05, d + 0.3, "k")
    m.box("andesite", 21.66, 22.06, 21.12, 21.19, d - 0.09, d + 0.3, "k")
    for k, s in enumerate((-0.35, -0.1, 0.12)):  # leaves in the field
        m.band(spline([(21.0 + s, 21.0), (20.9 + s, 21.2), (21.02 + s, 21.4 - 0.04 * k)], 5), 0.07, d + 0.25, 0.06)
    back = bow(c, u + 0.1, r + 0.12, 1.1, 172, 92, 18)
    m.tone((128, 112, 100))
    m.rib(back, [(0, d + 0.3), (0, d + 0.02), (0.2, d + 0.1), (0.22, d + 0.3)])
    for p, q in zip(back[1:-1:1], back[2::1]):
        way = unit(q - p)
        side = np.array([-way[1], way[0]])
        m.band([p + side * 0.03, (p + q) / 2 + side * 0.14, q + side * 0.05], 0.06, d + 0.06, 0.07)
    m.band(np.vstack([spline([(21.4, 22.06), (21.62, 21.98), (21.78, 22.2), (21.68, 22.5)], 5), curl(21.78, 22.5, 0.13, 180, 1.2, -1)]), 0.07, d + 0.1, 0.2)
    spike(m, 21.2, 22.0, d + 0.35, 1.0)

    # The middle: wall of plain stones, column on a pedestal, cornice, broken curved gable.
    d = -1.42
    wall = box(22.0, 18.6, AXIS, 23.0)
    m.ashlar(wall, d, look, 0.3, (0.36, 0.62))
    t, q, r = 22.19, -1.7, 0.125
    m.tone(SALMON)
    m.ledge([(t - 0.2, d), (t - 0.2, q - 0.19), (t + 0.2, q - 0.19), (t + 0.2, d)], [(0.03, 18.6), (0.03, 18.78), (0, 18.8), (0, 19.42), (0.03, 19.44), (0.04, 19.5)], top=False)
    m.tone(DARK)
    m.ledge([(t - 0.2, d), (t - 0.2, q - 0.19), (t + 0.2, q - 0.19), (t + 0.2, d)], [(0.04, 19.5), (0.08, 19.54), (0.08, 19.62), (0.05, 19.64)])
    m.tone(SALMON)
    m.turned("andesite", t, q, [(r * 1.4, 19.64), (r * 1.45, 19.7), (r * 1.15, 19.74), (r * 1.2, 19.79), (r, 19.82), (r, 20.4), (r * 0.86, 22.0)], 18)
    m.capital(t, q, 22.0, 22.36, r * 0.9)
    m.ledge([(t - 0.14, d), (t - 0.14, q - 0.14), (t + 0.14, q - 0.14), (t + 0.14, d)], [(0, 22.36), (0.06, 22.38), (0.06, 22.44), (0, 22.46), (0, 22.82), (0.05, 22.88)])
    m.ledge([(t + 0.16, d), (AXIS, d)], [(0, 22.16), (0.03, 22.18), (0.07, 22.24), (0.07, 22.29), (0, 22.3)], top=False)
    m.box("andesite", AXIS - 0.34, AXIS, 22.33, 22.62, d - 0.06, d, "k")
    m.ball(AXIS, 22.48, d - 0.07, 0.1, 10)
    m.tone((116, 98, 88))
    side = [(21.72, -0.45), (21.72, q - 0.2), (22.62, q - 0.2), (22.62, d - 0.24), (AXIS, d - 0.24)]
    m.ledge(side, [(-0.14, 22.8), (-0.1, 22.84), (-0.06, 22.92), (0.02, 22.98), (0.05, 23.0)], top=False)
    m.plate([(21.86, -0.45), (21.86, q - 0.06), (22.48, q - 0.06), (22.48, d), (21.86, d)], 22.81, up=-1)
    m.tone(SOOT)
    m.ledge(side, [(0.05, 23.0), (0.08, 23.02), (0.08, 23.14), (0.05, 23.15)])
    m.tone((78, 68, 62))
    m.slab("andesite", Polygon(np.vstack([[(AXIS, 23.1), (22.0, 23.1)], bow(AXIS, 23.1, 1.55, 1.05, 172, 90, 14)])), d + 0.1, d + 0.3, back=False)
    m.tone((120, 104, 94))
    m.rib(bow(AXIS, 23.12, 1.66, 1.08, 178, 112, 16), [(-0.14, d + 0.1), (-0.14, d - 0.2), (-0.08, d - 0.28), (-0.02, d - 0.38), (0.06, d - 0.38), (0.06, d + 0.3)])
    m.rib(bow(AXIS, 23.2, 1.76, 1.24, 176, 122, 12), [(0, d + 0.3), (0, d - 0.1), (0.14, d + 0.0), (0.14, d + 0.3)])
    m.band(curl(21.98, 23.4, 0.14, 100, 1.3, 1), 0.06, d - 0.1, 0.12)
    m.band(np.vstack([spline([(22.44, 24.36), (22.6, 24.2), (22.84, 24.3)], 5), curl(22.84, 24.44, 0.14, -90, 1.4, 1, 22)]), 0.07, d + 0.1, 0.18)
    spike(m, 22.4, 24.05, d + 0.42, 0.95)
    # The pierced frame around the blind window: strips that turn at right angles, and a broken arch.
    w = lambda x: AXIS - x
    lift = d - 0.0
    square = [(-0.045, lift), (-0.045, lift - 0.12), (-0.02, lift - 0.15), (0.045, lift - 0.15), (0.045, lift)]
    m.tone(SALMON)
    m.rib(np.vstack([[(w(0.27), 20.42)], bow(AXIS, 21.4, 0.27, 0.27, 180, 88, 9)]), square, ends=False)
    m.rib([(w(0.27), 20.42), (w(0.62), 20.42), (w(0.62), 20.62), (w(0.48), 20.62), (w(0.48), 22.1), (w(0.18), 22.1), (w(0.18), 21.92)], square)
    m.rib(np.vstack([[(w(1.2), 19.7), (w(1.2), 20.85), (w(1.32), 20.88)], bow(w(0.42), 20.9, 0.88, 0.74, 178, 92, 12)]), [(-0.06, lift), (-0.06, lift - 0.12), (0.0, lift - 0.2), (0.06, lift - 0.24), (0.06, lift)])
    m.rib(np.vstack([[(w(0.95), 20.5), (w(0.95), 20.9)], bow(w(0.55), 20.92, 0.42, 0.42, 175, 95, 8)]), square)


def medallion(m, c, u, d, letters):
    """An oval shield in a frame of rolled straps."""
    m.tone((152, 124, 108))
    m.cut(affinity.scale(Point(c, u).buffer(1, 12), 0.36, 0.4), d, 0.03)
    m.rib(bow(c, u, 0.21, 0.25, 0, 360, 25)[:-1][::-1], [(-0.02, d - 0.03), (-0.02, d - 0.08), (0.025, d - 0.09), (0.05, d - 0.06), (0.05, d - 0.03)], closed=True)
    m.cut(unary_union([thick(np.asarray(p) * [0.05, 0.075] + [c + x * 1.0, u], 0.018) for x, p in letters_of(letters, 0.07)]), d - 0.03, 0.012)
    for s in (-1, 1):
        for v in (-1, 1):
            m.band(curl(c + s * 0.25, u + v * 0.29, 0.11, 0 if s < 0 else 180, 1.1, -s * v), 0.045, d - 0.02, 0.06)
        m.band(bow(c + s * 0.1, u, 0.27, 0.22, -60, 60, 9) if s > 0 else bow(c + s * 0.1, u, 0.27, 0.22, 120, 240, 9), 0.04, d - 0.02, 0.05)


def spike(m, t, u, d, size):
    """A ball on a small obelisk."""
    m.tone((138, 116, 103))
    s = size
    m.ledge(post(t, d, 0.13 * s), [(0, u - 0.05), (0, u + 0.3 * s), (0.02, u + 0.32 * s), (0.02, u + 0.37 * s), (-0.03 * s, u + 0.39 * s), (-0.1 * s, u + 0.8 * s)])
    m.ball(t, u + 0.86 * s, d, 0.1 * s, 12)


def crest(m):
    """What stands on the axis: coat of arms, pedestal, two statues and the cross. Drawn whole."""
    c, d = AXIS, -1.32
    m.tone((130, 116, 105))
    m.slab("andesite", box(c - 0.42, 23.7, c + 0.42, 25.1), d + 0.02, d + 0.9, back=False)
    m.cut(unary_union([affinity.scale(Point(c, 24.32).buffer(1, 12), 0.4, 0.44), box(c - 0.26, 24.6, c + 0.26, 25.05)]), d + 0.02, 0.05)
    m.tone((140, 122, 110))
    m.rib(bow(c, 24.3, 0.4, 0.42, 0, 360, 29)[:-1][::-1], [(-0.05, d), (-0.05, d - 0.08), (0, d - 0.12), (0.05, d - 0.08), (0.05, d)], closed=True)
    m.rib(bow(c, 24.28, 0.2, 0.24, 0, 360, 25)[:-1], [(-0.03, d), (-0.03, d - 0.05), (0.0, d - 0.07), (0.03, d - 0.05), (0.03, d)], closed=True)
    m.cut(unary_union([thick([(c, 24.12), (c, 24.44)], 0.045), thick([(c - 0.11, 24.31), (c + 0.11, 24.31)], 0.045)]), d, 0.05)
    for s in (-1, 1):
        m.band(curl(c + s * 0.36, 24.84, 0.19, 180 if s > 0 else 0, 1.5, -s, 24), 0.07, d - 0.02, 0.13)
        m.band(np.vstack([spline([(c + s * 0.04, 24.62), (c + s * 0.12, 24.72)], 3), curl(c + s * 0.17, 24.64, 0.075, 90, 1.1, -s)]), 0.045, d - 0.02, 0.09)
        m.band(bow(c, 24.3, 0.3, 0.33, 60, -50, 9) if s > 0 else bow(c, 24.3, 0.3, 0.33, 120, 230, 9), 0.05, d, 0.07)
        m.band(np.vstack([spline([(c + s * 0.05, 23.72), (c + s * 0.16, 23.9)], 3), curl(c + s * 0.27, 23.88, 0.12, 180 if s > 0 else 0, 1.1, -s)]), 0.06, d - 0.02, 0.1)
        # Broken arch and slab behind, from which the statues rise.
        m.tone(SALMON)
        m.box("andesite", *sorted((c + s * 0.42, c + s * 1.4)), 24.9, 25.62, -0.5, 0.8)
        m.tone(SOOT)
        m.box("andesite", *sorted((c + s * 0.42, c + s * 1.45)), 25.62, 25.76, -0.56, 0.86)
        statue(m, c + s * 0.93, 25.76, 0.02, s)
    m.tone(GREY)
    q = 0.0
    m.box("andesite", c - 0.45, c + 0.45, 24.9, 25.7, -0.9, 0.6)
    m.ledge(post(c, q, 0.33), [(0.1, 25.68), (0.1, 25.8), (0.02, 25.84), (0, 25.86), (0, 26.06), (0.05, 26.1), (0.07, 26.13), (0.07, 26.2)])
    for s in (-1, 1):
        m.band(curl(c + s * 0.44, 25.98, 0.13, 0 if s < 0 else 180, 1.2, s), 0.08, q - 0.05, 0.12)
    m.tone((150, 122, 106))
    m.turned("andesite", c, q, [(0.38, 26.2), (0.41, 26.25), (0.41, 26.31), (0.33, 26.36), (0.31, 26.4), (0.32, 26.68), (0.27, 26.77), (0.1, 26.8), (0.001, 26.8)], 24)
    # The stone cross, with a rope edge and splayed ends.
    foot, top, arm, wide = 26.78, 28.12, 27.78, 0.45
    m.box("andesite", c - 0.085, c + 0.085, foot, top, q - 0.085, q + 0.085)
    m.box("andesite", c - wide, c + wide, arm - 0.085, arm + 0.085, q - 0.08, q + 0.08)
    m.box("andesite", c - 0.12, c + 0.12, top, top + 0.05, q - 0.12, q + 0.12)
    for s in (-1, 1):
        m.box("andesite", *sorted((c + s * wide, c + s * (wide + 0.05))), arm - 0.12, arm + 0.12, q - 0.12, q + 0.12)
    tablet(m)
    shelf(m, c, 13.8, 0.66, 0.62, -1.6, bowl=0.3)


def statue(m, t, u, d, s):
    """A weathered saint in a long robe."""
    m.tone((172, 152, 134))
    high, sides, rows = 1.36, 20, []
    outline = [(0.0, 0.17, 0.14), (0.04, 0.2, 0.17), (0.3, 0.19, 0.155), (0.55, 0.2, 0.16), (0.72, 0.225, 0.16), (0.8, 0.2, 0.14), (0.835, 0.08, 0.08), (0.86, 0.065, 0.07)]
    a = np.linspace(0, 2 * np.pi, sides + 1)
    for h, x, y in outline:
        fold = 1 + 0.1 * np.cos(a * 7 + h * 3) * max(0, 0.7 - h)
        rows.append(np.column_stack([t + x * fold * np.cos(a), np.full(sides + 1, u + h * high), d + y * fold * np.sin(a)]))
    v = np.array(rows)
    n = unit(np.cross(np.gradient(v, axis=0), np.gradient(v, axis=1)))
    n *= np.sign(n[..., 0:1] * np.cos(a)[None, :, None] + n[..., 2:3] * np.sin(a)[None, :, None] + 1e-9)
    i = (np.arange(len(outline) - 1)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    m.add("andesite", v.reshape(-1, 3), n.reshape(-1, 3), np.column_stack([np.tile(a * 0.2, len(outline)), np.repeat([h * high for h, _, _ in outline], sides + 1)]), np.concatenate([np.c_[i, i + 1, i + sides + 2], np.c_[i, i + sides + 2, i + sides + 1]]))
    m.ball(t, u + 0.935 * high, d - 0.01, 0.092, 12, squash=1.25)
    m.ball(t, u + 0.955 * high, d + 0.02, 0.1, 10, squash=1.05)  # hair
    for k in (-1, 1):  # forearms folded before the chest, and falls of the cloak
        for q in np.linspace(0, 1, 5):  # sleeves
            m.ball(t + k * (0.2 - 0.14 * q), u + (0.7 - 0.12 * q) * high, d - 0.02 - 0.14 * q, 0.07 - 0.02 * q, 8)
        m.turned("andesite", t + k * 0.11, d - 0.13, [(0.03, u + 0.03), (0.022, u + 0.35 * high), (0.03, u + 0.52 * high)], 6)
    m.box("andesite", t - 0.2, t + 0.2, u - 0.02, u + 0.03, d - 0.18, d + 0.18)


def gable(m, look):
    """The great round gable behind the attic, whole."""
    c, u, r = AXIS, 21.28, 4.12
    disc = Polygon(np.vstack([[(c - r, 20.4)], bow(c, u, r, r - 0.05, 180, 0, 61), [(c + r, 20.4)]]))
    m.ashlar(disc, -0.45, look, 0.31, (0.4, 0.8))
    line = np.vstack([[(c - r - 0.08, 20.5)], bow(c, u, r + 0.08, r + 0.03, 180, 0, 61), [(c + r + 0.08, 20.5)]])
    m.tone((108, 100, 92))
    m.rib(line, [(-0.13, -0.45), (-0.13, -0.5), (-0.08, -0.56), (0.03, -0.6), (0.08, -0.56), (0.1, -0.5), (0.1, BACK + 0.05)])
    m.tone((172, 163, 148))  # limewash
    m.rear(disc.buffer(0.15), BACK - 0.05)  # what is left of the scan's own back lies over it


def warmer(look, share=0.35):
    """Sunlit stone is tan in photographs; the scan was made under a blue sky."""
    return lambda *q: look(*q) * (1 - share) + tint((150, 126, 107)) * share


def moved(line, out):
    """A line in plan moved outwards, corners and all."""
    p = np.asarray(line, float)
    ahead = unit(np.diff(p, axis=0))
    n = np.column_stack([ahead[:, 1], -ahead[:, 0]])
    mitre = np.vstack([n[:1], (n[:-1] + n[1:]) / np.maximum(1 + (n[:-1] * n[1:]).sum(1, keepdims=True), 0.3), n[-1:]])
    if np.hypot(*(p[0] - p[-1])) < 1e-6:
        mitre[[0, -1]] = (n[-1] + n[0]) / max(1 + n[-1] @ n[0], 0.3)
    return p + mitre * out


def stained(m, line, u0, u1):
    """The pale band under a cornice, streaked black by the rain."""
    def look(*_):
        k = m.random.random()
        return tint(np.array((178, 160, 141) if k < 0.6 else (128, 116, 105) if k < 0.8 else (84, 79, 74)) * m.random.uniform(0.92, 1.05))
    m.coursed(line, u0, u1, look, u1 - u0, (0.1, 0.42))


def crown(m, line):
    """String course, frieze and great cornice, the same on the front and round the towers."""
    m.tone(SALMON)
    m.ledge(line, [(0, 18.5), (0.05, 18.52), (0.07, 18.56), (0.07, 18.6), (0.12, 18.64), (0.14, 18.68), (0.14, 18.74), (0.04, 18.76)], top=False)
    m.ledge(line, [(0.04, 18.94), (0.09, 18.97), (0.14, 19.0), (0.14, 19.06), (0.18, 19.08), (0.18, 19.13), (0.04, 19.15)], top=False)
    m.ledge(line, [(0.04, 19.5), (0.1, 19.55), (0.12, 19.6), (0.18, 19.64), (0.2, 19.7), (0.28, 19.78), (0.36, 19.82), (0.4, 19.84), (0.4, 19.9)], top=False)
    m.tone((120, 106, 94))
    m.ledge(line, [(0.4, 19.9), (0.405, 19.92), (0.405, 20.14), (0.46, 20.16)], top=False)
    stained(m, moved(line, 0.425), 19.91, 20.16)
    m.tone(SOOT)
    m.ledge(line, [(0.46, 20.16), (0.5, 20.18), (0.5, 20.22), (0.54, 20.24), (0.57, 20.3), (0.57, 20.36), (0.53, 20.42), (0.0, 20.5)], top=False)


def side_bay(m, look):
    """From the tower to the portal: side door with its gable, window, cornice, parapet and pinnacles."""
    c = 13.48
    # Openings in the plain wall.
    r, spring = 1.45, 7.28
    wc, wr, sill = 13.03, 1.15, 14.94
    light = Polygon([(wc - wr, sill), (wc + wr, sill), *bow(wc, 17.08, wr, 1.12, 0, 180, 25)])
    frame_ = box(10.62, FLOOR, 16.72, 9.66)
    gabled = Polygon([(10.6, 9.6), (16.4, 9.6), (16.3, 9.9), (14.45, 11.1), *bow(13.4, 11.05, 1.0, 0.88, 0, 180, 17), (12.35, 11.1), (10.5, 9.9)])
    voussoirs = Polygon([(wc - wr - 0.3, sill), (wc + wr + 0.3, sill), *bow(wc, 17.08, wr + 0.34, 1.42, 0, 180, 25)])
    wall = box(LEFT, FLOOR, 16.95, 18.62)
    m.ashlar(wall.difference(unary_union([frame_, gabled, voussoirs])), 0, look)
    # Stones around the window.
    m.slab_in(MORTAR, voussoirs.difference(light), 0.012)
    ring = np.degrees(np.linspace(0, np.pi, 14))
    for a, b in zip(ring, ring[1:]):
        p, q = bow(wc, 17.08, wr, 1.12, a + 0.4, b - 0.4, 2), bow(wc, 17.08, wr + 0.33, 1.41, a + 0.4, b - 0.4, 2)
        m.stone([p[0], q[0], q[1], p[1]], 0.012, 0.014, 0.01, look(*((p + q).mean(0) / 2), 0.4, 0.3))
    for y in np.arange(sill, 17.05, 0.355):
        for x0, x1 in ((wc - wr - 0.29, wc - wr), (wc + wr, wc + wr + 0.29)):
            m.stone([(x0, y + 0.007), (x1, y + 0.007), (x1, min(y + 0.348, 17.07)), (x0, min(y + 0.348, 17.07))], 0.012, 0.014, 0.01, look((x0 + x1) / 2, y + 0.17, 0.3, 0.3))
    window(m, wc, wr, sill)
    side_door(m, look, c, r, spring)

    # String courses, frieze, great cornice and parapet.
    end = 19.42
    m.ashlar(box(LEFT, 18.7, end, 19.62), -0.04, look, 0.3, (0.5, 0.9))
    m.tone(SALMON)
    crown(m, [(LEFT - 0.05, 0.0), (end, 0.0)])
    start = 8.95  # runs up to the belfry
    m.ashlar(box(start, 20.46, end, 21.2), 0.0, look, 0.36, (0.35, 0.6))
    m.tone((96, 92, 87))
    m.ledge([(start, 0.0), (end, 0.0)], [(0, 21.18), (0.05, 21.2), (0.09, 21.26), (0.1, 21.32), (0.08, 21.38), (0.04, 21.42), (0, 21.44)], top=False)
    m.plate([(start, -0.04), (end, -0.04), (end, BACK + 0.04), (start, BACK + 0.04)], 21.44)
    m.tone((172, 163, 148))
    m.rear(box(start, 19.9, end, 21.44), BACK - 0.05)
    for x, y in ((11.35, 19.28), (15.62, 19.32)):  # stone spouts
        m.tone((120, 108, 98))
        m.spout(x, y)
    # Where the parapet meets the round gable.
    m.tone(GREY)
    m.ledge([(19.02, 0.0), (19.02, -0.42), (19.62, -0.42), (19.62, -0.3)], [(0, 20.4), (0, 21.22), (0.05, 21.26), (0.1, 21.32), (0.1, 21.4), (0.05, 21.42)])
    for t, kind in ((10.93, 0), (12.63, 1), (14.38, 0), (16.12, 1), (17.84, 0)):
        pinnacle(m, t, 21.44, 0.5, kind)


def spout(self, t, u):
    part = Front()
    part.tint = self.tint
    part.lift = 0.0
    part.turned("andesite", 0, 0, [(0.13, 0), (0.13, 0.5), (0.1, 0.52), (0.12, 0.6), (0.07, 0.62), (0.06, 0.4)], 10)
    for material, q in part.parts.items():  # lay it down, pointing out of the wall
        for v, n, uv, f, colour in zip(q["v"], q["n"], q["uv"], q["f"], q["c"]):
            turn = lambda p: np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])
            self.add(material, turn(v) + [t, u, 0.0], turn(n), uv * SCALE[material], f, colour)


Front.spout = spout


def pinnacle(m, t, u, d, kind, s=1.0):
    """The two kinds on the parapet: a turned one like a stack of bells, and a square pier; both carry a ball."""
    if kind == 0:
        m.tone((132, 114, 102))
        m.turned("andesite", t, d, [(r * s, u + h * s) for r, h in ((0.0, 0.0), (0.53, 0.0), (0.53, 0.08), (0.52, 0.12), (0.48, 0.3), (0.4, 0.46), (0.35, 0.53))], 22)
        m.tone((112, 100, 91))
        m.turned("andesite", t, d, [(r * s, u + h * s) for r, h in ((0.35, 0.52), (0.46, 0.6), (0.49, 0.67), (0.46, 0.74), (0.36, 0.78), (0.34, 0.86), (0.4, 0.92), (0.42, 0.98), (0.39, 1.03), (0.33, 1.05), (0.33, 1.36), (0.28, 1.45), (0.14, 1.49))], 22)
        m.tone((138, 118, 105))
        m.turned("andesite", t, d, [(r * s, u + h * s) for r, h in ((0.14, 1.47), (0.12, 1.66), (0.17, 1.7), (0.17, 1.76), (0.1, 1.79), (0.07, 2.02))], 14)
        m.ball(t, u + 2.14 * s, d, 0.145 * s, 16)
        return
    h = 0.29 * s
    square = post(t, d, h)
    m.tone((146, 122, 107))
    m.ledge(square, [(0.05, u - 0.02), (0.05, u + 0.07), (0, u + 0.09), (0, u + 0.86 * s), (0.02, u + 0.88 * s), (0.02, u + 0.92 * s), (0, u + 0.94 * s), (0, u + 1.1 * s), (0.04, u + 1.14 * s), (0.08, u + 1.2 * s), (0.14, u + 1.27 * s)], top=False)
    m.tone(DARK)
    m.ledge(square, [(0.14, u + 1.27 * s), (0.16, u + 1.28 * s), (0.16, u + 1.34 * s), (0.0, u + 1.38 * s), (0.0, u + 1.46 * s)], top=False)
    m.tone((132, 114, 102))
    m.ledge(square, [(0.0, u + 1.46 * s), (0.02, u + 1.47 * s), (0.02, u + 1.5 * s), (-0.03, u + 1.52 * s), (-0.03, u + 1.72 * s), (-0.16, u + 1.76 * s), (-0.16, u + 1.86 * s), (-0.14, u + 1.88 * s), (-0.2, u + 1.92 * s), (-0.23, u + 2.12 * s)], top=False)
    m.ball(t, u + 2.22 * s, d, 0.15 * s, 16)


def window(m, c, r, sill):
    """The splayed window over the side door: stone tunnel, green lattice with a fan, dark panes."""
    near = np.vstack([[(c + r, sill)], bow(c, 17.08, r, 1.12, 0, 180, 25), [(c - r, sill)]])
    cc, rr = 12.97, 0.68
    far = np.vstack([[(cc + rr, sill)], bow(cc, 16.76, rr, 0.9, 0, 180, 25), [(cc - rr, sill)]])
    m.tone((140, 118, 104))
    n = len(near)
    v = np.vstack([np.c_[near, np.full(n, 0.0)], np.c_[far, np.full(n, 1.1)]])
    inward = unit(np.array([c, 16.4]) - near)
    k = np.arange(n - 1)
    m.add("andesite", v, np.vstack([unit(np.c_[inward, np.full(n, -0.35)])] * 2), np.vstack([np.c_[np.zeros(n), np.arange(n) * 0.17], np.c_[np.full(n, 1.2), np.arange(n) * 0.17]]), np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]]))
    m.plate([(c - r, 0.0), (c + r, 0.0), (cc + rr, 1.1), (cc - rr, 1.1)], sill)
    lattice(m, cc, rr, sill, 16.76, 0.9, 1.08, 0.24, 0.38, PALEGREEN)


def lattice(m, c, r, sill, fan, high, d, across, up, rgb):
    """Green iron window: upright and level bars, and a fan of rays under the arch."""
    m.slab("glass", Polygon([(c - r - 0.1, sill - 0.05), (c + r + 0.1, sill - 0.05), *bow(c, fan, r + 0.1, high + 0.1, 0, 180, 17)]), d + 0.06, d + 0.08, back=False)
    bars = [thick([(x, sill), (x, fan)], 0.035) for x in c + np.linspace(-r + 0.02, r - 0.02, max(3, round(2 * r / across)) + 1)]
    bars += [thick([(c - r, y), (c + r, y)], 0.035) for y in np.linspace(sill + 0.02, fan, max(3, round((fan - sill) / up)) + 1)]
    bars += [thick([(c, fan), (c + r * np.cos(a), fan + high * np.sin(a))], 0.03) for a in np.linspace(0, np.pi, 9)[1:-1]]
    bars += [Point(c, fan).buffer(r * 0.42, 10).intersection(box(c - 1, fan, c + 1, fan + 1)), thick([(c - r, fan), (c + r, fan)], 0.07)]
    bars += [thick(bow(c, fan, r - 0.01, high - 0.01, 0, 180, 25), 0.06), thick(bow(c, fan, r * 0.68, high * 0.68, 0, 180, 17), 0.03)]
    m.tint = {"wood": tint(rgb, WOOD)}
    m.slab("wood", unary_union(bars).buffer(0), d, d + 0.05, back=False)
    m.tone(SALMON)


def side_door(m, look, c, r, spring):
    """Rusticated frame with two shell niches, cornice and curved gable with the royal arms, and the studded door."""
    edge0, edge1 = 10.62, 16.72
    hole = Polygon([(c - r, FLOOR), (c + r, FLOOR), *bow(c, spring, r, 1.44, 0, 180, 25)])
    frame_ = box(edge0, FLOOR, edge1, 9.66).difference(hole)
    niches = [Polygon([(x - 0.27, 7.32), (x + 0.27, 7.32), *bow(x, 8.42, 0.27, 0.27, 0, 180, 13)]) for x in (c - 2.68, c + 2.68)]
    for shape in niches:
        frame_ = frame_.difference(shape)
    m.tone((158, 130, 113))
    m.slab("andesite", frame_, 0.0, 0.62, back=False)
    out, bevel, gap = 0.045, 0.03, 0.045
    tone = lambda t, u: look(t, u, 0.5, 0.3)

    def block(t0, t1, u0, u1):
        if t1 - t0 > 0.12:
            m.stone([(t0 + gap / 2, u0 + gap / 2), (t1 - gap / 2, u0 + gap / 2), (t1 - gap / 2, u1 - gap / 2), (t0 + gap / 2, u1 - gap / 2)], 0, out, bevel, tone((t0 + t1) / 2, (u0 + u1) / 2))

    rows = np.linspace(4.3, 6.95, 9)
    for k, (a, b) in enumerate(zip(rows, rows[1:])):
        for x0, x1, s in ((edge0, c - r, 1), (c + r, edge1, -1)):
            near = c - s * r  # stones are laid from the door outwards
            first = 0.62 if k % 2 == 0 else 0.82
            cuts = [near, near - s * first, near - s * (first + 0.6), x0 if s > 0 else x1]
            for p, q in zip(cuts, cuts[1:]):
                block(*sorted((p, q)), a, b)
    m.tone((146, 118, 103))
    for x0, x1 in ((edge0, c - r), (c + r, edge1)):
        inner = x1 if x0 == edge0 else x0
        line = [(x0, 0), (x1, 0), (x1, 0.5)] if inner == x1 else [(x0, 0.5), (x0, 0), (x1, 0)]
        m.ledge(line, [(0.09, FLOOR), (0.09, 4.05), (0.06, 4.08), (0.07, 4.14), (0.03, 4.2), (0, 4.26)], top=False)
        m.ledge(line, [(0, 6.96), (0.02, 6.98), (0.02, 7.06), (0.05, 7.08), (0.08, 7.14), (0.12, 7.18), (0.12, 7.28), (0, 7.31)], top=False)
    # Wedge stones of the arch.
    angle = np.linspace(0, 180, 18)
    for a, b in zip(angle, angle[1:]):
        g = 0.75
        p, q = bow(c, spring, r + 0.05, 1.49, a + g, b - g, 2), bow(c, spring, r + 0.67, 2.08, a + g * 0.7, b - g * 0.7, 2)
        m.stone([p[0], q[0], q[1], p[1]], 0, out + 0.01, bevel, tone(*((p + q).mean(0) / 2)))
    ring = Polygon([*bow(c, spring, r + 0.7, 2.11, 0, 180, 25)])
    for a, b, long in ((7.32, 7.66, 0), (7.66, 8.0, 1), (8.0, 8.36, 0), (8.92, 9.26, 1), (9.28, 9.62, 0)):
        t = edge0
        k = 0
        while t < edge1 - 0.1:
            w = 0.62 if (k + long) % 2 else 0.5
            cell = box(t + gap / 2, a + gap / 2, min(t + w, edge1) - gap / 2, b - gap / 2)
            free = cell.difference(unary_union([ring.buffer(gap), *[n.buffer(0.1) for n in niches]]))
            for part in getattr(free, "geoms", [free]):
                if part.geom_type == "Polygon" and part.area > 0.03 and not part.buffer(-0.06).is_empty:
                    corners = np.asarray(orient(part).exterior.coords)[:-1]
                    if part.area > cell.area * 0.995:
                        m.stone(np.asarray(orient(cell).exterior.coords)[:-1], 0, out, bevel, tone(*cell.centroid.coords[0]))
                    else:
                        keep, m.tint = m.tint, {"andesite": tone(*part.centroid.coords[0])}
                        m.slab("andesite", Polygon(corners).buffer(-0.012, join_style="mitre"), -out, 0, back=False)
                        m.tint = keep
            t += w
            k += 1
    for shape in niches:
        shell_niche(m, shape.centroid.x, 7.32, 8.42, 0.27)

    m.tone((150, 122, 107))
    m.ledge([(10.42, 0.0), (16.72, 0.0)], [(0, 9.62), (0.03, 9.64), (0.03, 9.68), (0.08, 9.7), (0.12, 9.75), (0.12, 9.78), (0.18, 9.8), (0.18, 9.88), (0, 9.9)], top=False)
    # The gable: straight, then arching up over the arms.
    field = Polygon([(10.52, 9.88), (16.32, 9.88), (14.44, 11.04), *bow(13.4, 11.02, 1.0, 0.86, 4, 176, 19), (12.36, 11.04)])
    m.ashlar(field, -0.02, look, 0.36, (0.5, 0.9))
    line = np.vstack([[(10.52, 9.9), (12.36, 11.04)], bow(13.4, 11.02, 1.0, 0.86, 176, 4, 19), [(14.44, 11.04), (16.32, 9.9)]])
    m.tone((138, 114, 100))
    m.rib(line, [(-0.08, -0.02), (-0.08, -0.09), (-0.02, -0.11), (-0.01, -0.15), (0.05, -0.17), (0.07, -0.21), (0.13, -0.21), (0.13, 0.02)])
    arms(m, 13.4, 10.66)
    for t, u, s in ((13.4, 11.98, 1.0), (10.72, 10.12, 0.72), (16.12, 10.12, 0.72)):
        obelisk(m, t, u, s, s < 1)
    leaves(m, c, r, 4.0, spring, 1.44, 0.6, [4.0, 6.05, 6.7, 7.38, 8.05], 1.23, 0.255, PALEGREEN)


def obelisk(m, t, u, s, scrolls):
    """A flat obelisk in relief against the wall."""
    m.tone((150, 122, 107))
    if scrolls:
        m.box("andesite", t - 0.16, t + 0.16, u - 0.02, u + 0.2, -0.1, 0, "k")
        for k in (-1, 1):
            m.band(curl(t + k * 0.2, u + 0.1, 0.075, 0 if k < 0 else 180, 1.1, k), 0.045, 0, 0.08)
        u += 0.2
    else:
        m.box("andesite", t - 0.21, t + 0.21, u - 0.02, u + 0.2, -0.14, 0, "k")
        m.box("andesite", t - 0.24, t + 0.24, u + 0.2, u + 0.26, -0.17, 0, "k")
        u += 0.28
    w, h, out = 0.23 * (1 if not scrolls else 0.95), 0.95 * s, 0.14
    a, b, tip = np.array([t - w, u, 0.0]), np.array([t + w, u, 0.0]), np.array([t, u + h, -0.02])
    p, q = np.array([t - w * 0.8, u + 0.0, -out]), np.array([t + w * 0.8, u + 0.0, -out])
    for tri, n in (((p, q, tip), (0, 0.1, -1)), ((a, p, tip), (-1, 0.2, -0.3)), ((q, b, tip), (1, 0.2, -0.3))):
        m.add("andesite", list(tri), np.tile(unit(np.array(n, float)), (3, 1)), [[0, 0], [2 * w, 0], [w, h]], [[0, 1, 2]])
    m.quad("andesite", [a, b, q, p], [0, -1, 0], [[0, 0], [w, 0], [w, 0.1], [0, 0.1]])
    m.cut(Polygon([(t - w * 0.45, u + 0.07), (t + w * 0.45, u + 0.07), (t, u + h * 0.6)]).difference(Polygon([(t - w * 0.28, u + 0.11), (t + w * 0.28, u + 0.11), (t, u + h * 0.48)])), -out + 0.012, 0.022)
    if scrolls:
        m.ball(t, u + h + 0.03, -0.07, 0.055, 10)


def shell_niche(m, c, u0, spring, r):
    """A round niche whose head is a scallop shell."""
    m.tone((146, 120, 105))
    a = np.linspace(0, np.pi, 13)
    ring = np.column_stack([c + r * np.cos(a), r * 0.95 * np.sin(a)])
    v = np.vstack([np.c_[ring[:, 0], np.full(13, u0), ring[:, 1]], np.c_[ring[:, 0], np.full(13, spring), ring[:, 1]]])
    n = np.vstack([np.c_[-np.cos(a), np.zeros(13), -np.sin(a)]] * 2)
    k = np.arange(12)
    m.add("andesite", v, n, np.vstack([np.c_[a * r, np.full(13, u0)], np.c_[a * r, np.full(13, spring)]]), np.concatenate([np.c_[k, k + 1, k + 14], np.c_[k, k + 14, k + 13]]))
    m.plate(np.vstack([ring]), u0)
    # Ribs run from the middle of the back up and forward to a wavy rim.
    fans, steps = 63, 7
    w, s = np.linspace(0, np.pi, fans), np.linspace(0, 1, steps)
    wave = np.abs(np.sin(w * 9))
    v = np.zeros((steps, fans, 3))
    for i, q in enumerate(s):
        rr = r * np.sin(q * np.pi / 2) * (1 + 0.09 * wave * q)
        depth = r * 0.95 * np.cos(q * np.pi / 2) + 0.045 * (0.6 - wave) * np.sqrt(q) - 0.01
        v[i] = np.column_stack([c + rr * np.cos(w), spring + rr * np.sin(w), depth])
    du, dv = np.gradient(v, axis=0), np.gradient(v, axis=1)
    n = unit(np.cross(du, dv))
    n *= -np.sign(n[..., 2:3] + 1e-9)
    i, j = np.meshgrid(np.arange(steps - 1), np.arange(fans - 1), indexing="ij")
    k = (i * fans + j).ravel()
    m.add("andesite", v.reshape(-1, 3), n.reshape(-1, 3), v[..., :2].reshape(-1, 2), np.concatenate([np.c_[k, k + 1, k + fans + 1], np.c_[k, k + fans + 1, k + fans]]))
    m.band(bow(c, spring, r + 0.045, r + 0.045, 0, 180, 19), 0.06, 0.0, 0.055)


def arms(m, c, u):
    """The arms of Castile and León under a crown, held by two eagles."""
    d = -0.03
    m.tone((148, 134, 122))
    outline = Polygon(np.vstack([[(c - 0.27, u + 0.34), (c - 0.27, u - 0.12)], bow(c, u - 0.12, 0.27, 0.24, 180, 360, 11), [(c + 0.27, u + 0.34)]]))
    m.cut(outline.buffer(0.09, 4), d, 0.05)
    m.cut(outline.buffer(0.025).difference(outline.buffer(-0.02)), d - 0.05, 0.03)
    m.cut(unary_union([thick([(c, u + 0.34), (c, u - 0.34)], 0.018), thick([(c - 0.27, u + 0.04), (c + 0.27, u + 0.04)], 0.018)]).intersection(outline), d - 0.05, 0.022)
    for s, v in ((-1, 1), (1, -1)):  # castles
        x, y = c + s * 0.135, u + (0.19 if v > 0 else -0.12)
        m.cut(unary_union([box(x - 0.075, y - 0.07, x + 0.075, y + 0.02), *[box(x + k * 0.055 - 0.02, y + 0.02, x + k * 0.055 + 0.02, y + 0.07) for k in (-1, 0, 1)]]).difference(box(x - 0.018, y - 0.07, x + 0.018, y - 0.02)), d - 0.05, 0.025)
    for s, v in ((1, 1), (-1, -1)):  # lions
        x, y = c + s * 0.135, u + (0.19 if v > 0 else -0.12)
        m.cut(unary_union([thick(np.array([(-0.05, -0.07), (-0.02, -0.01), (0.03, 0.03)]) + [x, y], 0.05), Point(x + 0.045, y + 0.055).buffer(0.03, 5), thick(np.array([(0.02, 0.01), (0.08, 0.0)]) + [x, y], 0.022), thick(np.array([(-0.01, -0.02), (0.04, -0.07)]) + [x, y], 0.024), thick(np.array([(-0.05, -0.05), (-0.085, 0.0), (-0.06, 0.05)]) + [x, y], 0.016)]), d - 0.05, 0.025)
    for s in (-1, 1):  # rolled straps around the shield
        for x, y, r, a, w in ((0.42, 0.27, 0.1, 180, -1), (0.4, 0.02, 0.09, 180, 1), (0.36, -0.3, 0.12, 180, 1), (0.13, -0.47, 0.08, 90, -1)):
            start = a if s > 0 else 180 - a
            m.band(curl(c + s * x, u + y, r, start, 1.15, w * s), 0.045, d, 0.075)
    # Crown: a band, and leaves between points.
    m.cut(Polygon([(c - 0.3, u + 0.47), (c + 0.3, u + 0.47), (c + 0.36, u + 0.6), (c - 0.36, u + 0.6)]), d, 0.07)
    m.cut(thick([(c - 0.33, u + 0.61), (c + 0.33, u + 0.61)], 0.03), d, 0.09)
    for k in range(7):
        x = c + (k - 3) * 0.115
        m.cut(unary_union([Point(x, u + 0.72).buffer(0.034, 5), thick([(x, u + 0.6), (x, u + 0.7)], 0.03), thick([(x - 0.045, u + 0.67), (x + 0.045, u + 0.67)], 0.026)]) if k % 2 == 0 else thick([(x, u + 0.6), (x, u + 0.68)], 0.024), d, 0.06)
    for s in (-1, 1):
        eagle(m, c + s * 0.93, u - 0.18, d, s)


def eagle(m, t, u, d, s):
    """Stands beside the shield, looks at it, and trails its wing outwards. Drawn for the right-hand side."""
    p = lambda *q: [(t + s * x, u + y) for x, y in q]
    m.cut(Polygon(p((-0.36, 0.42), (-0.3, 0.5), (-0.2, 0.48), (-0.16, 0.36), (0.0, 0.28), (0.2, 0.12), (0.4, -0.08), (0.52, -0.22), (0.4, -0.24), (0.12, -0.18), (-0.04, -0.2), (-0.12, -0.12), (-0.24, 0.0), (-0.3, 0.18), (-0.27, 0.34))).buffer(0.012), d, 0.045)
    m.cut(Polygon(p((-0.43, 0.38), (-0.33, 0.45), (-0.3, 0.38))), d, 0.05)  # beak
    m.tone((160, 146, 133))
    m.cut(Polygon(p((-0.14, 0.27), (0.02, 0.26), (0.22, 0.1), (0.42, -0.1), (0.5, -0.2), (0.24, -0.12), (0.0, -0.06), (-0.1, 0.06))).buffer(0.0), d, 0.075)  # wing
    m.tone((112, 101, 92))
    for k in range(7):
        a, b = 0.02 + k * 0.055, 0.2 - k * 0.045
        m.cut(thick(p((a - 0.03, b - 0.02), (a + 0.09, b - 0.17 + 0.012 * k)), 0.026), d - 0.075, 0.016)
    for k in range(4):
        m.cut(thick(p((-0.26 + 0.01 * k, 0.24 - 0.075 * k), (-0.16 + 0.015 * k, 0.21 - 0.075 * k)), 0.022), d - 0.045, 0.014)
    m.tone((148, 134, 122))
    for x in (-0.12, 0.02):
        m.cut(unary_union([thick(p((x, -0.16), (x - 0.02, -0.31)), 0.035), thick(p((x - 0.1, -0.33), (x + 0.05, -0.33)), 0.035)]), d, 0.05)


def leaves(m, c, r, foot, spring, high, d, rows, wicket, step, rgb):
    """A studded double door under a round arch: rails, stiles, a wicket in each leaf, and the bronze studs.
    wicket = its outer edge from the middle of the door."""
    wood = tint(rgb, WOOD)
    m.tint = {"wood": wood * 0.92}
    hole = Polygon([(c - r - 0.12, foot - 0.4), (c + r + 0.12, foot - 0.4), *bow(c, spring, r + 0.12, high + 0.12, 0, 180, 33)])
    w = 2 * (r + 0.12) / round(2 * (r + 0.12) / 0.21)
    for k, x in enumerate(np.arange(c - r - 0.12, c + r + 0.1, w)):  # boards
        m.tint = {"wood": wood * (0.86 + 0.14 * m.random.random())}
        m.upright(hole.intersection(box(x, foot - 0.5, x + w, 99)), d + 0.006 * (k % 2), d + 0.02)
    m.tint = {"wood": wood}
    inside = hole.buffer(-0.16)
    rails = [box(c - r - 0.2, y - 0.075, c + r + 0.2, y + 0.075) for y in rows]
    stiles = [box(c + s * 0.125 - 0.08, foot, c + s * 0.125 + 0.08, 99) for s in (-1, 1)]
    split = box(c - 0.022, 0, c + 0.022, 99)
    low, top = rows[0] + 0.11, rows[1] - 0.1  # the wicket stands between the two lowest rails
    levels = np.linspace(low + 0.1, top - 0.095, 7)
    frames, doors, spots = [], [], []
    across = lambda s, a, b, u0, u1: box(*(lambda q: (q[0], u0, q[1], u1))(sorted((c + s * a, c + s * b))))
    for s in (-1, 1):
        frames.append(across(s, wicket + 0.012, wicket + 0.18, foot - 0.4, rows[1]))  # the post it is hung on
        whole = across(s, 0.215, wicket - 0.012, low, top)
        doors.append(whole.difference(across(s, 0.375, wicket - 0.172, low + 0.16, top - 0.16)))
        doors += [across(s, 0.3, wicket - 0.1, y - 0.07, y + 0.07) for y in levels[[2, 4]]]
        columns = np.linspace(0.295, wicket - 0.092, 4)
        spots += [(c + s * x, y) for k, y in enumerate(levels) for x in (columns if k % 2 == 0 else columns[[0, 3]])]
        spots += [(c + s * (wicket + 0.096), y) for y in np.arange(rows[1] - 0.3, rows[0] + 0.1, -0.33)]
        if r - wicket > 0.4:  # a narrow panel is left beside it
            frames += [across(s, wicket + 0.1, r + 0.2, y - 0.075, y + 0.075) for y in (rows[1] - 0.66, rows[1] - 1.32)]
            spots += [(c + s * (wicket + r + 0.15) / 2, y) for y in (rows[1] - 0.66, rows[1] - 1.32)]
    m.slab("wood", unary_union([*rails, *stiles, *frames]).intersection(hole).difference(split), d - 0.055, d + 0.01, back=False)
    m.slab("wood", unary_union(doors), d - 0.048, d + 0.01, back=False)
    m.tint = {"wood": wood * 0.35}
    m.slab("wood", split.intersection(hole), d - 0.01, d + 0.02, back=False)
    # Studs.
    for y in rows:
        n = max(2, int((r - 0.32) / step))
        for s in (-1, 1):
            spots += [(c + s * (0.125 + (k + 1) * (r - 0.25) / (n + 0.3)), y) for k in range(n)]
    for y in np.arange(rows[0], spring + high - 0.1, (rows[-1] - rows[0]) / round((rows[-1] - rows[0]) / (step * 1.04))):
        spots += [(c - 0.125, y), (c + 0.125, y)]
    m.tint = {"metal": linear(*BRONZE) / linear(235, 235, 235)}
    done = []
    for x, y in spots:
        if inside.contains(Point(x, y)) and all((x - p) ** 2 + (y - q) ** 2 > (step * 0.45) ** 2 for p, q in done):
            done.append((x, y))
            m.stud(x, y, d - 0.05, 0.062)


def upright(self, shape, d0, d1):
    """Boards whose grain runs upwards."""
    self.slab("wood", shape, d0, d1, back=False)
    for k in range(-1 - len(shape.interiors) - 1, 0):
        self.parts["wood"]["uv"][k] = self.parts["wood"]["uv"][k][:, ::-1]


Front.upright = upright


def stud(self, t, u, d, r):
    """Domed nail with a petalled rim."""
    n = 10
    a = np.arange(n + 1) * 2 * np.pi / n
    rim = r * (1 - 0.13 * (np.arange(n + 1) % 2))
    rows = [(rim, 0.0), (rim, 0.45), (np.full(n + 1, r * 0.62), 0.62), (np.full(n + 1, r * 0.5), 1.0), (np.full(n + 1, r * 0.2), 1.25), (np.full(n + 1, 1e-4), 1.3)]
    v = np.array([np.column_stack([t + q * np.cos(a), u + q * np.sin(a), np.full(n + 1, d - h * r)]) for q, h in rows])
    slope = np.array([0.0, 0.45, 0.9, 0.7, 1.0, 1.0])[:, None]
    normal = unit(np.stack([np.cos(a) * (1 - slope * 0.9), np.sin(a) * (1 - slope * 0.9), -slope * np.ones(n + 1) - 0.05], 2))
    k = (np.arange(5)[:, None] * (n + 1) + np.arange(n)).ravel()
    self.add("metal", v.reshape(-1, 3), normal.reshape(-1, 3), v[..., :2].reshape(-1, 2), np.concatenate([np.c_[k, k + 1, k + n + 2], np.c_[k, k + n + 2, k + n + 1]]))


Front.stud = stud


# ---------------------------------------------------------------------------------------------------------------------
class Scan:
    """What the drone saw of the front, straightened: colours and depths. Measured by scan.py."""

    def __init__(self, side="colour"):
        """side: colour = the front; left, right = the towers' outer walls, along d."""
        data = np.load(PROCESSED / "front.npz")
        self.colour, self.t0, self.u1, self.px = data[side].astype(float), float(data["t0" if side == "colour" else "d0"]), float(data["u1"]), float(data["px"])
        self.random = np.random.default_rng(7)

    def look(self, t, u, w, h):
        """Average colour of a stone, as a tint."""
        i0, i1 = int((self.u1 - u - h * 0.4) * self.px), int((self.u1 - u + h * 0.4) * self.px) + 1
        j0, j1 = int((t - w * 0.4 - self.t0) * self.px), int((t + w * 0.4 - self.t0) * self.px) + 1
        for more in (0, 12, 40):  # look further where the drone saw nothing
            patch = self.colour[max(i0 - more, 0):max(i1 + more, 0), max(j0 - more, 0):max(j1 + more, 0)].reshape(-1, 3)
            patch = patch[patch.sum(1) > 60]
            if len(patch) > 3:
                break
        rgb = np.median(patch, 0) if len(patch) > 3 else np.array(SALMON, float)
        # Under the blue sky the grey stones look green in the scan's pictures: keep how light and how red a stone is.
        red = np.clip((rgb[0] / max(rgb[1], 1) - 1.05) / 0.13, 0, 1)
        kind = np.array([122.0, 116, 110]) * (1 - red) + np.array(SALMON) * red
        return tint(np.clip(kind * rgb.mean() / kind.mean() * self.random.uniform(0.93, 1.07), 40, 200))


def rosy(look):
    """In the deep shade of the portal the scan shows most stones too dark and grey."""
    return lambda *q: look(*q) * 0.45 + tint(SALMON) * 0.5


def mirror(m, part, flip):
    """Add a model to m, as it is or reflected in the axis; either way sinking a little to the right, as the building does."""
    for material, q in part.parts.items():
        start = 0
        for v, n, uv, f, colour in zip(q["v"], q["n"], q["uv"], q["f"], q["c"]):
            v, n = v.copy(), n.copy()
            if flip:
                v[:, 0], n[:, 0] = 2 * AXIS - v[:, 0], -n[:, 0]
            m.add(material, v, n, uv * SCALE[material], f - start, colour)
            start += len(v)


def settle(v):
    """Final heights: heights near the ground were read a little too high off the photograph, and the front is not level."""
    u = np.where(v[:, 1] < 9, 9 - (9 - v[:, 1]) * 1.05, v[:, 1])
    left = AXIS - np.abs(v[:, 0] - AXIS)  # the drawn half was read off the left side as it stands
    return np.column_stack([v[:, 0], u - SINK * (v[:, 0] - left), v[:, 2]])


def together(m):
    return {name: [np.concatenate(q[k]) for k in ("v", "f", "n", "uv", "c")] for name, q in m.parts.items()}


def depths(solids, t0, u0, wide, tall, behind, step=0.05):
    """How far back the nearest thing stands, seen from the front. solids = [(v, f)]"""
    random = np.random.default_rng(0)
    depth = np.full((int(wide / step), int(tall / step)), float(behind))
    for v, f in solids:
        tri = v[f]
        area = np.linalg.norm(np.cross((tri[:, 1] - tri[:, 0]) * [1, 1, 0], (tri[:, 2] - tri[:, 0]) * [1, 1, 0]), axis=1) / 2
        k = np.repeat(np.arange(len(tri)), (area / step**2 * 5).astype(int) + 2)
        a, b = random.random((2, len(k)))
        a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
        p = tri[k, 0] + (tri[k, 1] - tri[k, 0]) * a[:, None] + (tri[k, 2] - tri[k, 0]) * b[:, None]
        i, j = ((p[:, 0] - t0) / step).astype(int), ((p[:, 1] - u0) / step).astype(int)
        ok = (p[:, 0] > t0) & (p[:, 1] > u0) & (i < depth.shape[0]) & (j < depth.shape[1])
        np.minimum.at(depth, (i[ok], j[ok]), p[ok, 2])
    return depth


def daylight(v, n, depth, t0, u0, step=0.05):
    """Share of the sky before the front that reaches each corner: rays go out over the depth picture."""
    golden = np.pi * (3 - np.sqrt(5))
    k = np.arange(48)
    out = (k + 0.5) / 48  # rays over the half sphere before the front
    ring = np.sqrt(1 - out**2)
    rays = np.column_stack([ring * np.cos(k * golden), ring * np.sin(k * golden), -out])
    sky = np.where(rays[:, 1] > 0, 0.75 + 0.5 * rays[:, 1], 0.75 + 0.35 * rays[:, 1])
    light = np.zeros(len(v))
    for part in np.array_split(np.arange(len(v)), max(1, len(v) // 40000)):
        p, q = v[part] + n[part] * 0.03, n[part]
        facing = np.maximum(q @ rays.T, 0) * sky
        open_ = np.ones_like(facing)
        for r in (0.07, 0.13, 0.22, 0.36, 0.56, 0.85, 1.3, 2.0, 3.2):
            x = p[:, None] + rays[None] * r
            i, j = ((x[..., 0] - t0) / step).astype(int).clip(0, depth.shape[0] - 1), ((x[..., 1] - u0) / step).astype(int).clip(0, depth.shape[1] - 1)
            open_ *= x[..., 2] < depth[i, j] + 0.04
        light[part] = (facing * open_).sum(1) / np.maximum(facing.sum(1), 1e-6)
    return np.where(np.isfinite(light), light, 1)


def fine(name, v, f, n, uv, c):
    """Smaller triangles, so that shade can fall within a stone."""
    extra = np.column_stack([n, uv, c])
    tri = v[f]
    level = (np.abs(n[f][..., 1]) > 0.99).all(1) & (np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 0.3)
    out = []
    for some, limit in ((~level, {"wood": 1.2, "metal": 9}.get(name, 0.82)), (level, 5)):  # the tops of cornices and the like are hardly seen
        used, faces = np.unique(f[some], return_inverse=True)
        out.append(split_edges(v[used], faces.reshape(-1, 3), extra[used], limit))
    v, f, extra = np.concatenate([out[0][0], out[1][0]]), np.concatenate([out[0][1], out[1][1] + len(out[0][0])]), np.concatenate([out[0][2], out[1][2]])
    return v, f, unit(extra[:, :3]), extra[:, 3:5], extra[:, 5:]


def weather(m, name, v, f, n, uv, c, light):
    """Put a material back with its shade; soot lies on upper sides."""
    up = n[:, 1]
    tone = (0.1 + 0.9 * light**1.25) * np.where(up > 0, 1 + 1.1 * up, 1 + 0.5 * up)  # the viewer lights this front mostly from below: even that out
    if name in ("andesite", "pink"):
        wet = np.clip((up - 0.45) / 0.4, 0, 1) * np.clip((v[:, 1] - 5.5) / 1.0, 0, 1)
        c = c * (0.94 + 0.12 * noise(v))[:, None] * (1 - wet * 0.55)[:, None] * (1 + wet[:, None] * np.array([-0.06, 0.0, 0.03]))
    m.parts[name] = {"v": [v], "f": [f], "n": [n], "uv": [uv], "c": [np.clip(c * tone[:, None], 0, 1)], "count": len(v)}


def shade(m, beside=()):
    """Daylight on the front; beside = what else throws shade on it."""
    merged = together(m)
    t0, u0 = 8.5, 3.0
    depth = depths([q[:2] for q in merged.values()] + list(beside), t0, u0, 30.5, 26.5, 0.5)
    for name, q in merged.items():
        if name == "glass":
            continue
        v, f, n, uv, c = fine(name, *q)
        light = daylight(v, n, depth, t0, u0)
        light = np.where(v[:, 1] > 19.8, np.maximum(light, 0.8 * np.clip(n[:, 2] * 2, 0, 1)), light)  # what faces the roofs lies open behind
        weather(m, name, v, f, n, uv, c, light)


def noise(v):
    """Slow blotches, 0 to 1."""
    random = np.random.default_rng(3)
    out = np.zeros(len(v))
    for scale in (1.6, 0.7):
        w = random.normal(size=(5, 3)) / scale * 2.4
        out += np.sin(v @ w.T + random.uniform(0, 6.28, 5)).sum(1) / 5
    return np.clip(0.5 + out * 0.55, 0, 1)


def draw():
    """The whole front in its own coordinates."""
    scan = Scan()
    m = Front()
    for flip in (False, True):
        look = (lambda t, u, w, h: scan.look(2 * AXIS - t, u - SINK * 2 * (AXIS - t), w, h)) if flip else scan.look
        half = Front()
        half.random = np.random.default_rng(11 + flip)
        side_bay(half, look)
        pedestals(half)
        lower_wall(half, rosy(look))
        jamb(half)
        door_arch(half)
        entablature(half)
        upper_wall(half, rosy(look))
        scroll_console(half)
        upper_cornice(half)
        window_bay(half)
        attic(half, rosy(look))
        for (t, d, r), foot, top, high, rgb, word in ((P1, 5.98, 10.32, 10.88, (150, 124, 109), "IR"), (P2, 5.98, 10.28, 10.86, (138, 122, 110), "M"), (P3, 5.98, 10.4, 10.97, (141, 124, 111), "IHS")):
            half.tone((122, 112, 103))
            half.box("andesite", t - r * 1.5, t + r * 1.5, 5.84, 5.98, d - r * 1.5, d + r * 1.5, "b")
            half.tone(rgb)
            half.shaft(t, d, r, foot, top, 7.55, carved=word)
            half.tone((158, 130, 113))
            half.capital(t, d, top, high, r * 0.87)
        for (t, d, r), foot, top, high, ring in ((U1, 13.41, 16.66, 17.16, 14.56), (U2, 13.41, 16.66, 17.16, 14.56), (U3, 13.41, 16.94, 17.42, 14.82), (U4, 13.46, 16.94, 17.42, 14.82)):
            half.tone((130, 112, 101))
            half.box("andesite", t - r * 1.5, t + r * 1.5, 13.28, foot, d - r * 1.5, d + r * 1.5, "b")
            half.tone((160, 130, 113))
            half.shaft(t, d, r, foot, top, ring, swag=True)
            half.capital(t, d, top, high, r * 0.87)
        mirror(m, half, flip)
    whole = Front()
    whole.tone(SOOT)  # nothing may be seen through a joint
    whole.slab("andesite", box(16.6, FLOOR, 2 * AXIS - 16.6, 21.3).difference(box(AXIS - 1.2, 14.6, AXIS + 1.2, 18.6)), 0.03, 0.05, back=False)
    whole.random = np.random.default_rng(5)
    gable(whole, scan.look)
    crest(whole)
    leaves(whole, AXIS, 2.1, 4.0, 9.86, 1.98, -0.82, [4.0, 6.02, 6.66, 7.32, 7.98, 8.65, 9.32, 9.98, 10.66, 11.3], 1.43, 0.315, GREEN)
    lattice(whole, AXIS, 0.86, 14.72, 16.62, 0.86, 0.3, 0.36, 0.37, (44, 60, 50))
    mirror(m, whole, False)
    for q in m.parts.values():
        q["v"] = [settle(v) for v in q["v"]]
    return m
