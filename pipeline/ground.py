"""Paving, lawns, fountain, benches, lamps and trees of the plaza.

The ground follows the same height grid the player walks on. Benches, trees, lawns, flowerbeds and the
fountain's place come from OpenStreetMap; lamps, flagpoles and the shape of the fountain follow photographs.
"""
import numpy as np
import shapely
import stairs
import terrace
import trimesh
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter1d
from shapely.geometry import LineString, Point, Polygon

from arcade import SCALE, WALKWAY, Model, linear, surface
from survey import SECTORS

RADIUS = 410  # paved in detail out to here; walkers see it end from 110 m at the nearest
CLOSE = 30  # the plaza and the roads around it, paved from photographs; streets beyond follow general rules
PLAZA = 9321837
FOUNTAIN = (-9.7, -51.4)
POLES = [(19.0, -44.0), (24.0, -51.5)]  # bearings from a photograph
PARTERRE = (-48.5, -5.0, 8.2)  # the big flower pattern; not on the map, placed from a photograph
QUARTERED = (1384746451, 1384746452, 1384746453, 1384746454), (1384746455, 1384746456, 1384746457, 1384746458)
ROUND = (1384746449, 1384746450, 1384746459, 1384746460)
CORNER = 1.3  # radius of pavement corners in the streets
TREAD = 0.8  # depth of those steps
PLATFORM = 8.2  # radius of the level terrace around the fountain; steps lead down where the ground falls away
SCALE.update(plaza=2.8, road=2.4, zebra=0.5, soil=1.5, jet=1.0, broken=3.5)
SCALE["water"] = SCALE["shallow"] = 2.4
PALE = np.array([1.0, 0.95, 0.9])
GREEN = linear(26, 88, 52) / linear(235, 235, 235)
BRONZE = linear(108, 106, 94) / linear(235, 235, 235)
GOLD = linear(146, 112, 52) / linear(235, 235, 235)
DARK_GOLD = linear(92, 72, 42) / linear(235, 235, 235)
SILVER = linear(158, 163, 166) / linear(235, 235, 235)
YELLOW_KERBS = ("Compañía de Jesús", "Portal de la Compañía", "Portal de Belén", "Portal de Carrizos", "Portal de Comercio", "Portal de Confituría")
PAVEMENT = {"Compañía de Jesús": 7.6, "Portal de la Compañía": 1.15}  # the church stands 4.5 m forward, with a pavement in front of it
BOULDERS = [(-14, -71, 0.75, 1.1), (-33, -52, 1.0, 0.8), (-31, -8, 0.8, 0.9), (14, -96, 0.8, 0.9)]  # placed from photographs


# Pools beyond the plaza, by OSM id; measures from photographs. lift = rim above the ground, deep = water below the rim.
POOL_CAT, POOL_ROUND = 255536418, 648795845
POOLS_BORJA = {"upper": 1017742558, "middle": 1017742559, "lower": 1017742560}
# Strips of slabs among the river stones of lanes, where photographs show another pattern than one in the middle:
# (distance left of the mapped line, half the width). And streets with a line of pale stones along their middle.
STRIPS = {"Loreto": [(-1.0, 0.4), (1.0, 0.4)], "Cuesta del Almirante": [(0.4, 0.35)]}
SPINE = {"Arco Iris": 0.13}
# Lanes laid with broad broken flagstones between slabs that lie aslant along the houses: width of those slabs.
FLAGSTONES = {"Calle Marqués": 2.1}
REGOCIJO, ESPINAR, NAZARENAS, SANTA_CATALINA = (-161, -90), (-98, -196), (158, 123), (175, -147)
SNAKE_LAWN = 1340957918
BUST = (-97.1, -195.6)  # Plazoleta Espinar, mapped
PEDESTAL = (166.6, 107.3)  # Plazoleta Nazarenas; not on the map, placed from a photograph


class Local:
    """Stands in for a facade: t = east, d = north, measured from a point."""

    def __init__(self, x=0.0, n=0.0, turn=0.0):
        self.origin = np.array([x, n], float)
        self.along, self.back = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])

    def at(self, t, d):
        return self.origin + np.asarray(t, float)[..., None] * self.along + np.asarray(d, float)[..., None] * self.back


def drape(shape, grid, half, step, height, sink):
    """Cut a shape along the triangles of the height grid. Returns (points, heights, triangles)."""
    x0, n0, x1, n1 = shape.bounds
    i, j = np.meshgrid(np.arange(int((x0 + half) // step), int((x1 + half) // step) + 1), np.arange(int((n0 + half) // step), int((n1 + half) // step) + 1))
    x, n = i.ravel() * step - half, j.ravel() * step - half
    corner = lambda a, b: np.column_stack([x + a * step, n + b * step])
    tri = np.concatenate([np.stack([corner(0, 0), corner(1, 0), corner(0, 1)], 1), np.stack([corner(1, 0), corner(1, 1), corner(0, 1)], 1)])
    cells = shapely.polygons(tri)
    shapely.prepare(shape)
    whole = shapely.contains_properly(shape, cells)
    cut = cells[shapely.intersects(shape, cells) & ~whole]
    tile = np.floor(shapely.get_coordinates(shapely.centroid(cut)) / 20).astype(int)
    part = np.empty(len(cut), object)
    for a, b in np.unique(tile, axis=0):  # small pieces of the outline cut much faster
        here = (tile == (a, b)).all(1)
        nearby = shapely.intersection(shape, shapely.box(a * 20 - 3, b * 20 - 3, a * 20 + 23, b * 20 + 23))
        part[here] = shapely.intersection(nearby, cut[here])
    bits = [p for p in shapely.get_parts(part) if p.geom_type == "Polygon" and p.area > 1e-4]
    fans = shapely.get_parts(shapely.constrained_delaunay_triangles(np.array(bits, object))) if bits else np.array([])
    fans = np.concatenate([shapely.get_parts(f) if f.geom_type == "GeometryCollection" else [f] for f in fans]) if len(fans) else fans
    more = np.array([shapely.get_coordinates(f)[:3] for f in fans]).reshape(-1, 3, 2)
    points = np.round(np.concatenate([tri[whole], more]).reshape(-1, 2), 4)
    points, faces = np.unique(points, axis=0, return_inverse=True)
    z = height(points[:, 0], points[:, 1]) - sink(points)
    return points, z, faces.reshape(-1, 3)


def slope_normals(points, height):
    e = 1.5
    dx = (height(points[:, 0] + e, points[:, 1]) - height(points[:, 0] - e, points[:, 1])) / (2 * e)
    dn = (height(points[:, 0], points[:, 1] + e) - height(points[:, 0], points[:, 1] - e)) / (2 * e)
    n = np.column_stack([-dx, np.ones(len(points)), -dn])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def kerb(m, line, height, wide=0.28, raised=0.05, material="smooth", piece=1.25):
    """A stone edge along a line on the ground."""
    line = shapely.remove_repeated_points(line.segmentize(piece), 0.02)
    p = np.asarray(line.coords)[:, :2]
    ahead = np.gradient(p, axis=0)
    side = np.column_stack([-ahead[:, 1], ahead[:, 0]]) / np.linalg.norm(ahead, axis=1, keepdims=True) * wide / 2
    z, run = height(p[:, 0], p[:, 1]), np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    k = np.arange(len(p) - 1)[:, None] * 2
    faces = np.concatenate([k + [0, 1, 3], k + [0, 3, 2]])
    ring = [(-1, -0.1), (-1, raised), (1, raised), (1, -0.1)]
    for (s0, u0), (s1, u1), normal in zip(ring, ring[1:], (-1, 0, 1)):
        a, b = np.column_stack([p + side * s0, z + u0])[:, [0, 2, 1]], np.column_stack([p + side * s1, z + u1])[:, [0, 2, 1]]
        n = np.column_stack([side[:, 0] * normal, np.full(len(p), 1.0 if normal == 0 else 0.0), side[:, 1] * normal])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        m.add(material, np.stack([a, b], 1).reshape(-1, 3), np.repeat(n, 2, 0), np.stack([np.c_[run, run * 0], np.c_[run, run * 0 + wide]], 1).reshape(-1, 2), faces)


def capsule(m, a, b, r0, r1, colour, sides=10):
    """A rounded limb between two points (east, up, north); used for the fountain's figures."""
    a, b = np.array(a, float), np.array(b, float)
    axis = b - a
    length = np.linalg.norm(axis)
    axis /= length
    u = np.cross(axis, [0, 1, 0] if abs(axis[1]) < 0.9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    s = np.concatenate([np.sin(np.linspace(-np.pi / 2, 0, 4)) * r0, length + np.sin(np.linspace(0, np.pi / 2, 4)) * r1])
    r = np.concatenate([np.cos(np.linspace(-np.pi / 2, 0, 4)) * r0, np.cos(np.linspace(0, np.pi / 2, 4)) * r1])
    angle = np.linspace(0, 2 * np.pi, sides + 1)
    out = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * w
    v = a + s[:, None, None] * axis + r[:, None, None] * out
    n = out[None] + np.sign(s - length / 2)[:, None, None] * axis * (1 - r / max(r0, r1))[:, None, None]
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    i = np.arange((len(s) - 1) * (sides + 1)).reshape(len(s) - 1, sides + 1)[:, :-1].ravel()
    faces = np.concatenate([np.c_[i, i + 1, i + sides + 2], np.c_[i, i + sides + 2, i + sides + 1]])
    m.add("metal", v.reshape(-1, 3), n.reshape(-1, 3), v.reshape(-1, 3)[:, :2], faces, colour)


def tube(m, points, radii, colour, sides=9):
    for a, b, r0, r1 in zip(points, points[1:], radii, radii[1:]):
        capsule(m, a, b, r0, r1, colour, sides)


def octagon(m, r0, r1, u0, u1, material="smooth", top=None):
    """Eight-sided ring; r0 near zero makes a slab."""
    a = np.linspace(0, 2 * np.pi, 9) + np.pi / 8
    for p, q in zip(a, a[1:]):
        out = np.array([np.cos((p + q) / 2), 0, np.sin((p + q) / 2)])
        at = lambda r, w, u: [r * np.cos(w), u, r * np.sin(w)]
        side = 2 * r1 * np.sin(np.pi / 8)
        m.quad(material, [at(r1, p, u0), at(r1, q, u0), at(r1, q, u1), at(r1, p, u1)], out, [[0, u0], [side, u0], [side, u1], [0, u1]])
        corners = [at(r0, p, u1), at(r0, q, u1), at(r1, q, u1), at(r1, p, u1)]
        m.quad(top or material, corners, [0, 1, 0], np.array(corners)[:, [0, 2]])
        if r0 > 1:
            m.quad(material, [at(r0, p, u0), at(r0, q, u0), at(r0, q, u1), at(r0, p, u1)], -out, [[0, u0], [side, u0], [side, u1], [0, u1]])


def jet(m, angle, r0, u0, reach, fall, wide=0.09):
    """A thin arc of falling water, drawn as two crossed ribbons."""
    s = np.linspace(0, 1, 9)
    r, u = r0 + reach * s, u0 + 0.12 * np.sin(s * np.pi) - fall * s**2
    out, side = np.array([np.cos(angle), 0, np.sin(angle)]), np.array([-np.sin(angle), 0, np.cos(angle)])
    for across in (side, out):
        w = wide * (0.5 + 0.7 * s)[:, None]
        middle = r[:, None] * out + np.column_stack([s * 0, u, s * 0])
        v = np.stack([middle - across * w, middle + across * w], 1).reshape(-1, 3)
        k = np.arange(8)[:, None] * 2
        uv = np.stack([np.c_[s * 0, s * fall], np.c_[s * 0 + 1, s * fall]], 1).reshape(-1, 2)
        m.add("jet", v, np.tile([0, 1, 0], (18, 1)), uv, np.concatenate([k + [0, 1, 3], k + [0, 3, 2]]))


def fountain(m):
    """Terrace, octagonal basin, green iron pedestal with silver ornament, four tritons and two bowls."""
    dark = np.array([0.72, 0.7, 0.68])
    m.tint = {"smooth": dark}
    octagon(m, 0.01, PLATFORM + 0.05, -1.4, 0.03, top="plaza")
    for k in (1, 2, 3, 4, 5):
        octagon(m, PLATFORM - 0.1, PLATFORM + 0.05 + TREAD * k, -1.6, 0.03 - 0.16 * k)
    octagon(m, 5.05, 5.75, 0.0, 0.52)
    octagon(m, 5.1, 5.68, 0.52, 0.6)
    a = np.linspace(0, 2 * np.pi, 9) + np.pi / 8
    ring = np.c_[5.2 * np.cos(a), np.full(9, 0.44), 5.2 * np.sin(a)]
    m.add("water", ring, np.tile([0, 1, 0], (9, 1)), ring[:, [0, 2]], [[0, k, k + 1] for k in range(1, 7)])
    m.tint = {"metal": GREEN, "smooth": dark}
    m.box("smooth", -2.0, 2.0, 0.1, 0.56, -2.0, 2.0, "b")
    m.turned("metal", 0, 0, [(1.5, 0.5), (1.5, 0.74), (1.3, 0.78), (1.2, 1.36), (1.0, 1.42), (0.92, 1.5), (0.88, 2.62), (1.02, 2.7), (1.05, 2.82), (0.9, 2.86), (0.94, 3.0)], 8)
    # Lower bowl: eight-sided, with a silver frieze and a flat green lip.
    m.turned("metal", 0, 0, [(0.94, 3.0), (1.25, 3.12), (1.7, 3.26), (2.12, 3.44), (2.16, 3.72), (2.3, 3.76), (2.3, 3.84), (2.1, 3.86), (0.5, 3.7)], 8)
    m.turned("metal", 0, 0, [(0.42, 3.7), (0.34, 3.9), (0.24, 4.3), (0.26, 4.6), (0.36, 4.95), (0.42, 5.0)], 16)
    shell = [(0.42, 5.0), (0.7, 5.06), (1.02, 5.2), (1.16, 5.34), (1.1, 5.36), (0.9, 5.28), (0.3, 5.24)]
    m.turned("metal", 0, 0, shell, 24)
    for k in range(24):  # fluted underside and scalloped edge
        w = k * np.pi / 12
        tube(m, [[r * np.cos(w), u, r * np.sin(w)] for r, u in shell[:4]], [0.03, 0.04, 0.06, 0.07], None, 5)
    for k in range(16):  # reeds around the stem
        w, h = k * np.pi / 8, 0.35 + 0.35 * (k % 3)
        capsule(m, [0.27 * np.cos(w), 3.8, 0.27 * np.sin(w)], [0.33 * np.cos(w), 3.9 + h, 0.33 * np.sin(w)], 0.03, 0.01, None, 4)
    m.tint = {"metal": SILVER, "jet": None}
    for row, (r0, r1, u0, u1) in enumerate(((1.24, 1.32, 1.34, 1.1), (1.32, 1.45, 1.06, 0.8))):  # leaf collar
        for k in range(32):
            w = (k + row / 2) * np.pi / 16
            capsule(m, [r0 * np.cos(w), u0, r0 * np.sin(w)], [r1 * np.cos(w), u1, r1 * np.sin(w)], 0.1, 0.04, None, 5)
    for k in range(12):
        w = k * np.pi / 6
        capsule(m, [0.38 * np.cos(w), 4.84, 0.38 * np.sin(w)], [0.62 * np.cos(w), 5.02, 0.62 * np.sin(w)], 0.05, 0.1, None, 5)
    for k in range(8):
        w = k * np.pi / 4 + np.pi / 4
        out, side = np.array([np.cos(w), 0, np.sin(w)]), np.array([-np.sin(w), 0, np.cos(w)])
        at = lambda r, u, s=0.0: out * r + side * s + [0, u, 0]
        flat = np.cos(np.pi / 8)
        for q in np.linspace(0, 1, 9):  # leafy ornament on each panel of the shaft
            for s in (-1, 1):
                root = at(0.93 * flat, 1.76 + 0.6 * q, 0)
                capsule(m, root, root + side * s * (0.04 + 0.1 * np.sin(np.pi * min(q + 0.15, 1))) + [0, 0.07, 0], 0.03, 0.022, None, 5)
        for k2, q in enumerate(np.linspace(-0.74, 0.74, 19)):  # garland of scrolls and leaves along the bowl
            wave = 0.055 * np.sin(q * 13)
            capsule(m, at(2.15 * flat, 3.58 + wave, q), at(2.18 * flat, 3.58 + wave * 1.6 + 0.05 * (-1) ** k2, q + 0.07), 0.042, 0.02, None, 5)
            capsule(m, at(2.15 * flat, 3.58 + wave, q - 0.045), at(2.15 * flat, 3.58 + wave, q + 0.045), 0.028, 0.028, None, 5)
        m.tint["metal"] = GREEN  # raised frame of the panel
        for s in (-0.24, 0.24):
            tube(m, [at(0.92 * flat, 1.62, s), at(0.9 * flat, 2.4, s), at(0.9 * flat, 2.54, 0)], [0.025] * 3, None, 5)
        m.tint["metal"] = SILVER
        corner = k * np.pi / 4 + np.pi / 8  # spouts at the corners and between them, with hanging bosses
        c = np.array([np.cos(corner), 0, np.sin(corner)])
        capsule(m, c * 2.1 + [0, 3.6, 0], c * 2.36 + [0, 3.6, 0], 0.11, 0.08, None, 8)
        for q in np.linspace(0, 2 * np.pi, 7)[:-1]:  # petals around each spout
            e = np.array([-c[2], 0, c[0]]) * 0.13 * np.cos(q) + [0, 0.13 * np.sin(q), 0]
            capsule(m, c * 2.2 + [0, 3.6, 0] + e * 0.6, c * 2.24 + [0, 3.6, 0] + e, 0.05, 0.03, None, 5)
        m.turned("metal", *(c * 2.0)[[0, 2]], [(0.02, 3.02), (0.05, 3.08), (0.1, 3.2), (0.06, 3.26), (0.09, 3.34), (0.05, 3.42)], 8)
        jet(m, corner, 2.36, 3.6, 0.95, 3.16)
        jet(m, w, 2.2 * flat, 3.6, 0.8, 3.16, 0.07)
        jet(m, w + 0.2, 1.16, 5.33, 0.55, 1.48, 0.045)
    m.tint = {"metal": linear(226, 228, 226) / linear(235, 235, 235)}
    for k in range(3):  # white swans around the stem
        w = k * 2 * np.pi / 3 + 0.9
        out, side = np.array([np.cos(w), 0, np.sin(w)]), np.array([-np.sin(w), 0, np.cos(w)])
        at = lambda r, u, s=0.0: out * r + side * s + [0, u, 0]
        capsule(m, at(0.5, 4.08), at(0.74, 4.22), 0.09, 0.12, None, 8)
        tube(m, [at(0.78, 4.26), at(0.86, 4.42), at(0.76, 4.56), at(0.82, 4.68), at(0.93, 4.65)], [0.07, 0.04, 0.035, 0.045, 0.015], None, 7)
        for s in (-1, 1):
            tube(m, [at(0.66, 4.24, 0.08 * s), at(0.56, 4.44, 0.2 * s), at(0.4, 4.6, 0.24 * s)], [0.08, 0.07, 0.02], None, 6)
            capsule(m, at(0.6, 3.86, 0.05 * s), at(0.6, 4.1, 0.05 * s), 0.015, 0.02, None, 5)
    m.tint = {}
    for k in range(4):  # tritons blowing shells, with coiled fish tails
        w = k * np.pi / 2 + np.pi / 4
        out, side = np.array([np.cos(w), 0, np.sin(w)]), np.array([-np.sin(w), 0, np.cos(w)])
        at = lambda r, u, s=0.0: out * r + side * s + [0, u - 0.12, 0]
        tube(m, [at(2.0, 0.98), at(1.96, 1.2), at(1.9, 1.5), at(1.88, 1.78)], [0.3, 0.2, 0.23, 0.2], BRONZE)
        for s in (-1, 1):  # chest, shoulders, arms
            capsule(m, at(2.02, 1.62, 0.09 * s), at(2.04, 1.68, 0.11 * s), 0.11, 0.1, BRONZE, 8)
            capsule(m, at(1.88, 1.78, 0.12 * s), at(1.88, 1.8, 0.27 * s), 0.12, 0.1, BRONZE, 8)
        capsule(m, at(1.9, 1.86), at(1.94, 1.98), 0.08, 0.08, BRONZE, 8)
        capsule(m, at(1.95, 2.06), at(2.02, 2.14), 0.13, 0.12, BRONZE)
        for q in np.linspace(0, 2 * np.pi, 9)[:-1]:  # curly hair
            capsule(m, at(1.9 + 0.09 * np.cos(q), 2.14, 0.11 * np.sin(q)), at(1.86 + 0.13 * np.cos(q), 2.22, 0.15 * np.sin(q)), 0.05, 0.02, BRONZE, 5)
        tube(m, [at(1.9, 1.78, 0.3), at(2.14, 1.86, 0.42), at(2.36, 2.2, 0.16)], [0.085, 0.07, 0.05], BRONZE, 7)
        tube(m, [at(1.9, 1.76, -0.3), at(2.0, 1.45, -0.46), at(2.18, 1.25, -0.2)], [0.085, 0.07, 0.05], BRONZE, 7)
        tube(m, [at(2.12, 2.1, 0.02), at(2.4, 2.26, 0.08), at(2.62, 2.42, 0.1), at(2.74, 2.48, 0.1)], [0.025, 0.06, 0.1, 0.13], BRONZE, 9)
        for s in (-1, 1):
            q = np.linspace(0, 5.2, 15)
            coil = [at(2.08 + 0.05 * np.sin(p), 0.94 - 0.02 * p + 0.16 * np.sin(p) * (1 - p / 8), s * (0.2 + 0.52 * np.sin(p * 0.42))) - out * 0.17 * p * 0.6 for p in q]
            tube(m, coil, np.linspace(0.25, 0.07, 15), BRONZE, 9)
            for spread in (-0.5, 0, 0.5):  # tail fin
                tip = coil[-1] + side * s * 0.24 * np.cos(spread) + [0, 0.24 * np.sin(spread) + 0.06, 0]
                capsule(m, coil[-1], tip, 0.05, 0.025, BRONZE, 5)
    m.tint = {}


def inca(m):
    """Pachacutec in bronze: axe-headed staff in one hand, the other arm raised. t = viewer's right, d = away."""
    m.tint = {"metal": GOLD}
    dark = lambda points, radii, sides=8: tube(m, points, radii, DARK_GOLD, sides)
    # Legs: weight on one, the other foot forward; fringed bands under the knees, sandals.
    for hip, knee, ankle, toe in (([0.12, 0.92, 0], [0.13, 0.5, 0.02], [0.13, 0.08, 0.06], [0.16, 0.05, -0.14]), ([-0.12, 0.92, -0.02], [-0.2, 0.56, -0.2], [-0.19, 0.12, -0.14], [-0.24, 0.05, -0.34])):
        dark([hip, knee, ankle], [0.12, 0.085, 0.055])
        dark([ankle, toe], [0.06, 0.045], 6)
        for q in np.linspace(0, 2 * np.pi, 9)[:-1]:
            k = np.array(knee) + [0.085 * np.cos(q), -0.08, 0.085 * np.sin(q)]
            capsule(m, k, k - [0, 0.13, 0], 0.025, 0.02, GOLD, 5)
    # Tunic with a checked border and a sash, chest, shoulders, breast disc.
    a = np.linspace(0, 2 * np.pi, 25)
    rows = [(0.29, 0.72), (0.27, 0.84), (0.235, 1.02), (0.2, 1.16), (0.225, 1.34), (0.25, 1.5), (0.2, 1.62), (0.09, 1.68)]
    for (r0, u0), (r1, u1) in zip(rows, rows[1:]):
        fold0, fold1 = 1 + 0.05 * np.sin(a * 7) * (u0 < 1.1), 1 + 0.05 * np.sin(a * 7) * (u1 < 1.1)
        v = np.concatenate([np.c_[r * f * np.cos(a), np.full(25, u), r * f * 0.74 * np.sin(a)] for r, u, f in ((r0, u0, fold0), (r1, u1, fold1))])
        n = np.tile(np.c_[np.cos(a), np.zeros(25), np.sin(a) * 1.2], (2, 1))
        k = np.arange(24)
        m.add("metal", v, n / np.linalg.norm(n, axis=1, keepdims=True), v[:, :2], np.concatenate([np.c_[k, k + 1, k + 26], np.c_[k, k + 26, k + 25]]), GOLD * (1.25 if 1.0 < u0 < 1.2 else 1.0))
    for q in a[:-1]:
        capsule(m, [0.29 * np.cos(q), 0.74, 0.215 * np.sin(q)], [0.3 * np.cos(q), 0.66, 0.225 * np.sin(q)], 0.022, 0.012, DARK_GOLD, 4)
    capsule(m, [0, 1.44, -0.17], [0, 1.44, -0.2], 0.09, 0.09, GOLD * 1.3, 14)
    # Head with long hair, ear discs, headband and feathers.
    dark([[0, 1.62, 0], [0, 1.76, -0.01]], [0.075, 0.065])
    capsule(m, [0, 1.83, -0.03], [0, 1.92, -0.02], 0.095, 0.105, GOLD, 12)
    capsule(m, [0, 1.85, -0.12], [0, 1.88, -0.13], 0.02, 0.012, GOLD, 5)
    dark([[0, 1.94, 0.05], [0, 1.75, 0.1], [0, 1.6, 0.12]], [0.11, 0.1, 0.05])
    for s in (-1, 1):
        dark([[0.09 * s, 1.92, 0.02], [0.115 * s, 1.74, 0.0], [0.1 * s, 1.62, -0.03]], [0.05, 0.045, 0.02], 6)
        capsule(m, [0.1 * s, 1.83, -0.04], [0.125 * s, 1.83, -0.04], 0.035, 0.035, GOLD, 8)
    m.turned("metal", 0, -0.01, [(0.112, 1.93), (0.122, 1.94), (0.122, 2.0), (0.105, 2.01)], 14)
    for q in np.linspace(-1.35, 1.35, 5):
        root = np.array([0.11 * np.sin(q), 2.0, -0.01 - 0.1 * np.cos(q)])
        dark([root, root + [0.05 * np.sin(q), 0.17 + 0.04 * np.cos(q * 2), -0.03 * np.cos(q)]], [0.022, 0.006], 5)
    # Arms, and the staff with its axe blade and three prongs.
    dark([[0.22, 1.55, 0], [0.36, 1.68, -0.03], [0.4, 1.98, -0.05], [0.41, 2.1, -0.06]], [0.08, 0.065, 0.045, 0.045])
    for q in (-0.03, 0.0, 0.03):
        dark([[0.41 + q, 2.12, -0.06], [0.42 + q * 1.6, 2.26, -0.08]], [0.016, 0.01], 5)
    dark([[-0.22, 1.54, 0], [-0.34, 1.26, 0.0], [-0.55, 1.2, -0.12]], [0.08, 0.06, 0.045])
    staff = lambda u: np.array([-0.5 - 0.09 * u / 1.2, u, -0.14])
    dark([staff(0.0), staff(1.0), staff(2.0)], [0.045, 0.035, 0.022])
    for u in np.arange(0.1, 1.0, 0.07):  # feathers along the shaft
        capsule(m, staff(u), staff(u) + [-0.07, 0.03, 0], 0.025, 0.008, DARK_GOLD, 4)
    capsule(m, staff(1.38), staff(1.52), 0.055, 0.05, GOLD, 8)
    tip = staff(1.98)
    m.slab("metal", Polygon([(tip[0] - 0.24, tip[1] - 0.12), (tip[0] + 0.02, tip[1] - 0.05), (tip[0] + 0.2, tip[1] - 0.07), (tip[0] + 0.2, tip[1] - 0.01), (tip[0] + 0.02, tip[1] + 0.03), (tip[0] - 0.24, tip[1] + 0.05)]), -0.155, -0.125)
    for q in (-0.09, 0.0, 0.09):
        dark([tip, tip + [q * 0.8, 0.12, 0], tip + [q, 0.26, 0]], [0.02, 0.02, 0.005], 5)
    # Cloak: a long sheet hanging from the shoulders and blown to one side.
    s, u = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(0, 1, 9), indexing="ij")
    wide = 0.24 + 0.2 * u
    v = np.stack([s * wide + 0.3 * u**1.4 + 0.02 * np.sin(s * 9), 1.62 - 1.6 * u, 0.12 + 0.05 * np.cos(s * 1.5) + 0.28 * u + 0.035 * np.sin(s * 11) * (0.3 + u)], 2)
    n = np.cross(np.gradient(v, axis=0), np.gradient(v, axis=1))
    n = n / np.linalg.norm(n, axis=2, keepdims=True)
    n = n * np.sign(n[..., [2]] + 1e-9)
    i = (np.arange(14)[:, None] * 9 + np.arange(8)).ravel()
    faces = np.concatenate([np.c_[i, i + 1, i + 10], np.c_[i, i + 10, i + 9]])
    for side in (1, -1):
        m.add("metal", (v + n * 0.012 * side).reshape(-1, 3), (n * side).reshape(-1, 3), v.reshape(-1, 3)[:, :2], faces, DARK_GOLD)
    m.tint = {}


def boulder(m, seed):
    """Rough standing stone."""
    random = np.random.default_rng(seed)
    ball = trimesh.creation.icosphere(subdivisions=2)
    v = np.sign(ball.vertices) * np.abs(ball.vertices) ** 0.55
    v = v * [0.62, 0.62, 0.42] * (1 + random.normal(0, 0.035, (len(v), 1))) + [0, 0.45, 0]
    shape = trimesh.Trimesh(v, ball.faces, process=False)
    flat = v[ball.faces].reshape(-1, 3)
    m.add("smooth", flat, np.repeat(shape.face_normals, 3, 0), flat[:, [0, 1]] * 2, np.arange(len(flat)).reshape(-1, 3))


def litter_bin(m):
    m.tint = {"metal": linear(30, 52, 44) / linear(235, 235, 235)}
    for s in (-0.27, 0.27):
        m.box("metal", s - 0.025, s + 0.025, 0, 0.95, -0.025, 0.025)
    m.turned("metal", 0, 0, [(0.17, 0.25), (0.21, 0.27), (0.24, 0.85), (0.26, 0.87), (0.24, 0.9), (0.2, 0.86)], 14)


def bench(m, slats=(36, 86, 72), iron=(26, 58, 50)):
    m.tint = {"wood": linear(*slats) / linear(170, 165, 160), "metal": linear(*iron) / linear(235, 235, 235)}
    for k in range(5):
        m.box("wood", -0.95, 0.95, 0.44, 0.47, -0.22 + k * 0.095, -0.145 + k * 0.095)
    for k in range(5):
        m.box("wood", -0.95, 0.95, 0.54 + k * 0.09, 0.61 + k * 0.09, 0.27 + k * 0.028, 0.295 + k * 0.028)
    for t in (-0.82, 0, 0.82):
        tube(m, [[t, 0, -0.24], [t, 0.2, -0.16], [t, 0.42, -0.24], [t, 0.42, 0.22], [t, 0.7, 0.32], [t, 1.0, 0.42]], [0.022] * 6, None, 6)
        tube(m, [[t, 0, 0.32], [t, 0.2, 0.2], [t, 0.42, 0.22]], [0.022] * 3, None, 6)
        if t:
            tube(m, [[t, 0.42, -0.24], [t, 0.66, -0.26], [t, 0.68, 0.0], [t, 0.66, 0.3]], [0.02] * 4, None, 6)


def lamp(m, arms=0, middle=True):
    m.tint = {"metal": linear(38, 74, 74) / linear(235, 235, 235)}
    top = 4.45  # 5.2 m to the tip, measured against people in a photograph
    m.turned("metal", 0, 0, [(0.26, 0), (0.26, 0.12), (0.2, 0.2), (0.17, 0.7), (0.2, 0.78), (0.12, 0.95), (0.085, 1.1), (0.075, 2.2), (0.1, 2.25), (0.07, 2.32), (0.05, top - 0.2), (0.09, top - 0.12), (0.05, top)], 12)
    spots = [(0, 0, top)] * middle + [(0.62 * np.cos(a), 0.62 * np.sin(a), top - 0.35) for a in np.arange(arms) * 2 * np.pi / max(arms, 1)]
    for t, d, u in spots:
        if t or d:
            tube(m, [[0, u - 0.35, 0], [t * 0.6, u - 0.45, d * 0.6], [t, u, d]], [0.025] * 3, None, 6)
        m.turned("metal", t, d, [(0.04, u), (0.11, u + 0.05), (0.11, u + 0.08)], 8)
        m.turned("lamp", t, d, [(0.1, u + 0.08), (0.17, u + 0.42)], 6)
        m.turned("metal", t, d, [(0.2, u + 0.42), (0.19, u + 0.46), (0.08, u + 0.6), (0.03, u + 0.64), (0.03, u + 0.72)], 6)
        for a in np.arange(6) * np.pi / 3:
            capsule(m, [t + 0.1 * np.cos(a), u + 0.08, d + 0.1 * np.sin(a)], [t + 0.175 * np.cos(a), u + 0.43, d + 0.175 * np.sin(a)], 0.009, 0.009, None, 4)


def cards(m, centres, sizes, core, random, colour, flat=0.0, material="leaves"):
    """Leaf clumps facing all ways, lit as if they were one round crown around core."""
    for c, s in zip(centres, sizes):
        a = random.normal(size=3)
        a /= np.linalg.norm(a)
        b = np.cross(a, random.normal(size=3))
        b /= np.linalg.norm(b)
        if not flat:  # turned mostly outwards: seen edge-on, a clump is only a streak
            face = (c - core) / (np.linalg.norm(c - core) + 1e-6) + random.normal(0, 0.45, 3)
            face /= np.linalg.norm(face)
            a = np.cross(face, a)
            a /= np.linalg.norm(a)
            b = np.cross(face, a)
        if flat:
            a, b = np.array([a[0], 0, a[2]]) / np.hypot(a[0], a[2]), np.array([0, 1, 0]) * flat
        out = (c - core) / (np.linalg.norm(c - core) + 1e-6) + [0, 0.35, 0]
        out /= np.linalg.norm(out)
        shade = np.clip(0.55 + 0.5 * np.linalg.norm(c - core) / (np.abs(centres - core).max() + 1e-6), 0.5, 1.0) * random.uniform(0.85, 1.05)
        m.add(material, [c - a * s - b * s, c + a * s - b * s, c + a * s + b * s, c - a * s + b * s], np.tile(out, (4, 1)), [[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]], np.clip(np.array(colour) * shade, 0, 1))


def limb(m, points, radii, sides=7):
    """Bark-covered trunk or branch along a line of points."""
    p, r = np.array(points, float), np.array(radii, float)
    ahead = np.gradient(p, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    u = np.cross(ahead, [0.3, 0.1, 1.0])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w, angle = np.cross(ahead, u), np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(angle)[None, :, None] * u[:, None] + np.sin(angle)[None, :, None] * w[:, None]
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    uv = np.stack(np.broadcast_arrays(angle[None] / (2 * np.pi) * 0.8, run[:, None]), 2)
    i = (np.arange(len(p) - 1)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    m.add("bark", (p[:, None] + n * r[:, None, None]).reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate([np.c_[i, i + 1, i + sides + 2], np.c_[i, i + sides + 2, i + sides + 1]]))


def crown(m, lobes, count, random, colour, size=(0.24, 0.42), low=-0.75):
    """Foliage as a few overlapping rounded masses [(centre, radii)]: dark and closed inside, small leaf clumps outside."""
    centre, radii = (np.array(q, float) for q in zip(*lobes))
    middle, bottom, top = centre.mean(0), (centre - radii)[:, 1].min(), (centre + radii)[:, 1].max()
    light = lambda p, d: (0.46 + 0.22 * (p[:, 1] - bottom) / (top - bottom)) * (0.86 + 0.14 * d[:, 1])
    ball = trimesh.creation.icosphere(subdivisions=1)
    for c, r in lobes:
        v = ball.vertices * (1 + random.normal(0, 0.05, (len(ball.vertices), 1)))
        corner, p = ball.vertices[ball.faces].reshape(-1, 3), (v * r * 0.86 + c)[ball.faces].reshape(-1, 3)
        turn = np.repeat(random.uniform(0, 2 * np.pi, len(ball.faces)), 3) + np.tile(np.arange(3) * 2 * np.pi / 3, len(ball.faces))
        m.add("leaves", p, corner, 0.5 + 0.3 * np.column_stack([np.cos(turn), np.sin(turn)]), np.arange(len(p)).reshape(-1, 3), np.array(colour) * 0.8 * light(p, corner)[:, None])
    share = np.prod(radii, axis=1) ** (2 / 3)
    which = random.choice(len(lobes), count * 6, p=share / share.sum())
    d = random.normal(size=(count * 6, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = centre[which] + d * radii[which] * (0.84 + (0.26 - 0.12 * d[:, 1:].clip(0)[:, :1]) * random.random((len(d), 1)) ** 1.6)  # a few twigs stand out
    inside = np.linalg.norm((p[:, None] - centre) / radii, axis=2)
    inside[np.arange(len(p)), which] = 9
    keep = np.flatnonzero((inside.min(1) > 0.92) & (d[:, 1] > low))[:count]
    p, d = p[keep], d[keep]
    face = d * [1, 0.45, 1] + random.normal(0, 0.4, d.shape)  # turned outwards, those on top halfway to the side: seen edge-on, a clump is only a streak
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    a = np.cross(face, random.normal(size=d.shape))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b, s = np.cross(face, a), random.uniform(*size, (len(p), 1))
    a, b = a * s, b * s * 0.85
    out = p - middle
    out = d + 0.6 * out / np.linalg.norm(out, axis=1, keepdims=True) + [0, 0.08, 0]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    shade = np.array(colour) * (light(p, d) * random.uniform(0.8, 1.1, len(p)))[:, None]
    k = np.arange(len(p))[:, None] * 4
    m.add("leaves", np.stack([p - a - b, p + a - b, p + a + b, p - a + b], 1).reshape(-1, 3), np.repeat(out, 4, 0), np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (len(p), 1)), np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]), np.repeat(shade, 4, 0).clip(0, 1))


def tree(m, seed, tall=4.6, wide=2.7):
    """The low, dense, many-stemmed trees of the plaza."""
    random = np.random.default_rng(seed)
    m.tint = {}
    for k in range(4):
        a = k * np.pi / 2 + random.uniform(-0.4, 0.4)
        out = np.array([np.cos(a), 0, np.sin(a)])
        limb(m, [out * 0.06 - [0, 0.1, 0], out * wide * 0.09 + [0, tall * 0.17, 0], out * wide * 0.2 + [0, tall * 0.36, 0] + random.normal(0, 0.06, 3), out * wide * 0.42 + [0, tall * 0.62, 0]], [0.14, 0.115, 0.09, 0.05])
    lobes = [([0, tall * 0.7, 0], [wide * 0.66, tall * 0.3, wide * 0.66])]
    for k in range(5):
        a, r = k * 2 * np.pi / 5 + random.uniform(-0.3, 0.3), wide * random.uniform(0.36, 0.44)
        lobes.append(([wide * 0.5 * np.cos(a), tall * random.uniform(0.53, 0.68), wide * 0.5 * np.sin(a)], [r * 1.2, tall * random.uniform(0.17, 0.22), r * 1.2]))
    crown(m, lobes, 660, random, (0.6, 0.66, 0.54))


def round_tree(m, seed, tall=5.4, wide=2.5):
    """One short trunk that forks under a round, clipped crown, as in the Plazoleta Nazarenas."""
    random = np.random.default_rng(seed)
    m.tint = {}
    fork = np.array([0.12, tall * 0.27, -0.08])
    limb(m, [[0, -0.15, 0], [0.02, 0.15, 0], [0.1, tall * 0.15, -0.02], fork + [0, 0.1, 0]], [0.27, 0.2, 0.165, 0.15], 9)
    lobes = [([0, tall * 0.74, 0], [wide * 0.66, tall * 0.26, wide * 0.66])]
    for k in range(4):
        a, r = k * np.pi / 2 + random.uniform(-0.4, 0.4), wide * random.uniform(0.42, 0.52)
        tip = np.array([wide * 0.48 * np.cos(a), tall * random.uniform(0.6, 0.72), wide * 0.48 * np.sin(a)])
        limb(m, [fork, fork + (tip - fork) * [0.55, 0.4, 0.55] + random.normal(0, 0.05, 3), tip], [0.12, 0.09, 0.05])
        lobes.append((tip, [r, tall * random.uniform(0.16, 0.2), r]))
    crown(m, lobes, 640, random, (0.62, 0.66, 0.46))


def tall_tree(m, seed, tall=8.2, wide=2.9):
    """The old native trees of the small squares: a leaning trunk and dark tufts of leaves at several heights."""
    random = np.random.default_rng(seed)
    m.tint = {}
    lean = np.array([0.75, 0, 0.3])
    fork = lean * 0.75 + [0, tall * 0.3, 0]
    limb(m, [[0, -0.2, 0], [0.04, 0.2, 0], lean * 0.3 + [0, tall * 0.12, 0.08], lean * 0.45 + [0, tall * 0.21, -0.04], fork + [0, 0.12, 0]], [0.42, 0.3, 0.23, 0.2, 0.17], 9)
    lobes = []
    for k, (up, away, size) in enumerate(((0.9, 0.12, 0.5), (0.76, 0.56, 0.5), (0.7, 0.6, 0.55), (0.6, 0.66, 0.44), (0.55, 0.62, 0.42))):
        a = k * 2.35 + random.uniform(-0.25, 0.25)
        tip = fork * [1, 0, 1] + [wide * away * np.cos(a), tall * (up - 0.06), wide * away * np.sin(a)]
        limb(m, [fork, fork + (tip - fork) * [0.65, 0.35, 0.65] + random.normal(0, 0.1, 3), fork + (tip - fork) * [0.85, 0.7, 0.85], tip], [0.13, 0.1, 0.07, 0.035])
        r = wide * size
        lobes.append((tip, [r, r * random.uniform(0.72, 0.9), r]))
    lobes.append((fork * [1, 0, 1] + [0, tall * 0.7, 0], [wide * 0.5, tall * 0.13, wide * 0.5]))
    crown(m, lobes, 620, random, (0.52, 0.55, 0.44), (0.24, 0.44))


def cypress(m, seed=1):
    random = np.random.default_rng(seed)
    m.tint = {}
    limb(m, [[0, -0.1, 0], [0, 0.6, 0]], [0.12, 0.1], 6)
    crown(m, [([0, 1.9, 0], [0.72, 1.75, 0.72]), ([0, 3.1, 0], [0.42, 1.5, 0.42])], 150, random, (0.5, 0.64, 0.5), (0.16, 0.28), -0.95)


PALETTES = {  # screen colours and shares
    "shrubs": [((70, 84, 48), 0.45), ((92, 108, 60), 0.35), ((112, 66, 74), 0.2)],
    "red": [((190, 40, 48), 0.35), ((226, 150, 190), 0.25), ((240, 232, 232), 0.1), ((98, 124, 56), 0.3)],
    "hedge": [((86, 112, 50), 0.7), ((112, 134, 66), 0.3)],
    "edge": [((112, 122, 102), 0.65), ((94, 108, 82), 0.35)],
    "young": [((84, 108, 54), 0.75), ((112, 128, 66), 0.25)],
    "yellow": [((226, 192, 44), 0.55), ((214, 164, 34), 0.17), ((98, 122, 48), 0.28)],
    "purple": [((150, 104, 122), 1.0)],
}


def planted(m, points, height, palette, random, size=0.22):
    """Small tufts of plants standing on the ground."""
    tints, shares = zip(*PALETTES[palette])
    for (x, n), u in zip(points, height(points[:, 0], points[:, 1])):
        s = size * random.uniform(0.8, 1.2)
        c = np.array([x, u + s * 0.7, n])
        colour = linear(*tints[random.choice(len(tints), p=shares)]) / linear(205, 205, 205)
        # Every other tuft lies flatter, so the beds also look full from above.
        cards(m, c[None], [s], c - [0, 0.5, 0], random, colour, flat=random.choice([0.75, 0.0]), material="petals")


def scatter(shape, density, random):
    x0, n0, x1, n1 = shape.bounds
    p = random.uniform((x0, n0), (x1, n1), (int((x1 - x0) * (n1 - n0) * density), 2))
    return p[shapely.contains_xy(shape, p[:, 0], p[:, 1])]


def flax(m, x, n, height, random, tall=1.9):
    """Clump of long pointed leaves in the middle of the round beds."""
    u = float(height(np.array([x]), np.array([n]))[0])
    for _ in range(46):
        a, lean, h = random.uniform(0, 2 * np.pi), random.uniform(0.05, 0.4), tall * random.uniform(0.65, 1)
        out, side = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)]) * 0.035
        foot, bend, tip = np.array([x, u, n]) + out * 0.08, np.array([x, u + h * 0.6, n]) + out * lean * 0.4, np.array([x, u + h, n]) + out * lean
        colour = linear(92, 116, 52) * random.uniform(0.7, 1.2)
        for sign in (1, -1):
            m.add("metal", [foot - side, foot + side, bend + side, bend - side, tip], np.tile(out * sign + [0, 0.6, 0], (5, 1)), np.zeros((5, 2)), [[0, 1, 2], [0, 2, 3], [3, 2, 4]], colour)


def hedge(m, bed, height, random):
    """Low silver-grey hedge, two plants deep, around a bed."""
    for inset in (0.1, 0.3):
        ring = bed.buffer(-inset)
        for part in getattr(ring, "geoms", [ring]):
            line = part.exterior
            spots = np.array([line.interpolate(s).coords[0] for s in np.arange(0, line.length, 0.17)]).reshape(-1, 2)
            planted(m, spots + random.normal(0, 0.03, spots.shape), height, "edge", random, 0.17)


def clumps(m, lawn, beds, height):
    """The small round cushions of silver plants dotted along the lawns' edges."""
    random = np.random.default_rng(17)
    taken = shapely.union_all([*(b.buffer(0.8) for b in beds.values()), Point(PARTERRE[:2]).buffer(PARTERRE[2] + 0.8)])
    line = lawn.buffer(-1.7)
    for part in getattr(line, "geoms", [line]):
        for s in np.arange(2, part.exterior.length - 2, 5.2):
            c = part.exterior.interpolate(s)
            if not taken.contains(c):
                planted(m, scatter(c.buffer(0.5), 60, random), height, "edge", random, 0.15)


def flowers(m, beds, height, seed=9):
    """beds = {OSM id: shape}. Planting follows a photograph taken from the west corner."""
    random = np.random.default_rng(seed)
    red, green = QUARTERED
    for key, bed in beds.items():
        if key in green or key in red:  # patterned beds: young plants in rows inside silver hedges
            x0, n0, x1, n1 = bed.bounds
            x, n = (g.ravel() for g in np.meshgrid(np.arange(x0, x1, 0.42), np.arange(n0, n1, 0.36)))
            rows = np.column_stack([x, n]) + random.normal(0, 0.03, (len(x), 2))
            inside = bed.buffer(-0.5)
            planted(m, rows[shapely.contains_xy(inside, x, n)], height, "red" if key in red else "young", random, 0.13)
        else:
            planted(m, scatter(bed.buffer(-0.45), 11, random), height, "shrubs" if key in ROUND else "red", random)
        hedge(m, bed, height, random)
        if key in ROUND:
            flax(m, bed.centroid.x, bed.centroid.y, height, random)
    # Swirling pattern of yellow flowers around islands of grass and purple.
    x, n, r = PARTERRE
    p = scatter(Point(x, n).buffer(r - 0.4), 16, random)
    q = (p - [x, n]) / r
    away, angle = np.hypot(*q.T), np.arctan2(q[:, 1], q[:, 0])
    wave = np.sin(angle * 5 + away * 7) * 0.5 + np.sin(away * 15 - angle * 2) * 0.6
    purple = (np.hypot(away - 0.5, np.sin(angle * 2.5) * 0.5) < 0.13) | (away < 0.12)
    planted(m, p[(wave > -0.35) & ~purple], height, "yellow", random, 0.2)
    planted(m, p[(wave <= -0.35) & (wave > -0.55) & ~purple], height, "hedge", random, 0.15)
    planted(m, p[purple], height, "purple", random, 0.18)
    hedge(m, Point(x, n).buffer(r), height, random)


def flag(m, bands, tall=18.5):
    m.tint = {"metal": linear(225, 225, 225) / linear(235, 235, 235)}
    m.turned("metal", 0, 0, [(0.35, 0), (0.35, 0.5), (0.08, 0.52), (0.05, tall), (0.09, tall + 0.05), (0.02, tall + 0.2)], 10)
    m.tint = {}
    long, high, steps = 3.0, 2.0, 14
    vertical = len(bands) == 3
    for k, colour in enumerate(bands):
        n = steps if not vertical else steps // 3 + 1
        s = np.linspace(k / 3, (k + 1) / 3, n) if vertical else np.linspace(0, 1, n)
        u0, u1 = (0, 1) if vertical else (1 - (k + 1) / len(bands), 1 - k / len(bands))
        t, d = 0.06 + s * long * 0.92, 0.22 * np.sin(s * 9) * s
        sag = -0.35 * s**2
        v = np.concatenate([np.c_[t, tall - 0.2 - high + u * high + sag, d] for u in (u0, u1)])
        slope = np.gradient(d, t)
        normal = np.c_[-slope, np.zeros(n), np.ones(n)] / np.sqrt(1 + slope**2)[:, None]
        i = np.arange(n - 1)
        f = np.concatenate([np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]])
        for side in (1, -1):
            m.add("metal", v + [0, 0, 0.004 * side], np.tile(normal * side, (2, 1)), v[:, :2], f, linear(*colour))


def skin(m, material, rows, axis, colour, scale=1.0):
    """A closed surface through rings of points (rows, sides + 1, 3) around the points of axis, with rounded shading."""
    ahead, around = np.gradient(rows, axis=0), np.zeros_like(rows)
    around[:, 1:-1] = rows[:, 2:] - rows[:, :-2]
    around[:, 0] = around[:, -1] = rows[:, 1] - rows[:, -2]
    n = np.cross(around, ahead)
    n *= np.sign((n * (rows - axis[:, None])).sum((1, 2)))[:, None, None]
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
    sides = rows.shape[1] - 1
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=2).mean(1))])
    size = np.linalg.norm(rows - axis[:, None], axis=2).mean(1).max() * 2 * np.pi
    uv = np.stack(np.broadcast_arrays(np.linspace(0, size, sides + 1)[None], run[:, None]), 2) * scale
    i = (np.arange(len(rows) - 1)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    m.add(material, rows.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate([np.c_[i, i + 1, i + sides + 2], np.c_[i, i + sides + 2, i + sides + 1]]), colour)


def sweep(m, points, radii, colour, sides=8, material="metal"):
    """One smooth limb through the points, thicker and thinner on the way, with round ends."""
    p, r = np.array(points, float), np.array(radii, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if len(p) > 2:
        t = np.unique(np.concatenate([np.linspace(a, b, 3) for a, b in zip(s, s[1:])]))
        p, r = PchipInterpolator(s, p)(t), PchipInterpolator(s, r)(t)
    ahead = np.gradient(p, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    bend = np.array([np.pi / 2 - 0.08, 1.0, 0.5])
    p = np.concatenate([p[0] - np.outer(np.sin(bend) * r[0], ahead[0]), p, p[-1] + np.outer(np.sin(bend[::-1]) * r[-1], ahead[-1])])
    r = np.concatenate([np.cos(bend) * r[0], r, np.cos(bend[::-1]) * r[-1]])
    ahead = np.concatenate([np.tile(ahead[0], (3, 1)), ahead, np.tile(ahead[-1], (3, 1))])
    u = np.cross(ahead[0], [0, 1, 0] if abs(ahead[0][1]) < 0.9 else [1, 0, 0])
    angle, rows = np.linspace(0, 2 * np.pi, sides + 1), []
    for c, q, a in zip(p, r, ahead):  # the frame is carried along, so that the skin does not twist
        u = u - a * (u @ a)
        u /= np.linalg.norm(u)
        rows.append(c + q * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * np.cross(a, u)))
    skin(m, material, np.array(rows), p, colour)


def loft(m, rings, colour, sides=14, material="metal", at=lambda t, h, d: (t, h, d)):
    """A body built of level ovals [(height, half width, half depth, shift in depth)]."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    rows = np.array([[at(w * np.cos(q), h, d * np.sin(q) + shift) for q in a] for h, w, d, shift in rings])
    skin(m, material, rows, rows[:, :-1].mean(1), colour)


def figure(m, limbs, colour, sides=8, material="metal"):
    """Rounded limbs: [(points, radii)]."""
    for points, radii in limbs:
        sweep(m, points, radii, colour, sides, material)


def pumas(m):
    """The island in the long pool: pale gravel in a blue rim, a standing puma, a lying one and three cubs. t runs along the pool."""
    m.tint = {"smooth": linear(214, 186, 140) / linear(130, 118, 105), "plaster": linear(28, 128, 172) / linear(226, 220, 206)}
    long, wide = 1.42, 0.98
    m.box("plaster", -long, long, -0.4, 0.1, -wide, wide, "bu")
    m.box("smooth", -long, long, 0.1, 0.17, -wide, wide, "bu")
    for t0, t1, d0, d1 in ((-long, long, -wide, 0.07 - wide), (-long, long, wide - 0.07, wide), (-long, 0.07 - long, -wide, wide), (long - 0.07, long, -wide, wide)):
        m.quad("smooth", [[t0, 0.17, d0], [t1, 0.17, d0], [t1, 0.17, d1], [t0, 0.17, d1]], [0, 1, 0], [[t0, d0], [t1, d0], [t1, d1], [t0, d1]])
    m.quad("plaster", [[-long, 0.14, -wide], [long, 0.14, -wide], [long, 0.14, wide], [-long, 0.14, wide]], [0, 1, 0], np.array([[-long, -wide], [long, -wide], [long, wide], [-long, wide]]), linear(206, 184, 146) / linear(226, 220, 206))
    for t, d in ((-1.0, -0.62), (1.1, 0.7)):  # spotlights
        m.box("plaster", t - 0.07, t + 0.07, 0.14, 0.38, d - 0.06, d + 0.06, "b")
    stone, floor = linear(74, 64, 57) / linear(226, 220, 206), 0.14
    body = lambda limbs, sides=8: figure(m, limbs, stone, sides, "plaster")

    def place(t, d, heading, size):
        """Coordinates of one animal: x towards its head, u up, side to its left."""
        c, s = np.cos(heading), np.sin(heading)
        return lambda x, u, side=0.0: [t + size * (x * c - side * s), floor + size * u, d + size * (x * s + side * c)]

    def head(at, x, u, turn=0.0, down=0.0, side=0.0, size=1.0):
        """Broad skull, short blunt muzzle, small round ears."""
        q = lambda a, h, b=0.0: at(x + size * (a * np.cos(turn) - b * np.sin(turn)), u + size * (h - down * a), side + size * (a * np.sin(turn) + b * np.cos(turn)))
        body([([q(-0.1, 0.0), q(0.0, 0.02), q(0.11, 0.0)], [0.14, 0.185, 0.155]), ([q(0.12, -0.055), q(0.225, -0.07)], [0.115, 0.095])], 10)
        figure(m, [([q(0.305, -0.025, -0.025), q(0.305, -0.025, 0.025)], [0.032, 0.032]), *(([q(0.2, 0.045, 0.075 * b), q(0.185, 0.05, 0.105 * b)], [0.026, 0.026]) for b in (-1, 1))], stone * 0.25, 6, "plaster")  # nose and eyes
        for b in (-1, 1):
            body([([q(-0.03, 0.12, 0.115 * b), q(-0.035, 0.185, 0.135 * b)], [0.055, 0.045]), ([q(0.02, -0.07, 0.09 * b), q(0.09, -0.07, 0.08 * b)], [0.09, 0.085])], 5)

    def legs(at, spots, top=0.42, thick=0.085):
        for x, side, lean in spots:
            body([([at(x - lean, top, side), at(x, top * 0.45, side), at(x, 0.08, side), at(x + 0.1, 0.05, side)], [thick * 1.3, thick, thick * 0.85, thick * 0.8])], 6)

    at = place(-0.62, 0.32, np.pi + 0.35, 1.05)  # standing, looking over its shoulder
    body([([at(-0.5, 0.58), at(-0.2, 0.62), at(0.12, 0.7), at(0.26, 0.86), at(0.3, 1.02)], [0.235, 0.235, 0.275, 0.22, 0.17]), ([at(-0.68, 0.55), at(-0.77, 0.28), at(-0.68, 0.06)], [0.05, 0.045, 0.035])], 10)
    head(at, 0.32, 1.13, 1.1, 0.1)
    legs(at, ((0.18, -0.14, 0.02), (0.24, 0.14, 0.02), (-0.52, -0.15, -0.03), (-0.46, 0.15, -0.05)), 0.55, 0.105)
    at = place(0.72, -0.3, np.pi + 0.5, 1.0)  # lying, one paw stretched out
    body([([at(-0.46, 0.2), at(-0.12, 0.24), at(0.18, 0.3), at(0.3, 0.42)], [0.22, 0.235, 0.24, 0.17]), ([at(0.16, 0.18, 0.14), at(0.44, 0.08, 0.17), at(0.66, 0.06, 0.13)], [0.12, 0.08, 0.07]), ([at(0.18, 0.18, -0.14), at(0.46, 0.07, -0.17)], [0.11, 0.075]), ([at(-0.42, 0.2, 0.17), at(-0.22, 0.12, 0.25), at(-0.02, 0.07, 0.27)], [0.17, 0.11, 0.065])], 9)
    head(at, 0.36, 0.5, 0.15)
    at = place(-1.0, -0.42, np.pi - 0.15, 0.95)  # a cub bending down to drink
    body([([at(-0.32, 0.3), at(-0.08, 0.36), at(0.16, 0.3), at(0.3, 0.22)], [0.175, 0.19, 0.17, 0.13])], 10)
    head(at, 0.38, 0.14, 0.0, 0.5, 0.0, 0.8)
    legs(at, ((-0.32, -0.1, 0.0), (-0.32, 0.1, 0.0), (0.12, -0.11, 0.0), (0.12, 0.11, 0.0)), 0.26, 0.07)
    at = place(-0.1, -0.2, -0.2, 0.8)  # a cub reaching up to the lying one
    body([([at(-0.34, 0.25), at(0.0, 0.27), at(0.2, 0.31), at(0.32, 0.4)], [0.165, 0.18, 0.165, 0.125])], 10)
    head(at, 0.38, 0.46, 0.0, -0.3, 0.0, 0.85)
    legs(at, ((-0.32, -0.1, 0.0), (-0.32, 0.1, 0.0), (0.16, -0.1, 0.0), (0.16, 0.1, 0.0)), 0.22, 0.07)
    at = place(0.3, 0.55, -2.2, 0.85)  # a sitting cub
    body([([at(-0.16, 0.15), at(-0.04, 0.34), at(0.08, 0.54)], [0.2, 0.185, 0.13]), ([at(0.06, 0.38, -0.08), at(0.16, 0.2, -0.08), at(0.19, 0.05, -0.08)], [0.085, 0.065, 0.055]), ([at(0.06, 0.38, 0.08), at(0.16, 0.2, 0.08), at(0.19, 0.05, 0.08)], [0.085, 0.065, 0.055])], 9)
    head(at, 0.12, 0.66, 0.0, 0.0, 0.0, 0.85)
    m.tint = {}


RAIL = 1.2  # length of one piece of railing


def railing(m):
    """Iron railing: thin uprights with a row of rings between the two upper bars."""
    m.tint = {"metal": linear(34, 36, 42) / linear(235, 235, 235)}
    for u in (0.1, 0.5, 0.66):
        m.box("metal", 0, RAIL, u, u + 0.016, -0.012, 0.012, "lr")
    a = np.linspace(0, 2 * np.pi, 9)
    for k in range(9):
        t = k * RAIL / 8
        m.box("metal", t - 0.008, t + 0.008, 0, 0.8 if k % 2 else 0.74, -0.008, 0.008, "bu")
        for p, q in zip(a, a[1:]) if k < 8 else ():  # rings
            ring = [[t + RAIL / 16 + r * np.cos(w), 0.588 + r * np.sin(w), 0] for r, w in ((0.056, p), (0.056, q), (0.07, q), (0.07, p))]
            for side in (-1, 1):
                m.quad("metal", ring, [0, 0, side], np.zeros((4, 2)))


def plume(m):
    """The single tall jet of the Plaza Regocijo with five small ones around it."""
    random = np.random.default_rng(6)
    white = np.array([1.0, 1.0, 1.0])

    def column(x, d, tall, wide, planes):
        s = np.linspace(0, 1, 9)
        r = wide * np.array([0.94, 1.0, 0.94, 0.84, 0.71, 0.56, 0.4, 0.23, 0.04])
        for a in np.arange(planes) * np.pi / planes:
            side = np.array([np.cos(a), 0, np.sin(a)])
            middle = np.column_stack([np.full(9, x), s * tall, np.full(9, d)])
            v = np.stack([middle - side * r[:, None], middle + side * r[:, None]], 1).reshape(-1, 3)
            k = np.arange(8)[:, None] * 2
            m.add("jet", v, np.tile([0, 1, 0], (18, 1)), np.stack([np.c_[s * 0, s * tall * 0.4], np.c_[s * 0 + 1, s * tall * 0.4]], 1).reshape(-1, 2), np.concatenate([k + [0, 1, 3], k + [0, 3, 2]]), white)
        return s * tall, r

    u, r = column(0, 0, 5.2, 1.3, 9)
    column(0, 0, 5.05, 0.95, 8)
    column(0, 0, 4.8, 0.6, 7)
    m.turned("lamp", 0, 0, [(q * 0.3 + 0.04 * (-1) ** k * (q > 0.2), h) for k, (h, q) in enumerate(zip(np.linspace(0, 4.7, 17), np.interp(np.linspace(0, 4.7, 17), u, r)))], 9)  # too thick with foam to see through
    m.parts["lamp"]["c"][-1] = np.tile([0.86, 0.94, 1.0], (len(m.parts["lamp"]["v"][-1]), 1))
    for k in range(240):  # drops torn from the jet
        h, a = 4.95 * random.uniform(0.02, 1.0) ** 0.9, random.uniform(0, 2 * np.pi)
        away = np.interp(h, u, r) * random.uniform(0.45, 1.0) + 0.03
        cards(m, np.array([[away * np.cos(a), h, away * np.sin(a)]]), [random.uniform(0.015, 0.045)], np.array([0, h - 0.6, 0]), random, white, material="petals")
    for a in np.linspace(0, 2 * np.pi, 27)[:-1]:  # foam where it falls back
        r, q = random.uniform(0.9, 1.45), random.uniform(0.1, 0.2)
        c, e, f = np.array([r * np.cos(a), 0.015, r * np.sin(a)]), np.array([q, 0, 0]), np.array([0, 0, q])
        m.quad("jet", [c - e - f, c + e - f, c + e + f, c - e + f], [0, 1, 0], [[0.3, 0], [0.7, 0], [0.7, 0.4], [0.3, 0.4]], white)
    for k in range(5):
        a = k * 2 * np.pi / 5 + 0.3
        column(2.1 * np.cos(a), 2.1 * np.sin(a), 0.8, 0.14, 4)
        column(2.1 * np.cos(a), 2.1 * np.sin(a), 0.75, 0.07, 3)


def bust(m, u, size, officer=True):
    """Bronze head and shoulders, looking towards -d: an officer with cap and epaulettes, or a man in a hat."""
    dark = linear(74, 60, 50) / linear(235, 235, 235)
    at = lambda t, h, d=0.0: [t * size, u + h * size, d * size]
    loft(m, [(0, 0.3, 0.2, 0), (0.08, 0.31, 0.21, 0), (0.2, 0.38, 0.24, 0), (0.3, 0.45, 0.24, 0), (0.38, 0.47, 0.2, 0.01), (0.45, 0.38, 0.17, 0.02), (0.5, 0.2, 0.13, 0.02), (0.54, 0.125, 0.12, 0.01), (0.6, 0.12, 0.12, 0), (0.63, 0.125, 0.14, -0.02), (0.68, 0.14, 0.17, -0.02), (0.76, 0.155, 0.185, -0.01), (0.86, 0.16, 0.19, 0), (0.94, 0.14, 0.165, 0.01), (0.99, 0.08, 0.1, 0.01), (1.0, 0.005, 0.005, 0.01)], dark, 14, at=at)
    limbs = [([at(0, 0.8, -0.185), at(0, 0.745, -0.215)], [0.018, 0.03]), ([at(0, 0.66, -0.13), at(0, 0.63, -0.13)], [0.075, 0.055])]  # nose, beard
    limbs += [([at(0.151 * s, 0.79, 0.0), at(0.156 * s, 0.75, -0.01)], [0.03, 0.022]) for s in (-1, 1)]
    if officer:
        limbs += [([at(0.4 * s, 0.4, 0.0), at(0.49 * s, 0.33, 0.0)], [0.1, 0.13]) for s in (-1, 1)]
        loft(m, [(0.85, 0.165, 0.195, 0), (0.87, 0.175, 0.205, 0), (0.95, 0.17, 0.2, 0), (1.03, 0.155, 0.18, -0.01), (1.05, 0.13, 0.15, -0.01), (1.055, 0.005, 0.005, -0.01)], dark, 14, at=at)
        loft(m, [(0.835, 0.005, 0.005, -0.17), (0.835, 0.13, 0.13, -0.17), (0.855, 0.135, 0.135, -0.165), (0.865, 0.005, 0.005, -0.16)], dark, 12, at=at)
    else:
        loft(m, [(0.86, 0.005, 0.005, 0), (0.86, 0.34, 0.36, 0), (0.88, 0.34, 0.36, 0), (0.9, 0.17, 0.2, 0), (1.0, 0.155, 0.18, 0), (1.05, 0.11, 0.13, 0), (1.06, 0.005, 0.005, 0)], dark, 14, at=at)
    figure(m, limbs, dark, 7)


def block(m, half0, half1, u0, u1, colour, flat=0.0):
    """A square stone course; half0 and half1 are half its width at the foot and at the top."""
    out = (half0 - half1) / (u1 - u0)
    for a in range(4):
        c, s = np.cos(a * np.pi / 2), np.sin(a * np.pi / 2)
        at = lambda t, h, u: [t * c + h * s, u, t * s - h * c]
        normal = np.array([s, out, -c]) / np.hypot(1, out)
        m.quad("smooth", [at(-half0, half0, u0), at(half0, half0, u0), at(half1, half1, u1), at(-half1, half1, u1)], normal, [[-half0, u0], [half0, u0], [half1, u1], [-half1, u1]], colour)
    m.quad("smooth", [[-half1, u1, -half1], [half1, u1, -half1], [half1, u1, half1], [-half1, u1, half1]], [0, 1, 0], [[-half1, -half1], [half1, -half1], [half1, half1], [-half1, half1]], colour)


def espinar(m):
    """Plazoleta Espinar: a bust on a tapered pale stone pedestal, with a chain around it."""
    pale, grey = linear(214, 210, 198) / linear(130, 118, 105), np.array([0.75, 0.72, 0.68])
    block(m, 1.15, 1.15, -0.6, 0.2, grey)
    block(m, 0.9, 0.9, 0.2, 0.42, grey)
    block(m, 0.68, 0.43, 0.42, 2.95, pale)
    m.tint = {"metal": linear(96, 78, 52) / linear(235, 235, 235)}
    for u, wide, tall in ((2.45, 0.17, 0.2), (1.6, 0.26, 0.42)):  # two plaques, left blank
        a, front = np.linspace(0, 2 * np.pi, 17), lambda h: -(0.68 - 0.25 * (h - 0.42) / 2.53) - 0.02
        ring = np.array([[wide * np.cos(q), u + tall * np.sin(q), front(u + tall * np.sin(q))] for q in a])
        m.add("metal", np.concatenate([[[0, u, front(u) - 0.02]], ring]), np.tile([0, 0.1, -1], (18, 1)), np.zeros((18, 2)), [[0, k, k + 1] for k in range(1, 17)])
    bust(m, 2.95, 1.25)
    iron = linear(40, 42, 40) / linear(235, 235, 235)
    m.tint = {"metal": iron}
    posts = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]
    for (a, b), (c, d) in zip(posts, posts[1:]):
        p, q = np.array([a, 0, b]) * 1.95, np.array([c, 0, d]) * 1.95
        m.turned("metal", p[0], p[2], [(0.07, -0.1), (0.07, 0.1), (0.04, 0.14), (0.04, 0.72), (0.07, 0.76), (0.03, 0.8)], 8)
        capsule(m, p + [0, 0.84, 0], p + [0, 0.86, 0], 0.06, 0.06, GOLD, 7)
        tube(m, [p + (q - p) * s + [0, 0.68 - 0.9 * s * (1 - s), 0] for s in np.linspace(0, 1, 6)], [0.018] * 6, iron, 4)
    m.tint = {}


def nazarenas(m):
    """Plazoleta Nazarenas: a small bust on a square sand-coloured pedestal."""
    sand, grey = linear(186, 158, 112) / linear(130, 118, 105), np.array([0.75, 0.72, 0.68])
    block(m, 1.5, 1.5, -0.6, 0.15, grey)
    block(m, 0.62, 0.6, 0.15, 0.5, sand)
    block(m, 0.52, 0.46, 0.5, 2.3, sand)
    block(m, 0.54, 0.54, 2.3, 2.45, sand)
    m.tint = {"metal": linear(60, 52, 46) / linear(235, 235, 235)}
    m.box("metal", -0.16, 0.16, 1.7, 2.0, -0.51, -0.47, "k")
    bust(m, 2.45, 0.72, False)
    m.tint = {}


def snake(m):
    """Head of a green stone serpent lying in the lawn; its body is a winding bed."""
    green, light = linear(98, 114, 86) / linear(235, 235, 235), linear(140, 146, 112) / linear(235, 235, 235)
    figure(m, [([[-0.5, 0.06, 0], [-0.1, 0.14, 0], [0.24, 0.1, 0], [0.5, 0.04, 0]], [0.22, 0.32, 0.27, 0.16])], green, 12)
    for s in (-1, 1):
        capsule(m, [0.06, 0.32, 0.2 * s], [0.1, 0.33, 0.22 * s], 0.1, 0.09, light, 9)
        capsule(m, [0.09, 0.34, 0.285 * s], [0.1, 0.34, 0.3 * s], 0.05, 0.04, linear(196, 146, 40) / linear(235, 235, 235), 7)


def clipped(m, line, height, random, wide=0.55, tall=0.62):
    """A clipped hedge along a line: a dark body with leaves in the light on its three faces."""
    greens = [linear(*c) / linear(205, 205, 205) for c in ((74, 92, 40), (92, 108, 46), (106, 114, 52), (58, 74, 34))]
    p = np.asarray(line.segmentize(0.6).coords)[:, :2]
    ahead = np.gradient(p, axis=0)
    side = np.column_stack([-ahead[:, 1], ahead[:, 0]]) / np.linalg.norm(ahead, axis=1, keepdims=True)
    z, half = height(p[:, 0], p[:, 1]), wide / 2 - 0.06
    ring = [(-half, -0.1), (-half, tall - 0.06), (half, tall - 0.06), (half, -0.1)]
    dark = np.array([0.3, 0.34, 0.24])
    at = lambda k, s, u: [p[k, 0] + side[k, 0] * s, z[k] + u, p[k, 1] + side[k, 1] * s]
    for k in range(len(p) - 1):
        for j, ((s0, u0), (s1, u1)) in enumerate(zip(ring, ring[1:])):
            normal = [0, 1, 0] if j == 1 else np.array([side[k, 0], 0, side[k, 1]]) * (j - 1)
            corner = random.uniform(0.2, 0.32, 2)
            m.quad("leaves", [at(k, s0, u0), at(k + 1, s0, u0), at(k + 1, s1, u1), at(k, s1, u1)], normal, corner + [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]], dark)
    for k in (0, len(p) - 1):
        normal = np.array([ahead[k, 0], 0, ahead[k, 1]]) * (-1 if k == 0 else 1) / np.linalg.norm(ahead[k])
        m.quad("leaves", [at(k, *q) for q in ring], normal, [[0.25, 0.25], [0.25, 0.75], [0.75, 0.75], [0.75, 0.25]], dark)
    count = int(line.length * 16)
    for _ in range(count):
        k, f, face = random.integers(len(p) - 1), random.random(), random.choice(3, p=[0.33, 0.34, 0.33])
        out = np.array([side[k, 0], 0, side[k, 1]])
        s, u = (random.uniform(-half, half), tall - 0.05) if face == 1 else ((half + 0.03) * (face - 1), random.uniform(0.06, tall - 0.08))
        c = np.array(at(k, 0, u)) * (1 - f) + np.array(at(k + 1, 0, u)) * f + out * s
        normal = np.array([0, 1.0, 0]) if face == 1 else out * (face - 1)
        a = np.cross(normal, random.normal(size=3))
        a /= np.linalg.norm(a)
        b, r = np.cross(normal, a), random.uniform(0.09, 0.145)
        a, b = (a + normal * random.uniform(-0.25, 0.25)) * r, (b + normal * random.uniform(-0.25, 0.25)) * r
        glow = normal + [0, 0.5, 0]
        m.add("petals", [c - a - b, c + a - b, c + a + b, c - a + b], np.tile(glow / np.linalg.norm(glow), (4, 1)), [[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]], greens[random.choice(4, p=[0.36, 0.32, 0.14, 0.18])] * (0.55 + 0.45 * u / tall))


def build(elements, area_of, local, grid, half, step, height, buildings, paved, modelled, raised, square, streets, widths, squares, open_space, textures):
    """Returns (meshes, placed objects as (name, mesh dict, transforms), wall outlines)."""
    by_id = {e["id"]: e for e in elements}
    point = lambda e: local([e])[0]
    circle = Point(0, 0).buffer(RADIUS, 48)
    plaza = Polygon(area_of(by_id[PLAZA]).buffer(0).exterior)  # mapped with the lawns cut out
    lawn = shapely.union_all([area_of(e) for e in elements if e["tags"].get("landuse") == "grass"]).intersection(plaza.buffer(2)).buffer(0)
    beds = {e["id"]: area_of(e) for e in elements if e["tags"].get("landuse") == "flowerbed" and area_of(e) is not None}
    beds = {k: b for k, b in beds.items() if b.intersects(plaza)}
    # The fountain's steps show only where the ground falls away from it.
    a = np.linspace(0, 2 * np.pi, 97)[:-1]
    ring = lambda r: np.array(FOUNTAIN) + np.column_stack([r * np.cos(a), r * np.sin(a)])
    drop = float(height(*np.array(FOUNTAIN)[:, None])[0]) - height(*ring(np.full(96, PLATFORM + TREAD * 5)).T)
    drop = maximum_filter1d(drop, 7, mode="wrap")  # so that the ends of the steps stay clear
    platform = Polygon(ring(PLATFORM * 0.93 + TREAD * 0.93 * np.clip(drop / 0.16 - 0.3, 0, 5)))
    # The ground reaches a little under floors and walls, so no gap shows at their feet.
    hard = shapely.union_all([*(p.buffer(-1.2) for p in paved), buildings.buffer(-0.3), platform, raised.area.buffer(-0.3)]).simplify(0.03)
    solid, spans = shapely.union_all(modelled), []
    for s in SECTORS:  # pavements run only where a building stands behind them
        if not s.data.get("on_scan"):
            t = np.arange(0.25, s.length, 0.5)
            p = s.at(t, np.full(len(t), 1.0))
            behind = np.concatenate([[False], shapely.contains_xy(solid, p[:, 0], p[:, 1]), [False]])
            starts, ends = np.flatnonzero(behind[1:] & ~behind[:-1]), np.flatnonzero(behind[:-1] & ~behind[1:])
            spans += [(s, a * 0.5, b * 0.5) for a, b in zip(starts, ends) if b - a > 4]
    wide = lambda s: PAVEMENT.get(s.name, 2.6)
    # Join the two pavements across the mouth of the walk, without a kerb across it.
    church, _, end = next(row for row in spans if row[0].name == "Compañía de Jesús")
    portal = next(s for s in SECTORS if s.name == "Portal de la Compañía")
    corner = church.at(end, -wide(church))
    join = Polygon([corner, portal.at(0, -wide(portal)), portal.at(0, WALKWAY), church.at(end, 0)])
    footways = shapely.union_all([join, *(s.slab(a, b, -wide(s), 1.3) for s, a, b in spans)])
    other_grass = shapely.union_all([a for e in elements if (e["tags"].get("landuse") == "grass" or e["tags"].get("leisure") in ("garden", "park")) and (a := area_of(e)) is not None]).buffer(0)

    turn = np.arctan2(*church.along[::-1])  # rows of slabs run along the church front
    soil = shapely.union_all([*beds.values(), Point(PARTERRE[:2]).buffer(PARTERRE[2])])
    flights = stairs.planned(height, open_space)  # these and the terraced square are drawn by stairs.py
    built = shapely.union_all([stairs.SQUARE, *(area for spec, area, *_ in flights if not spec.get("sidewalk"))])
    m, left = Model(), circle.difference(hard).difference(built)
    around = plaza.buffer(CLOSE)
    setts = left.intersection(around).difference(shapely.union_all([plaza, lawn, soil, other_grass, footways]))  # where the road runs on
    objects_far, walls_far = far_streets(m, elements, area_of, local, left.difference(around), setts, lambda shape: drape(shape, grid, half, step, height, lambda p: 0), height, streets, widths, squares, open_space, textures, flights, square)
    left = left.intersection(around)
    layers = [("soil", soil, 0), ("grass", lawn, 0), ("plaza", plaza, turn), ("grass", other_grass, 0), ("paving", footways, turn), ("road", circle, turn)]
    for material, shape, angle in layers:
        shape = left.intersection(shape)
        if shape.area < 0.01:
            continue
        left = left.difference(shape)
        points, z, faces = drape(shape, grid, half, step, height, lambda p: 0)
        c, s = np.cos(angle), np.sin(angle)
        uv = points @ np.array([[c, -s], [s, c]])
        m.add(material, np.column_stack([points[:, 0], z, points[:, 1]]), slope_normals(points, height)[:, [0, 1, 2]], uv, faces)
    dark = {"smooth": np.array([0.55, 0.52, 0.5])}
    m.tint = dark
    kerb(m, plaza.exterior, height, 0.3, 0.07)
    for s, a, b in spans:
        if s == portal:  # only the unpainted stretch from the crossing to the rounded corner
            kerb(m, LineString(s.at([29, 32, 34], [-wide(s), -wide(s), -1.275])), height, 0.22, 0.078)
            continue
        edge = s.at([a, a, b, b], [0, -wide(s), -wide(s), 0])
        for line in shapely.get_parts(LineString(edge[:-1] if s == church else edge).intersection(around)):
            if line.length > 0.5:
                kerb(m, line, height, 0.25, 0.07)
    m.tint = {"plaster": linear(184, 138, 34) / linear(226, 220, 206)}
    for s, a, b in spans:  # no-parking paint
        if s.name in YELLOW_KERBS and s != portal:
            stripe = s.at([a + 0.4, b - 0.4], -wide(s) - 0.03)
            if s == church:
                stripe = [*stripe, corner, *portal.at([0, 29], -wide(portal))]
            for line in shapely.get_parts(LineString(stripe).intersection(around)):
                if line.length > 0.5:
                    kerb(m, line, height, 0.22, 0.095, "plaster")  # clear of the kerb, whose pieces bend elsewhere
    m.tint = {}
    for part in getattr(lawn, "geoms", [lawn]):
        kerb(m, part.exterior, height, 0.12, 0.05)

    # Zebra crossings.
    for e in elements:
        if e["tags"].get("footway") != "crossing" or e["type"] != "way" or e["tags"].get("crossing:markings") not in ("zebra", "yes"):
            continue
        line = LineString(local(e["geometry"]))
        if line.distance(plaza) > 15:
            continue
        a, b = np.asarray(line.coords)[[0, -1], :2]
        length = np.hypot(*(b - a))
        frame = Local(*a, np.arctan2(*(b - a)[::-1]))
        around_it = shapely.union_all([shapely.clip_by_rect(q, *line.buffer(4).bounds) for q in (plaza, hard, footways)])
        for t in np.arange(0.5, length - 0.5, 1.0):  # rows of white blocks set among the cobbles
            stripe = Polygon(frame.at([t, t + 0.5, t + 0.5, t], [-1.7, -1.7, 1.7, 1.7])).difference(around_it)
            if stripe.area > 0.3:
                points, z, faces = drape(stripe, grid, half, step, height, lambda p: -0.012)
                uv = np.column_stack([(points - frame.origin) @ frame.along - t, (points - frame.origin) @ frame.back])
                m.add("zebra", np.column_stack([points[:, 0], z, points[:, 1]]), np.tile([0, 1, 0], (len(points), 1)), uv, faces)
    # A low stone edge closes the join between the fountain's steps and the sloping ground.
    corners = np.asarray(platform.exterior.coords)
    for p, q in zip(corners, corners[1:]):
        (a0, b0), out = height(*np.array([p, q]).T), np.append(q - p, 0)[[1, 2, 0]] * [1, 1, -1]
        for sign in (1, -1):
            m.quad("smooth", [[p[0], a0 - 1.2, p[1]], [q[0], b0 - 1.2, q[1]], [q[0], b0 + 0.02, q[1]], [p[0], a0 + 0.02, p[1]]], sign * out / np.linalg.norm(out), [[0, 0], [0.5, 0], [0.5, 1.2], [0, 1.2]], np.array([0.72, 0.7, 0.68]))
    on_floor = lambda x, n: raised.height(x, n, height(x, n))
    cobbles = shapely.union_all(terrace.COBBLES).intersection(raised.floor)
    for material, shape in (("cobble", cobbles), ("flags", raised.floor.difference(cobbles))):
        points, z, faces = drape(shape, grid, half, terrace.CELL, on_floor, lambda p: 0)
        m.add(material, np.column_stack([points[:, 0], z, points[:, 1]]), slope_normals(points, on_floor), points @ np.array([[np.cos(0.695), np.sin(0.695)], [-np.sin(0.695), np.cos(0.695)]]), faces)
    # A low wall along the edge of the terrace, so no gap opens where the street lies lower or higher.
    ring = np.asarray(shapely.geometry.polygon.orient(raised.area).exterior.segmentize(1).coords)[:, :2]
    inner = np.asarray([shapely.ops.nearest_points(Point(p), raised.area.buffer(-0.06))[1].coords[0] for p in ring])
    z, outside = on_floor(inner[:, 0], inner[:, 1]), height(ring[:, 0], ring[:, 1])
    for flight in raised.flights.values():  # stray heights just past the kerb would stand up there as spikes
        crest = np.array(flight["crest"])[:, :2]
        line, spots = LineString(crest + terrace.frames(crest) * np.array(flight["kerb"])[:, None]), shapely.points(ring)
        level = np.interp(shapely.line_locate_point(line, spots), shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(line))), flight["edge"])
        z = np.where(shapely.distance(line, spots) < 0.15, np.minimum(z, level), z)
    top, foot = np.where(outside > z + 0.06, outside, z + 0.004), np.minimum(z, outside) - 0.5
    for k in range(len(ring) - 1):
        (p, q), (a, b), (c, d) = ring[k:k + 2], foot[k:k + 2], top[k:k + 2]
        size = np.hypot(*(q - p))
        if size > 1e-3 and np.isfinite(a + b):
            for sign in (1, -1):
                m.quad("smooth", [[p[0], a, p[1]], [q[0], b, q[1]], [q[0], d, q[1]], [p[0], c, p[1]]], sign * np.array([q[1] - p[1], 0, p[0] - q[0]]) / size, [[0, 0], [size, 0], [size, d - b], [0, c - a]], np.array([0.7, 0.67, 0.63]))
    terrace.steps(m, raised.flights, on_floor)
    kerb(m, LineString(np.asarray(terrace.MOUTH.exterior.coords)[:2]), on_floor, 0.35, 0.05)
    # A gap in the scan at the foot of the corner between the Cathedral and the Sagrada Familia.
    m.quad("stone", [[57.0, 4.0, 11.6], [60.4, 4.0, 8.6], [60.4, 6.4, 8.6], [57.0, 6.4, 11.6]], [-0.66, 0, -0.75], [[0, 0], [4.5, 0], [4.5, 2.4], [0, 2.4]], np.array([0.5, 0.45, 0.42]))
    flowers(m, beds, height)
    clumps(m, lawn, beds, height)
    meshes = m.meshes("ground", Local(), textures)
    meshes.update(objects_far["square"])
    m = Model()
    pools = {name: area_of(by_id[k]).simplify(0.1) for name, k in POOLS_BORJA.items()}
    walls_far += stairs.square(m, basin, height, pools) + stairs.rough_walls(m, height)
    for k, (spec, area, bands, tops) in enumerate(flights):
        stairs.flight(m, area, bands, tops, height, spec["tread"], heading(LineString(spec["line"])), drain=spec.get("drain"), slab=spec.get("slab"))
    meshes.update(m.meshes("stairs", Local(), textures))

    f = Model()
    f.lift = float(height(*np.array(FOUNTAIN)[:, None])[0])
    fountain(f)
    meshes.update(f.meshes("fountain", Local(*FOUNTAIN, turn + np.pi / 8), textures))
    statue = Model()
    statue.lift = f.lift + 5.26
    inca(statue)
    atrium = next(s for s in SECTORS if s.name == "Atrio de la Catedral")
    look = np.array(atrium.at(45, 0)).ravel() - FOUNTAIN  # he faces the Cathedral
    meshes.update(statue.meshes("inca", Local(*FOUNTAIN, np.arctan2(look[0], -look[1])), textures))
    walls = [Point(FOUNTAIN).buffer(5.8, 4), *walls_far]
    placed = lambda name, make, spots: copies(name, make, spots, lambda x, n: stairs.standing(x, n, square.height(x, n, on_floor(x, n))), textures)

    benches, soft = [], shapely.union_all([lawn, *beds.values()])
    for e in elements:
        if e["tags"].get("amenity") == "bench":
            p = Point(point(e))
            if p.distance(plaza) < 1:
                q = shapely.ops.nearest_points(p, soft.boundary)[1]
                away = np.array([p.x - q.x, p.y - q.y]) * (-1 if soft.contains(p) else 1)
                away = away / (np.hypot(*away) + 1e-9)
                spot = np.array([q.x, q.y]) + away * 0.45  # backs to the lawn, facing the path
                benches.append((*spot, np.arctan2(away[1], away[0]) + np.pi / 2, 1.0))
    bins = []
    for x, n, a, _ in benches[2::5]:
        p = Local(x, n, a).at(np.array([1.6]), np.array([0.1]))[0]
        if all(np.hypot(*(p - b[:2])) > 1.5 for b in benches):
            bins.append((*p, a, 1.0))
    # Beside the benches on the lower floor of Regocijo.
    bins += [(-160.8, -97.7, 0, 1), (-176, -69.6, 0, 1), (-144.5, -89.3, 0, 1)]
    # Lamps stand at the corners of the lawns and along their long sides, as in photos.
    lamps = []
    for part in getattr(lawn, "geoms", [lawn]):
        edge = part.buffer(0.5, join_style="mitre").simplify(1.5).exterior
        for s in np.arange(4, edge.length - 6, 15.5):
            p = edge.interpolate(s)
            if all(np.hypot(p.x - a, p.y - b) > 9 for a, b, *_ in lamps) and all(np.hypot(p.x - a, p.y - b) > 1.6 for a, b, *_ in benches):
                lamps.append((p.x, p.y, 0.0, 1.0))
    lamps += [(*p, 0.0, 1.0) for p in terrace.LAMPS]
    around = [(FOUNTAIN[0] + 13.6 * np.cos(a), FOUNTAIN[1] + 13.6 * np.sin(a), a, 1.0) for a in np.arange(4) * np.pi / 2 + turn + 0.35]
    trees = [(*point(e), i * 1.7, 0.85 + 0.12 * (i % 4)) for i, e in enumerate(e for e in elements if e["tags"].get("natural") == "tree" and e["tags"].get("leaf_type") != "needleleaved") if Point(point(e)).within(plaza)]
    pines = [(*point(e), 0.0, 1.0) for e in elements if e["tags"].get("natural") == "tree" and e["tags"].get("leaf_type") == "needleleaved" and Point(point(e)).within(plaza)]
    # Smaller trees visible in photos but not mapped; places are approximate.
    extra = [(-49, -24, 0.4, 0.95), (-22, 2, 2.0, 0.7), (-6, -31, 1.0, 0.62), (4, -44, 3.0, 0.6), (-38, -58, 5.0, 0.62), (-58, -30, 2.4, 0.55), (-22, -72, 4.0, 0.6)]
    trees += [t for t in extra if lawn.buffer(-0.5).contains(Point(t[:2]))]
    objects = [
        placed("bench", bench, benches + objects_far["bench"]),
        placed("lamp", lamp, lamps + objects_far["lamp"]),
        placed("post", lambda m: lamp(m, 2, False), objects_far["post"]),
        *(placed(name, make, objects_far[name]) for name, make in FAR.items() if objects_far.get(name)),
        *objects_far["level"],
        placed("lamps", lambda m: lamp(m, 4), around),
        placed("bin", litter_bin, bins),
        placed("boulder", lambda m: boulder(m, 4), [(x, n, k * 1.3, size) for k, (x, n, size, _) in enumerate(BOULDERS)]),
        placed("tree1", lambda m: tree(m, 1), trees[::2] + objects_far["low"]),
        placed("tree2", lambda m: tree(m, 2, 4.2, 2.9), trees[1::2]),
        placed("cypress", cypress, pines + objects_far["pine"]),
        placed("flag_peru", lambda m: flag(m, [(200, 20, 36), (245, 245, 245), (200, 20, 36)]), [(POLES[0][0], POLES[0][1], 0.5, 1.0)]),
        placed("flag_cusco", lambda m: flag(m, [(206, 32, 41), (240, 130, 30), (250, 214, 30), (30, 140, 60), (90, 170, 220), (30, 60, 150), (110, 50, 130)]), [(POLES[1][0], POLES[1][1], 0.5, 1.0)]),
    ]
    for spots, r in ((lamps + around, 0.26), (trees, 0.3), (POLES, 0.35), (bins, 0.3), (BOULDERS, 0.6)):
        walls += [Point(x, n).buffer(r, 2) for x, n, *_ in spots]
    walls += [Polygon(Local(x, n, a).at([-0.95, 0.95, 0.95, -0.95], [-0.25, -0.25, 0.4, 0.4])) for x, n, a, _ in benches]
    print(f"plaza: {len(benches)} benches, {len(lamps) + 4} lamps, {len(trees) + len(pines)} trees")
    return meshes, objects, walls


FAR = {  # what stands only in the small squares
    "slats": lambda m: bench(m, (150, 96, 56), (30, 74, 56)),
    "round": lambda m: round_tree(m, 5), "tall": lambda m: tall_tree(m, 8), "tall2": lambda m: tall_tree(m, 21, 7.0, 3.2),
    "espinar": espinar, "nazarenas": nazarenas, "snake": snake,
}


def copies(name, make, spots, floor, textures):
    """One model, many copies."""
    model = Model()
    make(model)
    transforms = []
    for x, n, angle, size in spots:
        t = trimesh.transformations.rotation_matrix(angle, [0, 1, 0])
        t[:3, :3] *= size
        t[:3, 3] = [x, float(floor(np.array([x]), np.array([n]))[0]), -n]
        transforms.append(t)
    return name, model.meshes(name, Local(), textures), transforms


def heading(line):
    a, b = np.asarray(line.coords)[[0, -1], :2]
    return np.arctan2(*(b - a)[::-1])


def parts_of(shape, smallest=0.3):
    return [p for p in shapely.get_parts(shape) if p.geom_type == "Polygon" and p.area > smallest]


def only_areas(shape, smallest=1e-4):
    """Without the stray lines and points that cutting leaves behind."""
    return shapely.union_all(parts_of(shape, smallest))


def basin(m, shape, height, lift=0.45, wide=0.3, deep=0.18, course=0.12, follow=False, outer=(0.62, 0.59, 0.56), coping=(0.72, 0.69, 0.66), inner=(0.5, 0.48, 0.46), water=(0.7, 1.0, 1.0), material="water", band=None):
    """A pool with a stone rim, on the mapped outline. Returns the heights of rim and water.

    follow: on a slope the rim rises with the ground behind the pool, so that the water lies in a terrace.
    """
    ring = lambda q: np.asarray(shapely.geometry.polygon.orient(q).exterior.segmentize(1.0).coords)[:, :2]
    outside, lip, inside = ring(shape), ring(shape.buffer(0.035, join_style="mitre")), ring(shape.buffer(-wide, join_style="mitre"))
    level = float(height(*outside.T).mean()) + lift
    rim = lambda q: np.maximum(level, height(q[:, 0], q[:, 1]) + 0.07) if follow else np.full(len(q), level)
    flood = level - deep

    def wall(q, low, high, sign, colour, material="smooth"):
        low, high = np.broadcast_to(low, len(q)), np.broadcast_to(high, len(q))
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        for k in range(len(q) - 1):
            a, b = q[k], q[k + 1]
            size = np.hypot(*(b - a))
            if size > 1e-3:
                out = np.array([b[1] - a[1], 0, a[0] - b[0]]) / size * sign
                m.quad(material, [[a[0], low[k], a[1]], [b[0], low[k + 1], b[1]], [b[0], high[k + 1], b[1]], [a[0], high[k], a[1]]], out, [[run[k], low[k]], [run[k + 1], low[k + 1]], [run[k + 1], high[k + 1]], [run[k], high[k]]], np.array(colour))

    wall(outside, height(*outside.T) - 0.5, rim(outside) - course, 1, outer)
    wall(lip, rim(lip) - course, rim(lip), 1, coping)
    wall(inside, flood - 0.3, rim(inside), -1, inner)
    if band is not None:
        wall(ring(shape.buffer(-wide - 0.012, join_style="mitre")), flood - 0.1, flood + 0.06, -1, band, "plaster")
    for kind, area, colour in (("smooth", Polygon(lip, [inside]), coping), (material, Polygon(inside), water)):
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(area)):
            p = np.asarray(t.exterior.coords)[:3, :2]
            u = rim(p) if kind == "smooth" else np.full(3, flood)
            m.add(kind, np.column_stack([p[:, 0], u, p[:, 1]]), np.tile([0, 1, 0], (3, 1)), p, [[0, 1, 2]], np.array(colour))
    return level, flood


def long_pool(m, shape, height, textures):
    """Plazoleta Santa Catalina: railing, spouts along both sides, and the island with the pumas. Returns placed objects."""
    level, flood = basin(m, shape, height, 0.5, 0.42, 0.68, 0.14, outer=(0.72, 0.6, 0.52), coping=(0.78, 0.74, 0.72), inner=(0.62, 0.58, 0.5), water=(1.0, 1.0, 1.0), material="shallow", band=linear(24, 112, 158) / linear(226, 220, 206))
    p = np.asarray(shape.exterior.coords)[:4, :2]  # the second side runs away from the street
    along = p[2] - p[1]
    frame = Local(*np.mean(p, axis=0), np.arctan2(along[1], along[0]))
    line = np.asarray(shapely.geometry.polygon.orient(shape.buffer(-0.2, join_style="mitre")).exterior.coords)[:, :2]
    pieces = []
    for a, b in zip(line, line[1:]):
        size, turn = np.hypot(*(b - a)), np.arctan2(*(b - a)[::-1])
        count = round(size / RAIL)
        for k in range(count):
            q = a + (b - a) * k / count
            end = (np.array([q, a + (b - a) * (k + 1) / count]) - frame.origin) @ np.column_stack([frame.along, frame.back])
            if end[:, 0].min() > 3.4 and end[:, 1].max() < -1:
                continue  # people sit on the open stretch of the rim
            t = trimesh.transformations.rotation_matrix(turn, [0, 1, 0])
            t[:3, 0] *= size / count / RAIL
            t[:3, 3] = [q[0], level, -q[1]]
            pieces.append(t)
    rail = Model()
    railing(rail)
    side = LineString(np.asarray(shape.exterior.coords)[1:3, :2])
    half = shape.area / side.length / 2 - 0.45
    for d, sign in ((half, -1), (-half, 1)):
        for k, t in enumerate(np.arange(-side.length / 2 + 1.1, side.length / 2 - 0.9, 1.15)):
            at = lambda dt, u, dd: [*(frame.at(t + dt, d + dd * sign))[:1], u, *(frame.at(t + dt, d + dd * sign))[1:]]
            back = np.array([frame.back[0], 0, frame.back[1]]) * sign
            m.quad("smooth", [at(-0.09, flood + 0.2, 0.015), at(0.09, flood + 0.2, 0.015), at(0.09, flood + 0.42, 0.015), at(-0.09, flood + 0.42, 0.015)], back, [[0, 0], [0.2, 0], [0.2, 0.2], [0, 0.2]], np.full(3, 0.12))
            capsule(m, at(0, flood + 0.28, 0.03), at(0, flood + 0.33, 0.12), 0.075, 0.05, linear(92, 82, 72) / linear(235, 235, 235), 6)
            s = np.linspace(0, 1, 7)
            for spread in (0.0, 1.0):
                v = [q for w in s for q in (at(-0.012 * (1 - spread), flood + 0.36 + 0.9 * w - 1.26 * w * w - 0.012 * spread, 0.14 + 1.0 * w), at(0.012 * (1 - spread), flood + 0.36 + 0.9 * w - 1.26 * w * w + 0.012 * spread, 0.14 + 1.0 * w))]
                i = np.arange(6)[:, None] * 2
                m.add("jet", v, np.tile([0, 1, 0], (14, 1)), [[0.4 + 0.2 * e, w] for w in s for e in (0, 1)], np.concatenate([i + [0, 1, 3], i + [0, 3, 2]]), np.ones(3))
    x, n = frame.origin
    return [("railing", rail.meshes("railing", Local(), textures), pieces), copies("pumas", pumas, [(x, n, np.arctan2(along[1], along[0]), 1.0)], lambda a, b: np.full(1, flood), textures)]


def far_streets(m, elements, area_of, local, land, setts, cut, height, streets, widths, squares, open_space, textures, flights, kusipata):
    """Paving of the streets beyond the plaza, as photographs show it, and what stands in the small squares.

    Traffic runs on setts or cobbles between narrow raised pavements of slabs; in lanes for walkers a strip
    of slabs runs down the middle with river stones on both sides. Returns (spots for objects, walls).
    """
    edging = lambda *q: kerb(*q, piece=2.2)
    street = land.intersection(open_space.buffer(0.7)).buffer(0)
    traffic = [s for s in streets if s["kind"] in widths and s["kind"] not in ("footway", "path", "steps", "pedestrian") and not s["covered"]]
    walk = [s for s in streets if s["kind"] in ("footway", "path", "steps", "pedestrian") and not s["covered"]]
    square = shapely.union_all(squares).intersection(street).buffer(0)
    lane = shapely.union_all([s["line"].buffer(widths[s["kind"]] / 2) for s in traffic])
    drive = lane.intersection(open_space.buffer(-0.95)).intersection(street).buffer(-0.5).buffer(0.5)
    drive = drive.buffer(2).buffer(-2).intersection(lane).intersection(street).buffer(0)  # not in pieces where the street narrows
    # Pavement corners are rounded as kerbs are built, and spits of pavement too narrow to stand on go to the road.
    setts = only_areas(setts.buffer(-0.3).buffer(0.31))
    drive = drive.union(setts).buffer(CORNER, quad_segs=6).buffer(-CORNER, quad_segs=6).union(drive).intersection(open_space.buffer(-0.9)).intersection(street).buffer(0)
    # The kerb runs straight past the pillars of an arcade, not in and out between them.
    pillars = [q for part in parts_of(open_space, 1) for ring in part.interiors if (q := Polygon(ring)).area < 4]
    rows = [shapely.union_all([p, q]).convex_hull.buffer(0.9) for k, p in enumerate(pillars) for q in pillars[:k] if p.distance(q) < 3.2]
    drive = only_areas(drive.difference(shapely.union_all(rows)).buffer(-0.05).buffer(0.05)).intersection(street).buffer(0)
    green = shapely.union_all([a for e in elements if (e["tags"].get("landuse") in ("grass", "flowerbed") or e["tags"].get("leisure") == "garden") and (a := area_of(e)) is not None]).buffer(0).intersection(land).difference(drive)
    near = Point(REGOCIJO).buffer(45)  # the tips of those lawns are rounded
    green = only_areas(shapely.union_all([p.buffer(-1.1).buffer(1.1) if p.intersects(near) else p for p in parts_of(green)]))
    pools = {e["id"]: a for e in elements if (e["tags"].get("amenity") == "fountain" or e["tags"].get("natural") == "water") and e["type"] == "way" and (a := area_of(e)) is not None and a.within(land) and a.area > 1.5}
    pools |= {e["id"]: Point(local([e])[0]).buffer(1.3, 2) for e in elements if e["tags"].get("amenity") == "fountain" and e["type"] == "node" and Point(local([e])[0]).within(land.buffer(-2)) and all(p.distance(Point(local([e])[0])) > 6 for p in pools.values())}
    if POOL_ROUND in pools:  # mapped with twenty corners
        c = pools[POOL_ROUND]
        pools[POOL_ROUND] = c.centroid.buffer(np.sqrt(c.area / np.pi), 12)
    for k, (spec, area, *rest) in enumerate(flights):  # stepped sidewalks take what the road leaves
        if spec.get("sidewalk"):
            flights[k] = (spec, only_areas(area.intersection(street).difference(drive), 0.1), *rest)
    stepped = shapely.union_all([area for spec, area, *_ in flights if spec.get("sidewalk")])
    around_square = stairs.SQUARE.buffer(4)  # its flights are real ones; the walk beside them is smooth
    left = only_areas(shapely.difference(only_areas(land), shapely.union_all([stepped, kusipata.area, *(p.buffer(-0.1) for p in pools.values())]), grid_size=0.001))

    def lay(items):
        """items = [(material, shape, angle)], earlier ones on top of later ones."""
        nonlocal left
        done = []
        for material, shape, angle in items:
            near = [d for d in done if shapely.box(*d.bounds).intersects(shape)]
            shape = only_areas(shape)
            shape = only_areas(shapely.difference(shape, shapely.union_all(near), grid_size=0.001)) if near else shape
            x0, n0, x1, n1 = shape.bounds if not shape.is_empty else (0, 0, 0, 0)
            around = only_areas(shapely.clip_by_rect(left, x0 - 1, n0 - 1, x1 + 1, n1 + 1).buffer(0))  # a small piece cuts much faster
            shape = only_areas(shapely.intersection(around, shape, grid_size=0.001), 0.02)
            if shape.is_empty:
                continue
            done.append(shape)
            points, z, faces = cut(shape)
            c, s = np.cos(angle), np.sin(angle)
            m.add(material, np.column_stack([points[:, 0], z, points[:, 1]]), slope_normals(points, height), points @ np.array([[c, -s], [s, c]]), faces)
        if done:
            left = only_areas(shapely.difference(left, shapely.union_all(done), grid_size=0.001))

    longest = lambda some: sorted(some, key=lambda s: (-s["line"].length, s["id"]))
    by_id = {e["id"]: e for e in elements}
    m.tint = {"grass": np.array([0.8, 0.68, 0.85])}  # duller than the watered lawns of the plaza
    soil = []
    if SNAKE_LAWN in by_id:  # the body of the stone serpent is a winding bed in the lawn
        lawn = np.asarray(area_of(by_id[SNAKE_LAWN]).exterior.coords)[:4, :2]
        frame = Local(*lawn[0], np.arctan2(*(lawn[1] - lawn[0])[::-1]))
        t = np.linspace(1.6, 12.4, 40)
        body = LineString(frame.at(t, 2.5 + 0.75 * np.sin((t - 1.6) * 0.72 - 1.4) + 0.12 * np.sin(t * 2.9)))
        soil = [("soil", body.buffer(0.36).intersection(area_of(by_id[SNAKE_LAWN]).buffer(-0.4)), 0.0)]
    lay(soil + [("grass", green, 0.0)])
    m.tint = {}
    lay([("cobble" if "cobble" in s["surface"] else "road", drive.intersection(s["line"].buffer(widths[s["kind"]] / 2 + 0.6)), heading(s["line"])) for s in sorted(longest(traffic), key=lambda s: "cobble" in s["surface"])] + [("road", drive, 0.0)])  # setts run on where a cobbled street joins
    for s in traffic:
        if s["name"] in SPINE and not (shape := only_areas(drive.intersection(s["line"].buffer(SPINE[s["name"]])))).is_empty:
            points, z, faces = cut(shape)
            a, b = np.asarray(s["line"].coords)[:2, :2]
            along = (b - a) / np.hypot(*(b - a))
            m.add("flags", np.column_stack([points[:, 0], z + 0.012, points[:, 1]]), slope_normals(points, height), np.column_stack([(points - a) @ along, (points - a) @ [-along[1], along[0]]]), faces)
    # The two small squares beside churches are slabs from wall to wall, though the map outlines only a part of them.
    square = shapely.union_all([square, *(Point(p).buffer(r).intersection(street) for p, r in ((SANTA_CATALINA, 30), (ESPINAR, 30), (NAZARENAS, 27)))])
    slabs = shapely.union_all([lane.buffer(4.5).intersection(street), square])
    shapely.prepare(slabs)
    middles = [s for s in walk if s["line"].length > 3 and s["line"].intersects(street) and not slabs.contains(s["line"])]
    strip = lambda s: shapely.union_all([s["line"].offset_curve(off).buffer(half) for off, half in STRIPS.get(s["name"], [(0, 0.62)])])
    flagged = [s for s in walk if s["name"] in FLAGSTONES]
    middles = [s for s in middles if s not in flagged]
    if flagged:
        lay([("flags", slabs, 0.0)])
    for s in flagged:
        a, b = np.asarray(s["line"].coords)[[0, -1], :2]
        along = (b - a) / np.hypot(*(b - a))
        way = open_space.intersection(s["line"].buffer(12, cap_style="flat")).buffer(-1).buffer(1)
        middle = open_space.buffer(-FLAGSTONES[s["name"]]).simplify(0.3).intersection(way)
        turn = heading(s["line"])
        lay([("broken", middle.intersection(street), turn), ("flags", way.intersection(street), turn + np.pi / 4)])
        points, z, faces = cut(only_areas(shapely.union_all([middle.boundary, way.boundary]).buffer(0.12).intersection(street)))
        m.add("flags", np.column_stack([points[:, 0], z - 0.012, points[:, 1]]), slope_normals(points, height), points, faces)  # so no light shows through the joints
        # Courses of long pale stones over both joints, and a wider one along the middle.
        m.tint = {"flags": PALE}
        for line, half in ((middle.boundary.intersection(way.buffer(-0.3)), 0.13), (s["line"], 0.3)):
            if not (course := only_areas(line.buffer(half, cap_style="flat").intersection(street).difference(slabs))).is_empty:
                points, z, faces = cut(course)
                m.add("flags", np.column_stack([points[:, 0], z + 0.012, points[:, 1]]), slope_normals(points, height), np.column_stack([(points - a) @ along, (points - a) @ [-along[1], along[0]]]), faces)
        m.tint = {}
    lay([("flags", slabs, 0.0)] + [("flags", strip(s).intersection(street), heading(s["line"])) for s in longest(middles)])
    # The stones reach a little under the slabs beside them, so no light shows through the joint.
    # Corners left over beside pavements are slabs too; only along a lane's own strip do the stones stay.
    strips, beside_slabs = shapely.union_all([strip(s).buffer(0.08) for s in middles]), slabs.buffer(0.1)
    corners = [p for p in parts_of(left.intersection(open_space.buffer(0.1)), 0.02) if p.area < 150 and p.intersects(beside_slabs) and p.intersects(street) and (not p.intersects(strips) or p.exterior.intersection(beside_slabs).length > 0.35 * p.exterior.length)]
    lay([("flags", shapely.union_all(corners), 0.0)])
    rest = only_areas(left).buffer(0.05).intersection(land)
    points, z, faces = cut(rest)
    m.add("cobble", np.column_stack([points[:, 0], z - 0.012, points[:, 1]]), slope_normals(points, height), points, faces)

    m.tint = {"smooth": np.array([0.55, 0.52, 0.5])}
    edges = drive.boundary.difference(shapely.union_all([land.boundary.buffer(0.4), stepped.buffer(0.3), *(s["line"].buffer(0.5) for s in traffic)]))  # none across the road
    seam = land.boundary.intersection(setts.buffer(0.02)).difference(shapely.union_all([drive.buffer(-0.1).buffer(0.25), open_space.boundary.buffer(0.5), *(s["line"].buffer(2) for s in streets)])).intersection(shapely.union_all([slabs, *corners]).buffer(0.1))
    edges = shapely.union_all([edges, *(q for q in shapely.get_parts(seam) if q.length > 0.5)])
    edges = shapely.line_merge(edges).simplify(0.05)
    # Keep the kerb out from under the Hotel Plaza de Armas.
    from fronts.heladeros import mantas_passage
    # The plaza kerb runs a little past the seam here. Leave the crossing unpainted.
    portal = next(s for s in SECTORS if s.name == "Portal de la Compañía")
    edges = edges.difference(mantas_passage().buffer(0.15)).difference(portal.slab(31, 34, -2, 0))
    for line in shapely.get_parts(edges):
        if line.length > 2:
            edging(m, line, height, 0.2, 0.08)
    # No-parking paint along the busier streets.
    busy = shapely.union_all([s["line"].buffer(widths[s["kind"]] / 2 + 1) for s in traffic if "cobble" not in s["surface"] and s["name"] not in ("Calle Suecia", "Calle Procuradores")])
    m.tint = {"plaster": linear(186, 146, 48) / linear(226, 220, 206)}
    for line in shapely.get_parts(shapely.line_merge(edges.intersection(busy).difference(portal.slab(33, 38.5, -2, 0.8)))):
        if line.geom_type == "LineString" and line.length > 4:
            edging(m, line, height, 0.23, 0.07, "plaster")
    floor = lambda x, n: kusipata.height(x, n, height(x, n))
    for part in parts_of(green, 1):
        if part.intersects(kusipata.banks):
            continue
        high = part.distance(Point(REGOCIJO)) < 45  # lawns edged with blocks of brown stone
        m.tint = {"smooth": np.array([0.62, 0.5, 0.45])} if high else {}
        for ring in [part.exterior, *part.interiors]:
            edging(m, ring, floor if high else height, *((0.24, 0.17) if high else (0.16, 0.09)))
    m.tint = {"smooth": np.array([0.7, 0.67, 0.63])}
    laid = []
    for s in walk:  # treads across the stepped lanes
        line, wide = s["line"], widths[s["kind"]] / 2
        if line.length < 2 or not line.intersects(street) or kusipata.area.contains(line.interpolate(0.5, normalized=True)):
            continue
        at = np.arange(0.4, line.length, 0.8)
        p = np.array([line.interpolate(d).coords[0][:2] for d in at])
        z = height(p[:, 0], p[:, 1])
        steep = np.abs(np.gradient(z, at)) if len(at) > 1 else np.zeros(len(at))
        for d, q, g in zip(at, p, steep):
            if s["name"] in ("Cuesta del Almirante", "Balcón Turístico") and g < 0.25 + (s["kind"] == "pedestrian"):
                continue  # a smooth ramp between its stepped sides; flat stretches between flights
            if s["kind"] == "steps" or g > 0.15:
                ahead = np.array(line.interpolate(min(d + 0.2, line.length)).coords[0][:2]) - np.array(line.interpolate(max(d - 0.2, 0)).coords[0][:2])
                side = np.array([-ahead[1], ahead[0]]) / (np.hypot(*ahead) + 1e-9) * (wide + 2)
                tread = LineString([q - side, q + side]).intersection(street).difference(shapely.union_all([drive, stepped, around_square]))
                if any(t.distance(tread) < 0.3 for other, t in laid if other != s["id"]):
                    continue  # another lane's treads are there already
                laid.append((s["id"], tread))
                for t in shapely.get_parts(tread):
                    if t.length > 0.5 and t.distance(Point(q)) < 0.3:
                        edging(m, t, height, 0.3, 0.035)
    m.tint = {}
    level_objects = []
    for key, p in pools.items():
        if key == POOL_CAT:
            level_objects += long_pool(m, p, height, textures)
        elif key == POOL_ROUND:
            _, flood = basin(m, p, floor, 0.52, 0.4, 0.2, 0.24, outer=(0.52, 0.45, 0.42), coping=(0.66, 0.58, 0.54), inner=(0.6, 0.7, 0.74), water=(0.38, 0.95, 1.0))
            level_objects.append(copies("plume", plume, [(p.centroid.x, p.centroid.y, 0.0, 1.0)], lambda a, b, u=flood: np.full(1, u), textures))
        else:
            basin(m, p, height)

    plaza = Model()
    cheeks = kusipata.draw(plaza, green, pools[POOL_ROUND])
    # Trees, benches and lamps.
    point = lambda e: local([e])[0]
    here = land.buffer(-0.4)
    shapely.prepare(here)
    trees, kinds = [], {}
    for k, e in enumerate(e for e in elements if e["tags"].get("natural") == "tree"):
        x, n = point(e)
        if not here.contains(Point(x, n)) or drive.contains(Point(x, n)):
            continue
        near = lambda place, r=45: np.hypot(x - place[0], n - place[1]) < r
        if e["tags"].get("leaf_type") == "needleleaved":
            kind, size = "pine", 1.35
        elif near(REGOCIJO):  # old native trees among a few low ones
            kind, size = ("low", 0.9) if k % 4 == 1 else (("tall", "tall2")[k % 2], 0.78 + 0.09 * (k % 4))
        elif near(NAZARENAS):  # mapped as 5 m high; two or three stand out above the rest
            kind, size = ("tall", 0.88) if k % 5 == 2 else ("round", 0.88 + 0.08 * (k % 4))
        else:
            kind, size = ("round", "tall2")[k % 2], 0.85 + 0.08 * (k % 4)
        trees.append((x, n, k * 1.9, size))
        kinds[x, n] = kind
    benches, lamps, wooden = [], [], set()
    edge = shapely.union_all([green, shapely.union_all(list(pools.values()))]).boundary if not green.is_empty else None
    for e in elements:
        if e["tags"].get("amenity") == "bench" and here.contains(q := Point(point(e))) and not drive.contains(q):
            near = shapely.ops.nearest_points(q, edge)[1]
            away = np.array([q.x - near.x, q.y - near.y]) * (-1 if green.contains(q) else 1)
            benches.append((q.x, q.y, float(np.arctan2(away[1], away[0]) + np.pi / 2), 1.0))
            if e["tags"].get("material") == "wood":
                if np.hypot(q.x - ESPINAR[0], q.y - ESPINAR[1]) < 30:  # long ones there: two joined
                    x, n, turn, _ = benches.pop()
                    benches += [(*Local(x, n, turn).at(shift, 0.0), turn, 1.0) for shift in (-0.96, 0.96)]
                    wooden.add(benches[-2])
                wooden.add(benches[-1])
    clear = lambda x, n, gap: all(np.hypot(x - a, n - b) > gap for a, b, *_ in lamps) and all(np.hypot(x - a, n - b) > 1.8 for a, b, *_ in benches + trees)
    for part in parts_of(green, 20):  # around the lawns of the small squares
        ring = part.buffer(0.5, join_style="mitre").simplify(1).exterior
        for s in np.arange(3, ring.length - 5, 17):
            p = ring.interpolate(s)
            if here.contains(p) and not drive.contains(p) and clear(p.x, p.y, 11):
                lamps.append((p.x, p.y, 0.0, 1.0))
    kept, wheels = street.buffer(-0.75), drive.buffer(0.2)
    shapely.prepare(kept)
    shapely.prepare(wheels)
    posts = []
    for s in traffic:  # on the pavements of the wider streets
        for k, d in enumerate(np.arange(8, s["line"].length - 4, 24)):
            p, q = (np.array(s["line"].interpolate(v).coords[0][:2]) for v in (d, d + 0.5))
            side = np.array([-(q - p)[1], (q - p)[0]]) / 0.5 * (1 if k % 2 else -1) * (widths[s["kind"]] / 2 + 0.45)
            spot = Point(p + side)
            if kept.contains(spot) and not wheels.contains(spot) and clear(spot.x, spot.y, 14):
                lamps.append((spot.x, spot.y, float(np.arctan2(*(q - p)[::-1]) + np.pi / 2), 1.0))
                posts.append(lamps[-1])
    ways = shapely.union_all([s["line"] for s in walk]).buffer(0.8)  # nothing stands in the middle of a path
    shapely.prepare(ways)
    benches, lamps, trees = ([p for p in spots if not ways.contains(Point(p[:2]))] for spots in (benches, lamps, trees))
    benches = [b for b in benches if stepped.distance(Point(b[:2])) > 0.5]
    benches, lamps, trees = ([p for p in spots if stairs.free(p)] for spots in (benches, lamps, trees))
    posts = [p for p in posts if p in lamps]
    benches = [b for b in benches if not any(s["name"] == "Inka Roq'a" and s["line"].distance(Point(b[:2])) < 1.5 for s in walk)]  # a lane, not a square
    benches += stairs.BENCHES
    trees += stairs.TREES
    kinds |= {t[:2]: "low" for t in stairs.TREES}
    walls = cheeks + [p.buffer(0.05) for p in pools.values()]
    # Monuments, and the clipped hedges around the garden of the Plazoleta Nazarenas with gaps where benches stand.
    solo = {"espinar": [(*BUST, np.arctan2(-0.86, 0.51), 1.0)], "nazarenas": [(*PEDESTAL, np.arctan2(0.5, 0.865), 1.0)]}
    solo["snake"] = [(*frame.at(1.15, 1.35), float(np.arctan2(*frame.along[::-1])) + 3.6, 1.0)] if soil else []
    walls += [Polygon(Local(*BUST, solo["espinar"][0][2]).at([-2.0, 2.0, 2.0, -2.0], [-2.0, -2.0, 2.0, 2.0])), Polygon(Local(*PEDESTAL, solo["nazarenas"][0][2]).at([-1.5, 1.5, 1.5, -1.5], [-1.5, -1.5, 1.5, 1.5]))]
    random = np.random.default_rng(31)
    for part in parts_of(green, 20):
        if part.distance(Point(NAZARENAS)) < 25:
            gaps = shapely.union_all([ways.buffer(0.3), *(Point(b[:2]).buffer(1.45) for b in benches)])
            for line in shapely.get_parts(shapely.line_merge(part.buffer(-0.42, join_style="mitre").exterior.difference(gaps))):
                if line.length > 0.8:
                    clipped(m, line, height, random)
                    walls.append(line.buffer(0.25, cap_style="flat"))
    for spots, r in ((lamps, 0.22), (trees, 0.3)):
        walls += [Point(x, n).buffer(r, 2) for x, n, *_ in spots]
    walls += [Polygon(Local(x, n, a).at([-0.95, 0.95, 0.95, -0.95], [-0.25, -0.25, 0.4, 0.4])) for x, n, a, _ in benches]
    print(f"streets: {len(benches)} benches, {len(lamps)} lamps, {len(trees)} trees, {len(pools)} pools")
    sorted_trees = {kind: [t for t in trees if kinds[t[:2]] == kind] for kind in ("low", "round", "tall", "tall2", "pine")}
    return {"square": plaza.meshes("kusipata", Local(), textures), "bench": [b for b in benches if b not in wooden], "slats": [b for b in benches if b in wooden], "lamp": [p for p in lamps if p not in posts], "post": posts, "level": level_objects, **sorted_trees, **solo}, walls


def extra_surfaces(textures):
    """Materials that are not stone, wood or plaster."""
    from arcade import SURFACES

    pbr = trimesh.visual.material.PBRMaterial
    SURFACES["water"] = pbr(name="water", baseColorTexture=Image.open(textures / "water.jpg"), normalTexture=Image.open(textures / "water_normal.jpg"), metallicFactor=0.0, roughnessFactor=0.08)
    pale = np.asarray(Image.open(textures / "water.jpg").resize((128, 128))).astype(float)  # over a light floor, in bright sun
    pale = Image.fromarray((np.array([134, 164, 146]) + (pale - pale.mean((0, 1))) * 0.8).clip(0, 255).astype(np.uint8))
    SURFACES["shallow"] = pbr(name="shallow", baseColorTexture=pale, normalTexture=Image.open(textures / "water_normal.jpg").resize((256, 256)), metallicFactor=0.0, roughnessFactor=0.12)
    SURFACES["jet"] = pbr(name="jet", baseColorTexture=Image.open(textures / "jet.png"), metallicFactor=0.0, roughnessFactor=0.3, alphaMode="BLEND", doubleSided=True)
    SURFACES["shop"] = pbr(name="shop", baseColorTexture=Image.open(textures / "shop.jpg"), metallicFactor=0.0, roughnessFactor=0.12)
    SURFACES["lamp"] = pbr(name="lamp", baseColorFactor=[250, 244, 226, 255], metallicFactor=0.0, roughnessFactor=0.3)
    SURFACES["leaves"] = pbr(name="leaves", baseColorTexture=Image.open(textures / "leaves.png"), metallicFactor=0.0, roughnessFactor=1.0, alphaMode="MASK", alphaCutoff=0.45, doubleSided=True)
    SURFACES["petals"] = pbr(name="petals", baseColorTexture=Image.open(textures / "petals.png"), metallicFactor=0.0, roughnessFactor=0.85, alphaMode="MASK", alphaCutoff=0.45, doubleSided=True)
    surface("stone", textures)
