"""Build the arcades around the plaza from their municipal drawings (Informe_Plaza_de_Armas.pdf pp. 39-55).

Everything is in facade coordinates: t = metres along the front, u = height, d = metres behind the front.
Heights in PORTALS were read off the drawings, in metres above the street at the middle of each building;
eaves come from the survey itself.
"""
import numpy as np
import trimesh
from mapbox_earcut import triangulate_float64
from PIL import Image
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient

from survey import SECTORS, measured

MANTAS = 3.0  # width of the return through the first bay of Comercio
WALKWAY = 3.3  # column front to shop wall
BACK = 14.0
RIDGE = 8.0
WALL = 0.5
SETBACK = 3.0  # where a third storey stands back from the front
APRON = 3.6  # Carnes: paving and steps in front, where the scan could not see under the eaves
# metres covered by one copy of each texture
SCALE = {"stone": 2.2, "smooth": 3.0, "plaster": 3.0, "wood": 0.9, "tile": 2.0, "paving": 2.4, "glass": 1.0, "metal": 1.0, "pink": 3.6, "pinksmooth": 3.0, "grass": 3.0, "leaves": 1.0, "petals": 1.0, "bark": 1.0, "dark": 1.0, "water": 1.0, "lamp": 1.0, "shop": 1.0, "rubble": 2.6, "poly": 3.4, "inca": 2.6, "roof": 2.4}


def linear(*rgb):
    """Screen colour (0-255) to linear light."""
    return (np.array(rgb) / 255) ** 2.2


WOOD = linear(170, 165, 160)  # average of the wood texture; tints are relative to it
TINTS = {"dark": linear(62, 44, 33) / WOOD, "brown": linear(98, 58, 38) / WOOD, "natural": linear(142, 88, 50) / WOOD, "blue": linear(38, 74, 122) / WOOD, "azure": linear(38, 86, 134) / WOOD, "black": linear(42, 35, 32) / WOOD, "maroon": linear(84, 42, 36) / WOOD, "mahogany": linear(108, 54, 36) / WOOD, "honey": linear(168, 112, 58) / WOOD, "green": linear(30, 78, 58) / WOOD}


# Walls inside the walkway, from photographs: whitewashed with stone door frames, or bare stone.
WHITE_SHOPS = {"5": 0.0}  # sector number -> height of the stone at the foot of the wall
SHOP_DOORS = {"5": ("brown", "natural", "blue", "dark"), "8": ("honey", "honey", "natural"), "7": ("honey", "dark", "natural")}


def carved(a, b, bays, bottom, **more):
    return {"kind": "balcony", "a": a, "b": b, "bays": bays, "bottom": bottom, **more}


def small(centres, width, bottom, rail, top):
    """French windows, each with its own small balcony."""
    return {"kind": "small", "at": centres, "width": width, "bottom": bottom, "rail": rail, "top": top}


def windows(centres, width, bottom, top, **more):
    return {"kind": "windows", "at": centres, "width": width, "bottom": bottom, "top": top, **more}


# front: (kind, from, to, bays) with columns between the bays; what is left over becomes a stone pier.
# Positions run from each building's left end. string = top of the arcade, spring = where arches start.
PORTALS = {
    "Portal de Carnes": {
        "9.01": {"tint": "dark", "eave": 7.35, "string": 4.02, "spring": 2.35, "rise": 2.6, "front": [("arch", 0.28, 14.8, 6)]},
        "9.02": {"tint": "dark", "eave": 6.80, "string": 3.80, "spring": 2.25, "rise": 2.5, "front": [("arch", 0.9, 13.4, 5)]},
        "9.03": {"tint": "maroon", "eave": 7.01, "string": 3.90, "spring": 2.2, "rise": 2.6, "front": [("arch", 0.5, 10.6, 4)]},
        "9.04": {"tint": "honey", "wall": "cream", "eave": 6.85, "string": 3.62, "spring": 2.0, "rise": 2.5, "hips": (False, True), "front": [("arch", 1.0, 10.47, 4)]},
    },
    "Portal de Belén": {
        "2.01": {"tint": "green", "string": 3.84, "spring": 2.05, "rise": 1.9, "hips": (True, False), "front": [("arch", 0.8, 6.2, 2)],
                 "upper": [small([2.0, 4.7], 1.7, 3.95, 4.95, 6.2)]},
        "2.02": {"tint": "brown", "string": 4.22, "spring": 2.35, "rise": 1.9, "front": [("arch", 0, 16.1, 6)],
                 "upper": [windows([1.0, 8.2], 0.95, 6.5, 7.7), carved(1.75, 6.8, 2, 5.1), carved(9.7, 14.75, 2, 5.1)]},
    },
    "Portal de Carrizos": {
        "3.01": {"tint": "natural", "string": 3.46, "spring": 1.96, "rise": 2.95, "hips": (True, False), "front": [("arch", 1.2, 14.1, 5)],
                 "upper": [carved(-0.55, 11.85, 9, 3.6), windows([12.4, 13.5], 0.5, 5.3, 6.3)]},
        "3.02": {"tint": "honey", "string": 3.4, "spring": 2.0, "rise": 3.3, "front": [("arch", 1.0, 11.5, 4)],
                 "upper": [carved(0.85, 11.3, 7, 3.6)]},
        "3.03": {"tint": "honey", "string": 4.27, "spring": 2.65, "rise": 3.3, "hips": (False, True), "front": [("arch", 0, 7.6, 3), ("arch", 9.15, 19.0, 4)],
                 "upper": [windows([1.65, 3.85, 7.1], 1.35, 4.5, 7.0, grille=True), carved(9.5, 19.4, 7, 4.4)]},
    },
    "Portal de Comercio": {
        "5.07": {"tint": "azure", "string": 4.18, "spring": 2.26, "rise": 1.8, "hips": (True, False), "front": [("arch", 1.2, 12.3, 4)],
                 "upper": [carved(1.3, 11.6, 3, 4.4, style="rail", doors=[3.8, 6.7, 9.6])], "attic": windows([], 0.6, 9.0, 9.5)},
        "5.06": {"tint": "natural", "string": 2.96, "spring": 2.96, "rise": 1.9, "front": [("post", 1.35, 11.0, 4)],
                 "upper": [windows([1.65, 9.45], 0.95, 4.5, 5.6), carved(2.9, 8.45, 4, 3.2, style="frieze")]},
        "5.05": {"tint": "blue", "string": 2.8, "spring": 2.8, "rise": 1.9, "front": [("post", 0, 10.2, 3)],
                 "upper": [small([1.6, 4.7, 7.8], 1.6, 3.1, 4.3, 5.4)]},
        "5.04": {"tint": "blue", "string": 3.13, "spring": 3.13, "rise": 1.3, "front": [("post", 0, 10.7, 3)],
                 "upper": [small([1.5, 4.8, 7.85], 2.0, 3.35, 4.45, 5.85)], "attic": windows([2.1, 5.45, 8.9], 0.6, 7.95, 8.55)},
        "5.03": {"tint": "blue", "string": 3.04, "spring": 3.04, "rise": 1.85, "front": [("post", 0, 6.0, 2)],
                 "upper": [carved(0.95, 6.7, 3, 3.25, style="glazed")]},
        "5.02": {"tint": "brown", "string": 3.5, "spring": 2.55, "rise": 1.9, "front": [("post", 0.2, 6.6, 3), ("arch", 7.65, 15.0, 3)],
                 "upper": [carved(0.9, 3.0, 1, 3.6), carved(4.8, 6.9, 1, 3.6), windows([8.9, 15.75], 0.95, 4.95, 5.95), carved(9.55, 14.9, 4, 3.7)]},
        "5.01": {"tint": "dark", "wall": "cream", "string": 3.46, "spring": 1.9, "rise": 1.85, "front": [("arch", 0.0, 16.3, 7)],
                 "upper": [windows([0.95, 15.25], 0.95, 4.65, 5.6), small([3.2, 13.2], 1.05, 3.6, 4.65, 5.6), carved(4.7, 12.3, 6, 3.55)]},
    },
    "Portal de Confituría": {
        "6.04": {"tint": "maroon", "string": 3.55, "spring": 1.8, "rise": 1.9, "front": [("arch", 1.15, 14.1, 5), ("arch", 15.1, 18.55, 1)],
                 "upper": [carved(0.0, 19.25, 12, 3.65, style="gallery")]},
        "6.03": {"tint": "natural", "string": 3.26, "spring": 1.6, "rise": 1.9, "wall": "cream", "front": [("arch", 0.6, 4.6, 1)],
                 "upper": [small([2.5], 2.3, 3.4, 4.45, 5.4)]},
        "6.02": {"tint": "blue", "string": 3.36, "spring": 1.75, "rise": 1.8, "front": [("arch", 0.5, 21.2, 8)],
                 "upper": [small([2.0, 7.65, 12.1, 18.75], 1.95, 3.75, 4.95, 6.3)]},
        "6.01": {"tint": "brown", "string": 4.25, "spring": 2.07, "rise": 1.9, "front": [("arch", 1.2, 4.1, 1)],
                 "upper": [carved(0.0, 5.65, 4, 4.3)]},
    },
    "Portal de Panes": {
        "7.01a": {"tint": "dark", "string": 5.0, "spring": 3.1, "rise": 1.9, "front": [("arch", 0.95, 17.1, 6)],
                  "upper": [carved(-0.5, 4.2, 3, 5.05), small([5.5, 6.9, 9.5, 10.9, 13.5, 14.9], 1.0, 5.2, 6.1, 7.25)],
                  "attic": windows([1.8, 3.5, 6.0, 7.7, 10.2, 11.9, 14.0, 15.5], 0.9, 9.15, 10.7)},
        "7.01b": {"tint": "brown", "string": 4.1, "spring": 2.2, "rise": 2.2, "front": [("arch", 0, 16.5, 6)],
                  "upper": [small([1.4, 4.1, 12.2, 14.9], 1.05, 4.35, 5.3, 6.5), carved(5.6, 11.0, 4, 4.2, style="closed")]},
        "7.02": {"tint": "honey", "string": 3.97, "spring": 2.17, "rise": 2.7, "front": [("arch", 0, 7.9, 3)],
                 "upper": [carved(0.2, 7.7, 5, 4.05)]},
        "7.03": {"tint": "mahogany", "string": 3.8, "spring": 2.15, "rise": 2.7, "wall": "cream", "front": [("arch", 0, 8.5, 3)],
                 "upper": [carved(1.35, 7.8, 4, 3.9, style="arched")]},
        "7.04": {"tint": "dark", "string": 3.5, "spring": 2.1, "rise": 2.4, "front": [("arch", 0, 6.1, 2)],
                 "upper": [carved(1.1, 5.3, 3, 3.6, style="closed")]},
        "7.05": {"tint": "natural", "string": 3.97, "spring": 2.08, "rise": 2.4, "front": [("arch", 0, 6.5, 2)],
                 "upper": [carved(0.3, 6.25, 4, 4.0)]},
        "7.06": {"tint": "dark", "string": 3.82, "spring": 2.1, "rise": 2.7, "front": [("arch", 0, 15.3, 5)],
                 "upper": [carved(0.75, 14.7, 5, 3.9, style="open", doors=[3.1, 6.6, 10.1, 13.6])]},
    },
    "Portal de la Compañía": {  # not in the survey: proportions from a photograph
        "10.01": {"tint": "black", "string": 4.5, "spring": 2.75, "rise": 1.7, "hips": (True, True), "front": [("arch", 0.9, 4.7, 1), ("arch", 4.9, 35.8, 12)],
                  # The crowd hides the limits of the opening by the small door and the last few windows.
                  "seat": [(1.0, 20.6), (25.2, 35.7)],
                  "plain": {"gate": (6.1, 1.48, 2.32), "coping": [(0, 1.68), (23, 2.07), (36.87, 2.16)],
                            "openings": [(21.7, 1.15, 0, 2.03), (26, 0.65, 1.02, 0.79), (29, 0.65, 1.02, 0.79),
                                         (24.5, 0.31, 3.15, 0.89), (28, 0.31, 3.15, 0.89), (31.5, 0.31, 3.15, 0.89), (35, 0.31, 3.15, 0.89)],
                            "pilasters": [13.6, 17.3, 21, 24, 27.5, 31, 34.5]},
                  "upper": [windows([1.9, 13.75, 24.55], 1.1, 5.35, 7.0, grille=True), carved(3.5, 12.9, 3, 4.6, style="rail"), carved(14.6, 23.8, 3, 4.6, style="rail"), carved(25.3, 34.5, 3, 4.6, style="rail")], "attic": windows([], 0.6, 9.0, 9.5)},
    },
    "Portal de Harinas": {
        "8.02": {"tint": "dark", "string": 3.92, "spring": 2.05, "rise": 2.25, "front": [("arch", 1.4, 15.2, 5)],
                 "upper": [carved(1.65, 7.15, 4, 4.0), small([8.65, 11.3, 14.1], 1.4, 4.1, 4.95, 6.15)]},
        "8.01": {"tint": "natural", "string": 3.46, "spring": 1.9, "rise": 2.5, "front": [("arch", 1.2, 11.05, 4)],
                 "upper": [carved(4.6, 7.6, 1, 3.5), small([2.2, 9.75], 1.3, 3.8, 4.7, 5.85)]},
    },
}
START = 9.9  # Carnes: the street before it, Calle Suecia, is open


class Model:
    def __init__(self):
        self.parts = {}
        self.random = np.random.default_rng(1650)
        self.lift = 0.0  # added to every height, so a building can be described from its own street level
        self.tint = {}  # material -> colour multiplier

    def add(self, material, v, n, uv, faces, colour=None):
        part = self.parts.setdefault(material, {"v": [], "n": [], "uv": [], "f": [], "c": [], "count": 0})
        v = np.asarray(v, float) + [0, self.lift, 0]
        colour = self.tint.get(material) if colour is None else colour
        part["v"].append(v)
        part["n"].append(np.asarray(n, float))
        part["uv"].append(np.asarray(uv, float) / SCALE[material])
        part["f"].append(np.asarray(faces) + part["count"])
        part["c"].append(np.ones((len(v), 3)) if colour is None else np.broadcast_to(colour, (len(v), 3)))
        part["count"] += len(v)

    def quad(self, material, corners, normal, uv, colour=None):
        self.add(material, corners, np.tile(normal, (4, 1)), uv, [[0, 1, 2], [0, 2, 3]], colour)

    def box(self, material, t0, t1, u0, u1, d0, d1, skip=""):
        """Axis-aligned box. Texture runs along the longest side, so wood grain follows the beam."""
        lo, hi = np.array([t0, u0, d0], float), np.array([t1, u1, d1], float)
        longest = int(np.argmax(hi - lo))
        shift = self.random.random(2) * 3 if material == "wood" else np.zeros(2)
        for axis, names in enumerate(("lr", "bu", "fk")):  # left right, bottom up, front back
            others = [k for k in range(3) if k != axis]
            if longest in others and others[0] != longest and material == "wood":
                others.reverse()
            elif material != "wood" and axis == 0:
                others = [2, 1]
            for side, name in enumerate(names):
                if name in skip:
                    continue
                corners = np.zeros((4, 3))
                corners[:, axis] = (lo, hi)[side][axis]
                corners[:, others[0]] = [lo[others[0]], hi[others[0]], hi[others[0]], lo[others[0]]]
                corners[:, others[1]] = [lo[others[1]], lo[others[1]], hi[others[1]], hi[others[1]]]
                normal = np.zeros(3)
                normal[axis] = side * 2 - 1
                self.quad(material, corners, normal, corners[:, others] + shift)

    def slab(self, material, polygon, d0, d1, back=True):
        """A wall drawn in elevation (t, u), with openings, extruded from d0 to d1."""
        for poly in getattr(polygon, "geoms", [polygon]):
            if poly.geom_type != "Polygon" or poly.area < 1e-5:
                continue
            poly = orient(poly)
            rings = [np.asarray(r.coords)[:-1] for r in (poly.exterior, *poly.interiors)]
            flat = np.concatenate(rings)
            tri = triangulate_float64(flat, np.cumsum([len(r) for r in rings]).astype(np.uint32)).reshape(-1, 3)
            for d, sign in ((d0, -1), (d1, 1))[: 2 if back else 1]:
                self.add(material, np.column_stack([flat, np.full(len(flat), d)]), np.tile([0, 0, sign], (len(flat), 1)), flat, tri)
            for ring in rings:
                a, b = ring, np.roll(ring, -1, 0)
                run = np.concatenate([[0], np.cumsum(np.hypot(*(b - a).T))])
                edge = b - a
                length = np.maximum(np.hypot(*edge.T), 1e-9)
                normals = np.column_stack([edge[:, 1] / length, -edge[:, 0] / length, np.zeros(len(a))])
                v = np.stack([np.c_[a, np.full(len(a), d0)], np.c_[b, np.full(len(a), d0)], np.c_[b, np.full(len(a), d1)], np.c_[a, np.full(len(a), d1)]], 1)
                uv = np.stack([np.c_[run[:-1], np.zeros(len(a))], np.c_[run[1:], np.zeros(len(a))], np.c_[run[1:], np.full(len(a), d1 - d0)], np.c_[run[:-1], np.full(len(a), d1 - d0)]], 1)
                start = np.arange(len(a))[:, None] * 4
                self.add(material, v.reshape(-1, 3), np.repeat(normals, 4, 0), uv.reshape(-1, 2), np.concatenate([start + [0, 1, 2], start + [0, 2, 3]]))

    def turned(self, material, t, d, profile, sides=12):
        """A turned post or column: profile = [(radius, u)], going up the outside (and down the inside of a bowl)."""
        profile = np.asarray(profile, float)
        angle = np.linspace(0, 2 * np.pi, sides + 1)
        r, u = profile.T
        dr, du = np.gradient(r), np.gradient(u)
        size = np.hypot(dr, du) + 1e-9
        out, up = np.where(size > 1e-6, du / size, 1.0), -dr / size
        v = np.stack([t + np.outer(r, np.cos(angle)), np.outer(u, np.ones(sides + 1)), d + np.outer(r, np.sin(angle))], 2)
        n = np.stack([np.outer(out, np.cos(angle)), np.outer(up, np.ones(sides + 1)), np.outer(out, np.sin(angle))], 2)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        uv = np.stack([np.outer(u, np.ones(sides + 1)), np.outer(np.ones(len(r)), angle * r.max())], 2) + self.random.random(2) * 2
        i = np.arange((len(r) - 1) * (sides + 1)).reshape(len(r) - 1, sides + 1)[:, :-1].ravel()
        faces = np.concatenate([np.c_[i, i + 1, i + sides + 2], np.c_[i, i + sides + 2, i + sides + 1]])
        self.add(material, v.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), faces)

    def tiles(self, t0, t1, eave, ridge, d0, d1, hips=(False, False), coarse=1):
        """Clay barrel tiles as real geometry on a slope from (eave, d0) up to (ridge, d1).

        coarse=2 draws tiles twice the size, for slopes seen only from far away.
        """
        pitch, course = 0.23 * coarse, 0.42 * coarse
        count = max(1, round((t1 - t0) / pitch))
        pitch = (t1 - t0) / count
        run = np.array([ridge - eave, d1 - d0])
        length = np.hypot(*run)
        up, out = run / length, np.array([abs(run[1]), -run[0] * np.sign(run[1])]) / length  # along the slope, away from it (u, d)
        phase = np.array([0, 0.24, 0.5, 0.76])
        height = np.array([-0.045, 0.05, 0.07, 0.05])
        across = np.concatenate([(np.arange(count)[:, None] + phase).ravel(), [count]]) * pitch
        bump = np.concatenate([np.tile(height, count), height[:1]])
        for r in range(int(np.ceil(length / course))):
            s0, s1 = r * course, min((r + 1) * course + 0.05, length)
            inset = (s0 / length) * abs(run[1])  # hipped ends slope back at the same rate as the front
            limit = (across >= (inset if hips[0] else 0) - 0.01) & (across <= t1 - t0 - (inset if hips[1] else 0) + 0.01)
            a, h = across[limit], bump[limit]
            if len(a) < 5:
                break
            strip = [np.column_stack([t0 + a, eave + up[0] * s + out[0] * (h + e), d0 + up[1] * s + out[1] * (h + e)]) for s, e in ((s0, 0.035), (s1, 0.0))]
            slope = np.gradient(h, a)
            normal = np.column_stack([-slope, np.full(len(a), out[0]), np.full(len(a), out[1])])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            which = np.minimum((a / pitch + 1e-6).astype(int), count)
            shade = self.random.uniform(0.62, 1.05, count + 1)[which]
            warm = self.random.uniform(-0.025, 0.025, count + 1)[which]
            colour = np.column_stack([shade * 0.40, shade * (0.205 + warm), shade * (0.13 + warm)])
            k = np.arange(len(a) - 1)
            faces = np.concatenate([np.c_[k, k + 1, k + 1 + len(a)], np.c_[k, k + 1 + len(a), k + len(a)]])
            uv = np.concatenate([np.c_[a, np.full(len(a), s0)], np.c_[a, np.full(len(a), s1)]])
            self.add("tile", np.concatenate(strip), np.tile(normal, (2, 1)), uv, faces, np.tile(colour, (2, 1)))

    def hip(self, edge, side, eave, front, ridge_d, rate):
        """The triangle of tiles closing a roof end; side is -1 on the left, 1 on the right."""
        steps = int((ridge_d - front) / 0.23)
        for k in range(steps):
            reach = (k + 0.5) * (ridge_d - front) / steps
            for d in (front + reach, 2 * ridge_d - front - reach):
                colour = np.array([0.40, 0.205, 0.13]) * self.random.uniform(0.62, 1.05)
                w, top = 0.115, eave + rate * reach
                v = [[edge, eave, d - w], [edge, eave + 0.09, d], [edge, eave, d + w], [edge - side * reach, top, d - w], [edge - side * reach, top + 0.09, d], [edge - side * reach, top, d + w]]
                n = np.array([[side * 0.25, 0.7, -0.6], [side * 0.25, 1, 0], [side * 0.25, 0.7, 0.6]] * 2)
                self.add("tile", v, n / np.linalg.norm(n, axis=1, keepdims=True), [[p[0], p[2]] for p in v], [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]], colour)

    def cap(self, p, q):
        """Rounded tiles covering the edge between two roof slopes."""
        p, q = np.array(p, float), np.array(q, float)
        length = np.linalg.norm(q - p)
        along = (q - p) / length
        side = np.cross(along, [0, 1, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, along)
        angle = np.linspace(-1.5, 1.5, 6)
        out = np.sin(angle)[:, None] * side + np.cos(angle)[:, None] * up
        k = np.arange(5)
        for s in np.arange(0, length, 0.42):
            v = np.concatenate([p + along * x + out * r for x, r in ((s, 0.19), (min(s + 0.45, length), 0.165))])
            colour = np.array([0.40, 0.21, 0.135]) * self.random.uniform(0.7, 1.0)
            self.add("tile", v, np.concatenate([out, out]), v[:, [0, 2]], np.concatenate([np.c_[k, k + 1, k + 7], np.c_[k, k + 7, k + 6]]), colour)

    def ridge(self, t0, t1, u, d):
        cap = np.linspace(-0.12, 0.12, 5)
        rise = 0.09 * np.sqrt(np.maximum(0, 1 - (cap / 0.13) ** 2))
        k = np.arange(4)
        for t in np.arange(t0, t1 - 0.2, 0.42):
            v = np.array([[x, u + 0.05 + r, d + c] for x in (t, t + 0.44) for c, r in zip(cap, rise)])
            n = np.array([[0, 0.3 + r * 8, c * 6] for _ in range(2) for c, r in zip(cap, rise)])
            colour = np.array([0.40, 0.21, 0.135]) * self.random.uniform(0.7, 1.0)
            self.add("tile", v, n / np.linalg.norm(n, axis=1, keepdims=True), v[:, [0, 2]], np.concatenate([np.c_[k, k + 1, k + 6], np.c_[k, k + 6, k + 5]]), colour)

    def meshes(self, name, sector, textures):
        """Finished meshes in glTF axes (z = south), one per material."""
        out = {}
        for material, part in self.parts.items():
            v, n = np.concatenate(part["v"]), np.concatenate(part["n"])
            faces, uv, c = np.concatenate(part["f"]), np.concatenate(part["uv"]), np.concatenate(part["c"])
            ground = sector.at(v[:, 0], v[:, 2])
            world = np.column_stack([ground[:, 0], v[:, 1], -ground[:, 1]])
            east, north = (n[:, [0]] * sector.along + n[:, [2]] * sector.back).T
            normals = np.column_stack([east, n[:, 1], -north])
            a, b, d = (world[faces[:, k]] for k in range(3))
            wrong = (np.cross(b - a, d - a) * normals[faces].sum(1)).sum(1) < 0
            faces[wrong] = faces[wrong][:, ::-1]
            mesh = trimesh.Trimesh(world, faces, vertex_normals=normals, process=False)
            mesh.visual = trimesh.visual.TextureVisuals(uv, material=surface(material, textures))
            if material in GAIN:
                c = c / np.array(GAIN[material]) ** 2.2
            if (c != 1).any():
                mesh.visual.vertex_attributes["color"] = np.c_[(c * 255).clip(0, 255), np.full(len(c), 255)].astype(np.uint8)
            out[f"{name}_{material}"] = mesh
        return out


SURFACES = {}
# Vertex colours can only darken. These pictures are stored brighter and darkened again, which leaves room for paler tints.
GAIN = {"plaster": (1.05, 1.07, 1.11), **{name: (1.3, 1.3, 1.3) for name in ("smooth", "stone", "inca", "poly", "rubble", "roof")}}


def brighter(image, gain):
    return image if gain is None else Image.fromarray((np.asarray(image.convert("RGB")) * np.array(gain)).round().clip(0, 255).astype(np.uint8))


def surface(name, textures):
    """One shared material per name, so each picture is stored once."""
    if name not in SURFACES:
        pbr = trimesh.visual.material.PBRMaterial
        if name == "glass":
            SURFACES[name] = pbr(name=name, baseColorFactor=[5, 7, 9, 255], metallicFactor=0.0, roughnessFactor=0.08)
        else:
            SURFACES[name] = pbr(
                name=name, metallicFactor=0.0, roughnessFactor={"wood": 0.7, "smooth": 0.8, "metal": 0.45}.get(name, 0.9),
                baseColorTexture=brighter(Image.open(textures / f"{name}.jpg"), GAIN.get(name)), normalTexture=Image.open(textures / f"{name}_normal.jpg"), doubleSided=name == "tile",
            )
    return SURFACES[name]


def arch(centre, half, spring, rise, base=0.0):
    a = np.linspace(0, np.pi, 17)
    return Polygon([(centre + half, base), *np.column_stack([centre + half * np.cos(a), spring + rise * np.sin(a)]), (centre - half, base)])


def balusters(m, t0, t1, u0, u1, d, gap=0.14, r=0.035):
    h = u1 - u0
    if getattr(m, "coarse", False):  # side streets: square ones, further apart
        for t in np.arange(t0 + 0.1, t1, 0.2):
            m.box("wood", t - r * 0.8, t + r * 0.8, u0, u1, d - r * 0.8, d + r * 0.8, "bu")
        return
    for t in np.arange(t0 + gap / 2, t1, gap):
        m.turned("wood", t, d, [(r * 0.7, u0), (r * 0.7, u0 + h * 0.12), (r * 1.25, u0 + h * 0.3), (r * 0.55, u0 + h * 0.55), (r * 1.0, u0 + h * 0.8), (r * 0.7, u1)], 6)


def door(m, centre, half, u0, u1, d, columns=2, rows=4):
    """Panelled wooden shutters set 15 cm into a wall whose face is at d."""
    face = d + 0.15
    m.box("wood", centre - half, centre + half, u0, u1, face, face + 0.05, "k")
    w, h = 2 * half / columns, (u1 - u0) / rows
    for i in range(columns):
        for j in range(rows):
            t, u = centre - half + i * w, u0 + j * h
            m.box("wood", t + 0.07, t + w - 0.07, u + 0.07, u + h - 0.07, face - 0.035, face, "k")


def window(m, centre, half, u0, u1, d, bars=(1, 2)):
    m.box("glass", centre - half, centre + half, u0, u1, d + 0.1, d + 0.12, "k")
    for k in range(bars[0] + 2):
        t = centre - half + k * 2 * half / (bars[0] + 1)
        m.box("wood", t - 0.03, t + 0.03, u0, u1, d + 0.04, d + 0.1, "k")
    for k in range(bars[1] + 2):
        u = u0 + k * (u1 - u0) / (bars[1] + 1)
        m.box("wood", centre - half, centre + half, u - 0.03, u + 0.03, d + 0.045, d + 0.1, "k")


def shop_window(m, c, half, u0, u1, d, inside):
    """A lit shop behind a dark frame; inside picks one of the four drawn interiors."""
    m.quad("shop", [[c - half, u0, d + 0.12], [c + half, u0, d + 0.12], [c + half, u1, d + 0.12], [c - half, u1, d + 0.12]], [0, 0, -1], [[(inside + a) / 4, b] for a, b in ((0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98))])
    for t in (c - half, c + half - 0.05):
        m.box("wood", t, t + 0.05, u0, u1, d + 0.03, d + 0.12, "bk")
    for u in (u0, u1 - 0.05, u1 - 0.45):
        m.box("wood", c - half, c + half, u, u + 0.05, d + 0.03, d + 0.12, "k")


def front_openings(unit):
    """The unit's bays as (kind, from, to, bays, start of the building) in sector coordinates."""
    return [(kind, unit["from"] + a, unit["from"] + b, bays) for kind, a, b, bays in unit["front"]]


def panel_gate(m, c, half, foot, head, d):
    """Pairs of small panels above and below the two broad rows."""
    m.tint["wood"] = TINTS["maroon"]
    h = (head - foot) / 7
    for a in (c - half, c):
        m.box("wood", a, a + half, foot, head, d, d + 0.05, "k")
        for j, y in enumerate((0, 1, 2, 3.5, 5, 6)):
            large = j in (2, 3)
            w = half / (2 if large else 4)
            for x in np.arange(2 if large else 4) * w + a:
                u, v = foot + y * h, foot + (y + (1.5 if large else 1)) * h
                m.box("wood", x + 0.045, x + w - 0.045, u + 0.05, v - 0.05, d - 0.035, d, "k")
                m.box("wood", x + 0.07, x + w - 0.07, u + 0.08, v - 0.08, d - 0.05, d - 0.035, "k")
    m.tint["wood"] = TINTS["dark"]
    m.box("wood", c - 0.015, c + 0.015, foot, head, d - 0.02, d, "k")


def plain_walk(m, unit, floor, solids):
    """Dressed courses, a stepped coping and a flat arch over the carriage gate."""
    spec, d = unit["plain"], WALKWAY
    a, b, top, low = unit["from"], unit["to"], unit["string"], unit["low"]
    own = m.tint.copy()
    wall = box(a, low, b, top)
    c, half, tall = spec["gate"]
    c += a
    head = floor(c) + tall
    wall = wall.difference(box(c - half, low - 1, c + half, head))
    panel_gate(m, c, half, floor(c + half) - 0.06, head, d + 0.17)
    for t, width, sill, height in spec["openings"]:
        t += a
        foot = floor(t) + sill if sill else low - 1
        u = floor(t) + sill + height
        hole = box(t - width / 2, foot, t + width / 2, u)
        wall = wall.difference(hole)
        m.tint["wood"] = TINTS["black"]
        if sill:
            m.slab("wood", hole, d + 0.16, d + 0.18, back=False)
        else:
            door(m, t, width / 2, floor(t) - 0.12, u, d)
    # The long descent is steeper here than in the photographs.
    shoulder, crown = half + 0.95, half + 0.42
    first, *rest = [(a + t, floor(a + t) + h) for t, h in spec["coping"]]

    def steps(sign):
        x, y = c + sign * shoulder, c + sign * crown
        return [(x, head - 0.28), (x, head + 0.09), (y, head + 0.09), (y, head + 0.65)]

    edge = [first, *steps(-1), *steps(1)[::-1], *rest]
    base = Polygon([(a, low - 1), (b, low - 1), *edge[::-1]])
    m.slab("plaster", wall.difference(base), d, d + 0.25, back=False)
    stone = wall.intersection(base)
    m.tint["smooth"] = (1.25, 1.2, 1.18)
    m.slab("smooth", stone, d - 0.02, d + 0.25, back=False)
    m.slab("smooth", LineString(edge).buffer(0.075, cap_style="flat", join_style="mitre"), d - 0.095, d, back=False)
    # Thin pale joints between flush blocks. Only the faces need drawing.
    random = np.random.default_rng(10)
    field = stone.difference(box(c - crown, head, c + crown, head + 0.65))
    for u in np.arange(head, low, -0.36):
        x = a - random.uniform(0, 0.85)
        while x < b:
            end = x + random.uniform(0.62, 1.15)
            cut = field.intersection(box(x, u - 0.35, end - 0.01, u))
            for p in getattr(cut, "geoms", [cut]):
                if p.geom_type == "Polygon" and p.area > 0.001:
                    q = np.asarray(p.exterior.coords)[:-1]
                    tri = triangulate_float64(q, np.array([len(q)], np.uint32)).reshape(-1, 3)
                    tone = random.uniform(0.75, 1.08) * np.array([1, 0.94, 0.99])
                    m.add("smooth", np.c_[q, np.full(len(q), d - 0.03)], np.tile([0, 0, -1], (len(q), 1)), q, tri, tone)
            x = end
    for i in range(-5, 6):
        x, y = (i - 0.48) / 5.5, (i + 0.48) / 5.5
        m.tint["smooth"] = (1, 0.94, 0.99) if i % 2 else (0.92, 0.87, 0.9)
        wedge = Polygon([(c + x * half, head), (c + y * half, head), (c + y * crown, head + 0.62), (c + x * crown, head + 0.62)])
        m.slab("smooth", wedge, d - 0.045, d, back=False)
    for t in spec["pilasters"]:
        t += a
        m.box("plaster", t - 0.11, t + 0.11, np.interp(t, *zip(*edge)), top, d - 0.09, d, "buk")
    for t in np.arange(a + 2, b, 4.8):
        m.box("metal", t - 0.12, t + 0.12, top - 0.05, top, 1.78, 2.02, "u")
        m.box("lamp", t - 0.075, t + 0.075, top - 0.18, top - 0.05, 1.825, 1.975, "u")
    m.tint = own
    solids.append(box(a, d - 0.03, b, BACK))


def ground_floor(m, unit, street, solids, ends, inner):
    """Arches or posts, the walkway behind them and the shop wall. street(t) = floor height above m.lift."""
    t0, t1, top, spring = unit["from"], unit["to"], unit["string"], unit["spring"]
    low = min(street(t0), street(t1)) - 0.5
    spans, wall = front_openings(unit), box(t0, low, t1, top)
    seats = [(t0 + a, t0 + b) for a, b in unit.get("seat", [])]
    seat = lambda t: street(t) + 0.24 + 0.2 * (t - t0) / (t1 - t0)
    for a, b in seats:
        ts = np.linspace(a, b, round(b - a) + 1)
        m.slab("stone", Polygon([(a, low), (b, low), *[(t, seat(t) - 0.12) for t in ts[::-1]]]), 0, WALL)
        m.slab("smooth", Polygon([*[(t, seat(t) - 0.12) for t in ts], *[(t, seat(t)) for t in ts[::-1]]]), -0.025, WALL + 0.025)
        solids.append(box(a, -0.025, b, WALL + 0.025))
    for kind, start, end, bays in spans:
        pitch = (end - start) / bays
        columns = [start + k * pitch for k in range(1, bays)]
        # A bay that runs up to the neighbour's shares a column with it; the left-hand building draws it.
        joined_left = start - t0 < 0.3 and t0 > ends[0] + 0.1
        joined_right = t1 - end < 0.45 and t1 < ends[1] - 0.1 and unit["next_open"]
        edges = (start - (0.4 if joined_left else 0), end + (0.5 if joined_right else 0))
        if joined_right:
            columns.append(t1)
        if kind == "post":
            wall = wall.difference(box(edges[0], low - 1, edges[1], top + 1))
            m.box("wood", max(t0, start), min(t1, end), top - 0.24, top, 0.04, WALL)
            m.box("plaster", max(t0, start), min(t1, end), top - 0.02, top + 0.02, 0.0, WALL)
            for t in columns:
                base = street(t)
                m.box("smooth", t - 0.27, t + 0.27, base - 0.3, base + 0.16, WALL / 2 - 0.27, WALL / 2 + 0.27, "b")
                m.turned("smooth", t, WALL / 2, [(0.24, base + 0.16), (0.25, base + 0.22), (0.19, base + 0.3), (0.175, base + 0.4), (0.155, top - 0.72), (0.2, top - 0.66), (0.2, top - 0.6)], 14)
                m.slab("smooth", Polygon([(t - 0.24, top - 0.6), (t + 0.24, top - 0.6), (t + 0.5, top - 0.36), (t + 0.5, top - 0.24), (t - 0.5, top - 0.24), (t - 0.5, top - 0.36)]), WALL / 2 - 0.2, WALL / 2 + 0.2)
                solids.append(box(t - 0.22, WALL / 2 - 0.22, t + 0.22, WALL / 2 + 0.22))
            continue
        for other, a, _, _ in spans:  # one column between arches of different widths
            if other == "arch" and 0 <= a - end < 0.3:
                columns.append((end + a) / 2)
                wall = wall.difference(box(end - 0.3, low - 1, a + 0.3, spring))
        half = pitch / 2 - 0.17
        rise = min(half * 1.06, top - 0.25 - spring)
        for k in range(bays):
            c = start + (k + 0.5) * pitch
            wall = wall.difference(arch(c, half, spring, rise, low - 1))
        # The strips left between arches below the spring line are replaced by round columns.
        wall = wall.difference(box(edges[0] if joined_left else start + 0.3, low - 1, edges[1] if joined_right else end - 0.3, spring))
        for k in range(bays):  # projecting ring of voussoirs
            c = start + (k + 0.5) * pitch
            ring = arch(c, half + 0.24, spring, rise + 0.24, spring).difference(arch(c, half, spring, rise, spring - 1))
            m.slab("smooth", ring.intersection(box(c - pitch / 2, spring, c + pitch / 2, top)), -0.04, 0.0, back=False)
        for t in columns:
            base = seat(t) if any(a <= t <= b for a, b in seats) else street(t)
            cap = min(spring, unit["next_spring"]) if t == t1 else spring
            m.box("smooth", t - 0.27, t + 0.27, base - 0.3, base + 0.16, WALL / 2 - 0.27, WALL / 2 + 0.27, "b")
            m.turned("smooth", t, WALL / 2, [(0.25, base + 0.16), (0.26, base + 0.21), (0.2, base + 0.27), (0.22, base + 0.31), (0.175, base + 0.36), (0.17, base + (cap - base) * 0.6), (0.155, cap - 0.3), (0.18, cap - 0.27), (0.16, cap - 0.24), (0.21, cap - 0.12), (0.25, cap - 0.09)], 14)
            m.box("smooth", t - 0.26, t + 0.26, cap - 0.09, max(spring, unit["next_spring"] if t == t1 else spring) + 0.01, WALL / 2 - 0.27, WALL / 2 + 0.27)
            solids.append(box(t - 0.22, WALL / 2 - 0.22, t + 0.22, WALL / 2 + 0.22))
    m.slab("stone", wall, 0, WALL)
    # What is still solid at street level is a pier.
    for piece in getattr(wall.intersection(box(t0, low, t1, low + 0.4)), "geoms", [wall.intersection(box(t0, low, t1, low + 0.4))]):
        if piece.area > 0.02:
            a, _, b, _ = piece.bounds
            if b - a > 0.45 and any(kind == "arch" for kind, *_ in spans):
                m.box("smooth", a, b + 0.03, spring - 0.08, spring + 0.04, -0.05, WALL + 0.05)
            solids.append(box(a, 0, max(b, a + 0.3), WALL))
    m.box("smooth", t0, t1, top - 0.13, top, -0.09, 0.0, "k")
    # Ceiling and inner wall.
    m.quad("plaster", [[t0, top, WALL], [t1, top, WALL], [t1, top, WALKWAY], [t0, top, WALKWAY]], [0, -1, 0], [[t0, 0], [t1, 0], [t1, 3], [t0, 3]])
    if "plain" in unit:
        return plain_walk(m, unit, inner, solids)
    for t in np.arange(t0 + 0.4, t1, 0.85):
        m.box("plaster" if unit["name"].split(".")[0] in WHITE_SHOPS else "wood", t - 0.07, t + 0.07, top - 0.16, top, WALL, WALKWAY, "ufk")
    # The Mantas walkway turns into the first bay of Comercio.
    shop_start = MANTAS if unit["name"] == "5.07" else t0
    shop, count = box(shop_start, low, t1, top), 0
    sector, own = unit["name"].split(".")[0], m.tint.get("wood")
    white, colours = WHITE_SHOPS.get(sector), SHOP_DOORS.get(sector, ("brown", "natural", "dark", "brown"))
    offset = int(t0)  # so that neighbours differ
    for _, start, end, bays in spans:
        pitch = (end - start) / bays
        for k in range(bays):
            c, count = start + (k + 0.5) * pitch, count + 1
            if c < shop_start:
                continue
            floor = street(c)
            head = min(2.7, top - floor - 0.45)
            m.tint["wood"] = TINTS[colours[(count + offset) % len(colours)]]
            pick = (count * 7 + offset * 3) % 11
            glazed = pick > 6 if count % 2 else pick > 1  # most windows are shop windows, some doors stand open
            half, foot = (0.75, floor) if count % 2 else (0.95 if white is not None or glazed else 0.7, floor + (0.6 if glazed else 0.95))
            half = min(half, pitch / 2 - 0.25)
            if glazed:
                m.tint["wood"] = TINTS["black"]
            if white is not None:  # dressed stone around each opening
                ring = box(c - half - 0.22, foot - (0 if count % 2 else 0.18), c + half + 0.22, floor + head + 0.22).difference(box(c - half, low - 1 if count % 2 else foot, c + half, floor + head - (0 if count % 2 else 0.1)))
                m.slab("smooth", ring, WALKWAY - 0.04, WALKWAY, back=False)
            if count % 2:
                shop = shop.difference(box(c - 0.75, low - 1, c + 0.75, floor + head))
                if glazed:
                    shop_window(m, c, 0.75, floor + 0.02, floor + head, WALKWAY, 3 if pick % 2 else pick % 3)
                else:
                    door(m, c, 0.75, floor + 0.02, floor + head, WALKWAY)
            else:
                shop = shop.difference(box(c - half, foot, c + half, floor + head - 0.1))
                if glazed:
                    shop_window(m, c, half, foot, floor + head - 0.1, WALKWAY, pick % 3)
                elif white is not None:
                    window(m, c, half, foot, floor + head - 0.1, WALKWAY, (1, 0))
                else:
                    door(m, c, half, foot, floor + head - 0.1, WALKWAY, 2, 2)
    m.tint["wood"] = own
    if white is None:
        m.slab("stone", shop, WALKWAY, WALKWAY + 0.25, back=False)
    else:
        ts = np.linspace(t0, t1, 12)
        foot = Polygon([(t0, low), (t1, low), *[(t, street(t) + white) for t in ts[::-1]]]) if white else Polygon()
        m.slab("plaster", shop.difference(foot), WALKWAY, WALKWAY + 0.25, back=False)
        if white:
            m.slab("stone", shop.intersection(foot), WALKWAY - 0.03, WALKWAY + 0.25, back=False)
    solids.append(box(shop_start, WALKWAY, t1, BACK))


def stone_end(m, unit, floor, solids):
    """Gable-end wall of Portal de la Compañía: one wide arch into the walkway and a small window above."""
    from church import Stone, graft

    # At the uphill end the arch has to flatten to fit under the ceiling.
    end, deep, spring = Stone(), WALKWAY + 0.6, unit["string"] - 1.2
    c, half = deep / 2, 1.3  # here "t" runs along the end wall
    window = arch(c, 0.4, 6.2, 0.4, 5.3)
    wall = box(0, floor - 0.8, deep, unit["eave"] + 0.05).difference(arch(c, half, spring, 0.85, floor - 1)).difference(window)
    end.slab("stone", wall, -0.35, 0.12)
    end.slab("glass", window, -0.05, -0.03, back=False)
    end.slab("smooth", arch(c, half + 0.32, spring, 1.1, floor).difference(arch(c, half, spring, 0.85, floor - 1)), -0.4, -0.35, back=False)
    end.slab("smooth", arch(c, 0.56, 6.2, 0.56, 5.15).difference(window), -0.4, -0.35, back=False)
    end.box("smooth", 0, deep, unit["string"] - 0.13, unit["string"], -0.44, -0.35, "k")
    # The opposite end also has an arch across the walk.
    far = Stone()
    far.slab("stone", box(0, unit["low"], deep, unit["string"]).difference(arch(c, half, 2.15, half, unit["low"] - 1)), -0.04, 0.36)
    graft(m, far, unit["to"], 0, np.pi / 2)
    solids += [box(unit["to"] - 0.36, d, unit["to"] + 0.04, d + c - half) for d in (0, c + half)]
    graft(m, end, 0, deep, -np.pi / 2)
    solids += [box(-0.35, 0, 0.1, c - half), box(-0.35, c + half, 0.1, deep)]


def walkway(m, t0, t1, street_at):
    """Paving that follows the slope of the street."""
    ts, ds = np.linspace(t0, t1, max(2, int((t1 - t0) / 1.2))), np.linspace(-0.53, WALKWAY + 0.2, 7)
    t, d = np.meshgrid(ts, ds, indexing="ij")
    v = np.stack([t, street_at(t, d) + 0.03, d], 2).reshape(-1, 3)
    i = (np.arange(len(ts) - 1)[:, None] * len(ds) + np.arange(len(ds) - 1)).ravel()
    m.add("paving", v, np.tile([0, 1, 0], (len(v), 1)), v[:, [0, 2]], np.concatenate([np.c_[i, i + 1, i + len(ds) + 1], np.c_[i, i + len(ds) + 1, i + len(ds)]]))


def upper_wall(m, unit, material, openings, d=0.12):
    wall = box(unit["from"], unit["string"], unit["to"], unit["eave"])
    for o in openings:
        wall = wall.difference(o)
    m.slab(material, wall, d, d + 0.3, back=False)


def balcony_frame(m, a, b, u0, u1, reach, bays):
    """Floor beam, corner and intermediate posts, and brackets. Returns the post positions."""
    m.box("wood", a, b, u0, u0 + 0.12, -reach, 0.12)
    m.box("wood", a - 0.04, b + 0.04, u0 + 0.12, u0 + 0.22, -reach - 0.05, 0.12)
    for t in np.arange(a + 0.3, b, 0.75):
        m.box("wood", t - 0.06, t + 0.06, u0 - 0.16, u0, -reach + 0.05, 0.0, "uk")
    posts = np.linspace(a + 0.07, b - 0.07, bays + 1)
    for t in posts:
        m.box("wood", t - 0.06, t + 0.06, u0 + 0.2, u1, -reach, -reach + 0.12, "bu")
    m.box("wood", a, b, u1 - 0.12, u1, -reach - 0.02, -reach + 0.14)
    return posts


def ends(m, a, b, u0, u1, reach, solid):
    for t in (a, b - 0.05):
        if solid:
            m.box("wood", t, t + 0.05, u0, u1, -reach + 0.1, 0.12)
        else:
            m.box("wood", t, t + 0.06, u1 - 0.07, u1, -reach + 0.1, 0.12)
            for d in np.arange(-reach + 0.22, 0.05, 0.16):
                m.box("wood", t + 0.01, t + 0.05, u0, u1 - 0.05, d - 0.02, d + 0.02)


def upper_9_01(m, unit):
    """One balcony along the whole front: turned rail below, small arches above."""
    a, b, top = unit["from"], unit["to"], unit["eave"]
    doors = np.linspace(a + 1.6, b - 1.6, 6)
    upper_wall(m, unit, "plaster", [box(c - 0.45, 4.2, c + 0.45, 6.25) for c in doors])
    for c in doors:
        door(m, c, 0.45, 4.2, 6.25, 0.12, 2, 3)
    posts = balcony_frame(m, a, b, unit["string"] + 0.02, top, 0.85, 14)
    m.box("wood", a, b, 5.08, 5.17, -0.89, -0.7)
    m.box("wood", a, b, 6.66, 6.74, -0.86, -0.72)
    for p, q in zip(posts, posts[1:]):
        balusters(m, p + 0.06, q - 0.06, 4.26, 5.08, -0.79, 0.135)
        panel = box(p + 0.06, 6.74, q - 0.06, top - 0.12)
        n = 4
        w = (q - p - 0.12) / n
        for k in range(n):
            panel = panel.difference(arch(p + 0.06 + (k + 0.5) * w, w * 0.33, 7.0, 0.13, 6.76))
        m.slab("wood", panel, -0.81, -0.77)
    ends(m, a, b, 4.25, 5.12, 0.85, False)


def upper_9_02(m, unit):
    """Stone front with ten arched windows between small columns."""
    a, b = unit["from"] + 0.95, unit["to"] - 0.95
    pitch, holes = (b - a) / 10, []
    for k in range(10):
        c = a + (k + 0.5) * pitch
        holes.append(arch(c, pitch / 2 - 0.12, 5.88, 0.46, 4.72))
        m.slab("glass", arch(c, pitch / 2 - 0.12, 5.88, 0.46, 4.72), 0.3, 0.32, back=False)
        for t in (c - pitch / 2 + 0.15, c, c + pitch / 2 - 0.15):
            m.box("wood", t - 0.03, t + 0.03, 4.72, 5.9 if t != c else 6.3, 0.22, 0.29)
        for u in (4.76, 5.35, 5.88):
            m.box("wood", c - pitch / 2 + 0.12, c + pitch / 2 - 0.12, u - 0.035, u + 0.035, 0.215, 0.29)
        ring = arch(c, pitch / 2 - 0.01, 5.88, 0.6, 5.88).difference(arch(c, pitch / 2 - 0.12, 5.88, 0.46, 5))
        m.slab("smooth", ring, -0.03, 0.0, back=False)
    upper_wall(m, unit, "stone", holes, 0.0)
    for k in range(11):
        t = a + k * pitch
        m.turned("smooth", t, 0.0, [(0.12, 4.72), (0.12, 4.8), (0.08, 4.86), (0.075, 5.72), (0.11, 5.8), (0.12, 5.88)], 10)
    m.box("smooth", a - 0.1, b + 0.1, 4.6, 4.72, -0.12, 0.0, "k")


def upper_9_03(m, unit):
    """Enclosed balcony: carved panels, short turned rail, glazing, and a turned frieze."""
    a, b, top = unit["from"] + 0.05, unit["to"] - 1.15, unit["eave"]
    upper_wall(m, unit, "plaster", [])
    posts = balcony_frame(m, a, b, unit["string"] + 0.1, top, 0.8, 7)
    for u in (4.62, 5.03, 6.12, 6.2):
        m.box("wood", a, b, u, u + 0.07, -0.84, -0.68)
    for p, q in zip(posts, posts[1:]):
        p, q = p + 0.06, q - 0.06
        sunk(m, p, q, 4.2, 4.62, -0.74, -0.7)
        w = (q - p) / 3
        for k in range(3):
            fret(m, p + (k + 0.5) * w, 4.41, w * 0.4, 0.16, -0.74)
        balusters(m, p, q, 4.69, 5.03, -0.75, 0.13, 0.03)
        balusters(m, p, q, 6.27, top - 0.12, -0.75, 0.13, 0.03)
        m.box("glass", p, q, 5.1, 6.12, -0.73, -0.71)
        for t in np.linspace(p, q, 4)[1:-1]:
            m.box("wood", t - 0.025, t + 0.025, 5.1, 6.12, -0.77, -0.71)
        for u0, u1 in ((4.69, 5.03), (6.27, top - 0.12)):  # dark backing behind the rails
            m.box("wood", p, q, u0, u1, -0.66, -0.64)
    ends(m, a, b, 4.2, top, 0.8, True)


def sunk(m, *extent):
    """The sunk ground of a carved panel, darker so that the carving stands out from across the street."""
    full = m.tint.get("wood")
    m.tint["wood"] = full * 0.45
    m.box("wood", *extent)
    m.tint["wood"] = full


def fret(m, c, u, w, h, d):
    """The square spiral carved on the balcony panels."""
    s = 0.036
    for t0, t1, u0, u1 in ((-w, w, h - s, h), (-w, w, -h, -h + s), (-w, -w + s, -h, h), (w - s, w, -h, h), (-w * 0.55, w * 0.55, h * 0.4, h * 0.4 + s), (w * 0.55 - s, w * 0.55, -h * 0.45, h * 0.4), (-w * 0.55, w * 0.55, -h * 0.45, -h * 0.45 + s), (-w * 0.55, -w * 0.55 + s, -h * 0.45, 0.0)):
        m.box("wood", c + t0, c + t1, u + u0, u + u1, d - 0.03, d, "k")


def upper_9_04(m, unit):
    """Open gallery with slim posts and a fretwork rail; hipped roof at the corner."""
    a, b, top = unit["from"] + 0.95, unit["to"] - 0.35, unit["eave"]
    doors = [a + 2.4, a + 5.4, a + 9.0]
    upper_wall(m, unit, "plaster", [box(c - 0.75, 4.2, c + 0.75, 6.2) for c in doors])
    for c in doors:
        window(m, c, 0.75, 4.2, 6.2, 0.12, (2, 2))
    posts = balcony_frame(m, a, b, unit["string"] + 0.12, top, 0.85, 4)
    m.box("wood", a, b, 5.0, 5.08, -0.89, -0.7)
    m.box("wood", a, b, 4.62, 4.68, -0.86, -0.72)
    for p, q in zip(posts, posts[1:]):
        p, q = p + 0.06, q - 0.06
        balusters(m, p, q, 4.68, 5.0, -0.79, 0.12, 0.028)
        w = (q - p) / 4
        for k in range(4):
            c = p + (k + 0.5) * w
            sunk(m, c - w / 2 + 0.03, c + w / 2 - 0.03, 3.96, 4.62, -0.79, -0.76)
            fret(m, c, 4.3, w * 0.4, 0.26, -0.79)
        for t, sign in ((p, 1), (q, -1)):  # brackets under the eave
            m.slab("wood", Polygon([(t, top - 0.12), (t + sign * 0.35, top - 0.12), (t, top - 0.45)]), -0.8, -0.74)
    ends(m, a, b, 4.0, 5.04, 0.85, False)


def balcony(m, a, b, u0, u1, bays, style="carved", doors=None):
    """A wooden balcony. Returns the door openings behind it.

    carved: fretwork panels, turned rail, arched frieze. frieze: the same with plain panels. rail: no frieze.
    arched: big lattice arches. gallery: glazed above an iron rail. glazed: boarded and glazed. open: rail only, no roof.
    closed: carved, with glass between rail and frieze.
    """
    reach, wall = 0.85, 0.12
    top = u0 + 1.42 if style == "open" else u1
    posts = balcony_frame(m, a, b, u0, top, reach, bays)
    rail = u0 + 1.32
    solid = style == "glazed"
    if style != "gallery":
        m.box("wood", a, b, rail - 0.04, rail + 0.04, -reach - 0.04, -reach + 0.15)
        m.box("wood", a, b, u0 + 0.8, u0 + 0.86, -reach - 0.01, -reach + 0.13)
    for p, q in zip(posts, posts[1:]):
        p, q = p + 0.06, q - 0.06
        if style == "gallery":
            m.box("wood", p, q, u0 + 0.92, u0 + 1.0, -reach + 0.02, -reach + 0.1)
            for t in np.arange(p + 0.1, q, 0.14):  # iron bars
                m.box("metal", t - 0.01, t + 0.01, u0 + 0.22, u0 + 0.92, -reach + 0.05, -reach + 0.07, "bu")
            m.box("glass", p, q, u0 + 1.0, u1 - 0.5, -reach + 0.06, -reach + 0.08)
            m.box("wood", (p + q) / 2 - 0.025, (p + q) / 2 + 0.025, u0 + 1.0, u1 - 0.5, -reach + 0.04, -reach + 0.09)
        else:
            board = (p, q, u0 + 0.2, u0 + 0.82, -reach + 0.06, -reach + 0.09)
            if style not in ("carved", "arched", "open", "closed"):
                m.box("wood", *board)
            else:
                sunk(m, *board)
                n = max(1, round((q - p) / 0.55))
                for k in range(n):
                    fret(m, p + (k + 0.5) * (q - p) / n, u0 + 0.51, (q - p) / n * 0.41, 0.25, -reach + 0.06)
            if solid:
                m.box("wood", p, q, u0 + 0.82, rail, -reach + 0.06, -reach + 0.09)
                m.box("glass", p, q, rail, u1 - 0.12, -reach + 0.07, -reach + 0.09)
                for t in np.linspace(p, q, 4)[1:-1]:
                    m.box("wood", t - 0.025, t + 0.025, rail, u1 - 0.12, -reach + 0.04, -reach + 0.09)
            else:
                balusters(m, p, q, u0 + 0.86, rail - 0.04, -reach + 0.06, 0.15)
        if style in ("closed", "arched"):
            m.box("glass", p, q, rail + 0.04, u1 - 0.55, -reach + 0.085, -reach + 0.1)
        if style == "closed":
            m.box("wood", (p + q) / 2 - 0.02, (p + q) / 2 + 0.02, rail, u1 - 0.55, -reach + 0.05, -reach + 0.1)
        if style in ("carved", "frieze", "gallery", "closed"):
            low, n = u1 - 0.62, max(2, round((q - p) / 0.3))
            w = (q - p) / n
            panel = box(p, low, q, u1 - 0.12)
            for k in range(n):
                panel = panel.difference(arch(p + (k + 0.5) * w, w * 0.34, low + 0.24, 0.12, low + 0.05))
            m.slab("wood", panel, -reach + 0.04, -reach + 0.08)
        elif style == "arched":
            c, half = (p + q) / 2, (q - p) / 2 - 0.02
            m.slab("wood", box(p, rail + 0.5, q, u1 - 0.12).difference(arch(c, half, u1 - 1.25, 0.72, rail)), -reach + 0.03, -reach + 0.08)
        elif style == "rail":
            for t, sign in ((p, 1), (q, -1)):  # brackets under the eave
                m.slab("wood", Polygon([(t, u1 - 0.12), (t + sign * 0.35, u1 - 0.12), (t, u1 - 0.45)]), -reach + 0.05, -reach + 0.11)
    ends(m, a, b, u0 + 0.2, u1 if solid else rail, reach, solid)
    if style in ("closed", "arched", "gallery"):
        for t in (a + 0.02, b - 0.04):
            m.box("glass", t, t + 0.02, rail, u1 - 0.12, -reach + 0.12, 0.12)
    if doors is None:
        n = max(1, round((b - a) / 2.9))
        doors = [a + (k + 0.5) * (b - a) / n for k in range(n)]
    holes = []
    for c in doors:
        half, head = min(0.7, (b - a) / 2 - 0.2), min(u0 + 2.5, u1 - 0.35)
        holes.append(box(c - half, u0 + 0.22, c + half, head))
        window(m, c, half, u0 + 0.22, head, wall, (1, 2))
    return holes


def upper(m, unit):
    """The upper floor: white wall, windows, small balconies and long balconies."""
    holes, t0 = [], unit["from"]
    for f in unit["upper"]:
        if f["kind"] == "balcony":
            holes += balcony(m, t0 + f["a"], t0 + f["b"], f["bottom"], unit["eave"], f["bays"], f.get("style", "carved"), f.get("doors") and [t0 + c for c in f["doors"]])
            continue
        for c in f["at"]:
            c, half = t0 + c, min(f["width"] / 2, 0.55) if f["kind"] == "small" else f["width"] / 2
            holes.append(box(c - half, f["bottom"], c + half, f["top"]))
            window(m, c, half, f["bottom"], f["top"], 0.12, (1, 2))
            if f["kind"] == "small":
                w = max(f["width"] / 2, half + 0.12)
                m.box("wood", c - w, c + w, f["bottom"] - 0.1, f["bottom"], -0.42, 0.12)
                m.box("wood", c - w, c + w, f["rail"] - 0.06, f["rail"] + 0.02, -0.42, -0.34)
                m.box("wood", c - w, c + w, f["bottom"], f["bottom"] + 0.28, -0.39, -0.36)
                balusters(m, c - w, c + w, f["bottom"] + 0.28, f["rail"] - 0.06, -0.38, 0.14, 0.03)
                for t in (c - w, c + w - 0.06):
                    m.box("wood", t, t + 0.06, f["bottom"], f["rail"], -0.4, -0.34)
                    m.box("wood", t, t + 0.05, f["rail"] - 0.06, f["rail"], -0.36, 0.12)
                    for d in (-0.22, -0.08):
                        m.box("wood", t + 0.01, t + 0.04, f["bottom"], f["rail"] - 0.05, d - 0.02, d + 0.02)
            if f.get("grille"):
                for k in np.linspace(-half, half, 7):
                    m.box("wood", c + k - 0.012, c + k + 0.012, f["bottom"], f["top"], 0.02, 0.045)
                for u in np.linspace(f["bottom"], f["top"], 9):
                    m.box("wood", c - half, c + half, u - 0.012, u + 0.012, 0.025, 0.05)
    upper_wall(m, unit, "plaster", holes)


def roof(m, unit):
    t0, t1, eave = unit["from"], unit["to"], unit["eave"]
    hips, attic = unit.get("hips", (False, False)), unit.get("attic_eave")
    front, low = -1.35, eave + 0.1
    left, right = t0 - (1.0 if hips[0] else 0), t1 + (1.0 if hips[1] else 0)
    ridge = eave + unit["rise"] if not attic else attic + unit["rise"]
    corner = unit["name"] == "5.07"
    if corner:
        m.tint["wood"] = linear(232, 232, 230) / WOOD
    m.box("wood", left, right, eave, eave + 0.05, front + 0.08, 0.3)  # soffit boards
    if corner:
        m.tint["wood"] = TINTS["azure"]
    for t in np.arange(left + 0.25, right, 0.5):
        m.box("wood", t - 0.045, t + 0.045, eave - 0.1, eave, front + 0.12, 0.12, "uk")
    if attic:
        # A lower strip of roof, then a wall standing back with its own roof.
        m.tiles(left, right, low, eave + 0.95, front, SETBACK, hips)
        # At Comercio the upper roof stands back from both streets.
        if corner:
            left += 0.6  # the survey still sees this wall 0.7 m in from Mantas
            m.cap([-1, low, front], [3.35, eave + 0.95, SETBACK])
            m.box("plaster", left + 1, left + 1.1, eave, attic, SETBACK, BACK, "rfbu")
            m.tint["wood"] = linear(232, 232, 230) / WOOD
            m.box("wood", left, left + 1.1, attic, attic + 0.05, SETBACK + 0.1, BACK + 0.7)
            m.tint["wood"] = TINTS["azure"]
            for t in np.arange(left + 0.25, right, 0.55):
                m.box("wood", t - 0.045, t + 0.045, attic - 0.1, attic, SETBACK - 0.62, SETBACK, "uk")
        wall = box(left + 1 if corner else t0, eave, t1, attic)
        for c in unit["attic"]["at"]:
            c, half, u0, u1 = t0 + c, unit["attic"]["width"] / 2, unit["attic"]["bottom"], unit["attic"]["top"]
            wall = wall.difference(box(c - half, u0, c + half, u1))
            window(m, c, half, u0, u1, SETBACK, (1, 1))
        m.slab("plaster", wall, SETBACK, SETBACK + 0.3, back=False)
        if corner:  # white boards between blue rafters
            m.tint["wood"] = linear(232, 232, 230) / WOOD
        m.box("wood", left, right, attic, attic + 0.05, SETBACK - 0.65, SETBACK + 0.1)
        if corner:
            m.tint["wood"] = TINTS["azure"]
        front, low, eave = SETBACK - 0.7, attic + 0.1, attic
        hips = (hips[0], hips[1])
    top = RIDGE + (0.5 if attic else 0)
    rate = (ridge - low) / (top - front)
    m.tiles(left, right, low, ridge, front, top, hips)
    m.tiles(left, right, low, ridge, 2 * top - front, top, hips, coarse=2)
    reach = top - front
    m.ridge(left + (reach if hips[0] else 0), right - (reach if hips[1] else 0), ridge, top)
    for hipped, edge, side in ((hips[0], left, -1), (hips[1], right, 1)):
        if hipped:
            m.hip(edge, side, low, front, top, rate)
            for d in (front, 2 * top - front):
                m.cap([edge, low, d], [edge - side * reach, ridge, top])
    floor = unit["low"]
    step = SETBACK if attic else 0.12
    outline = [(step, eave), (top, ridge - 0.08), (BACK, ridge - 0.08 - rate * (BACK - top)), (BACK, floor), (WALKWAY, floor), (WALKWAY, unit["string"]), (0.12, unit["string"])]
    if attic:
        outline += [(0.12, unit["eave"]), (SETBACK, unit["eave"])]
    for t, side, hipped in ((t0, -1, hips[0]), (t1, 1, hips[1])):  # end walls, seen where the neighbour is lower
        body = Polygon(outline) if not hipped else box(0.12, floor, BACK, unit["eave"] + 0.05).union(box(step, floor, BACK, eave + 0.05)).difference(box(0, floor - 1, WALKWAY, unit["string"]))
        if corner and side == -1:
            body = box(0.12, unit["string"], BACK, unit["eave"] + 0.15)
        flat = np.asarray(orient(body).exterior.coords)[:-1]
        tri = triangulate_float64(flat, np.array([len(flat)], np.uint32)).reshape(-1, 3)
        m.add("plaster", np.column_stack([np.full(len(flat), t + side * -0.01), flat[:, 1], flat[:, 0]]), np.tile([side, 0, 0], (len(flat), 1)), flat, tri)
    m.box("plaster", MANTAS if corner else t0, t1, floor, unit["eave"] if corner else eave, BACK - 0.1, BACK, "fbu")
    if corner:
        m.box("plaster", t0, MANTAS, unit["string"], unit["eave"] + 0.15, BACK - 0.1, BACK, "fbu")
        m.box("plaster", left + 1, t1, unit["eave"], eave, BACK - 0.1, BACK, "fbu")


def apron(m, sector, height):
    """Paving that meets the plaza, with level steps up to the arcade where the plaza lies lower."""
    ts = np.linspace(START - 1, sector.length + 0.5, 60)
    ds = np.array([-APRON, -3.0, -2.4, -1.8, -1.2, -0.5])
    t, d = np.meshgrid(ts, ds, indexing="ij")
    level = lambda t, d: height(*sector.at(t.ravel(), d.ravel()).T).reshape(t.shape) - sector.floor_level
    outer = level(t, np.full(t.shape, -APRON))
    u = np.minimum(level(t, d), outer) + 0.03
    v = np.stack([t, u, d], 2).reshape(-1, 3)
    i = (np.arange(len(ts) - 1)[:, None] * len(ds) + np.arange(len(ds) - 1)).ravel()
    faces = np.concatenate([np.c_[i, i + 1, i + len(ds) + 1], np.c_[i, i + len(ds) + 1, i + len(ds)]])
    m.add("paving", v, np.tile([0, 1, 0], (len(v), 1)), v[:, [0, 2]], faces)
    count = int(np.ceil(max(0, -outer.min()) / 0.16))
    for k in range(1, count):
        top, front = 0.02 - 0.16 * k, -0.52 - 0.55 * k
        for a, b in zip(ts, ts[1:]):  # leave out the parts that would be buried
            if level(np.array([a, b]), np.full(2, -APRON)).min() < top:
                m.box("paving", a, b, top - 0.5, top, front, -0.5, "bk")


def units_of(sector, street):
    """Drawing data joined with the survey; eaves placed so that they meet the surveyed heights."""
    out = []
    for data in sector.data["units"]:
        spec = PORTALS[sector.name][data["unit"]]
        unit = {**spec, "name": data["unit"], "from": data["from"], "to": data["to"]}
        middle = (data["from"] + data["to"]) / 2
        if "eave" in spec:  # Carnes stands on a level floor
            unit["lift"] = sector.floor_level
        else:
            unit["lift"] = street(middle)
            unit["eave"] = float(np.mean([street(t) + h for t, h in measured(data)])) - unit["lift"]
            if "attic" in spec:
                unit["attic_eave"] = unit["eave"]
                unit["eave"] = street(data["from"]) + data["front"]["left"] - unit["lift"]
        out.append(unit)
    for unit, following in zip(out, out[1:] + [None]):
        kind, start, *_ = following["front"][0] if following else ("", 9, 0)
        unit["next_open"] = following is not None and start < 0.3 and kind == unit["front"][-1][0]
        unit["next_spring"] = following["spring"] + following["lift"] - unit["lift"] if unit["next_open"] else unit["spring"]
    return out


def build(textures, height):
    """All arcades: meshes, wall outlines, walkway lines, footprints and paved areas on the map."""
    out = {"meshes": {}, "walls": [], "lines": [], "footprints": [], "paving": []}
    for sector in SECTORS:
        if sector.name not in PORTALS:
            continue
        level = hasattr(sector, "floor_level")
        ground = lambda t, d: height(*sector.at(np.ravel(t), np.ravel(d)).T).reshape(np.shape(t))
        street = (lambda t: sector.floor_level) if level else (lambda t: float(ground([t], [0.0])[0]))
        m, solids, units = Model(), [], units_of(sector, street)
        extent = (units[0]["from"], units[-1]["to"])
        for unit in units:
            m.lift = unit["lift"]
            m.tint = {"wood": TINTS[unit["tint"]], "plaster": linear(238, 216, 170) / linear(226, 220, 206) if unit.get("wall") == "cream" else None}
            unit["low"] = min(street(unit["from"]), street(unit["to"])) - unit["lift"] - 0.8
            ground_floor(m, unit, lambda t: street(t) - unit["lift"], solids, extent, lambda t: float(ground(t, WALKWAY)) - unit["lift"])
            special = globals().get("upper_" + unit["name"].replace(".", "_"))
            (special or upper)(m, unit)
            roof(m, unit)
            if sector.data.get("unsurveyed"):
                stone_end(m, unit, street(0) - unit["lift"], solids)
        m.lift, m.tint = 0.0, {}
        if level:
            m.lift = sector.floor_level
            a, b = extent
            m.quad("paving", [[a, 0.02, -0.53], [b, 0.02, -0.53], [b, 0.02, WALKWAY + 0.2], [a, 0.02, WALKWAY + 0.2]], [0, 1, 0], [[a, 0], [b, 0], [b, 3.8], [a, 3.8]])
            m.box("smooth", a, b, -1.2, 0.02, -0.52, -0.5, "uk")
            apron(m, sector, height)
        else:
            walkway(m, *extent, ground)
        out["meshes"].update(m.meshes(sector.name.replace("Portal de ", "").lower(), sector, textures))
        a, b = extent
        out["walls"] += [Polygon(sector.at(*np.asarray(s.exterior.coords).T)) for s in solids]
        out["lines"].append((sector.name, LineString(sector.at([a + 0.5, b - 0.5], [1.9, 1.9]))))
        out["footprints"].append(sector.slab(a - 0.3, b + 0.3, -1.0, BACK - 0.2))
        out["paving"].append(sector.slab(a - 1, b + 0.5, -APRON, WALKWAY) if level else sector.slab(a, b, -0.5, WALKWAY))
    return out
