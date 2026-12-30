"""The streets around the plaza: every mapped building gets a facade in the manner of its street.

Only outlines and approximate heights are known. Doors, windows, balconies and colours are invented,
following rules read off about 45 photographs of these streets. Each building is described once and drawn
twice: simply, for the distance, and in detail for tiles that the browser loads as the player comes near.
"""
import zlib
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import shapely
import shapely.affinity
import trimesh
from mapbox_earcut import triangulate_float64
from scipy.spatial import Delaunay, Voronoi
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient

import fronts
from arcade import TINTS, WOOD, Model, arch, balcony, door, linear, shop_window, window
from ground import Local

TILE = 80.0  # side of a detail tile
DETAIL = 345.0  # detailed out to here; the player can walk to 300
STOREY = 2.85
EAVE = 0.62  # how far roofs reach over the street
PITCH = 0.42
BEAMS = (98, 66, 46)  # the rafters under them
PLASTER = linear(226, 220, 206)  # average of the plaster texture; tints are relative to it
# Whitewash and creams dominate; a few houses are ochre or pale blue.
WALLS = [linear(*c) / PLASTER for c in ((230, 224, 210), (230, 224, 210), (228, 218, 196), (222, 206, 170), (226, 208, 158), (214, 190, 150), (214, 216, 214))]
WALL_SHARE = [0.3, 0.2, 0.18, 0.14, 0.09, 0.05, 0.04]
JOINERY = ["blue", "azure", "green", "brown", "natural", "dark", "maroon", "honey"]
JOINERY_SHARE = [0.2, 0.1, 0.16, 0.17, 0.12, 0.13, 0.07, 0.05]
ROOF = linear(132, 94, 75)  # average of the roof texture
STONES = {"stone": linear(126, 112, 102), "rubble": linear(134, 120, 104), "inca": linear(114, 100, 92), "poly": linear(128, 112, 100), "smooth": linear(138, 122, 111)}
GLASS, DARK = linear(46, 52, 58), linear(52, 42, 34)

# What photographs show, street by street. base: masonry at the foot; high: how far up it reaches (metres);
# shops: share of ground floors open as shops; style: how the upper floors look.
STREETS = {
    "Loreto": {"base": "inca", "high": 3.5, "shops": 0.0, "style": "blind"},
    "Hatunrumiyoc": {"base": "poly", "high": 4.4, "shops": 0.1, "style": "small"},
    "Inka Roq'a": {"base": "poly", "high": 4.0, "shops": 0.0, "style": "blind"},
    "Siete Culebras": {"base": "rubble", "high": 2.1, "shops": 0.0, "style": "blind"},
    "Santa Catalina Angosta": {"base": "smooth", "high": 1.5, "shops": 0.6, "style": "row"},
    "Calle Arequipa": {"base": "inca", "high": 3.4, "shops": 0.3, "style": "small"},
    "Herrajes": {"base": "inca", "high": 2.6, "shops": 0.4, "style": "small"},
    "San Agustín": {"base": "inca", "high": 2.4, "shops": 0.4, "style": "small"},
    "Cuesta del Almirante": {"base": "inca", "high": 1.9, "shops": 0.25, "style": "small"},
    "Calle Ataúd": {"base": "inca", "high": 1.8, "shops": 0.3, "style": "small"},
    "Palacio": {"base": "inca", "high": 2.2, "shops": 0.15, "style": "small"},
    "Avenida El Sol": {"base": "smooth", "high": 1.0, "shops": 0.6, "style": "civic"},
    "Plateros": {"base": "rubble", "high": 0.7, "shops": 0.8, "style": "row"},
    "Calle Mantas": {"base": "smooth", "high": 0.9, "shops": 0.8, "style": "row"},
    "Calle Heladeros": {"base": "smooth", "high": 0.8, "shops": 0.6, "style": "row"},
    "Espaderos": {"base": "smooth", "high": 0.8, "shops": 0.8, "style": "row"},
    "Calle del Medio": {"base": "smooth", "high": 0.8, "shops": 0.8, "style": "row"},
    "Calle Garcilaso": {"base": "rubble", "high": 1.0, "shops": 0.4, "style": "row"},
    "Santa Teresa": {"base": "rubble", "high": 0.9, "shops": 0.5, "style": "row"},
    "Calle Procuradores": {"base": "rubble", "high": 0.9, "shops": 0.85, "style": "small"},
    "Calle Triunfo": {"base": "inca", "high": 1.6, "shops": 0.7, "style": "row"},
}
USUAL = {"base": "rubble", "high": 1.1, "shops": 0.3, "style": "small"}
UPHILL = {"base": "rubble", "high": 1.5, "shops": 0.08, "style": "small"}  # the residential slopes north of the plaza
# Single buildings known from photographs: (wall, joinery, more).
KNOWN = {
    83720006: {"wall": (232, 230, 224), "joinery": "black", "style": "civic", "base": "smooth", "high": 1.6, "shops": 0},  # Palacio de Justicia
    584928768: {"wall": (232, 226, 210), "joinery": "brown", "style": "civic", "shops": 0},  # Municipalidad
    584928769: {"wall": (232, 226, 210), "joinery": "brown", "style": "civic", "shops": 0},
    4461413: {"wall": (150, 132, 116), "joinery": "brown", "style": "blind", "base": "inca", "high": 3.4, "shops": 0},  # Santa Catalina
    8261812: {"wall": (230, 224, 210), "joinery": "green", "style": "plain", "base": "poly", "high": 4.4, "shops": 0},  # Archbishop's palace
    3616285: {"wall": (230, 224, 210), "joinery": "azure", "style": "small", "base": "inca", "high": 2.4, "shops": 0},  # Palacio Nazarenas
    3616286: {"wall": (226, 214, 188), "joinery": "brown", "style": "small", "base": "rubble", "high": 1.4, "shops": 0},  # Monasterio
    9046466: {"wall": (230, 224, 210), "joinery": "azure", "style": "row", "base": "stone", "high": 1.6, "shops": 0},  # Casa Garcilaso
    446991884: {"wall": (158, 126, 112), "joinery": "brown", "style": "blind", "base": "smooth", "high": 0.6, "shops": 0},  # Santa Teresa
    446991885: {"wall": (226, 214, 188), "joinery": "brown", "style": "blind", "shops": 0},
    76344171: {"wall": (228, 220, 204), "joinery": "azure", "style": "blind", "base": "rubble", "high": 0.8, "shops": 0},  # San Cristóbal
    584936271: {"wall": (200, 178, 160), "joinery": "green", "style": "blind", "base": "smooth", "high": 0.8, "shops": 0},  # San Antonio Abad
}


def rng(*key):
    """The same choices at every build, whatever the order of the buildings."""
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


class Streets:
    """Names and closeness of the mapped streets, and the open space they run through."""

    def __init__(self, streets, solids):
        self.streets = [s for s in streets if s["kind"] != "corridor"]
        self.tree = shapely.STRtree([s["line"] for s in self.streets])
        free = Point(0, 0).buffer(DETAIL + 15).difference(shapely.union_all(solids).buffer(0.3, join_style="mitre"))
        lines = shapely.union_all([s["line"] for s in self.streets if not s["covered"]])
        self.open = shapely.union_all([p for p in getattr(free, "geoms", [free]) if p.area > 30 and p.intersection(lines).length > 4])
        self.reach = self.open.buffer(0.6).intersection(lines.buffer(11))  # beyond that it is somebody's yard
        shapely.prepare(self.reach)

    def rules(self, x, n):
        near = self.tree.query(Point(x, n), predicate="dwithin", distance=13)
        named = [(self.streets[i]["line"].distance(Point(x, n)), self.streets[i]["name"]) for i in near if self.streets[i]["name"] in STREETS]
        if named:
            return STREETS[min(named)[1]]
        return UPHILL if n > 130 and x < 130 or x < -230 else USUAL


def tint_of(joinery):
    return TINTS[joinery] if isinstance(joinery, str) else linear(*joinery) / WOOD


def real(front, w, shift, ground, joinery):
    """Fill one wall from the part of a real front that lies on it."""
    ref = front["ref"]
    joinery = front.get("joinery", joinery)
    for kind, t, wide, u0, u1, *more in front.get("openings", ()):
        s, half = t - shift, wide / 2
        if not -0.01 <= s - half or s + half > w["length"] + 0.01:
            if 0 < s < w["length"]:
                print(f"front {front['name']}: the {kind} at {t} reaches past its wall ({shift:.1f} to {shift + w['length']:.1f})")
            continue
        look = more[1] if len(more) > 1 else {}
        low = look.get("from", "street" if kind in ("door", "gate", "shop", "open") else "ref") == "street"
        foot = max(ground(s - half), ground(s + half)) if low else ref
        w["holes"].append((kind, s, half, foot + u0, foot + u1, more[0] if more and more[0] else joinery, look))
    for t0, t1, u0, u1, style, *more in front.get("balconies", ()):
        if 0 <= (t0 + t1) / 2 - shift < w["length"]:
            w["balconies"].append((t0 - shift, t1 - shift, ref + u0, ref + u1, style, more[0] if more else joinery))


def outline(ring):
    """Corners without the tiny steps that map outlines have."""
    keep = [ring[0]]
    for p in ring[1:-1]:
        if np.hypot(*(p - keep[-1])) > 0.12:
            keep.append(p)
    return np.array(keep)


def describe(number, piece, top, built, streets, height, low=None, flat=False):
    """One building as walls with openings. low: bottom of the walls when a passage runs underneath."""
    c = piece.centroid
    random = rng(round(c.x, 1), round(c.y, 1))
    known = KNOWN.get(number, {})
    wall = linear(*known["wall"]) / PLASTER if "wall" in known else WALLS[random.choice(len(WALLS), p=WALL_SHARE)]
    joinery = known.get("joinery") or JOINERY[random.choice(len(JOINERY), p=JOINERY_SHARE)]
    corners = [outline(np.asarray(ring.coords)[:, :2]) for ring in [orient(piece).exterior, *orient(piece).interiors]]
    runs = [(k, *part) for k, points in enumerate(corners) for a, b in zip(points, np.roll(points, -1, 0)) if np.hypot(*(b - a)) > 1e-6 for part in (fronts.cut(a, b) if low is None and not flat else [(a, b, None, 0)])]
    for _, a, b, front, _ in runs:
        if front:
            p, q = (np.array(v, float) for v in front["line"])
            out = np.array([(q - p)[1], -(q - p)[0]]) / np.hypot(*(q - p))
            x, n, up = front.get("datum", (*((p + q) / 2 + out * 0.6), 0.0))
            front["ref"] = float(height(*np.array([[x], [n]]))[0]) + up
            if "eave" in front:
                top = max(front["ref"] + front["eave"], height(*np.array([a, b]).T).max() + 2.4)
    walls = []
    grand = False  # one large doorway for each building
    boxed = random.random() < 0.16
    for index, a, b, front, shift in runs:
        length = float(np.hypot(*(b - a)))
        if length < 0.05:
            continue
        along = (b - a) / length
        out = np.array([along[1], -along[0]])
        t = np.linspace(0, length, max(2, int(length / 1.5) + 1))
        foot = a + along * t[:, None]
        ground = height(*(foot + out * 0.4).T)
        middle = a + along * np.arange(0.5, max(length, 0.6), 1.0)[:, None]
        middle = middle[(middle - a) @ along < length]
        middle = middle if len(middle) else np.array([(a + b) / 2])
        aired = ~(shapely.contains_xy(built, *(middle + out * 0.8).T) | shapely.contains_xy(built, *(middle + out * 0.3).T))
        faces = aired & shapely.contains_xy(streets.reach, *(middle + out * 0.7).T)
        kind = "street" if low is None and faces.mean() > 0.3 else "yard" if aired.any() else "party"
        rules = {**streets.rules(*((a + b) / 2 + out)), **known}
        w = {"a": a, "along": along, "length": length, "kind": kind, "t": t, "ground": ground, "rules": rules, "holes": [], "balconies": [], "front": front, "shift": shift, "wall": wall, "tone": None}
        walls.append(w)
        if front:
            w["kind"] = "street"
            w["rules"] = {**rules, **{k: front[k] for k in ("base", "high") if k in front}}
            w["wall"] = linear(*front["wall"]) / PLASTER if "wall" in front else wall
            w["tone"] = linear(*front["base_tone"]) if "base_tone" in front else None
            real(front, w, shift, lambda s, w=w: float(np.interp(s, w["t"], w["ground"])), joinery)
            continue
        # Party walls above the Mantas arcade stop at its ceiling.
        if fronts.heladeros.mantas_partition(number, a, b):
            x, n, up = fronts.heladeros.TALL_ZERO
            w["under"] = float(height(x, n)) + up + 4.2
            w["kind"] = "party"
            continue
        if kind == "party" or length < 1.9:
            continue
        g = lambda s, w=w: float(np.interp(s, w["t"], w["ground"]))
        count = max(1, int((length - 0.6) // (3.0 if rules["style"] != "civic" else 2.7)))
        spots = (np.arange(count) + 0.5) * length / count
        ok = [aired[np.abs((middle - a) @ along - s) < 1.0].all() for s in spots]
        levels = [top - STOREY * k for k in range(1, 9)]
        style = rules["style"]
        gate = None
        if kind == "street" and not grand and length > 9 and rules["base"] != "inca":
            gate, grand = int(random.integers(count)), True
        for i, s in enumerate(spots):
            if not ok[i]:
                continue
            floors = [f for f in levels if f >= max(g(max(0, s - 0.9)), g(min(length, s + 0.9)), low or -1e9) + 2.5]
            for f in floors:
                if style == "blind" and (kind == "street" and (i % 2 or f < g(s) + rules["high"] - 0.4) or f != levels[0]):
                    continue
                if kind == "yard" or style == "blind":
                    w["holes"].append(("window", s, 0.42, f + 0.9, f + 2.0, joinery, {}))
                elif style == "row" or style == "small" and (index + i) % 2 == int(c.x) % 2:
                    w["holes"].append(("french", s, 0.48, f + 0.08, f + 2.1, joinery, {}))
                elif style == "civic":
                    w["holes"].append(("window", s, 0.62, f + 0.75, f + 2.3, "dark", {}))
                else:
                    w["holes"].append(("window", s, 0.45, f + 0.85, f + 2.05, joinery, {}))
            if low is not None:
                continue
            base, ceiling = g(s), (floors[-1] if floors else top)
            room = ceiling - max(g(max(0, s - 0.9)), g(min(length, s + 0.9))) - 0.2
            if room < 2.0:
                continue
            pick = random.random()
            if kind == "yard":
                kind_, half, lift, head = ("door", 0.5, 0, 2.1) if i % 3 == 1 else ("window", 0.42, 0.95, 2.0)
            elif i == gate and room > 2.75 and length / count > 2.7:
                kind_, half, lift, head = "gate", 1.05, 0, min(3.1, room)
            elif pick < rules["shops"]:
                kind_, half, lift, head = "shop", 0.85, 0, min(2.5, room)
            elif rules["base"] in ("inca", "poly") and rules["high"] > 3:
                if pick < 0.86:
                    continue  # long blank Inca walls
                kind_, half, lift, head = "door", 0.6, 0, min(2.3, room)
            elif pick < rules["shops"] + 0.36:
                kind_, half, lift, head = "door", 0.62, 0, min(2.35, room)
            elif pick < rules["shops"] + 0.6:
                kind_, half, lift, head = "grille", 0.42, 1.15, min(2.15, room)
            else:
                continue
            # Doors need a level sill: they start at the higher end of a sloping street.
            sill = max(g(s - half), g(s + half)) if lift == 0 else base
            w["holes"].append((kind_, s, half, sill + lift, sill + head, joinery, {}))
        if kind == "street" and boxed and style in ("small", "row") and length > 6.5 and top - ground.max() > 5.3:
            wide = min(length - 1.6, 3.1 * min(count, 3))
            s0 = (length - wide) / 2
            w["holes"] = [h for h in w["holes"] if not (h[3] > levels[0] - 0.05 and s0 - 0.6 < h[1] < s0 + wide + 0.6)]
            w["balconies"].append((s0, s0 + wide, levels[0] - 0.1, top - 0.02, ["carved", "closed", "glazed", "rail"][int(random.integers(4))], joinery))
            boxed = False
    return {"number": number, "piece": piece, "top": top, "wall": wall, "joinery": joinery, "walls": walls, "low": low, "flat": flat}


# ---------------------------------------------------------------- roofs


def roof_shade(piece):
    """New tiles are orange, old ones brown or grey with lichen."""
    random = rng("roof", round(piece.centroid.x, 1), round(piece.centroid.y, 1))
    age = random.random()
    return random.uniform(0.85, 1.4) * ((1 - age) * np.array([1.2, 1.0, 0.86]) + age * np.array([0.72, 0.86, 1.0]))


def slopes(polygon, top, reach=5.0):
    """Roof rising from every edge, folded along its ridges. Returns (corners per triangle, uv per corner)."""
    rings = [np.asarray(r.segmentize(1.6).coords)[:-1, :2] for r in [polygon.exterior, *polygon.interiors]]
    edge = np.concatenate(rings)
    ridge = np.zeros((0, 2))
    if len(edge) > 6:
        corners = Voronoi(edge).vertices  # equally far from two edges: these are the ridges
        ridge = corners[shapely.contains_xy(polygon.buffer(-0.3), corners[:, 0], corners[:, 1])]
    if len(ridge):
        _, first = np.unique(np.round(ridge / 0.7), axis=0, return_index=True)
        ridge = ridge[np.sort(first)]
    flat = polygon.buffer(-reach)
    if not flat.is_empty:
        ridge = np.concatenate([ridge, *(np.asarray(r.segmentize(2.5).coords)[:-1, :2] for p in getattr(flat, "geoms", [flat]) for r in [p.exterior, *p.interiors])])
    points = np.concatenate([edge, ridge])
    rise = np.concatenate([np.zeros(len(edge)), np.minimum(shapely.distance(polygon.boundary, shapely.points(ridge)), reach)])
    tri = Delaunay(points).simplices
    middle = points[tri].mean(1)
    tri = tri[shapely.contains_xy(polygon.buffer(0.02), middle[:, 0], middle[:, 1])]
    p = points[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    tri, p, area = tri[np.abs(area) > 1e-4], p[np.abs(area) > 1e-4], area[np.abs(area) > 1e-4]
    h = rise[tri] * PITCH
    # The slope's direction, so that the rows of tiles run downhill.
    gx = ((h[:, 1] - h[:, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (h[:, 2] - h[:, 0]) * (p[:, 1, 1] - p[:, 0, 1])) / area
    gn = ((h[:, 2] - h[:, 0]) * (p[:, 1, 0] - p[:, 0, 0]) - (h[:, 1] - h[:, 0]) * (p[:, 2, 0] - p[:, 0, 0])) / area
    up = np.column_stack([gx, gn])
    size = np.hypot(gx, gn)[:, None]
    up = np.where(size > 0.05, up / np.maximum(size, 1e-9), [0.0, 1.0])
    uv = np.stack([p[:, :, 0] * up[:, [1]] - p[:, :, 1] * up[:, [0]], (p * up[:, None]).sum(2) * np.hypot(1, PITCH)], 2)
    normal = np.column_stack([-gx, np.ones(len(p)), -gn])
    return np.dstack([p[:, :, 0], top + h, p[:, :, 1]]), uv, normal / np.linalg.norm(normal, axis=1, keepdims=True)


def eaves(walls):
    """Outer corners of the eave over each street wall: neighbours in a row meet at a mitre."""
    out = {}
    count = len(walls)
    for i, w in enumerate(walls):
        if w["kind"] != "street":
            continue
        ends = []
        for j, end in ((i - 1, 0.0), ((i + 1) % count, w["length"])):
            other = walls[j]
            shift = 0.0
            meet = other["a"] + other["along"] * (other["length"] if end == 0 else 0)
            here = w["a"] + w["along"] * end
            if other["kind"] == "street" and np.hypot(*(meet - here)) < 0.2:
                cross = w["along"][0] * other["along"][1] - w["along"][1] * other["along"][0]
                turn = np.arctan2(cross, w["along"] @ other["along"]) * (-1 if end == 0 else 1)
                shift = np.clip(np.tan(turn / 2), -0.9, 1.2)
            ends.append(end + shift * (1 if end else -1))
        out[i] = ends  # where the eave's outer edge begins and ends, per metre of overhang
    return out


# ---------------------------------------------------------------- the distant version


class Far:
    """Flat-coloured shapes. Stored in glTF axes (z = south)."""

    def __init__(self):
        self.v, self.f, self.c, self.count = [], [], [], 0

    def add(self, v, faces, colour):
        v = np.asarray(v, float) * [1, 1, -1]
        self.v.append(v)
        self.f.append(np.asarray(faces)[:, ::-1] + self.count)
        self.c.append(np.broadcast_to(colour, (len(v), 3)))
        self.count += len(v)

    def quad(self, w, t0, t1, u0, u1, colour, gap=0.0):
        p, q = (w["a"] + w["along"] * t + np.array([w["along"][1], -w["along"][0]]) * gap for t in (t0, t1))
        self.add([[p[0], u0, p[1]], [q[0], u0, q[1]], [q[0], u1, q[1]], [p[0], u1, p[1]]], [[0, 2, 1], [0, 3, 2]], colour)

    def building(self, b, simple=False):
        """simple: beyond the detailed part, so nothing needs to match a detailed version."""
        top, over = b["top"], {} if b["flat"] else eaves(b["walls"])
        for i, w in enumerate(b["walls"]):
            low = b["low"] if b["low"] is not None else w["ground"].min() - 0.5
            tint = w["wall"] * PLASTER
            self.quad(w, 0, w["length"], low, top, tint)
            if w["kind"] == "party":
                continue
            if w["kind"] == "street" and not simple:
                high, stone = min(w["rules"]["high"], top - w["ground"].max() - 0.6), STONES[w["rules"]["base"]] if w["tone"] is None else w["tone"]
                if high > 0.3 and b["low"] is None:
                    for t0, t1, g0, g1 in zip(w["t"], w["t"][1:], w["ground"], w["ground"][1:]):
                        p, q = (w["a"] + w["along"] * t + np.array([w["along"][1], -w["along"][0]]) * 0.05 for t in (t0, t1))
                        self.add([[p[0], g0 - 0.4, p[1]], [q[0], g1 - 0.4, q[1]], [q[0], g1 + high, q[1]], [p[0], g0 + high, p[1]]], [[0, 2, 1], [0, 3, 2]], stone)
            for kind, s, half, u0, u1, joinery, look in w["holes"]:
                wood = tint_of(joinery) * WOOD
                if kind == "open":
                    self.quad(w, s - half, s + half, u0, u1, DARK * 0.5, 0.1)
                elif kind in ("door", "gate", "shutter"):
                    if not simple and look.get("frame", "stone") == "stone" and kind != "shutter":
                        self.quad(w, s - half - 0.17, s + half + 0.17, u0, u1 + 0.17, STONES["smooth"], 0.08)
                    self.quad(w, s - half, s + half, u0, u1, wood * 0.8, 0.1)
                elif simple or w["kind"] == "yard":
                    self.quad(w, s - half, s + half, u0, u1, GLASS * 0.7 + wood * 0.3, 0.07)
                else:
                    self.quad(w, s - half - 0.05, s + half + 0.05, u0, u1 + 0.05, DARK if kind == "shop" else wood, 0.07)
                    self.quad(w, s - half + 0.04, s + half - 0.04, u0 + 0.06, u1 - 0.04, linear(82, 58, 38) if kind == "shop" else GLASS, 0.1)
                    if kind == "french":
                        self.quad(w, s - half - 0.14, s + half + 0.14, u0 - 0.1, u0 + 0.85, wood * 0.75 + w["wall"] * PLASTER * 0.12, 0.4)
            for t0, t1, u0, u1, style, joinery in w["balconies"]:
                wood = tint_of(joinery) * WOOD
                self.quad(w, t0, t1, u0, u0 + 1.3, wood * 0.85, 0.85)
                if style != "open":
                    self.quad(w, t0, t1, u0 + 1.3, u1 - 0.08, wood * 0.35, 0.82)
            if w["front"]:
                front, shift = w["front"], w["shift"]
                for t0, t1, u0, u1, depth, material, colour in front.get("bands", ()):
                    t0, t1 = max(t0 - shift, 0), min(t1 - shift, w["length"])
                    if t1 > t0:
                        self.quad(w, t0, t1, front["ref"] + u0, front["ref"] + u1, linear(*colour) if colour else STONES.get(material, w["wall"] * PLASTER), depth)
                for t0, t1, u0, u1, colour, *gap in front.get("flat", ()):
                    if 0 <= (t0 + t1) / 2 - shift < w["length"]:
                        self.quad(w, t0 - shift, t1 - shift, front["ref"] + u0, front["ref"] + u1, linear(*colour), gap[0] if gap else 0.12)
            if i in over and not simple:
                look = (w["front"] or {}).get("eaves", {})
                if look is None:
                    continue
                a, b_ = over[i]
                reach, pitch, boards = look.get("reach", EAVE), look.get("pitch", PITCH), look.get("boards", (92, 66, 48))
                p = lambda t, d, u, w=w: (lambda q: [q[0], u, q[1]])(w["a"] + w["along"] * t + np.array([w["along"][1], -w["along"][0]]) * d)
                end0, end1, edge = a * reach, w["length"] + (b_ - w["length"]) * reach, top - reach * pitch
                self.add([p(end0, reach, edge), p(end1, reach, edge), p(w["length"], 0, top), p(0, 0, top)], [[0, 2, 1], [0, 3, 2]], ROOF)
                self.add([p(end0, reach, edge - 0.05), p(end1, reach, edge - 0.05), p(w["length"], 0, top - 0.05), p(0, 0, top - 0.05)], [[0, 1, 2], [0, 2, 3]], linear(*boards))
        if b["low"] is not None:
            flat, tri = flat_triangles(b["piece"])
            self.add(np.column_stack([flat[:, 0], np.full(len(flat), b["low"]), flat[:, 1]]), tri, b["wall"] * PLASTER * 0.7)
        if b["flat"]:
            return
        corners, _, _ = slopes(b["piece"], top)
        shade = roof_shade(b["piece"])
        p = corners[:, :, [0, 2]]
        ccw = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]) > 0
        faces = np.arange(len(corners) * 3).reshape(-1, 3)
        faces[ccw] = faces[ccw][:, ::-1]
        self.add(corners.reshape(-1, 3), faces, ROOF * shade)

    def mesh(self):
        mesh = trimesh.Trimesh(np.concatenate(self.v), np.concatenate(self.f), process=False)
        colour = (np.concatenate(self.c) * 255).clip(0, 255)
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.c_[colour, np.full(len(colour), 255)].astype(np.uint8))
        return mesh


def flat_triangles(polygon):
    """Triangles of a polygon, anticlockwise seen from above."""
    rings = [np.asarray(r.coords)[:-1, :2] for r in [polygon.exterior, *polygon.interiors]]
    flat = np.concatenate(rings)
    tri = triangulate_float64(flat, np.cumsum([len(r) for r in rings]).astype(np.uint32)).reshape(-1, 3).astype(int)
    p, q, r = (flat[tri[:, k]] for k in range(3))
    ccw = (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0]) > 0
    return flat, np.where(ccw[:, None], tri, tri[:, ::-1])


# ---------------------------------------------------------------- the detailed version


class Near(Model):
    """A model whose parts are placed wall by wall; repeated parts are made once and stamped."""

    made = {}
    coarse = True

    def __init__(self):
        super().__init__()
        self.frame = None
        self.lanterns = []  # where they hang: east, up, north

    def add(self, material, v, n, uv, faces, colour=None):
        if self.frame is not None:
            v, n = np.asarray(v, float), np.asarray(n, float)
            v, n = v + [0, self.lift, 0], n
            (x, z), out = self.frame.at(v[:, 0], v[:, 2]).T, n[:, [0]] * self.frame.along + n[:, [2]] * self.frame.back
            v, n = np.column_stack([x, v[:, 1] - self.lift, z]), np.column_stack([out[:, 0], n[:, 1], out[:, 1]])
        super().add(material, v, n, uv, faces, colour)

    def stamp(self, key, make, t, u):
        if key not in Near.made:
            model = Model()
            make(model)
            Near.made[key] = [(m, *(np.concatenate(p[k]) for k in ("v", "n", "uv", "f", "c"))) for m, p in model.parts.items()]
        for material, v, n, uv, f, c in Near.made[key]:
            part = self.parts.setdefault(material, {"v": [], "n": [], "uv": [], "f": [], "c": [], "count": 0})
            x, z = self.frame.at(v[:, 0] + t, v[:, 2]).T
            out = n[:, [0]] * self.frame.along + n[:, [2]] * self.frame.back
            part["v"].append(np.column_stack([x, v[:, 1] + u + self.lift, z]))
            part["n"].append(np.column_stack([out[:, 0], n[:, 1], out[:, 1]]))
            for k, value in (("uv", uv), ("c", c), ("f", f + part["count"])):
                part[k].append(value)
            part["count"] += len(v)

    # -------------------------------- pieces of a facade, drawn around t = 0 with the sill at u = 0

    def opening(self, kind, half, tall, joinery):
        half, tall = round(half, 2), round(tall * 20) / 20

        def frame(m, wide, sill):
            ring = box(-half - wide, 0 if not sill else -wide, half + wide, tall + wide).difference(box(-half, -1 if not sill else 0, half, tall))
            m.slab("smooth", ring, -0.06, 0.0, back=False)

        def make(m):
            m.tint = {"wood": TINTS[joinery], "metal": linear(34, 34, 36) / linear(235, 235, 235)}
            if kind == "window":
                window(m, 0, half, 0, tall, 0.08, (1, 2 if tall > 1.3 else 1))
                m.box("wood", -half - 0.12, half + 0.12, tall, tall + 0.1, -0.025, 0.2, "k")
                m.box("smooth", -half - 0.08, half + 0.08, -0.07, 0.0, -0.06, 0.2, "k")
            elif kind == "grille":
                window(m, 0, half, 0, tall, 0.1, (1, 1))
                frame(m, 0.12, True)
                for t in np.linspace(-half, half, 6)[1:-1]:
                    m.box("metal", t - 0.01, t + 0.01, 0, tall, -0.02, 0.0, "bu")
                for u in np.linspace(0, tall, 5)[1:-1]:
                    m.box("metal", -half, half, u - 0.01, u + 0.01, -0.025, -0.005, "lr")
            elif kind == "french":
                window(m, 0, half, 0, tall, 0.08, (1, 2))
                m.box("wood", -half - 0.1, half + 0.1, tall, tall + 0.1, -0.025, 0.2, "k")
                w = half + 0.14
                m.box("wood", -w, w, -0.12, 0.0, -0.42, 0.1, "k")
                m.box("wood", -w, w, 0.88, 0.95, -0.42, -0.35)
                m.box("wood", -w, w, 0.08, 0.14, -0.4, -0.36, "k")
                for t in np.linspace(-w + 0.03, w - 0.03, 10):
                    m.box("wood", t - 0.016, t + 0.016, 0, 0.9, -0.4, -0.368, "bu")
                for t in (-w, w - 0.05):
                    m.box("wood", t, t + 0.05, 0.88, 0.94, -0.36, 0.05, "fk")
                    for d in (-0.26, -0.13):
                        m.box("wood", t + 0.01, t + 0.04, 0, 0.9, d - 0.016, d + 0.016, "bu")
                for t in (-w * 0.7, w * 0.7):  # brackets
                    m.box("wood", t - 0.05, t + 0.05, -0.24, -0.12, -0.32, 0.0, "uk")
            elif kind == "shop":
                frame(m, 0.15, False)
                shop_window(m, 0, half, 0.0, tall, 0.12, joinery_shop)
            elif kind in ("door", "gate"):
                frame(m, 0.17 if kind == "door" else 0.32, False)
                door(m, 0, half, 0.0, tall, 0.06, 2, 4 if kind == "door" else 5)
                if kind == "gate":
                    m.box("smooth", -half - 0.42, half + 0.42, tall + 0.32, tall + 0.46, -0.14, 0.0, "k")
                    for t in np.linspace(-half + 0.2, half - 0.2, 4):
                        for u in np.linspace(0.35, tall - 0.35, 5):
                            m.box("metal", t - 0.025, t + 0.025, u - 0.025, u + 0.025, 0.14, 0.18, "k")
            if kind in ("shop", "door", "gate"):
                m.box("smooth", -half - 0.1, half + 0.1, -0.6, 0.0, -0.1, 0.3, "k")

        joinery_shop = 0
        if kind == "shop":
            joinery_shop, joinery = joinery if isinstance(joinery, int) else 0, "black"
        return (kind, half, tall, joinery, joinery_shop), make

    def shaped(self, kind, half, tall, joinery, look):
        """An opening of a real front: any frame, arched or not. Returns (key, maker, shape around t = 0, u = 0)."""
        half, tall = round(half, 2), round(tall, 2)
        arched = look.get("arched", False)
        rise = min(half if arched is True else float(arched or 0), tall * 0.8)
        spring = tall - rise
        shape = arch(0, half, spring, rise, 0) if rise else box(-half, 0, half, tall)
        frame = look.get("frame", "stone" if kind in ("door", "gate", "shop") else None)
        wide = look.get("wide", 0.18)
        columns, rows = look.get("panes", (2, 3 if tall > 1.5 else 2))

        def make(m):
            m.tint = {"wood": tint_of(joinery), "metal": linear(34, 34, 36) / linear(235, 235, 235)}
            sill = kind in ("window", "grille", "shutter")
            if frame:
                material = {"stone": "smooth", "wood": "wood", "plaster": "plaster"}[frame]
                around = arch(0, half + wide, spring, rise + wide, -wide if sill else 0) if rise else box(-half - wide, -wide if sill else 0, half + wide, tall + wide)
                tone = look.get("tone")
                before = m.tint
                if tone:
                    m.tint = {**before, material: linear(*tone) / {"smooth": STONES["smooth"], "wood": WOOD, "plaster": PLASTER}[material]}
                m.slab(material, around.difference(shape), -0.05, 0.02, back=False)
                if not sill:  # the sides of the opening are of the same stuff
                    m.slab(material, shape.difference(shape.buffer(-0.02, join_style="mitre")), 0.02, 0.24, back=False)
                m.tint = before
            if kind in ("window", "grille", "french"):
                bars = shape.difference(shape.buffer(-0.06, join_style="mitre"))
                for t in np.linspace(-half, half, columns + 1)[1:-1]:
                    bars = bars.union(box(t - 0.022, 0, t + 0.022, tall))
                for u in np.linspace(0, spring if rise else tall, rows + 1)[1:]:
                    bars = bars.union(box(-half, u - 0.022, half, u + 0.022))
                m.slab("wood", bars.intersection(shape), 0.1, 0.16, back=False)
                m.slab("glass", shape, 0.16, 0.17, back=False)
            if kind == "grille":
                for t in np.linspace(-half, half, max(4, round(half * 12)))[1:-1]:
                    m.box("metal", t - 0.01, t + 0.01, 0, tall - rise * (1 - np.sqrt(max(0, 1 - (t / half) ** 2))), -0.03, -0.01, "bu")
                for u in np.arange(0.25, spring, 0.4):
                    m.box("metal", -half, half, u - 0.01, u + 0.01, -0.035, -0.015, "lr")
            if kind == "french":
                reach, w, high = look.get("reach", 0.42), half + look.get("side", 0.16), look.get("high", 0.95)
                m.box("wood", -w, w, -0.12, 0.0, -reach, 0.1, "k")
                m.box("wood", -w, w, high - 0.06, high, -reach, -reach + 0.07)
                iron = look.get("rail") == "iron"
                for t in np.linspace(-w + 0.03, w - 0.03, max(5, round(w * 2 / (0.11 if iron else 0.13)))):
                    m.box("metal" if iron else "wood", t - (0.008 if iron else 0.02), t + (0.008 if iron else 0.02), 0, high - 0.05, -reach + 0.02, -reach + (0.036 if iron else 0.06), "bu")
                for t in (-w, w - 0.05):
                    m.box("wood", t, t + 0.05, high - 0.06, high, -reach + 0.06, 0.03, "fk")
                    for d in np.arange(-reach + 0.14, -0.02, 0.13):
                        m.box("metal" if iron else "wood", t + 0.015, t + 0.035, 0, high - 0.05, d - 0.01, d + 0.01, "bu")
                for t in (-w * 0.7, w * 0.7):
                    m.box("wood", t - 0.05, t + 0.05, -0.26, -0.12, -reach * 0.75, 0.0, "uk")
            elif kind == "shutter":
                m.slab("wood", shape, 0.08, 0.12, back=False)
                m.box("wood", -0.02, 0.02, 0.03, spring, 0.05, 0.08, "k")
                if look.get("louvres"):
                    for u in np.arange(0.1, spring - 0.05, 0.09):
                        for a, b in ((-half + 0.07, -0.05), (0.05, half - 0.07)):
                            m.box("wood", a, b, u, u + 0.045, 0.055, 0.08, "k")
            elif kind == "shop":
                shop_window(m, 0, half, 0.0, spring, 0.14, look.get("inside", 0))
                if rise:
                    top = arch(0, half, spring, rise, spring)
                    m.slab("glass", top, 0.24, 0.25, back=False)
                    m.slab("wood", top.difference(top.buffer(-0.06)), 0.18, 0.25, back=False)
            elif kind == "open":
                m.tint = {**m.tint, "wood": linear(20, 17, 15) / WOOD}
                m.slab("wood", shape, 0.5, 0.52, back=False)
            elif kind in ("door", "gate"):
                if rise:
                    m.slab("wood", shape, 0.17, 0.24, back=False)
                    m.box("wood", -0.03, 0.03, 0, tall - 0.04, 0.14, 0.17, "k")
                else:
                    door(m, 0, half, 0.0, tall, 0.08, 2, 4 if kind == "door" else 5)
                if look.get("studs"):
                    inside = shape.buffer(-0.12)
                    for t in np.linspace(-half + 0.2, half - 0.2, max(4, round(half * 5))):
                        for u in np.arange(0.35, tall - 0.15, 0.45):
                            if inside.covers(Point(t, u)):
                                m.box("metal", t - 0.026, t + 0.026, u - 0.026, u + 0.026, 0.1, 0.17, "k")
            if kind in ("shop", "door", "gate", "open"):
                m.box("smooth", -half - 0.1, half + 0.1, -0.6, 0.0, -0.1, 0.3, "k")

        return ("real", kind, half, tall, joinery, repr(sorted(look.items()))), make, shape

    def lantern(self, m):
        m.tint = {"metal": linear(34, 40, 40) / linear(235, 235, 235)}
        m.box("metal", -0.015, 0.015, 0.42, 0.45, -0.5, 0.0, "k")
        m.box("metal", -0.02, 0.02, 0.2, 0.55, -0.03, 0.0, "k")
        m.box("metal", -0.012, 0.012, 0.36, 0.42, -0.46, -0.44)
        m.turned("lamp", 0, -0.45, [(0.07, 0.0), (0.12, 0.28)], 4)
        m.turned("metal", 0, -0.45, [(0.14, 0.28), (0.13, 0.31), (0.02, 0.4)], 4)

    def building(self, b):
        top, over = b["top"], eaves(b["walls"])
        random = rng("near", round(b["piece"].centroid.x, 1), round(b["piece"].centroid.y, 1))
        drawn = []
        for i, w in enumerate(b["walls"]):
            plaster = w["wall"]
            self.frame = Local(*w["a"], np.arctan2(w["along"][1], w["along"][0]))
            length, ground, street = w["length"], w["ground"], w["kind"] == "street"
            low = b["low"] if b["low"] is not None else ground.min() - 0.5
            low = w.get("under", low)
            if not street:  # seen only from above or far away
                self.quad("plaster", [[0, low, 0], [length, low, 0], [length, top, 0], [0, top, 0]], [0, 0, -1], [[0, low], [length, low], [length, top], [0, top]], plaster)
                for kind, s, half, u0, u1, joinery, _ in w["holes"]:
                    wood = tint_of(joinery)
                    self.quad("wood", [[s - half - 0.06, u0, -0.03], [s + half + 0.06, u0, -0.03], [s + half + 0.06, u1 + 0.06, -0.03], [s - half - 0.06, u1 + 0.06, -0.03]], [0, 0, -1], [[0, 0], [1, 0], [1, 1], [0, 1]], wood)
                    if kind != "door":
                        self.quad("glass", [[s - half, u0 + 0.06, -0.05], [s + half, u0 + 0.06, -0.05], [s + half, u1, -0.05], [s - half, u1, -0.05]], [0, 0, -1], [[0, 0], [1, 0], [1, 1], [0, 1]])
                continue
            holes, cuts = [], []
            front = w["front"]
            for kind, s, half, u0, u1, joinery, look in w["holes"]:
                if front:
                    key, make, shape = self.shaped(kind, half, u1 - u0, joinery, look)
                    self.stamp(key, make, s, u0)
                    holes.append(shapely.affinity.translate(shape, s, u0))
                    continue
                holes.append(box(s - half, u0, s + half, u1))
                name = int(random.integers(3)) if kind == "shop" else joinery
                key, make = self.opening(kind, half, u1 - u0, name)
                self.stamp(key, make, s, u0)
            for t0, t1, u0, u1, style, joinery in w["balconies"]:
                self.tint = {"wood": tint_of(joinery)}
                holes += balcony(self, t0, t1, u0, u1, max(2, round((t1 - t0) / 1.4)), style)
                self.tint = {}
            if front:
                holes += [shapely.affinity.translate(shape, -w["shift"], front["ref"]) for shape in front.get("cuts", ())]
                for t0, t1, u0, u1, depth, material, colour in front.get("bands", ()):
                    t0, t1 = max(t0 - w["shift"], 0), min(t1 - w["shift"], length)
                    if t1 > t0:
                        base = {"plaster": PLASTER, "wood": WOOD}.get(material, STONES.get(material, STONES["smooth"]))
                        self.tint = {material: linear(*colour) / base} if colour else {"plaster": plaster}
                        self.slab(material, box(t0, front["ref"] + u0, t1, front["ref"] + u1).difference(shapely.union_all(holes)), -depth, 0.0, back=False)
                self.tint = {}
                if fronts.DRAW[front["name"]] and front["name"] not in drawn:
                    drawn.append(front["name"])
                    frame, (p, q) = self.frame, np.array(front["line"], float)
                    size = np.hypot(*(q - p))
                    way = w["along"] if length > 0.8 * size else (q - p) / size
                    p = w["a"] - way * w["shift"]  # on the mapped wall
                    self.frame, self.lift = Local(*p, np.arctan2(way[1], way[0])), front["ref"]
                    here = SimpleNamespace(length=float(np.hypot(*(np.subtract(*front["line"])))), top=top - front["ref"], street=lambda t, w=w: float(np.interp(t - w["shift"], w["t"], w["ground"])) - front["ref"])
                    fronts.DRAW[front["name"]](self, here)
                    self.frame, self.lift, self.tint = frame, 0.0, {}
            face, rules = box(0, low, length, top), w["rules"]
            high = min(rules["high"], top - ground.max() - 0.6)
            if high > 0.3:
                line = np.column_stack([w["t"], ground + high])
                foot = Polygon([(0, low), (length, low), *line[::-1]])
                proud = 0.05
                gap = 0 if front else 0.02
                openings = shapely.union_all([box(s - half - gap, u0 - 0.6, s + half + gap, u1) for kind, s, half, u0, u1, *_ in w["holes"] if kind in ("door", "gate", "shop", "open") and not (front and "arched" in _[1])] + holes)
                self.tint = {} if w["tone"] is None else {rules["base"]: w["tone"] / STONES[rules["base"]]}
                self.slab(rules["base"], foot.difference(openings), -proud, 0.0, back=False)
                cuts = [Polygon([(-1, low - 1), (length + 1, low - 1), (length + 1, line[-1, 1] - 0.1), *(line[::-1] - [0, 0.1]), (-1, line[0, 1] - 0.1)])]
            self.tint = {"plaster": plaster}
            self.slab("plaster", face.difference(shapely.union_all(holes + cuts)), 0, 0.22, back=False)
            if holes and cuts:  # the sides of doorways through the masonry
                for hole in holes:
                    if front and len(hole.exterior.coords) > 5:
                        continue
                    t0, u0, t1, u1 = hole.bounds
                    if u0 < np.interp((t0 + t1) / 2, line[:, 0], line[:, 1]):
                        for t, side in ((t0, 1), (t1, -1)):
                            self.quad("smooth", [[t, u0, 0], [t, u1, 0], [t, u1, 0.24], [t, u0, 0.24]], [side, 0, 0], [[0, 0], [0, 1], [0.24, 1], [0.24, 0]])
                        self.quad("smooth", [[t0, u1, 0], [t1, u1, 0], [t1, u1, 0.24], [t0, u1, 0.24]], [0, -1, 0], [[0, 0], [1, 0], [1, 0.24], [0, 0.24]])
            self.tint = {}
            if b["flat"]:
                continue
            # Eaves: a row of barrel tiles on rafters.
            look = (front or {}).get("eaves", {})
            if look is None:
                continue
            a, z = over[i]
            reach, pitch, beams = look.get("reach", EAVE), look.get("pitch", PITCH), look.get("beams", BEAMS)
            start, end = a * reach, length + (z - length) * reach
            drop = top - reach * pitch
            boards = linear(*look.get("boards", (120, 84, 58))) / WOOD
            self.quad("wood", [[start, drop - 0.03, -reach], [end, drop - 0.03, -reach], [length, top - 0.03, 0], [0, top - 0.03, 0]], [0, -1, -0.4], [[start, 0], [end, 0], [length, 0.6], [0, 0.6]], boards)
            if beams:
                usual = (beams, reach, pitch) == (BEAMS, EAVE, PITCH)
                for t in np.arange(0.2, length, look.get("gap", 0.62)):
                    self.stamp("rafter" if usual else ("rafter", beams, reach, pitch), rafter if usual else lambda m: rafter(m, beams, reach, pitch), t, top)
            self.eave(start, end, length, top, *(() if (reach, pitch) == (EAVE, PITCH) else (reach, pitch)))
            for t in np.arange(5.0, length - 2, 15.0):
                if all(abs(t - h[1]) > h[2] + 0.5 for h in w["holes"]) and not w["balconies"] and not front:
                    u = float(np.interp(t, w["t"], ground)) + 2.9
                    self.stamp("lantern", self.lantern, t, u)
                    x, n = self.frame.at(np.array([t]), np.array([-0.45]))[0]
                    self.lanterns.append([round(float(v), 2) for v in (x, u + self.lift + 0.15, n)])
        self.frame = None
        if b["flat"]:
            return
        corners, uv, normal = slopes(b["piece"], top)
        self.add("roof", corners.reshape(-1, 3), np.repeat(normal, 3, 0), uv.reshape(-1, 2), np.arange(len(corners) * 3).reshape(-1, 3), roof_shade(b["piece"]))
        if b["low"] is not None:
            flat, tri = flat_triangles(b["piece"])
            self.add("plaster", np.column_stack([flat[:, 0], np.full(len(flat), b["low"]), flat[:, 1]]), np.tile([0, -1, 0], (len(flat), 1)), flat, tri, plaster)

    def eave(self, start, end, length, top, reach=EAVE, slope=PITCH):
        """One row of real barrel tiles along the edge, so that roofs do not look cut from paper."""
        pitch = 0.27
        count = max(1, round((end - start) / pitch))
        x = (np.arange(count)[:, None] + [0.0, 0.3, 0.7]).ravel() / count
        x = np.append(x, 1.0)
        bump = np.append(np.tile([-0.02, 0.07, 0.07], count), -0.02)
        shade = rng(round(start, 2), round(length, 2), round(top, 2)).uniform(0.66, 1.06, count + 1)[np.minimum(np.arange(len(x)) // 3, count)]
        colour = np.column_stack([shade * 0.40, shade * 0.205, shade * 0.13])
        outer = np.column_stack([start + x * (end - start), top - reach * slope + bump, np.full(len(x), -reach - 0.05)])
        inner = np.column_stack([x * length, top + 0.02 + bump, np.full(len(x), 0.05)])
        across = np.gradient(bump, np.maximum(x * (end - start), 1e-9) if end > start else x + 1e-9)
        n = np.column_stack([-across, np.ones(len(x)), np.full(len(x), -slope)])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        k = np.arange(len(x) - 1)
        c = len(x)
        self.add("tile", np.concatenate([outer, inner]), np.tile(n, (2, 1)), np.concatenate([np.c_[outer[:, 0], np.zeros(c)], np.c_[outer[:, 0], np.full(c, 0.7)]]), np.concatenate([np.c_[k, k + 1, k + 1 + c], np.c_[k, k + 1 + c, k + c]]), np.tile(colour, (2, 1)))


def rafter(m, colour=BEAMS, reach=EAVE, pitch=PITCH):
    m.tint = {"wood": linear(*colour) / WOOD}
    u = lambda d: pitch * d - 0.04
    d0, d1 = -reach + 0.06, 0.0
    for side in (-0.045, 0.045):
        m.quad("wood", [[side, u(d0) - 0.1, d0], [side, u(d1) - 0.1, d1], [side, u(d1), d1], [side, u(d0), d0]], [np.sign(side), 0, 0], [[0, 0], [0.6, 0], [0.6, 0.1], [0, 0.1]])
    m.quad("wood", [[-0.045, u(d0) - 0.1, d0], [0.045, u(d0) - 0.1, d0], [0.045, u(d1) - 0.1, d1], [-0.045, u(d1) - 0.1, d1]], [0, -1, 0.4], [[0, 0], [0, 0.09], [0.6, 0.09], [0.6, 0]])
    m.quad("wood", [[-0.045, u(d0) - 0.1, d0], [0.045, u(d0) - 0.1, d0], [0.045, u(d0), d0], [-0.045, u(d0), d0]], [0, 0, -1], [[0, 0], [0.09, 0], [0.09, 0.1], [0, 0.1]])


# ---------------------------------------------------------------- tiles


def bare(name, _):
    """Tiles carry only the names of their materials: the pictures are already in the browser."""
    return trimesh.visual.material.PBRMaterial(name=name, metallicFactor=0.0, roughnessFactor=0.9)


def detail(job):
    import arcade

    key, buildings = job
    model = Near()
    for b in buildings:
        model.building(b)
    plain, arcade.surface = arcade.surface, bare
    try:
        meshes = model.meshes("near", Local(), None)
    finally:
        arcade.surface = plain
    scene = trimesh.Scene()
    faces = 0
    for name, mesh in meshes.items():
        assert np.isfinite(mesh.vertices).all() and np.isfinite(mesh.vertex_normals).all(), f"bad numbers in {key} {name}"
        scene.add_geometry(mesh, node_name=f"{name}_{key}", geom_name=f"{name}_{key}")
        faces += len(mesh.faces)
    return key, scene.export(file_type="glb", include_normals=True), faces, model.lanterns


def tile_of(piece):
    c = piece.centroid
    return f"{int(np.floor(c.x / TILE))}_{int(np.floor(c.y / TILE))}"


def draw(buildings, folder):
    """Writes the detailed tiles; returns the distant meshes, the tiles with their extents, and the lanterns."""
    near, far, outer = {}, {}, Far()
    for b in buildings:
        if b["piece"].distance(Point(0, 0)) < DETAIL:
            near.setdefault(tile_of(b["piece"]), []).append(b)
        else:
            outer.building(b, simple=True)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.glb"):
        old.unlink()
    faces, tiles, lanterns, meshes = 0, [], [], {"far_outer": outer.mesh()}
    order = sorted(near)
    with ProcessPoolExecutor(8) as pool:
        for key, data, count, hanging in pool.map(detail, [(k, near[k]) for k in order]):
            (folder / f"{key}.glb").write_bytes(data)
            faces += count
            lanterns += hanging
    for key in order:
        far[key] = Far()
        for b in near[key]:
            far[key].building(b)
        meshes[f"far_{key}"] = far[key].mesh()
        x0, n0, x1, n1 = shapely.total_bounds([b["piece"] for b in near[key]])
        tiles.append({"name": key, "box": [round(float(v), 1) for v in (x0, n0, x1, n1)]})
    print(f"tiles: {len(tiles)} with {faces} triangles in detail; {sum(len(m.faces) for m in meshes.values())} for the distance")
    return meshes, tiles, lanterns
