"""Compile data/raw into models (data/processed/raw, then compressed for the web) and world.json (walking).

Local frame: metres, x = east, y = up, z = north, origin at the plaza centre.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, grey_opening
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

import arcade
import towers
import chapels
import church
import city
import ground
import kusipata
import slopes
import stairs
import terrace
from fronts import heladeros
from survey import SECTORS, fit_terrain, measured

ROOT = Path(__file__).parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "web" / "public" / "world"
HOUSES = ROOT / "data" / "houses.json"  # seen in photographs, missing on the maps
TEXTURES, MODELS = RAW / "textures", ROOT / "data" / "processed" / "raw"
LAT, LON = -13.5163, -71.9787
# The map draws the Triunfo church up to 4 m further into Calle Triunfo than the scanned wall stands.
BEFORE_TRIUNFO = Polygon([(133.3, -29.35), (135.6, -28.15), (146.9, -22.0), (157.2, -16.4), (162, -18), (161, -23), (146, -27.5), (134.5, -31.5)])
# The house after the church and its stone annexe. The map lets it stand 3.6 m further out than the scanned walls; a photograph
# shows them in one line. Its front now runs from the end of the scan to its mapped corner.
HOUSE_AFTER = 648792289
AFTER_TRIUNFO = Polygon([(153.65, -17.9), (171.682, -13.106), (164, 0.4), (149.3, -7.1)])
CHURCHES = (448924553, 554501325, 554501326, 1308690752)  # Cathedral, Sagrada Familia, Triunfo, chapel: from the scan
BESIDE = (554501325, 1308690752)  # Sagrada Familia and the chapel beside it: from the scan

WALK_RADIUS = 300.0  # the player stays inside this
BEYOND = {"Calle Marqués": 6}  # and may follow these streets out of it, to so many metres before their mapped end
VIEW_RADIUS = 460.0  # buildings are drawn out to this
HALF = 480.0  # half-size of the terrain square
STEP = 2.5  # terrain grid spacing
TEXTURE = 1024
DEFAULT_HEIGHT = 7.0  # typical eave height in the municipal survey
LEVEL_HEIGHT = 3.5
PASSAGE_HEIGHT = 3.5
PASSAGE_WIDTH = 3.0

STREET_WIDTH = {
    "primary": 9, "secondary": 8, "tertiary": 7, "residential": 5, "living_street": 5,
    "unclassified": 5, "service": 4, "pedestrian": 5, "footway": 2.5, "path": 2, "steps": 2.5,
}
PAINT = {"ground": "#85807a", "street": "#75726d", "foot": "#8d877d", "steps": "#8c8272", "grass": "#5d7638"}

to_utm = Transformer.from_crs(4326, 32719, always_xy=True)
to_wgs = Transformer.from_crs(32719, 4326, always_xy=True)
E0, N0 = to_utm.transform(LON, LAT)


def local(geometry):
    lon, lat = zip(*[(p["lon"], p["lat"]) for p in geometry if p])
    e, n = to_utm.transform(lon, lat)
    return np.column_stack([np.array(e) - E0, np.array(n) - N0])


def polygons(shape):
    if shape.is_empty:
        return []
    if isinstance(shape, Polygon):
        return [shape]
    return [p for g in getattr(shape, "geoms", []) for p in polygons(g)]


def area_of(element):
    """Polygon for a closed way or a multipolygon relation, or None."""
    if element["type"] == "way":
        xy = local(element["geometry"])
        if len(xy) < 4 or not np.allclose(xy[0], xy[-1]):
            return None
        shape = Polygon(xy)
    elif element["type"] == "relation":
        rings = {"outer": [], "inner": []}
        for m in element["members"]:
            if m["type"] == "way" and m.get("geometry"):
                rings["inner" if m["role"] == "inner" else "outer"].append(LineString(local(m["geometry"])))
        outer, inner = (unary_union(list(polygonize(unary_union(r)))) if r else Polygon() for r in rings.values())
        shape = outer.difference(inner)
    else:
        return None
    shape = shapely.make_valid(shape)
    return None if shape.is_empty or shape.area < 1 else shape


def terrain(outlines):
    """Bare-ground grid from four 30 m height models, whose pixels include roofs."""
    dems = np.load(RAW / "dems.npz")
    axis = np.arange(-HALF, HALF + STEP / 2, STEP)
    x, n = np.meshgrid(axis, axis)  # row = north, column = east
    lon, lat = to_wgs.transform(x + E0, n + N0)
    middle, grids = len(axis) // 2, []
    for name in ("copernicus", "gedtm", "aw3d", "nasadem"):
        z = gaussian_filter(grey_opening(dems[name].astype(float), size=(3, 3)), 1.5)
        sample = RegularGridInterpolator((dems[f"{name}_lat"][::-1], dems[f"{name}_lon"]), z[::-1], method="cubic")
        grids.append(sample(np.column_stack([lat.ravel(), lon.ravel()])).reshape(x.shape))
    grid = np.mean(grids, 0)
    base = float(grid[middle, middle])
    return axis, *fit_terrain(axis, grid - base, height_at, outlines), base


def height_at(grid, x, n):
    """Same triangle split as the mesh and as heightAt in web/src/walk.ts."""
    fx, fn = (np.asarray(x) + HALF) / STEP, (np.asarray(n) + HALF) / STEP
    last = grid.shape[0] - 2
    i, j = np.clip(fx.astype(int), 0, last), np.clip(fn.astype(int), 0, last)
    u, v = fx - i, fn - j
    a, b, c, d = grid[j, i], grid[j, i + 1], grid[j + 1, i], grid[j + 1, i + 1]
    return np.where(u + v <= 1, a + (b - a) * u + (c - a) * v, d + (c - d) * (1 - u) + (b - d) * (1 - v))


class RoofHeights:
    """Google's satellite estimate. It sees whole roofs, so it is scaled to eaves on the surveyed facades."""

    def __init__(self):
        data = np.load(RAW / "heights.npz")
        self.height, self.presence = data["height"].astype(float), data["presence"].astype(float)
        self.x, self.n = np.meshgrid(data["axis"], data["axis"])
        self.eave_ratio = 1.0

    def median(self, polygon):
        x0, n0, x1, n1 = polygon.bounds
        i0, i1 = (np.searchsorted(self.x[0], v) for v in (x0, x1))
        j0, j1 = (np.searchsorted(self.n[:, 0], v) for v in (n0, n1))
        window = np.s_[j0:j1, i0:i1]
        inside = shapely.contains_xy(polygon, self.x[window], self.n[window]) & (self.presence[window] > 0.4)
        return float(np.median(self.height[window][inside])) if inside.sum() >= 8 else None

    def calibrate(self, pairs):
        """pairs = [(satellite median, surveyed eave)]. Returns leave-one-out errors in metres."""
        seen, eave = np.array(pairs).T
        ratio = eave / seen
        self.eave_ratio = float(np.median(ratio))
        return np.array([seen[i] * np.median(np.delete(ratio, i)) - eave[i] for i in range(len(eave))])


def building_height(tags, polygon, roofs):
    seen = roofs.median(polygon)
    if seen is not None:
        return float(np.clip(seen * roofs.eave_ratio, 2.8, 25)), "estimated"
    try:
        return float(tags["height"].replace("m", "")), "osm"
    except (KeyError, ValueError):
        pass
    try:
        return float(tags["building:levels"]) * LEVEL_HEIGHT, "osm"
    except (KeyError, ValueError):
        return DEFAULT_HEIGHT, "default"


def surveyed_pieces(building_id, polygon):
    """Cut a footprint into surveyed facade units plus the rest: [(piece, sector, unit, is_setback_front)]."""
    rest, found = polygon, []
    for sector in SECTORS:
        units = sector.data["units"]
        for unit in units:
            if unit.get("building", building_id) != building_id:
                continue
            # Map corners are rarely square, so the end units reach a little past the surveyed line.
            start = unit["from"] - (3 if unit is units[0] and "building" not in unit else 0)
            end = unit["to"] + (3 if unit is units[-1] and "building" not in unit else 0)
            behind = 90 if "building" in unit else sector.data["depth"]
            reach = rest.intersection(sector.slab(start, end, sector.data.get("near", -8), behind))
            if reach.area < 2:
                continue
            front = min(sector.depths(np.asarray(p.exterior.coords)[:, :2]).min() for p in polygons(reach))
            piece = reach.intersection(sector.slab(start, end, front - 1, front + unit.get("depth", behind)))
            if "front" in unit:
                strip = piece.intersection(sector.slab(start, end, front - 1, front + unit["front"]["depth"]))
                found += [[p, sector, unit, True] for p in polygons(strip)]
                rest, piece = rest.difference(strip), piece.difference(strip)
            found += [[p, sector, unit, False] for p in polygons(piece)]
            rest = rest.difference(piece)
    found += [[p, None, None, False] for p in polygons(rest)]
    # Leftovers thinner than 2 m would stand up as blades: give them to the neighbour they touch most.
    is_sliver = lambda item: item[0].area < 0.5 or item[1] is None and item[0].buffer(-1).is_empty
    slivers = [item for item in found if is_sliver(item)]
    kept = [item for item in found if not is_sliver(item)]
    for sliver in slivers:
        if not kept:
            return [tuple(item) for item in found]
        neighbour = max(kept, key=lambda item: item[0].buffer(0.02).intersection(sliver[0]).area)
        merged = polygons(neighbour[0].union(sliver[0].buffer(0.01, join_style="mitre")))
        neighbour[0] = max(merged, key=lambda p: p.area)
    return [tuple(item) for item in kept]


def surveyed_top(grid, piece, sector, unit, is_front):
    """Eave elevation: surveyed height above the ground just outside the facade."""
    front = sector.depths(np.asarray(piece.exterior.coords)[:, :2]).min()
    heights = [(unit["from"], unit["front"]["left"])] if is_front else measured(unit)
    if "building" in unit:  # may be cut by the footprint, so measure at the piece itself
        t = (np.asarray(piece.exterior.coords)[:, :2] - sector.origin) @ sector.along / sector.scale
        heights = [(np.clip(at, t.min(), t.max()), h) for at, h in heights]
    ground = [height_at(grid, *sector.at(t, front - 0.7)) for t, _ in heights]
    return float(np.mean([g + h for g, (_, h) in zip(ground, heights)]))


def stepped(grid, piece, height):
    """On steep ground a long building is a row of roofs at different heights: [(part, eave elevation)]."""
    ring = np.asarray(piece.exterior.segmentize(3).coords)[:, :2]
    level = height_at(grid, ring[:, 0], ring[:, 1])
    eave = lambda z: max(float(np.median(z)) + height, float(z.max()) + 2.5)
    slope = np.linalg.lstsq(np.c_[ring - ring.mean(0), np.ones(len(ring))], level, rcond=None)[0][:2]
    steep = np.hypot(*slope)
    along = ring @ (slope / max(steep, 1e-9))
    count = min(int(np.ceil(np.ptp(level) / 2.6)), int(np.ptp(along) // 7))
    if count < 2:
        return [(piece, eave(level))]
    # Cut square to the longest wall rather than to the slope, as party walls are.
    a, b = max(zip(ring, ring[1:]), key=lambda s: np.hypot(*(s[1] - s[0])) * abs((s[1] - s[0]) @ slope))
    axis = (b - a) / np.hypot(*(b - a))
    side, t = np.array([-axis[1], axis[0]]), ring @ axis
    cuts, out = np.linspace(t.min() - 1, t.max() + 1, count + 1), []
    for p, q in zip(cuts, cuts[1:]):
        band = Polygon([axis * p - side * 9999, axis * q - side * 9999, axis * q + side * 9999, axis * p + side * 9999])
        for part in polygons(piece.intersection(band)):
            if part.area > 1:
                corners = np.asarray(part.exterior.segmentize(3).coords)[:, :2]
                out.append((part, eave(height_at(grid, corners[:, 0], corners[:, 1]))))
    return out


def extra_buildings(taken):
    """Footprints missing from OpenStreetMap, trimmed so they never cover known streets or buildings."""
    for item in json.loads((RAW / "extra_footprints.json").read_text()):
        shape = shapely.geometry.shape(item["geometry"])
        shape = shapely.make_valid(shapely.transform(shape, lambda c: np.column_stack(to_utm.transform(c[:, 0], c[:, 1])) - [E0, N0]))
        x0, n0, x1, n1 = shape.bounds
        free = shape.difference(shapely.clip_by_rect(taken, x0 - 1, n0 - 1, x1 + 1, n1 + 1).buffer(0))
        for polygon in polygons(free.buffer(-0.5, join_style="mitre").buffer(0.5, join_style="mitre")):
            if polygon.area > 15 and free.area > 0.5 * shape.area:
                yield item, polygon


def ground_texture(layers):
    image = Image.new("RGB", (TEXTURE, TEXTURE), PAINT["ground"])
    draw = ImageDraw.Draw(image)
    pixel = lambda ring: [((x + HALF) / (2 * HALF) * TEXTURE, (HALF - n) / (2 * HALF) * TEXTURE) for x, n in np.asarray(ring.coords)[:, :2]]
    for name, shape in layers:
        for polygon in polygons(shape):
            # Pillow cannot draw holes, so polygons with holes are drawn as triangles.
            parts = shapely.constrained_delaunay_triangles(polygon).geoms if polygon.interiors else [polygon]
            for part in parts:
                draw.polygon(pixel(part.exterior), fill=PAINT[name])
    return image


def main():
    elements = json.loads((RAW / "osm.json").read_text())["elements"]
    outlines = [area_of(e) for e in elements if e["id"] == 584929948]  # the Cathedral platform
    view = Point(0, 0).buffer(VIEW_RADIUS)

    streets, passages, paved, grass = [], [], [], []
    plots = [s for e in elements if e["tags"].get("building", "no") != "no" and (s := area_of(e)) is not None]
    for e in elements:
        t = e["tags"]
        kind = t.get("highway")
        if t.get("landuse") in ("grass", "flowerbed") or t.get("leisure") == "garden" or t.get("surface") == "grass":
            shape = area_of(e)
            if shape is not None:
                grass.append(shape)
        elif t.get("place") == "square" or (kind and t.get("area") == "yes") or e["type"] == "relation" and kind:
            shape = area_of(e)
            if shape is not None:
                paved.append(shape)
        elif t.get("name", "").replace("Companía", "Compañía") in arcade.PORTALS:
            continue  # replaced by the modelled arcades
        elif kind in STREET_WIDTH and e["type"] == "way":
            if t.get("layer", "0").startswith("-") or t.get("indoor") == "yes":
                continue  # subways and corridors
            line = LineString(local(e["geometry"]))
            covered = t.get("covered") == "yes" or t.get("tunnel") == "building_passage"
            if kind == "footway" and not covered:  # paths drawn straight through a building use a passage
                covered = any(line.intersection(b).length > 1 for b in plots if b.intersects(line))
            elif line.is_closed and any(b.buffer(1).contains(line) for b in plots):
                continue  # the gallery around a courtyard
            streets.append({"id": e["id"], "kind": kind, "name": t.get("name"), "line": line, "covered": covered, "surface": t.get("surface", "")})
            if covered:
                passages.append(line.buffer(PASSAGE_WIDTH / 2, cap_style="square", join_style="mitre"))
    passage = unary_union(passages)

    road = lambda *kinds: unary_union([s["line"].buffer(STREET_WIDTH[s["kind"]] / 2) for s in streets if s["kind"] in kinds])
    axis, grid, held, base = terrain(outlines)
    x, north = np.meshgrid(axis, axis)
    away = np.hypot(x - ground.FOUNTAIN[0], north - ground.FOUNTAIN[1])
    level = grid[away < ground.PLATFORM].mean() + 0.2  # the fountain stands on a level terrace; feet climb its steps as a ramp
    part = np.clip((away - ground.PLATFORM) / (ground.TREAD * 5), 0, 1)
    grid[:] = level * (1 - part) + grid * part
    raised = terrace.Raised()
    raised.lower(grid, HALF, STEP)
    raised.meet(grid, HALF, STEP, LineString([(30, 19), (42, 38)]).buffer(5))  # Cuesta del Almirante
    raised.meet(grid, HALF, STEP, LineString([(117, -40), (145, -27)]).buffer(7))  # Calle Triunfo
    held[shapely.contains_xy(raised.area.union(shapely.union_all(raised.strips)).buffer(STEP), x, north)] = 1
    walks = [(s["line"], s["kind"], STREET_WIDTH[s["kind"]]) for s in streets if not s["covered"]]
    grid = np.round(slopes.even(grid, HALF, STEP, walks, held, [s.buffer(-1) for s in paved if s.area > 180]), 3)
    stairs.level(grid, HALF, STEP)  # flat terraces below the Colegio San Francisco de Borja
    height_of = lambda x, n: raised.height(x, n, height_at(grid, x, n))
    ground.extra_surfaces(TEXTURES)
    portals = arcade.build(TEXTURES, height_of)
    # The last tiles of the arcade's roof would stick out of the front of the first house in Calle Triunfo.
    house = LineString([(126.75, -42.95), (133.6, -39.9)]).buffer(1.5, cap_style="flat")
    tiles = portals["meshes"]["belén_tile"]
    tiles.update_faces(~shapely.contains_xy(house, tiles.vertices[:, 0], -tiles.vertices[:, 2])[tiles.faces].any(1))
    streets += [{"id": 0, "kind": "footway", "name": name, "line": line, "covered": True, "surface": ""} for name, line in portals["lines"]]
    church_meshes, church_walls, church_plot = church.build(TEXTURES, height_of)
    footprints = []
    for e in elements:
        if e["tags"].get("building", "no") != "no" and (shape := area_of(e)) is not None:
            if e["id"] in CHURCHES:
                shape = shape.difference(BEFORE_TRIUNFO)
            if e["id"] == HOUSE_AFTER:
                shape = shape.difference(Polygon([(153.65, -17.9), (171.682, -13.106), (158, -24)])).union(Polygon([(153.65, -17.9), (157.5, -16.876), (149.353, -7.099)]))
            footprints += [(f"{e['type'][0]}{e['id']}", e["id"], e["tags"], p) for p in polygons(shape.simplify(0.05))]
    missing = json.loads(HOUSES.read_text())["houses"]
    taken = unary_union([p for *_, p in footprints] + [Polygon(h["corners"]) for h in missing] + [road(*STREET_WIDTH), *paved, *grass]).buffer(0.3)
    known = unary_union([p for *_, p in footprints])
    for item, polygon in extra_buildings(taken):
        if polygon.area < 40 and polygon.distance(known) > 1:
            continue  # kiosks, awnings and trees taken for buildings
        footprints.append((item["id"], None, {"source": item["dataset"]}, polygon))
    footprints += [(h["id"], None, {"source": "photographs"}, Polygon(h["corners"])) for h in missing]
    footprints = [(*f[:3], p) for f in footprints if f[3].intersects(view) for p in polygons(f[3]) if p.area > 2]

    roofs, pieces = RoofHeights(), []
    for label, number, tags, polygon in footprints:
        for piece in surveyed_pieces(number, polygon):
            pieces.append((label, tags, polygon, *piece))
    pairs = [
        (seen, np.mean([h for _, h in measured(unit)]))
        for *_, piece, sector, unit, is_front in pieces
        if sector and not is_front and piece.area > 60 and not {"building", "scaled", "front"} & unit.keys() and sector.name != "Compañía de Jesús" and (seen := roofs.median(piece))
    ]
    errors = roofs.calibrate(pairs)
    # Modelled buildings replace the plain volumes; whatever stands behind them stays.
    modelled = unary_union([*portals["footprints"], *church_walls, *church_plot, terrace.FRONTS[0]])
    remainder = lambda shape: [p for p in polygons(shape.difference(modelled).buffer(-0.5).buffer(0.5, join_style="mitre")) if p.area > 8] if shape.intersects(modelled) else [shape]
    pieces = [(label, tags, p, q, *rest) for label, tags, polygon, piece, *rest in pieces for p in remainder(polygon) for q in polygons(piece.intersection(p)) if q.area > 6]
    footprints = [(*f[:3], p) for f in footprints for p in remainder(f[3]) if p.area > 6]  # none without a house on it

    # The map draws a recess between the two halves of the hotel. The arcade runs through it.
    link = Polygon([heladeros.MANTAS_LINE[1], heladeros.BEND, heladeros.COMERCIO.at(2, 13.8), (-24, -149)])

    def hotel(label, p):
        return p.union(link).simplify(0.02) if label == "w584931683" else p

    mantas = heladeros.mantas_passage()
    buildings, jobs, openings, solids, mapped = [], [], {}, [], []
    for label, _, _, polygon in footprints:
        rest = polygon
        if polygon.intersection(passage).area > 0.05:
            # Strips under 2 m between walkway and street are the arches: leave them open.
            rest = polygon.difference(passage)
            strips = rest.difference(rest.buffer(-1, join_style="mitre").buffer(1.01, join_style="mitre"))
            arches = [p for p in polygons(strips) if p.distance(passage) < 0.1]
            rest = unary_union([p for p in polygons(rest.difference(unary_union(arches))) if p.area > 0.5])
            openings[polygon] = rest
        mapped += polygons(rest)
        if label in ("w584931683", "w648754978"):
            openings.pop(polygon, None)
            rest = hotel(label, polygon).difference(mantas)
        solids += polygons(rest)

    # Lay out the streets against the mapped block, before opening the covered walk to feet.
    plain = unary_union(mapped)
    fixed = portals["walls"] + church_walls + terrace.FRONTS
    street_space = city.Streets(streets, mapped + fixed).open
    solids += fixed
    footprints = [(label, n, tags, hotel(label, p)) for label, n, tags, p in footprints]
    pieces = [(label, tags, hotel(label, p), hotel(label, q), *rest) for label, tags, p, q, *rest in pieces]
    # Comercio already paves the turn.
    floor = mantas.difference(heladeros.COMERCIO.slab(0, 3.2, -1, arcade.WALKWAY + 0.17))
    points, z, faces = ground.drape(floor, grid, HALF, STEP, height_of, lambda p: -0.045)
    paving = arcade.Model()
    paving.add("paving", np.c_[points[:, 0], z, points[:, 1]], ground.slope_normals(points, height_of), points, faces)
    portals["meshes"].update(paving.meshes("mantas", ground.Local(), TEXTURES))
    solids.extend(heladeros.mantas_columns())

    built = shapely.union_all([p.buffer(0.05) for *_, p in footprints] + [modelled])
    shapely.prepare(built)
    named = city.Streets(streets, solids)
    for label, tags, polygon, piece, sector, unit, is_front in pieces:
        number = int(label[1:]) if label[0] in "wr" and label[1:].isdigit() else None
        if label in {f"w{c}" for c in {*CHURCHES, *BESIDE}}:
            buildings.append({"id": label, "name": tags.get("name"), "source": "scan", "area": round(piece.area, 1)})
            continue
        ring = np.asarray(piece.exterior.coords)[:, :2]
        level = height_at(grid, ring[:, 0], ring[:, 1])
        if sector:
            top = surveyed_top(grid, piece, sector, unit, is_front)
            height = unit["front"]["left"] if is_front else float(np.mean([h for _, h in measured(unit)]))
            source = "estimated" if unit.get("estimated") else "scaled" if is_front or unit.get("scaled") else "measured"
        else:
            height, source = building_height(tags, polygon, roofs)
            top = max(float(np.median(level)) + height, float(level.max()) + 2.5)
        lower = piece.intersection(openings[polygon]) if polygon in openings else piece
        if piece.area - lower.area > 0.05:
            ceiling = max(float(np.median(level)) + PASSAGE_HEIGHT, float(level.max()) + 2.4)
            top = max(top, ceiling + 1)
            jobs.append((number, orient(piece), top, {"low": ceiling}))
            jobs += [(number, orient(part), ceiling, {"flat": True}) for part in polygons(lower) if part.area > 0.5]
        elif sector:
            jobs.append((number, orient(piece), top, {}))
        else:
            for part, part_top in stepped(grid, piece, height) if number not in chapels.FRONTS else [(piece, max(float(np.median(level)) + height, float(level.max()) + 2.5))]:
                jobs.append((number, orient(part), part_top, {}))
        record = {"id": label, "name": tags.get("name"), "height": round(height, 2), "source": source, "area": round(piece.area, 1)}
        if sector:
            record |= {"unit": unit["unit"], "ref": f"{sector.data['source']} p. {unit['page']}"}
        if label[0] not in "wr" or not label[1:].isdigit():
            record["footprint"] = tags["source"]
        buildings.append(record)

    drawn = [city.describe(number, piece, top, built, named, height_of, **more) for number, piece, top, more in jobs]
    # For pipeline/preview.py, which redraws a few houses without a whole build.
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "houses.pickle").write_bytes(pickle.dumps({"jobs": jobs, "built": built, "streets": streets, "solids": solids, "grid": grid}))
    chapel_meshes = chapels.build(drawn, height_of, TEXTURES)
    vehicle = [k for k in STREET_WIDTH if k not in ("footway", "path", "steps", "pedestrian")]
    texture = ground_texture([
        ("foot", unary_union(paved)), ("street", road(*vehicle)), ("grass", unary_union(grass)),
        ("foot", road("footway", "path", "pedestrian")), ("steps", road("steps")),
    ])

    n = len(axis)
    x, north = np.meshgrid(axis, axis)
    index = np.arange(n * n).reshape(n, n)
    a, b, c, d = (q.ravel() for q in (index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]))
    faces = np.concatenate([np.column_stack([a, b, c]), np.column_stack([b, d, c])])
    # Out to ground.RADIUS the ground is paved in detail.
    detailed = (np.hypot(x, north).ravel() < ground.RADIUS)[faces].all(1)
    terrain_mesh = trimesh.Trimesh(np.column_stack([x.ravel(), grid.ravel(), -north.ravel()]), faces[~detailed], process=False)
    uv = np.column_stack([(x.ravel() + HALF) / (2 * HALF), (north.ravel() + HALF) / (2 * HALF)])
    terrain_mesh.visual = trimesh.visual.TextureVisuals(uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=1.0))
    terrain_mesh.vertex_normals  # noqa: B018 - computed here so the GLB carries them

    scene = trimesh.Scene()
    scene.add_geometry(terrain_mesh, node_name="terrain", geom_name="terrain")
    distant, tiles, lanterns = city.draw(drawn, MODELS / "near")
    for name, part in distant.items():
        scene.add_geometry(part, node_name=name, geom_name=name)
    # Tiles name their materials without carrying the pictures; these four are used nowhere else.
    samples = arcade.Model()
    sampled = ("rubble", "poly", "inca", "roof")
    for k, name in enumerate(sampled):
        samples.quad(name, [[k, -60, 0], [k + 1, -60, 0], [k + 1, -59, 0], [k, -59, 0]], [0, 0, -1], [[0, 0], [1, 0], [1, 1], [0, 1]], np.full(3, 0.5))
    for name, part in samples.meshes("sample", ground.Local(), TEXTURES).items():
        scene.add_geometry(part, node_name=name, geom_name=name)
    for folder in (OUT, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    (MODELS / "world.glb").write_bytes(scene.export(file_type="glb", include_normals=True))

    import hills

    square = kusipata.Square(lambda x, n: height_at(grid, x, n))
    plaza_meshes, objects, plaza_walls = ground.build(elements, area_of, local, grid, HALF, STEP, lambda x, n: height_at(grid, x, n), plain, portals["paving"], [*portals["footprints"], *church_walls], raised, square, streets, STREET_WIDTH, paved, street_space, TEXTURES)
    solids += plaza_walls
    solids.append(chapels.FORECOURT)
    hill_meshes = hills.build(base)
    faces_drawn, carried = {}, set(sampled)
    for name, meshes, placed in (("portals", portals["meshes"], []), ("plaza", plaza_meshes, objects), ("compania", church_meshes, []), ("front", towers.build(TEXTURES), []), ("hills", hill_meshes, []), ("chapels", chapel_meshes, [])):
        model = trimesh.Scene()
        for key, part in meshes.items():
            model.add_geometry(part, node_name=key, geom_name=key)
        for key, parts, transforms in placed:
            for k, transform in enumerate(transforms):
                for part_name, part in parts.items():
                    model.add_geometry(part, node_name=f"{part_name}_{k}", geom_name=part_name, transform=transform) if k == 0 else model.graph.update(frame_to=f"{part_name}_{k}", geometry=part_name, matrix=transform)
        new = set()
        for key, part in model.geometry.items():
            name_of = getattr(getattr(part.visual, "material", None), "name", None)
            if name_of in carried:  # an earlier file brings the pictures; the viewer shares them
                part.visual.material = city.bare(name_of, None)
            new.add(name_of)
            assert np.isfinite(part.vertices).all() and np.isfinite(part.vertex_normals).all(), f"bad numbers in {key}"
        carried |= new - {None}
        (MODELS / f"{name}.glb").write_bytes(model.export(file_type="glb", include_normals=True))
        faces_drawn[name] = sum(len(model.geometry[g].faces) for g in (model.graph[n][1] for n in model.graph.nodes_geometry))

    circle = Point(0, 0).buffer(WALK_RADIUS)

    def ends(s):  # square across the street
        far = shapely.ops.substring(s["line"], BEYOND[s["name"]], s["line"].length - BEYOND[s["name"]])
        return s["line"].buffer(9, cap_style="square").difference(far.buffer(9, cap_style="flat"))

    # A little of the circle belongs to each, so that nobody stumbles at the seam.
    beyond = [p for s in streets if s["name"] in BEYOND for p in polygons(s["line"].buffer(6.5, cap_style="flat").difference(circle.buffer(-3)).difference(ends(s))) if p.area > 20]
    reach = unary_union([circle, *beyond]).buffer(5)
    rings = [np.round(np.asarray(r.coords)[:, :2], 2).tolist() for s in map(orient, solids) if s.intersects(reach) for r in [s.exterior, *s.interiors]]
    world = {
        "origin": {"lat": LAT, "lon": LON, "elevation": round(base, 1)},
        "walkRadius": WALK_RADIUS,
        "beyond": [np.round(p.exterior.coords, 2)[:, :2].tolist() for p in beyond],
        "terrain": {"half": HALF, "step": STEP, "size": n, "heights": np.round(grid, 2).ravel().tolist()},
        "terraces": [raised.patch(), square.patch()],
        "walls": rings,
        "tiles": tiles,
        "lanterns": lanterns,
        "streets": [
            {"name": s["name"], "kind": s["kind"], "covered": s["covered"], "points": np.round(np.asarray(s["line"].coords), 2).tolist()}
            for s in streets if s["line"].intersects(reach)
        ],
    }
    (OUT / "world.json").write_text(json.dumps(world, ensure_ascii=False, separators=(",", ":")))
    (ROOT / "data" / "buildings.json").write_text(json.dumps(buildings, ensure_ascii=False, indent=1))

    near = [b for b, p in zip(buildings, pieces) if p[3].distance(Point(0, 0)) < WALK_RADIUS]
    for title, group in (("drawn", buildings), ("within 300 m", near)):
        area = sum(b["area"] for b in group)
        share = {k: f"{sum(b['area'] for b in group if b['source'] == k) / area:.0%}" for k in ("scan", "measured", "scaled", "estimated", "osm", "default")}
        print(f"{title}: {len({b['id'] for b in group})} buildings, {len({b['id'] for b in group if 'footprint' in b})} of them not in OSM; roof area by height source {share}")
    print(f"satellite roof x {roofs.eave_ratio:.2f} = eave; error on {len(errors)} surveyed facades: median {np.median(abs(errors)):.1f} m, worst {abs(errors).max():.1f} m")
    print(f"triangles {len(terrain_mesh.faces)} terrain + {sum(len(p.faces) for p in distant.values())} distant buildings + {faces_drawn}")
    print(f"walkable circle {np.pi * WALK_RADIUS**2:.0f} m2, of which buildings {unary_union(solids).intersection(Point(0, 0).buffer(WALK_RADIUS)).area:.0f} m2")
    inside = [h for h, r in zip(grid.ravel(), np.hypot(x, north).ravel()) if r <= WALK_RADIUS]
    print(f"relief inside walk radius {max(inside) - min(inside):.1f} m; base elevation {base:.1f} m")


if __name__ == "__main__":
    main()
