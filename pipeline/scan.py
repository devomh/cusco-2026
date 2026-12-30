"""Turn the drone scan of the Cathedral into a web model of its walls and roofs and maps of the ground.

Source: "Catedral del Cusco" by Industrial-Drones, Julio Durand (CC BY 4.0), data/scans/catedral.
Writes scan_ground.npz, steps.json, floor.json, floor.npz, front.npz and cathedral_raw.glb in data/processed.
"""
import json

import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw
from scipy.ndimage import percentile_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import cathedral
import lane_wall
import terrace as steps
import towers
from arcade import APRON, START
from build import AFTER_TRIUNFO, BEFORE_TRIUNFO, BESIDE, CHURCHES, RAW, ROOT, area_of, polygons
from survey import SECTORS, ScanGround

SCAN = ROOT / "data" / "scans" / "catedral" / "scene.gltf"
OUT = ROOT / "data" / "processed"
ATRIUM = 584929948
CARNES = [(-4, 30), (-3, 16), (1, 8), (6, 3.5), (13, 0.5), (22, -1), (25, 10), (0, 30)]  # the terrace before the arcade
TOWERS = ((3, -44), (33, -20))  # rough positions in the file; refined below
DATUM = 49.28  # puts the atrium floor at the level the survey gave it
ATLAS = 4096
SITTING = [(44.5, -5.5, 1.5), (28.9, 12.3, 1.2)]  # people leaning on walls, and how far they reach
# The upload to Sketchfab baked in a 2.2 degree lean. These are the columns of the file's root matrix, used to undo it.
LEAN = np.array([[0, 0, -1], [-0.037891287, -0.99928188, 0], [-0.99928188, 0.037891287, 0]])


def outlines():
    elements = json.loads((RAW / "osm.json").read_text())["elements"]
    return {e["id"]: s for e in elements if (e["tags"].get("building") or e["id"] == ATRIUM) and (s := area_of(e)) is not None}


def load():
    """Meshes with positions in the local frame (east, up, north)."""
    scene = trimesh.load(SCAN, process=False)
    parts = []
    for name in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[name]
        mesh = scene.geometry[geometry]
        raw = trimesh.transform_points(mesh.vertices, transform) @ LEAN.T  # LEAN holds the matrix columns as rows, so this inverts it
        parts.append((np.column_stack([-raw[:, 2], -raw[:, 1], raw[:, 0]]), mesh.faces, mesh.visual.uv, mesh.visual.material))
    points = np.concatenate([p[0] for p in parts])

    def tower(guess):
        near = points[np.hypot(*(points[:, [0, 2]] - guess).T) < 14]
        return np.median(near[near[:, 1] > near[:, 1].max() - 3][:, [0, 2]], axis=0)

    atrium = next(s for s in SECTORS if s.name == "Atrio de la Catedral")
    a, b = (complex(*tower(g)) for g in TOWERS)
    p, q = (complex(*atrium.at(t, 4.7)) for t in (26.9, 64.3))
    turn = (q - p) / (b - a)
    tops = [points[np.hypot(*(points[:, [0, 2]] - (c.real, c.imag)).T) < 5][:, 1].max() for c in (a, b)]
    print(f"tower tops differ by {abs(tops[0] - tops[1]):.2f} m")
    assert abs(tops[0] - tops[1]) < 0.5, "the scan is not level"
    print(f"scan scale {abs(turn):.4f}, turned {np.degrees(np.angle(turn)):.1f} degrees")
    out = []
    for v, faces, uv, material in parts:
        flat = turn * (v[:, 0] + 1j * v[:, 2] - a) + p
        out.append((np.column_stack([flat.real, v[:, 1] * abs(turn) + DATUM, flat.imag]), faces, uv, material))
    return out


def ground_map(parts, buildings):
    """Lowest scanned point per metre outside buildings, cleaned of people and cars."""
    v = np.concatenate([p[0] for p in parts])
    half = 130
    i, j = np.floor(v[:, 0] + half).astype(int), np.floor(v[:, 2] + half).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < 2 * half) & (j < 2 * half)
    low = np.full((2 * half, 2 * half), np.inf)
    np.minimum.at(low, (j[ok], i[ok]), v[ok, 1])
    axis = np.arange(2 * half) - half + 0.5
    x, n = np.meshgrid(axis, axis)
    square = shapely.Polygon([(-52, 60), (-10, 60), (30, 24), (60, 26), (125, -32), (112, -70), (60, -95), (-52, -20)])
    good = np.isfinite(low) & shapely.contains_xy(square, x, n) & ~shapely.contains_xy(shapely.union_all(buildings).buffer(0.6), x, n)
    z = np.where(good, low, np.nan)
    # Roofs of buildings missing from the map stand far above the low ground within 12 m.
    low_ground = percentile_filter(np.where(np.isfinite(z), z, 99), 12, size=25)
    z = np.where(z - low_ground > 3.6, np.nan, z)
    for _ in range(3):  # drop cells standing above their surroundings
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(z, 2, constant_values=np.nan), (5, 5)).reshape(*z.shape, 25)
        few = np.isfinite(windows).sum(2) < 6
        around = np.nanmedian(np.where(few[..., None], 0, windows), axis=2)
        z = np.where(few | (np.abs(z - around) > 0.6), np.nan, z)
    return axis, z


def lift_shadows(image):
    """The photos' shadows are nearly black next to the rest of the scene."""
    light = image.astype(np.float32).mean(2, keepdims=True)
    return (image * (1 + 0.7 * np.clip(1 - light / 150, 0, 1))).clip(0, 255).astype(np.uint8)


def crop_and_pack(parts, tall):
    """Keep the walls and roofs inside the area and copy only their texture patches into fewer atlases."""
    charts, meshes, dropped = [], [], 0
    ground = ScanGround()
    for v, faces, uv, material in parts:
        corners = v[faces]
        centre, cross = corners.mean(1), np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        level = np.abs(cross[:, 1]) > 0.75 * np.linalg.norm(cross, axis=1)
        floor = (centre[:, 1] < ground.height(centre[:, [2, 0]]) + 0.25) & level  # the floor is drawn afresh
        faces = faces[shapely.contains_xy(tall, centre[:, 0], centre[:, 2]) & ~floor]
        # Surfaces the drone never photographed were filled in with plain white.
        image = np.asarray(material.baseColorTexture.convert("RGB"))
        h, w = image.shape[:2]
        for x, n, reach in SITTING:  # paint their clothes over with the wall around them
            away, height = np.hypot(*(v[:, [0, 2]] - [x, n]).T), v[:, 1] - ground.height(v[:, [2, 0]])
            stained = faces[((away < reach) & (height < 1.7))[faces].any(1)]
            around = faces[((away > reach) & (away < reach + 1.5) & (height > 0.4) & (height < 2.6))[faces].all(1)]
            if not len(stained) or not len(around):
                continue
            corner = lambda f: np.column_stack([uv[f][..., 0].ravel() * w, (1 - uv[f][..., 1]).ravel() * h]).reshape(-1, 3, 2)
            q = corner(around).mean(1).astype(int).clip(0, [w - 1, h - 1])
            wall, spots = image[q[:, 1], q[:, 0]].astype(float), v[around].mean(1)
            nearest = cKDTree(spots).query(v[stained].mean(1), k=min(12, len(spots)))[1].reshape(len(stained), -1)
            picture = Image.fromarray(image)
            pen = ImageDraw.Draw(picture)
            for triangle, fill in zip(corner(stained), np.median(wall[nearest], axis=1)):
                fill = tuple(int(c) for c in fill)
                pen.polygon([tuple(p) for p in triangle], fill=fill, outline=fill, width=3)
            image = np.asarray(picture)
        pixel = np.column_stack([uv[:, 0] * w, (1 - uv[:, 1]) * h])
        spot = pixel[faces].mean(1).astype(int).clip(0, [w - 1, h - 1])
        blank = image[spot[:, 1], spot[:, 0]].min(1) >= 250
        dropped += blank.sum()
        faces = faces[~blank]
        if not len(faces):
            continue
        used, faces = np.unique(faces, return_inverse=True)
        faces = faces.reshape(-1, 3)
        v, pixel = v[used], pixel[used]
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
        count, label = connected_components(coo_matrix((np.ones(len(edges)), edges.T), (len(v), len(v))), directed=False)
        lo, hi = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
        np.minimum.at(lo, label, pixel)
        np.maximum.at(hi, label, pixel)
        lo, hi = np.maximum(np.floor(lo).astype(int) - 2, 0), np.minimum(np.ceil(hi).astype(int) + 2, [w, h])
        index = len(meshes)
        meshes.append((v, faces, pixel, label, lo, image))
        charts += [(int(hi[k, 1] - lo[k, 1]), int(hi[k, 0] - lo[k, 0]), index, k) for k in range(count)]
    # Shelf packing, tallest first.
    charts.sort(reverse=True)
    place, page, x, y, shelf = {}, 0, 0, 0, 0
    for h, w, mesh, k in charts:
        if x + w > ATLAS:
            x, y, shelf = 0, y + shelf, 0
        if y + h > ATLAS:
            page, x, y, shelf = page + 1, 0, 0, 0
        place[mesh, k] = (page, x, y, w, h)
        x, shelf = x + w, max(shelf, h)
    pages = [np.zeros((ATLAS, ATLAS, 3), np.uint8) for _ in range(page + 1)]
    out = [[] for _ in pages]
    for index, (v, faces, pixel, label, lo, image) in enumerate(meshes):
        spots = np.array([place[index, k] for k in range(len(lo))])
        for (p, px, py, w, h), (sx, sy) in zip(spots, lo):
            pages[p][py : py + h, px : px + w] = image[sy : sy + h, sx : sx + w]
        moved = (pixel - lo[label] + spots[label, 1:3]) / ATLAS
        for p in range(len(pages)):
            mine = faces[spots[label[faces[:, 0]], 0] == p]
            if len(mine):
                out[p].append((v, mine, np.column_stack([moved[:, 0], 1 - moved[:, 1]])))
    print(f"{sum(len(m[1]) for m in meshes)} faces, {len(charts)} texture patches on {len(pages)} atlases, {dropped} unphotographed faces dropped")
    scene = trimesh.Scene()
    for p, (image, group) in enumerate(zip(pages, out)):
        offsets = np.cumsum([0] + [len(g[0]) for g in group])
        v = np.concatenate([g[0] for g in group]) * [1, 1, -1]
        f = np.concatenate([g[1] + o for g, o in zip(group, offsets)])
        mesh = trimesh.Trimesh(v, f, process=False)
        texture = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(lift_shadows(image)), metallicFactor=0.0, roughnessFactor=1.0)
        mesh.visual = trimesh.visual.TextureVisuals(np.concatenate([g[2] for g in group]), material=texture)
        mesh.remove_unreferenced_vertices()
        scene.add_geometry(mesh, node_name=f"cathedral_{p}", geom_name=f"cathedral_{p}")
    return scene


def close_holes(scene, longest=4.0):
    """The scan has some small holes in walls and roofs: each is closed with the colour found at its edge."""
    names = list(scene.geometry)
    points = np.vstack([scene.geometry[n].vertices for n in names])
    owner = np.repeat(np.arange(len(names)), [len(scene.geometry[n].vertices) for n in names])
    first = np.cumsum([0, *(len(scene.geometry[n].vertices) for n in names)])
    faces = np.vstack([scene.geometry[n].faces + first[k] for k, n in enumerate(names)])
    _, back, place = np.unique(points.round(3), axis=0, return_index=True, return_inverse=True)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    code = place.ravel()[edges]
    known = set(map(tuple, code))
    after = {}  # border edges run the other way round the hole
    for (a, b), (_, corner) in zip(code, edges):
        if a != b and (b, a) not in known:
            after.setdefault(b, []).append((a, corner))
    closed, seen = 0, set()
    for start in after:
        ring, at = [], start
        while at not in seen and len(after.get(at, ())) == 1:
            seen.add(at)
            ring.append(at)
            at = after[at][0][0]
        corners = points[back[ring]] if ring else np.zeros((0, 3))
        if at != start or len(ring) < 3 or np.linalg.norm(corners - np.roll(corners, 1, 0), axis=1).sum() > longest:
            continue
        corner = after[start][0][1]
        mesh = scene.geometry[names[owner[corner]]]
        uv = mesh.visual.uv
        fan = np.array([(0, i, i + 1) for i in range(1, len(ring) - 1)]) + len(mesh.vertices)
        colour = np.tile(uv[corner - first[owner[corner]]], (len(ring), 1))
        material = mesh.visual.material
        mesh = trimesh.Trimesh(np.vstack([mesh.vertices, corners]), np.vstack([mesh.faces, fan]), process=False)
        mesh.visual = trimesh.visual.TextureVisuals(np.vstack([uv, colour]), material=material)
        scene.geometry[names[owner[corner]]] = mesh
        closed += 1
    print(f"closed {closed} small holes")


def front_map(scene, px=24):
    """The Cathedral's front and the outer walls of its towers seen straight on: the colour of each spot, for cathedral.py."""
    place, u0, u1 = cathedral.frame(), 3.0, 31.0
    pieces = []
    for mesh in scene.geometry.values():
        v = np.asarray(mesh.vertices)
        flat = v[:, [0, 2]] * [1, -1] - place.origin
        pieces.append((np.column_stack([flat @ place.along, v[:, 1], flat @ place.back])[mesh.faces], mesh.visual.uv[mesh.faces], np.asarray(mesh.visual.material.baseColorTexture)))
    # name -> (what runs across, from, to; what runs away from the viewer, its sign, from, to)
    views = {"colour": (0, 0.4, 46.8, 2, 1, -4, 3), "left": (2, -0.8, 8.5, 0, 1, -0.5, 1.6), "right": (2, -0.8, 8.5, 0, -1, -47.8, -45.6)}
    out = {}
    for name, (across, a0, a1, away, sign, near, far) in views.items():
        wide, tall = int((a1 - a0) * px), int((u1 - u0) * px)
        colour, front = np.zeros((tall * wide, 3), np.uint8), np.full(tall * wide, np.inf)
        random = np.random.default_rng(0)
        for q, uv, image in pieces:
            q = np.stack([q[..., across], q[..., 1], q[..., away] * sign], 2)
            inside = (q[..., 0].max(1) > a0) & (q[..., 0].min(1) < a1) & (q[..., 2].min(1) > near) & (q[..., 2].max(1) < far)
            q, uv = q[inside], uv[inside]
            area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 2
            k = np.repeat(np.arange(len(q)), (area * px * px * 8).astype(int) + 3)
            share = random.random((len(k), 2))
            over = share.sum(1) > 1
            share[over] = 1 - share[over]
            share = np.column_stack([1 - share.sum(1), share])
            p, c = np.einsum("ijk,ij->ik", q[k], share), np.einsum("ijk,ij->ik", uv[k], share)
            x, y = np.floor((p[:, 0] - a0) * px).astype(int), np.floor((u1 - p[:, 1]) * px).astype(int)
            ok = (x >= 0) & (x < wide) & (y >= 0) & (y < tall)
            order = np.flatnonzero(ok)[np.argsort(-p[ok, 2])]  # the nearest is written last
            last = np.full(tall * wide, -1)
            last[y[order] * wide + x[order]] = order
            spot = np.flatnonzero(last >= 0)
            spot = spot[p[last[spot], 2] < front[spot]]
            front[spot] = p[last[spot], 2]
            h, w = image.shape[:2]
            c = c[last[spot]]
            colour[spot] = image[((1 - c[:, 1]) * h).astype(int).clip(0, h - 1), (c[:, 0] * w).astype(int).clip(0, w - 1)]
        out[name] = colour.reshape(tall, wide, 3)
    np.savez_compressed(OUT / "front.npz", **out, t0=views["colour"][1], d0=views["left"][1], u1=u1, px=px)


def without_front(scene):
    """The scan without the Cathedral's front and towers, which cathedral.py and towers.py draw."""
    for name, mesh in scene.geometry.items():
        v, faces, uv = towers.cut_out(np.asarray(mesh.vertices) * [1, 1, -1], mesh.faces, mesh.visual.uv)
        cut = trimesh.Trimesh(v * [1, 1, -1], faces, process=False)
        cut.visual = trimesh.visual.TextureVisuals(uv, material=mesh.visual.material)
        scene.geometry[name] = cut


def main():
    parts, shapes = load(), outlines()
    buildings = [s for i, s in shapes.items() if i != ATRIUM and s.distance(shapely.Point(50, 0)) < 150]
    axis, z = ground_map(parts, buildings)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "scan_ground.npz", axis=axis, z=z.astype("f4"))
    print(f"ground cells {np.isfinite(z).sum()}")
    look = steps.survey(parts)
    flights = steps.measure(look).values()
    churches = shapely.union_all([shapes[i] for i in CHURCHES])
    carnes = next(s for s in SECTORS if s.name == "Portal de Carnes")
    arcade = carnes.slab(START - 1, carnes.length + 0.5, -APRON, 40)
    others = shapely.union_all([s for i, s in shapes.items() if i not in (*CHURCHES, *BESIDE, ATRIUM) and s.distance(churches) < 40 and not s.intersects(arcade.buffer(-2))])
    # The map places the Cathedral's left-hand neighbours up to 6 m behind their real fronts.
    beside = shapely.union_all([shapes[i] for i in BESIDE]).buffer(6.5, join_style="mitre").difference(shapely.union_all([shapes[CHURCHES[0]], others.buffer(0.3), arcade, steps.RAMP]))
    # The terraces between the buildings, the steps and the street.
    beyond = [steps.strip(f, 0, 12) for f in flights]
    floor = shapely.union_all([shapes[ATRIUM].buffer(1.2), shapely.Polygon(CARNES)]).difference(shapely.union_all([shapely.box(-40, 10, -3, 60), *beyond]))
    floor = shapely.union_all([floor, steps.MOUTH.difference(shapely.union_all([steps.strip(f, 0) for f in flights]))]).buffer(0.3, join_style="mitre").buffer(-0.3, join_style="mitre")
    floor = shapely.union_all([floor, floor.buffer(6).intersection(shapely.union_all([churches, beside]))]).difference(shapely.union_all([others.buffer(0.3), arcade]))
    floor = floor.union(floor.buffer(2).intersection(shapely.union_all([churches, beside]).buffer(1.5))).difference(shapely.union_all([others.buffer(0.3), arcade]))
    floor = shapely.Polygon(max(polygons(floor), key=lambda p: p.area).exterior)
    (OUT / "floor.json").write_text(json.dumps(np.round(np.asarray(floor.exterior.coords), 2).tolist()))
    steps.measure_floor(look, floor.difference(shapely.union_all([churches.buffer(0.8), *(shapes[i].buffer(0.5) for i in BESIDE), *(f.buffer(0.9) for f in steps.FRONTS)])))
    # Along Calle Triunfo the scan holds torn pieces of lamp posts and of the houses opposite: keep only the wall.
    lane = shapely.box(122, -45, 170, -10).difference(churches.buffer(1.3)).union(BEFORE_TRIUNFO).union(AFTER_TRIUNFO)
    parts, (corners, faces, uv, wall) = lane_wall.mend(parts)
    # Behind the chapel it holds only torn backs of houses and a yard; those houses are drawn like all others.
    torn = shapely.Polygon([(28, 12.5), (39, 28.3), (47.3, 23.8), (49.5, 23.5), (52.5, 26.5), (56, 24), (90, 60), (90, 70), (20, 70), (20, 12.5)])
    side = shapely.LineString([(28.35, 12.95), (39, 28)]).buffer(0.8, cap_style="flat")  # drawn in chapels.py
    lane = shapely.union_all([lane, side, torn.difference(shapely.union_all([churches.buffer(1.3), steps.FRONTS[0]]))])
    scene = crop_and_pack(parts, churches.buffer(2.5).union(beside).difference(lane))
    close_holes(scene)
    front_map(scene)
    without_front(scene)
    foot = trimesh.Trimesh(corners * [1, 1, -1], faces, process=False)
    foot.visual = trimesh.visual.TextureVisuals(uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(lift_shadows(wall)), metallicFactor=0.0, roughnessFactor=1.0))
    scene.add_geometry(foot, node_name="cathedral_foot", geom_name="cathedral_foot")
    scene.export(OUT / "cathedral_raw.glb", include_normals=False)


if __name__ == "__main__":
    main()
