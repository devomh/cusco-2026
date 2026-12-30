"""Measure the finished models (before compression) against the municipal survey, using only its triangles."""
import json
import sys

import numpy as np
import shapely
import terrace
import trimesh
from shapely.geometry import Point

from arcade import PORTALS, SETBACK
from build import MODELS, OUT, height_at
from church import FRONT
from survey import ScanGround, SECTORS

HEIGHT_LIMIT = 0.5
SLOPE_LIMIT = 0.5


class Surface:
    def __init__(self, mesh):
        tri = mesh.triangles[mesh.face_normals[:, 1] > 0.01]
        self.p = tri[:, :, [0, 2]] * [1, -1]  # east, north
        self.z = tri[:, :, 1]
        self.low, self.high = self.p.min(1), self.p.max(1)

    def top(self, point):
        """Highest upward-facing surface over a point, or None."""
        k = np.flatnonzero(((self.low <= point) & (self.high >= point)).all(1))
        a, b, c = self.p[k, 0], self.p[k, 1], self.p[k, 2]
        cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        area = cross(b - a, c - a)
        ok = np.abs(area) > 1e-9
        a, b, c, k, area = a[ok], b[ok], c[ok], k[ok], area[ok]
        v, w = cross(point - a, c - a) / area, cross(b - a, point - a) / area
        hit = (v >= -1e-6) & (w >= -1e-6) & (v + w <= 1 + 1e-6)
        z = self.z[k, 0] * (1 - v - w) + self.z[k, 1] * v + self.z[k, 2] * w
        return float(z[hit].max()) if hit.any() else None


world = json.loads((OUT / "world.json").read_text())
grid = np.array(world["terrain"]["heights"]).reshape(world["terrain"]["size"], -1)
walk = lambda p: height_at(grid, *np.atleast_2d(p).T)
roofs = Surface(trimesh.util.concatenate([g for k, g in trimesh.load(MODELS / "world.glb").geometry.items() if k.startswith("far_")]))
errors, slopes, missing, shared = [], [], [], []

for s in SECTORS:
    if not s.data.get("on_scan") and not s.data.get("unsurveyed"):
        points, z = s.profile()
        have = walk(points)
        slopes.append((s.name, z[-1] - z[0], have[-1] - have[0]))
    if s.name in PORTALS or "building" in s.data["units"][-1] or s.name == "Compañía de Jesús":
        continue  # modelled in detail or scanned: checked below
    for unit in s.data["units"]:
        if unit.get("scaled") or unit.get("estimated"):
            continue
        middle = (unit["from"] + unit["to"]) / 2
        for t, want in ((unit["from"] + 0.7, unit["left"]), (middle, unit["mid"]), (unit["to"] - 0.7, unit["right"])):
            if not want:
                continue
            # A corner can belong to two surveyed facades with different eaves; the builder gives it to the first.
            x = s.at(t, 1)
            if "building" not in unit and any(o.slab(0, o.length, 0, o.data["depth"]).contains(Point(x)) for o in SECTORS[: SECTORS.index(s)] if "building" not in o.data["units"][-1]):
                shared.append((s.name, unit["unit"], want))
                continue
            # Churches overlap in the drawing, one behind another, so take the front that fits best.
            found = []
            hits = [d for d in np.arange(s.data.get("near", -8), 60, 0.25) if roofs.top(s.at(t, d)) is not None]
            fronts = [d for d in hits if roofs.top(s.at(t, d - 0.25)) is None]
            for front in fronts:
                inside = front + 0.05 + unit.get("front", {}).get("depth", 0)
                top = roofs.top(s.at(t, inside))
                if top is not None:
                    found.append(top - walk(s.at(t, front - 0.7))[0])
            if not found:
                missing.append((s.name, unit["unit"], round(float(t), 1)))
                continue
            got = min(found, key=lambda h: abs(h - want)) if "building" in unit else found[0]
            errors.append((s.name, unit["unit"], want, got, got - want))

portals, church = (trimesh.load(MODELS / f"{name}.glb", process=False) for name in ("portals", "compania"))


def wall_top(model, names, s, t, d0, d1):
    """Top of the wall that crosses t between two depths."""
    tri = np.concatenate([g.vertices[g.faces] for n in names if (g := model.geometry.get(n)) is not None]) * [1, 1, -1]
    flat = tri[:, :, [0, 2]] - s.origin
    along, depth = flat @ s.along / s.scale, flat @ s.back
    k = (along.min(1) <= t) & (along.max(1) >= t) & (np.ptp(along, axis=1) > 1e-6) & (depth > d0).all(1) & (depth < d1).all(1)
    if not k.any():
        return None
    # Highest point of each crossed triangle exactly at t.
    a, u = along[k], tri[k][:, :, 1]
    b, v = np.roll(a, -1, 1), np.roll(u, -1, 1)
    span = np.where(np.abs(b - a) < 1e-9, np.nan, b - a)
    w = (t - a) / span
    return float(np.where((w >= 0) & (w <= 1), u + w * (v - u), -np.inf).max())


for s in SECTORS:
    if s.name not in PORTALS and s.name != "Compañía de Jesús":
        continue
    slug = s.name.replace("Portal de ", "").lower()
    for unit in s.data["units"]:
        if unit.get("scaled") or unit.get("estimated"):
            continue
        middle = (unit["from"] + unit["to"]) / 2
        wanted = [(unit["from"] + 0.7, unit["left"], 0), (middle, unit["mid"], 0), (unit["to"] - 0.7, unit["right"], 0)]
        if "front" in unit:  # the main wall stands back behind a lower strip
            wanted = [(t, h, SETBACK) for t, h, _ in wanted] + [(unit["from"] + 0.7, unit["front"]["left"], 0)]
        for t, want, back in wanted:
            if not want:
                continue
            if s.name in PORTALS:
                got = wall_top(portals, [f"{slug}_plaster", f"{slug}_stone"], s, t, back - 0.05, back + 0.45)
                street = s.floor_level if hasattr(s, "floor_level") else walk(s.at(t, 0))[0]
            else:
                if "tower" in unit["unit"]:
                    t = middle
                if unit["unit"] == "4.04":  # its ends carry pillars, so measure just inside them
                    t = float(np.clip(t, 43.4, 57.4))
                reach = {"4.01": (-0.1, 0.7), "4.02 front": (FRONT + 0.9, FRONT + 2.1), "4.03": (FRONT + 1.1, FRONT + 1.9), "4.04": (FRONT + 0.8, FRONT + 1.7)}.get(unit["unit"], (FRONT - 1.2, FRONT + 8))
                got = wall_top(church, ["compania_pinksmooth" if "tower" in unit["unit"] else "compania_pink"], s, t, *reach)
                street = walk(s.at(21.8 if "4.02" in unit["unit"] else t, FRONT - 1.5))[0]
            if got is None:
                missing.append((s.name, unit["unit"], round(float(t), 1)))
            else:
                errors.append((s.name, unit["unit"], want, got - street, got - street - want))

print("FACADE HEIGHTS (m)      survey  model")
for name, unit, want, got, error in errors:
    if abs(error) > HEIGHT_LIMIT:
        print(f"  over limit: {name} {unit}: {want:.2f} vs {got:.2f} ({error:+.2f})")
e = np.abs([x[-1] for x in errors])
print(f"  {len(e)} dimensions: median error {np.median(e):.2f}, 90% under {np.percentile(e, 90):.2f}, worst {e.max():.2f}; {np.mean(e <= HEIGHT_LIMIT):.0%} within {HEIGHT_LIMIT}")
print("STREET DROPS (m, along each facade)")
for name, want, have in slopes:
    print(f"  {name:22} survey {want:+.2f}  model {have:+.2f}")
# Walking height against the ground people see: the Cathedral's terrace against the original scan, then the modelled paving.
raised = terrace.Raised()
scanned = ScanGround()
x, n = np.meshgrid(scanned.axis, scanned.axis)
walls = shapely.union_all([shapely.Polygon(r).buffer(0) for r in world["walls"]])
inside = np.isfinite(scanned.z) & shapely.contains_xy(raised.area.buffer(-1), x, n) & ~shapely.contains_xy(walls.buffer(1), x, n)
# The scan map holds the lowest point of each square metre, so take the model's lowest there too.
corner = np.linspace(-0.45, 0.45, 5)
dx, dn = (g.ravel() for g in np.meshgrid(corner, corner))
gap = np.abs(raised.height(x[inside][:, None] + dx, n[inside][:, None] + dn, np.nan).min(1) - scanned.z[inside])
feet = np.nanpercentile(gap, [50, 90])
print(f"TERRACE AGAINST THE SCAN: median gap {feet[0]:.2f} m, 90% under {feet[1]:.2f} m, over {len(gap)} square metres")
plaza = trimesh.load(MODELS / "plaza.glb", process=False)
paved = [plaza.geometry[f"ground_{n}"] for n in ("grass", "plaza", "paving", "road", "cobble", "flags", "broken")] + [g for n, g in portals.geometry.items() if n.endswith("_paving") and not n.startswith("carnes")]
paved = np.concatenate([g.triangles.mean(1) for g in paved]) * [1, 1, -1]
paved = paved[~shapely.contains_xy(raised.area.buffer(0.1), paved[:, 0], paved[:, 2]) & (np.hypot(paved[:, 0], paved[:, 2]) < 300)]
step = np.abs(walk(paved[:, [0, 2]]) - paved[:, 1])
print(f"FEET ON THE PAVING: 99% under {np.percentile(step, 99):.2f} m, worst {step.max():.2f} m, over {len(step)} surfaces")
floor = np.concatenate([plaza.geometry[f"ground_{n}"].triangles.mean(1) for n in ("cobble", "flags")]) * [1, 1, -1]
# Paving also runs in under the steps, where nobody sees it.
under = shapely.union_all([terrace.strip(f, 0, 5.8) for f in raised.flights.values()])
floor = floor[~shapely.contains_xy(under, floor[:, 0], floor[:, 2])]
lift = np.abs(raised.height(floor[:, 0], floor[:, 2], np.nan) - floor[:, 1])
print(f"FEET ON THE TERRACE: 90% under {np.nanpercentile(lift, 90):.2f} m, worst {np.nanmax(lift):.2f} m, over {np.isfinite(lift).sum()} surfaces")
print("corners shared with an earlier facade, not checked:", ", ".join(f"{n} {u} ({w})" for n, u, w in shared))
if missing:
    print("not found in model:", missing)
sys.exit(bool(missing or feet[1] > 0.2 or np.nanpercentile(lift, 90) > 0.1 or np.percentile(step, 99) > 0.1 or e.max() > HEIGHT_LIMIT or max(abs(w - h) for _, w, h in slopes) > SLOPE_LIMIT))
