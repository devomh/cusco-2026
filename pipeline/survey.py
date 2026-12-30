"""The municipal survey (data/survey.json) placed on the map."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Polygon

SCAN_GROUND = Path(__file__).parent.parent / "data" / "processed" / "scan_ground.npz"
SURVEY = json.loads((Path(__file__).parent.parent / "data" / "survey.json").read_text())["sectors"]


class Sector:
    """Facade coordinates: t = surveyed metres from the left end, depth = metres behind the facade."""

    def __init__(self, data):
        self.data, self.name, self.length = data, data["sector"], data["length"]
        a, b = np.array(data["line"], float)
        self.origin, span = a, b - a
        self.scale = np.hypot(*span) / self.length  # the map and the survey differ by a few percent
        self.along = span / np.hypot(*span)
        self.back = np.array([-self.along[1], self.along[0]])

    def at(self, t, depth=0.0):
        t, depth = np.asarray(t, float)[..., None], np.asarray(depth, float)[..., None]
        return self.origin + self.along * t * self.scale + self.back * depth

    def depths(self, xy):
        return (np.asarray(xy) - self.origin) @ self.back

    def slab(self, start, end, near, far):
        return Polygon(self.at([start, end, end, start], [near, near, far, far]))

    def profile(self):
        """Ground heights along the facade, relative within the sector: (points, z)."""
        # Eaves are level, so a facade that is taller on the right stands on ground that falls to the right.
        t, z = [0.0], [0.0]
        for u in self.data["units"]:
            t.append(u["to"])
            z.append(z[-1] + ((u["left"] - u["right"]) if u["left"] and u["right"] else np.nan))
        if np.isnan(z).any() or abs(z[-1] - self.data["rise"]) > 0.3:
            t, z = [0.0, self.length], [0.0, self.data["rise"]]
        else:
            z = np.array(z) * self.data["rise"] / z[-1]
        s = np.arange(0, self.length + 0.1, 4.0)
        return self.at(s, np.full(len(s), -1.0)), np.interp(s, t, z)


SECTORS = [Sector(s) for s in SURVEY]


def measured(unit):
    """[(t, height)] for the dimensions that exist."""
    ts = (unit["from"], (unit["from"] + unit["to"]) / 2, unit["to"])
    return [(t, h) for t, h in zip(ts, (unit["left"], unit["mid"], unit["right"])) if h]


class ScanGround:
    """Ground measured by the drone scan: exact where it was seen, usable up to 4 m beyond."""

    def __init__(self):
        data = np.load(SCAN_GROUND)
        self.axis, self.z = data["axis"], data["z"].astype(float)
        missing = ~np.isfinite(self.z)
        away, nearest = distance_transform_edt(missing, return_indices=True)
        filled = self.z[tuple(nearest)]
        self.height = RegularGridInterpolator((self.axis, self.axis), filled, bounds_error=False, fill_value=0)
        self.away = RegularGridInterpolator((self.axis, self.axis), away, bounds_error=False, fill_value=99)

    def points(self, avoid, spacing=6):
        """Street-level samples as (points, z)."""
        x, n = np.meshgrid(self.axis[::spacing], self.axis[::spacing])
        z = self.z[::spacing, ::spacing]
        keep = np.isfinite(z) & ~shapely.contains_xy(avoid, x, n)
        return np.column_stack([x[keep], n[keep]]), z[keep]

    def near(self, points, limit):
        """[(index, z)] for points within limit metres of scanned ground."""
        away = self.away(points[:, ::-1])
        return [(i, float(self.height(points[i, ::-1])[0])) for i in np.flatnonzero(away < limit)]


def fit_terrain(axis, grid, height_at, outlines):
    """Pull the satellite terrain onto the drone scan and the surveyed street profiles."""
    scan = ScanGround()
    streets = [s for s in SECTORS if not s.data.get("on_scan") and not s.data.get("unsurveyed")]
    profiles = [s.profile() for s in streets]
    # One vertical offset per sector: meet the scan and the neighbours, and stay near the satellite ground.
    rows, rhs = [], []

    def equation(weight, value, **terms):
        row = np.zeros(len(streets))
        for k, v in terms.items():
            row[int(k[1:])] = v * weight
        rows.append(row)
        rhs.append(value * weight)

    for i, (p, z) in enumerate(profiles):
        equation(0.3, float(np.mean(height_at(grid, p[:, 0], p[:, 1]) - z)), **{f"s{i}": 1})
        seen = scan.near(p, 5)
        if seen:
            equation(2.0, float(np.mean([h - z[k] for k, h in seen])), **{f"s{i}": 1})
        for j in range(i):
            q, w = profiles[j]
            d = np.hypot(*(p[:, None] - q[None]).transpose(2, 0, 1))
            a, b = np.unravel_index(d.argmin(), d.shape)
            if d[a, b] < 18:
                equation(1.0, w[b] - z[a], **{f"s{i}": 1, f"s{j}": -1})
    offsets = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    raised = shapely.union_all([s.slab(0, s.length, -9, 40) for s in SECTORS if s.data.get("on_scan")] + list(outlines))
    scan_points, scan_z = scan.points(raised)
    points = np.concatenate([p for p, _ in profiles] + [scan_points])
    target = np.concatenate([z + o for (_, z), o in zip(profiles, offsets)] + [scan_z])
    residual = target - height_at(grid, points[:, 0], points[:, 1])

    # Smoothly spread the corrections (kriging): close on the measurements, fading out over about 50 m.
    kernel = lambda p, q: np.exp(-((p[:, None] - q[None]) ** 2).sum(2) / (2 * 22.0**2))
    weights = np.linalg.solve(kernel(points, points) + 0.004 * np.eye(len(points)), residual)
    x, n = np.meshgrid(axis, axis)
    nodes = np.column_stack([x.ravel(), n.ravel()])
    fitted = grid.ravel() + kernel(nodes, points) @ weights

    w = np.clip(1 - scan.away(nodes[:, ::-1]) / 5, 0, 1)
    # Surveyed streets keep their own profile where the edge of the scan reaches them.
    own = shapely.union_all([shapely.LineString(p).buffer(4) for p, _ in profiles])
    beside = shapely.distance(own, shapely.points(nodes))
    w *= np.clip(beside / 5, 0, 1)
    held = np.maximum(w, np.clip(1 - beside / 5, 0, 1))  # how firmly each height was measured
    fitted = fitted * (1 - w) + scan.height(nodes[:, ::-1]) * w

    for s in SECTORS:
        f = s.data.get("floor", {})
        if "front" not in f:
            continue
        t = np.arange(f["from"] + 8, f["to"] - 3, 2.0)
        ahead = s.at(t, np.full(len(t), -1.5))
        s.floor_level = float(np.median([h for _, h in scan.near(ahead, 1.5)]))
        slab = s.slab(f["from"], f["to"], f["front"], s.data["depth"])
        w = np.clip(1 - shapely.distance(slab, shapely.points(nodes)) / f["ramp"], 0, 1)
        fitted, held = fitted * (1 - w) + s.floor_level * w, np.maximum(held, w)
    return fitted.reshape(grid.shape), held.reshape(grid.shape)
