"""The Cathedral's terrace: its floor, steps and pavement, and the terrace before Portal de Carnes.

The drone scan shows where everything is but is a blur at eye level, so scan.py measures the shapes here
(data/processed/steps.json and floor.npz) and the plaza draws them afresh with sharp paving.
"""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates, percentile_filter
from shapely.geometry import LineString, Polygon

from arcade import SCALE

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
CELL = 0.5  # spacing of the floor heights
SCALE.update(flags=3.2, cobble=1.6)
# Rough crest of each flight, left to right seen from the terrace, and the distance from the crest to the kerb as (metres along, metres out).
FLIGHTS = {
    "cathedral": ([(18.5, -1.8), (62.5, -54.3), (65.8, -57.6), (69.2, -59.9), (73.3, -60.9), (78.3, -60.3), (85.0, -57.2), (118.3, -31.8)], [(0, 7.0), (81, 7.0), (93, 3.9), (117, 3.0), (136, 2.4)]),
    "carnes": ([(-14.2, 33.2), (-5.8, 22.8), (7.5, 7.4), (10.4, 7.0), (15.0, 7.7), (18.0, 8.5)], [(0, 5.8), (33, 5.8), (37, 4.4), (41, 3.0), (44, 1.4)]),
}
# Between the flights a cobbled ramp climbs to Cuesta del Almirante; there the scan's own ground is kept.
MOUTH = Polygon([(5.3, 3.4), (13.1, -6.3), (18.7, -1.9), (19, 9), (8, 8)])
LAMPS = [(4.7, 5.2), (33.6, -17.3), (57.4, -45.8), (84.8, -52.5), (102.3, -40.8), (22.9, 2.2)]  # read off the scan
PLAN = lambda *p: Polygon([(a / 12 - 45, 62 - b / 12) for a, b in p])  # traced on a plan of the scan, 12 pixels to the metre
# Cobbled parts; the rest is flagstones.
COBBLES = [
    PLAN((700, 800), (630, 715), (700, 690), (790, 620), (860, 500), (935, 370), (990, 385), (900, 560), (845, 650), (790, 735), (745, 790)),
    PLAN((965, 690), (1030, 560), (1080, 490), (1245, 630), (1140, 720), (1060, 790), (1000, 740)).difference(LineString([(51.9, 15.3), (37.1, -1.3)]).buffer(1.5)),
    PLAN((500, 480), (560, 440), (800, 590), (760, 640), (640, 655)),
    PLAN((1440, 1190), (1770, 890), (1960, 1110), (1560, 1390), (1500, 1330)).difference(LineString([(75, -48), (112, -22)]).buffer(1.0)),
]
COBBLES[0] = COBBLES[0].buffer(1.3)  # with its banks
RAMP = COBBLES[0].buffer(0.5)
# Real fronts of the chapel, the Sagrada Familia and the houses between them, which the map places too far back.
FRONTS = [Polygon([(28.3, 12.9), (36.1, 6.9), (41.4, 15.3), (47.0, 23.5), (39.0, 28.0)]), Polygon([(57.7, 9.7), (49.0, 21.0), (53, 26), (62, 14)])]
SPACING = 0.5


def frames(points):
    """Unit vectors pointing out of the terrace at each point of a crest."""
    ahead = np.gradient(points, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    return np.column_stack([ahead[:, 1], -ahead[:, 0]])


def resample(points, smooth):
    line = LineString(points)
    s = np.linspace(0, line.length, round(line.length / SPACING) + 1)
    p = shapely.get_coordinates(line.interpolate(s))
    return s, gaussian_filter1d(p, smooth / SPACING, axis=0, mode="nearest") if smooth else p


def survey(parts):
    """Highest scanned point under 9 m in each 10 cm cell; gaps take the nearest value. Returns a height lookup."""
    px, x0, n1, wide, high = 10, -45, 62, 173, 137
    z = np.full((high * px + 1, wide * px + 1), np.nan)
    random = np.random.default_rng(0)
    for v, faces, *_ in parts:
        c = v[faces].mean(1)
        f = faces[(c[:, 0] > x0) & (c[:, 0] < x0 + wide) & (c[:, 2] > n1 - high) & (c[:, 2] < n1) & (c[:, 1] < 9)]
        if len(f):
            area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
            k = np.repeat(np.arange(len(f)), np.maximum(1, (area * 300).astype(int)))
            p = (v[f[k]] * random.dirichlet([1, 1, 1], len(k))[..., None]).sum(1)
            i, j = ((n1 - p[:, 2]) * px).astype(int).clip(0, high * px), ((p[:, 0] - x0) * px).astype(int).clip(0, wide * px)
            order = np.argsort(p[:, 1])
            z[i[order], j[order]] = np.fmax(z[i[order], j[order]], p[order, 1])
    z = z[tuple(distance_transform_edt(~np.isfinite(z), return_indices=True)[1])]
    return lambda x, n: map_coordinates(z, [(n1 - n) * px, (x - x0) * px], order=1, mode="nearest")


def measure_floor(look, floor):
    """Heights every half metre over the floor, without people, benches and walls."""
    x0, n0, x1, n1 = floor.bounds
    axis_x, axis_n = (np.arange(np.floor(a) - 1, np.ceil(b) + 1.1, CELL) for a, b in ((x0, x1), (n0, n1)))
    x, n = np.meshgrid(axis_x, axis_n)
    a = np.arange(-0.6, 0.61, 0.15)
    dx, dn = (g.ravel() for g in np.meshgrid(a, a))
    near = shapely.contains_xy(floor.buffer(1), x, n)
    z = np.full(x.shape, np.nan)
    z[near] = np.percentile(look(x[near][:, None] + dx, n[near][:, None] + dn), 30, axis=1)
    nearest = z[tuple(distance_transform_edt(np.isnan(z), return_indices=True)[1])]
    around = percentile_filter(nearest, 25, size=9)
    ramp = shapely.contains_xy(RAMP, x, n)
    z[(z > around + np.where(ramp, 1.3, 0.35)) | ~shapely.contains_xy(floor, x, n)] = np.nan
    z = z[tuple(distance_transform_edt(np.isnan(z), return_indices=True)[1])]
    smooth = gaussian_filter1d(gaussian_filter1d(z, 1.5, axis=0), 1.5, axis=1)
    np.savez_compressed(PROCESSED / "floor.npz", x=axis_x, n=axis_n, z=np.where(ramp, gaussian_filter1d(gaussian_filter1d(z, 1, axis=0), 1, axis=1), smooth).astype("f4"))


def measure(look):
    """Crest, step size, kerb and pavement of each flight."""
    depth = np.arange(-3, 8, 0.1)

    def profile(p):
        """Height by station and distance from the crest; the 35th percentile over 3 m along it leaves out people."""
        q = p[:, None] + frames(p)[:, None] * depth[None, :, None]
        return percentile_filter(look(q[..., 0], q[..., 1]), 35, size=(7, 1))

    out = {}
    for name, (guess, kerbs) in FLIGHTS.items():
        s, p = resample(guess, 0.6)
        for _ in range(2):  # move the crest to where the ground first drops by half a step
            h = profile(p)
            flat = (depth > -3) & (depth < -1.7)
            slope, level = np.polyfit(depth[flat], h[:, flat].T, 1)
            drop = level[:, None] + slope[:, None] * depth - h > 0.13
            drop[:, depth < -1.6] = False
            found = drop.any(1) & (depth[drop.argmax(1)] < 1.6)
            shift = np.interp(s, s[found], depth[drop.argmax(1)][found])
            shift = gaussian_filter1d(percentile_filter(shift, 50, size=13), 4)
            p = p + frames(p) * shift[:, None]
            s, p = resample(p, 0.5)
        h = profile(p)
        slope, level = np.polyfit(depth[flat], h[:, flat].T, 1)
        crest = gaussian_filter1d(percentile_filter(level, 50, size=9), 4)
        kerb = np.interp(s, *np.array(kerbs).T)
        # Pavement: a plane between the foot of the steps and the kerb.
        edge, fall = np.empty(len(s)), np.empty(len(s))
        for k in range(len(s)):
            near = (depth < kerb[k] - 0.3) & (depth > max(kerb[k] - 1.7, 0.4 * kerb[k]))
            fall[k], edge[k] = np.polyfit(kerb[k] - depth[near], h[k, near], 1)
        fall = gaussian_filter1d(percentile_filter(fall.clip(0, 0.13), 50, size=9), 4)
        edge = gaussian_filter1d(percentile_filter(edge, 50, size=9), 4)
        foot = edge + fall * kerb
        on = (depth > 0.3) & (depth < 1.6)
        steep = [np.polyfit(depth[on], h[k, on], 1)[0] for k in np.flatnonzero(crest - foot > 0.7 * (crest - foot).max())]
        out[name] = {"crest": np.round(np.column_stack([p, crest]), 3).tolist(), "kerb": np.round(kerb, 2).tolist(), "edge": np.round(edge, 3).tolist(), "fall": np.round(fall, 4).tolist(), "steep": round(float(-np.median(steep)), 3)}
        print(f"{name} steps: {s[-1]:.0f} m long, {-np.median(steep):.2f} m down per metre, {(crest - edge).max():.1f} m high at most")
    (PROCESSED / "steps.json").write_text(json.dumps(out))
    return out


class Patch:
    def height(self, x, n, otherwise):
        """The same split into triangles as web/src/walk.ts."""
        x, n = np.asarray(x, float), np.asarray(n, float)
        fx, fn = (x - self.x[0]) / CELL, (n - self.n[0]) / CELL
        i, j = np.floor(fx).astype(int).clip(0, len(self.x) - 2), np.floor(fn).astype(int).clip(0, len(self.n) - 2)
        u, v = fx - i, fn - j
        a, b, c, d = self.z[j, i], self.z[j, i + 1], self.z[j + 1, i], self.z[j + 1, i + 1]
        z = np.where(u + v <= 1, a + (b - a) * u + (c - a) * v, d + (c - d) * (1 - u) + (b - d) * (1 - v))
        inside = np.isfinite(z) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & shapely.contains_xy(self.area, x, n)
        return np.where(inside, z, otherwise)

    def patch(self):
        """For world.json; cells outside are null."""
        return {"x": self.x[0], "n": self.n[0], "step": CELL, "columns": len(self.x), "outline": np.round(np.asarray(self.area.exterior.coords), 2).tolist(), "heights": [None if np.isnan(v) else round(float(v), 2) for v in self.z.ravel()]}


class Raised(Patch):
    """Everything above, ready to build from; heights hold on the floor, the steps (as a ramp) and the pavement."""

    def __init__(self):
        self.flights = json.loads((PROCESSED / "steps.json").read_text())
        data = np.load(PROCESSED / "floor.npz")
        self.x, self.n, self.z = data["x"], data["n"], data["z"].astype(float)
        self.strips = [strip(f, 0) for f in self.flights.values()]
        borders = [strip(f, -0.6, 0.1) for f in self.flights.values()]
        lane = Polygon([(27.6, 20.2), (31.6, 16.3), (39.5, 27.7), (36, 31)])  # Cuesta del Almirante is ordinary street
        floor = shapely.union_all([Polygon(json.loads((PROCESSED / "floor.json").read_text())).difference(lane), *self.strips, *borders])
        self.floor = floor.buffer(1.2, join_style="mitre").buffer(-1.2, join_style="mitre").difference(shapely.union_all(self.strips))
        self.area = shapely.union_all([self.floor, *self.strips]).buffer(0.02)
        x, n = (g.ravel() for g in np.meshgrid(self.x, self.n))
        for flight, ground in zip(self.flights.values(), self.strips):
            on = np.flatnonzero(shapely.contains_xy(ground.buffer(0.75).difference(self.floor), x, n))
            crest = np.array(flight["crest"])
            line = LineString(crest[:, :2])
            where = shapely.line_locate_point(line, shapely.points(x[on], n[on]))
            away = shapely.distance(line, shapely.points(x[on], n[on]))
            s = shapely.line_locate_point(line, shapely.points(crest[:, :2]))
            level, edge, fall, kerb = (np.interp(where, s, v) for v in (crest[:, 2], flight["edge"], flight["fall"], flight["kerb"]))
            self.z.ravel()[on] = np.maximum(level - flight["steep"] * np.maximum(away - 0.2, 0), edge + fall * (kerb - away))
        self.z[~shapely.contains_xy(self.area.buffer(0.72), x, n).reshape(self.z.shape)] = np.nan
        self.z = np.round(self.z, 2)

    def lower(self, grid, half, step):
        """The coarse height grid would ramp from the steps down over the street: keep it at street level up to the kerbs."""
        axis = np.arange(grid.shape[0]) * step - half
        x, n = (g.ravel() for g in np.meshgrid(axis, axis))
        for flight in self.flights.values():
            crest, kerb = np.array(flight["crest"])[:, :2], np.array(flight["kerb"])
            line = LineString(crest + frames(crest) * kerb[:, None])
            on = np.flatnonzero(shapely.contains_xy(self.area.intersection(line.buffer(4.2)), x, n))
            points = shapely.points(x[on], n[on])
            s = shapely.line_locate_point(line, points)
            street = np.interp(s, shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(line))), flight["edge"]) - 0.12
            grid.ravel()[on] = np.minimum(grid.ravel()[on], np.round(street, 3))

    def meet(self, grid, half, step, street, reach=10):
        """Let a street that leaves the terrace start at its level."""
        axis = np.arange(grid.shape[0]) * step - half
        x, n = (g.ravel() for g in np.meshgrid(axis, axis))
        steps = shapely.union_all(self.strips).buffer(step * 1.5)  # `lower` has set the street in front of these
        on = np.flatnonzero(shapely.contains_xy(street.difference(steps), x, n))
        rim, inner, changed = self.area.exterior, self.area.buffer(-0.1), {}
        street_at = lambda a, b: float(map_coordinates(grid, [[(b + half) / step], [(a + half) / step]], order=1)[0])
        for k in on:
            here = shapely.Point(x[k], n[k])
            edge = rim.interpolate(rim.project(here))
            level = float(self.height(*shapely.get_coordinates(shapely.shortest_line(edge, inner))[1], np.nan))
            if self.area.contains(here):
                changed[k] = float(self.height(x[k], n[k], level))
            else:
                changed[k] = grid.ravel()[k] + (level - street_at(edge.x, edge.y)) * max(0, 1 - here.distance(edge) / reach)
        for k, z in changed.items():
            grid.ravel()[k] = round(z, 3)

def strip(flight, near, far=None):
    """The ground between two distances from the crest."""
    p = np.array(flight["crest"])[:, :2]
    out = frames(p)
    far = np.array(flight["kerb"]) if far is None else np.full(len(p), far)
    a, b = p + out * near, p + out * far[:, None]
    return shapely.union_all(shapely.make_valid([Polygon([a[k], a[k + 1], b[k + 1], b[k]]) for k in range(len(p) - 1)])).buffer(0.01)


def steps(m, flights, beyond):
    """Treads, risers, the border along the crest, the pavement and its kerb."""
    rng = np.random.default_rng(12)
    for flight in flights.values():
        crest, kerb = np.array(flight["crest"]), np.array(flight["kerb"])
        p, level, out = crest[:, :2], crest[:, 2], frames(crest[:, :2])
        edge, fall = np.array(flight["edge"]), np.array(flight["fall"])
        tread = 0.53
        rise = tread * flight["steep"]
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        pavement = lambda d: edge + fall * (kerb - d)
        at = lambda d, u: np.column_stack([p + out * np.broadcast_to(d, len(p))[:, None], np.broadcast_to(u, len(p))])[:, [0, 2, 1]]

        def ribbon(material, a, b, normal, v0, v1, shade=None, use=None):
            k = np.arange(len(p) - 1)
            k = k if use is None else k[use[:-1] | use[1:]]
            f = np.concatenate([np.c_[k, k + 1, k + 1 + len(p)], np.c_[k, k + 1 + len(p), k + len(p)]])
            uv = np.concatenate([np.c_[run, np.broadcast_to(v0, len(p))], np.c_[run, np.broadcast_to(v1, len(p))]])
            m.add(material, np.concatenate([a, b]), np.tile(normal, (2, 1)), uv, f, shade)

        up, face = np.tile([0.0, 1.0, 0.0], (len(p), 1)), np.column_stack([out[:, 0], np.zeros(len(p)), out[:, 1]])
        ribbon("flags", at(-0.55, level + 0.02), at(0.0, level + 0.02), up, 0, 0.55, np.array([1.0, 0.98, 0.94]))
        for k in range(1, 14):
            d, top = tread * (k - 1), level - rise * (k - 1) + 0.02
            seen = top > pavement(d) + 0.03
            if not seen.any():
                break
            offset = rng.random() * 2
            tone = np.array([0.9, 0.94, 0.9]) * rng.uniform(0.88, 1.0)
            ribbon("smooth", at(d, top), at(d, top - rise - 0.02), face, offset, offset + rise, tone * 0.86, seen)
            below = top - rise
            on = below > pavement(d + tread) - rise
            ribbon("smooth", at(d - 0.02, below), at(d + tread, below), up, offset, offset + tread, tone, on)
            joint = np.arange(rng.uniform(0.2, 0.9), run[-1], 0.92)  # dark joints between the blocks of a step
            at_joint = lambda q: np.column_stack([np.interp(joint, run, q[:, c]) for c in range(3)])
            side = np.column_stack([np.interp(joint, run, -out[:, 1]), np.zeros(len(joint)), np.interp(joint, run, out[:, 0])]) * 0.009
            shown = np.interp(joint, run, seen.astype(float)) > 0.99
            for a, b, n in ((at(d + 0.004, top), at(d + 0.004, top - rise), face), (at(d, below + 0.004), at(d + tread, below + 0.004), up)):
                a, b, n = at_joint(a)[shown], at_joint(b)[shown], at_joint(n)[shown]
                i = np.arange(len(a))
                w, c = side[shown], len(a)
                m.add("smooth", np.concatenate([a - w, a + w, b + w, b - w]), np.tile(n, (4, 1)), np.zeros((4 * c, 2)), np.concatenate([np.c_[i, i + c, i + 2 * c], np.c_[i, i + 2 * c, i + 3 * c]]), np.array([0.3, 0.29, 0.27]))
        cross = np.linspace(0, 1, 5)
        for a, b in zip(cross, cross[1:]):  # the pavement runs in under the steps
            ribbon("flags", at(kerb * a, pavement(kerb * a)), at(kerb * b, pavement(kerb * b)), up, kerb * a, kerb * b)
        # Where the steps end beside higher ground, a wall closes the difference.
        for k, side in ((0, -1), (-1, 1)):
            d = np.linspace(0, kerb[k], 9)
            row, past = p[k] + out[k] * d[:, None], side * np.array([-out[k][1], out[k][0]])
            if past @ (p[k] - p[k - 1 if k else 1]) < 0:
                past = -past
            low = np.maximum(level[k] - flight["steep"] * d, edge[k] + fall[k] * (kerb[k] - d))
            for shift in (0.05, 0.3):
                high = beyond(*(row + past * shift).T)
                if np.isfinite(high).any():
                    break
            high = np.where(np.isfinite(high), high, low)
            for i in range(len(d) - 1):
                a, b = row[i], row[i + 1]
                top, foot = np.maximum(high[i:i + 2], low[i:i + 2] - 0.1), low[i:i + 2] - rise - 0.4
                for sign in (1, -1):
                    m.quad("smooth", [[a[0], foot[0], a[1]], [b[0], foot[1], b[1]], [b[0], top[1], b[1]], [a[0], top[0], a[1]]], sign * np.array([past[0], 0, past[1]]), [[d[i], 0], [d[i + 1], 0], [d[i + 1], 1], [d[i], 1]], np.array([0.7, 0.67, 0.63]))
        grey = np.array([0.66, 0.68, 0.68])
        ribbon("smooth", at(kerb - 0.25, edge + 0.012), at(kerb, edge + 0.012), up, 0, 0.25, grey)
        ribbon("smooth", at(kerb, edge + 0.012), at(kerb, edge - 0.5), face, 0, 0.5, grey)
