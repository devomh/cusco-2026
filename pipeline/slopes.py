"""Street heights: even slopes along the streets, level from side to side, tied to what was measured."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy import sparse
from scipy.sparse.linalg import splu

GRADES = Path(__file__).parent.parent / "data" / "grades.json"
CARS = {"residential", "pedestrian", "living_street", "unclassified", "tertiary", "secondary", "primary", "service"}


class Rows:
    """Weighted equations between grid heights."""

    def __init__(self, count, half, step):
        self.n, self.half, self.step = count, half, step
        self.parts, self.right, self.used = [], [], 0

    def inside(self, points):
        return (np.abs(points) < self.half - 2 * self.step).all(1)

    def add(self, terms, value, weight):
        """terms: [(points, factor)]; the sum of factor x height at the points is value."""
        count = len(terms[0][0])
        weight = np.broadcast_to(np.asarray(weight, float), count)
        for points, factor in terms:
            f = (points + self.half) / self.step
            i = np.clip(np.floor(f).astype(int), 0, self.n - 2)
            u = f - i
            for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                share = np.where(du, u[:, 0], 1 - u[:, 0]) * np.where(dv, u[:, 1], 1 - u[:, 1])
                self.parts.append((np.arange(count) + self.used, (i[:, 1] + dv) * self.n + i[:, 0] + du, share * factor * weight))
        self.right.append(np.broadcast_to(np.asarray(value, float), count) * weight)
        self.used += count

    def solve(self, guess):
        r, c, v = (np.concatenate(p) for p in zip(*self.parts))
        a = sparse.csr_matrix((v, (r, c)), shape=(self.used, self.n**2))
        rest = np.concatenate(self.right) - a @ guess.ravel()
        return guess + splu((a.T @ a).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(a.T @ rest).reshape(guess.shape)


def even(grid, half, step, streets, held, squares=()):
    """streets: [(line, kind, width)]; held: 0-1 per grid point, how firmly its present height was measured."""
    n = grid.shape[0]
    axis = np.arange(n) * step - half
    x, north = np.meshgrid(axis, axis)
    nodes = np.column_stack([x.ravel(), north.ravel()])
    rows = Rows(n, half, step)

    # Everywhere: stay near the terrain model, loosely, and firmly where it was measured.
    index = np.arange(n * n)
    weight = 0.02 + 3.0 * held.ravel()
    rows.parts.append((index, index, weight))
    rows.right.append(grid.ravel() * weight)
    rows.used += n * n
    # Smooth ground: second differences both ways (weak, so that measured ground keeps its shape).
    calm = 1.0 - 0.9 * held
    for a, b in ((0, 1), (1, 0)):
        k = np.arange(n * n).reshape(n, n)
        before, here, after = (k[:, :-2], k[:, 1:-1], k[:, 2:]) if b else (k[:-2], k[1:-1], k[2:])
        w = 0.6 * calm.ravel()[here.ravel()]
        row = np.arange(here.size) + rows.used
        for cells, factor in ((before, 1), (here, -2), (after, 1)):
            rows.parts.append((row, cells.ravel(), factor * w))
        rows.right.append(np.zeros(here.size))
        rows.used += here.size

    firm = lambda p: held[np.clip(np.rint((p[:, 1] + half) / step).astype(int), 0, n - 1), np.clip(np.rint((p[:, 0] + half) / step).astype(int), 0, n - 1)]
    for line, kind, width in streets:
        if line.length < 6:
            continue
        s = np.arange(0, line.length, step)
        at = lambda q: shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(q, 0, line.length)))
        p = at(s)
        ahead = at(s + 1) - at(s - 1)
        ahead /= np.maximum(np.hypot(*ahead.T), 1e-6)[:, None]
        side = np.column_stack([-ahead[:, 1], ahead[:, 0]]) * (width / 2 + 1)
        ok = rows.inside(p)
        # Level from side to side (a slope across the street would show in every front).
        free = 1 - 0.95 * np.maximum.reduce([firm(p), firm(p + side), firm(p - side)])
        rows.add([(p[ok] + side[ok], 1), (p[ok] - side[ok], -1)], 0, (1.2 if kind in CARS else 0.4) * free[ok])
        # The same slope before and after: over 5 m against kinks and over 25 m against waves.
        for reach, w in ((5, 4.0), (25, 1.5)):
            t = s[(s >= reach) & (s <= line.length - reach)]
            if not len(t) or kind == "steps":
                continue
            a, b, c = at(t - reach), at(t), at(t + reach)
            ok = rows.inside(a) & rows.inside(b) & rows.inside(c)
            free = 1 - 0.95 * np.minimum.reduce([firm(a), firm(b), firm(c)])
            rows.add([(a[ok], 1), (b[ok], -2), (c[ok], 1)], 0, (w if kind in CARS else w / 3) * free[ok])

    for square in squares:  # one plane: every small triangle in it tilts alike
        inner = np.flatnonzero(shapely.contains_xy(square, nodes))
        p = nodes[inner]
        for d in (np.array([5.0, 0]), np.array([0, 5.0])):
            ok = shapely.contains_xy(square, p + d) & shapely.contains_xy(square, p - d)
            if ok.any():
                rows.add([(p[ok] - d, 1), (p[ok], -2), (p[ok] + d, 1)], 0, 2.0)

    # What the photos show, against the level lines of the fronts.
    seen = json.loads(GRADES.read_text())
    for g in seen["rises"]:
        a, b = np.array([g["from"]], float), np.array([g["to"]], float)
        if rows.inside(np.concatenate([a, b])).all():
            rows.add([(b, 1), (a, -1)], g["rise"], 1 / g["error"])
    for g in seen["level"]:
        p = np.array(g["points"], float)
        rows.add([(p[1:], 1), (p[:-1], -1)], 0, 12.0)
    return rows.solve(grid)
