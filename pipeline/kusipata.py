"""The sunken floor of Plaza Regocijo. Distances down the west street and across towards Garcilaso."""
import numpy as np
import shapely
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import LineString, Polygon

import stairs
import terrace

LEVEL = 1.65  # low corner by the crossing at the south end of Garcilaso
DOWN = np.array([0.483, -np.sqrt(1 - 0.483**2)])
ACROSS = np.array([-DOWN[1], DOWN[0]])


def at(u, v):
    return [-195.2, -69.9] + np.asarray(u)[..., None] * DOWN + np.asarray(v)[..., None] * ACROSS


# Pairs of points at foot and crest. The diagonal way 1185154490 runs up the mitre.
# About seven risers in the photo Plaza Regocijo, Cusco.jpg, six mapped on 1122188914. The two narrow lawns between
# flights are banks. The high corner needs ten to reach the existing pavement without a jump.
CORNER = (6.8, 5.4, 0.4, 0.8)
WEST = [(u, 4.4, u, 0.8) for u in (17.7, 26.4, 45, 51.8, 59)]
# City Hall: five or six below the gable, dying away round the right end.
HALL = [CORNER, (7.7, 12, 1.6, 12), (8, 21, 2, 21), (8, 29, 2.4, 29),
        (7.9, 31, 2.6, 31), (7.6, 33, 2.8, 33), (7, 35, 3, 35), (6.4, 36, 3.2, 36),
        (6, 36.5, 3.4, 36.5), (5.9, 37, 3.6, 37)]
# On the low sides the paving itself climbs the last few decimetres.
WALK = [WEST[-1], (61, 6, 65, 2), (64.5, 19, 66.4, 19), (64, 44.8, 65.6, 46.5),
        (12, 44.8, 12, 46.3), (9.3, 42, 5.6, 43.5), (8, 39, 4.2, 40), HALL[-1]]
RIM = [(10, HALL), (10, [CORNER, WEST[0]]), (0, WEST[:2]), (7, WEST[1:3]),
       (0, WEST[2:4]), (6, WEST[3:]), (0, WALK)]


class Square(terrace.Patch):
    def __init__(self, height):
        rim = np.array([CORNER, *WEST, *WALK[1:], *HALL[-2:0:-1]])
        self.floor = Polygon(at(*rim[:, :2].T))
        self.area = Polygon(at(*rim[:, 2:].T))
        banks = []
        self.strips = []
        samples = []
        for count, pairs in RIM:
            # Sample the pavement at short intervals. Allow the upper steps to run out as it falls.
            line = np.array(pairs)
            rows = [np.linspace(a, b, int(np.linalg.norm(b - a)) + 1, endpoint=False) for a, b in zip(line, line[1:])]
            u, v, x, y = np.vstack([*rows, line[-1]]).T
            foot, crest = at(u, v), at(x, y)
            rise = height(*crest.T) - LEVEL
            t = np.linspace(0, 1, 2 * (count or 1) + 1)[:, None]
            p = foot + t[:, :, None] * (crest - foot)
            z = t * rise
            fade = np.ones(len(u))
            if count:
                fade = np.clip((37 - v) / 5, 0, 1) * np.clip((59 - u) / 3, 0, 1)
                if pairs is HALL:
                    z += fade * (np.minimum(t * rise[0], rise) - z)
            bank = not count and pairs is not WALK
            if bank:
                banks.append(Polygon([foot[0], foot[-1], crest[-1], crest[0]]))
            self.strips.append((count, p, LEVEL + z, fade, bank))
            samples.append(np.column_stack([p.reshape(-1, 2), z.ravel() + LEVEL]))
        self.banks = shapely.union_all(banks)
        # Feet follow a ramp through the middle of each tread, as on the Cathedral steps.
        x0, n0, x1, n1 = self.area.bounds
        self.x, self.n = (np.arange(a - 1, b + 1.5, terrace.CELL) for a, b in ((x0, x1), (n0, n1)))
        x, n = np.meshgrid(self.x, self.n)
        data = np.vstack(samples)
        self.z = height(x, n)
        inside = shapely.contains_xy(self.area, x, n)
        self.z[inside] = LinearNDInterpolator(data[:, :2], data[:, 2])(x[inside], n[inside])
        self.z[shapely.contains_xy(self.floor, x, n)] = LEVEL
        self.z[~shapely.contains_xy(self.area.buffer(0.75), x, n)] = np.nan
        self.z = self.z.round(2)

    def draw(self, m, green, pool):
        walls = []
        lawn = green.intersection(self.floor)
        flat = lambda p: np.full(len(p), LEVEL)
        grass = np.array([0.8, 0.68, 0.85])
        stairs.surface(m, "grass", lawn, flat, grass)
        stairs.surface(m, "flags", self.floor.difference(lawn).difference(pool.buffer(-0.1)), flat, stairs.SLABS)
        for count, p, z, fade, bank in self.strips:
            if bank:
                stairs.wall(m, LineString(p[0]), 0.22, lambda q: LEVEL - 0.1, lambda q: LEVEL + 0.13, "smooth", stairs.STEP_STONE)
                for j in (0, -1):
                    line = LineString(p[:, j])
                    slope = (z[-1, j] - LEVEL) / line.length
                    top = lambda q: LEVEL + 0.19 - (q - p[0, j]) @ ACROSS * slope
                    walls.append(stairs.wall(m, line, 0.24, lambda q: LEVEL - 0.15, top, "rubble", stairs.RUBBLE, 0.08, stairs.STEP_STONE))
            # Half a tread at either end puts each riser midway between ramp samples.
            previous = z[0]
            for k in range(count + 1):
                start, end = (max(0, 2 * k - 1), min(2 * count, 2 * k + 1)) if count else (0, 2)
                a, b = p[start], p[end]
                low, high = z[start], z[end]
                material, tone = ("grass", grass) if bank else ("flags", stairs.SLABS)
                if count:
                    material, tone = "smooth", stairs.STEP_STONE * (1 - 0.06 * (k % 2))
                    low = low + (z[2 * k] - low) * fade
                    high = high + (z[2 * k] - high) * fade
                # The worn front edge catches the light. Shade the back under the next riser.
                edge = np.clip((low - previous) * 10, 0, 1)
                back = np.clip((z[min(2 * k + 2, 2 * count)] - high) * 10, 0, 1) * fade
                for i in range(len(a) - 1):
                    pair = slice(i, i + 2)
                    q = np.array([a[i], a[i + 1], b[i + 1], b[i]])
                    h = np.r_[low[pair], high[pair][::-1]]
                    colour = tone
                    if count:
                        colour = tone * np.r_[1 + 0.23 * edge[pair], 1 - 0.42 * back[pair][::-1]][:, None]
                    m.quad(material, np.c_[q[:, 0], h, q[:, 1]], [0, 1, 0], q, colour)
                    if count and k:
                        normal = a[i] - b[i]
                        normal /= np.linalg.norm(normal)
                        out = [normal[0], 0, normal[1]]
                        stairs.quads(m, "smooth", *a[pair], previous[pair] - 0.015, low[pair], out, tone * 0.67)
                previous = high
            # Seal the joint where the coarse street mesh cuts across the crest.
            for i in range(len(b) - 1):
                pair = slice(i, i + 2)
                dx, dn = b[i + 1] - b[i]
                normal = np.array([dn, 0, -dx]) / np.hypot(dx, dn)
                for side in (normal, -normal):
                    stairs.quads(m, "smooth", *b[pair], high[pair] - 0.06, high[pair], side, stairs.STEP_STONE)
        return walls
