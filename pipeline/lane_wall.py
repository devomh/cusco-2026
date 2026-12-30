"""The foot of the Triunfo church in Calle Triunfo, which the drone could not see.

The scan's wall is sound down to a torn edge some 2-4 m above the street. A flat panel in the plane of the wall takes over
from there: at its top it repeats the scan's own picture, and further down that picture goes on with stones copied from
the same wall higher up, joined along the least visible line. The photograph "Calle Triunfo - Cusco.jpg" shows that the
courses do run down to the pavement without a plinth. The stone house after it stands on darker courses: see chapels.py.
"""
import numpy as np
import trimesh
from PIL import Image

A, B = np.array([123.5, -34.5]), np.array([158.0, -16.5])  # a line along the lane; walls stand 0.2-0.8 m behind it
ALONG = (B - A) / np.hypot(*(B - A))
OUT = np.array([ALONG[1], -ALONG[0]])  # towards the street
CELL = 0.02  # metres per pixel
LOW, HIGH = 2.8, 13.4
START, CORNER, END = 9.6, 27.45, 34.42  # the walled yard, the stone house, and the end of that
FOOT = 6.95  # the stone house: chapels.py draws what is below
# Down to these heights the scan is sound (metres along, height).
SOUND = np.array([(START, 4.75), (13.5, 4.85), (14.4, 5.2), (15.3, 6.3), (17, 6.3), (18, 6.3), (20, 6.7), (22.6, 7.0), (23.4, 7.75), (27, 7.75), (CORNER, 7.75), (CORNER + 0.01, FOOT), (END, FOOT)])
OVERLAP = 0.6  # more than the pieces reach into the sound wall
# What each stretch is mended with: (from, to), size of the pieces, and clean patches of wall (along, along, height, height).
MEND = [
    ((START, 15.0), 1.7, [(9.9, 15.0, 5.0, 8.4)]),
    ((14.6, CORNER), 1.4, [(19.1, 22.65, 6.9, 10.3), (25.2, 27.35, 7.9, 10.0), (23.5, 24.7, 7.9, 10.0)]),
]
SEED = 3


def place(v):
    """Along the wall, height, and distance in front of the line."""
    flat = v[..., [0, 2]] - A
    return np.stack([flat @ ALONG, v[..., 1], flat @ OUT], -1)


def street(t):
    return 3.44 + 0.036 * (t - START)


def picture(parts):
    """The wall seen straight from the street: colours, and how far each spot lies in front of the line (-9: nothing there)."""
    wide, tall = int(END / CELL) + 1, int((HIGH - LOW) / CELL)
    colours, front = np.zeros((tall, wide, 3), np.uint8), np.full((tall, wide), -9.0)
    for v, faces, uv, material in parts:
        q = place(v)[faces]
        near = (q[..., 0].max(1) > START) & (q[..., 0].min(1) < END) & (q[..., 1].min(1) < HIGH) & (np.abs(q[..., 2] + 0.45) < 0.6).all(1)
        if not near.any():
            continue
        q, t = q[near], uv[faces[near]]
        image = np.asarray(material.baseColorTexture.convert("RGB"))
        h, w = image.shape[:2]
        steps = np.ceil(np.maximum(np.linalg.norm(q[:, 1] - q[:, 0], axis=1), np.linalg.norm(q[:, 2] - q[:, 0], axis=1)) / CELL / 0.6).astype(int) + 1
        for n in np.unique(steps):
            i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
            share = np.stack([i, j], -1)[i + j <= n] / n
            share = np.column_stack([1 - share.sum(1), share])
            p, c = ((share @ x[steps == n]).reshape(-1, x.shape[-1]) for x in (q, t))
            x, y = (p[:, 0] / CELL).astype(int), ((HIGH - p[:, 1]) / CELL).astype(int)
            order = np.argsort(p[:, 2])
            order = order[((x >= 0) & (x < wide) & (y >= 0) & (y < tall))[order]]
            order = order[p[order, 2] >= front[y[order], x[order]]]
            front[y[order], x[order]] = p[order, 2]
            colours[y[order], x[order]] = image[((1 - c[order, 1]) * h).astype(int).clip(0, h - 1), (c[order, 0] * w).astype(int).clip(0, w - 1)]
    return colours, front


def seam(cost):
    """The cheapest way through a strip from top to bottom: its column in every row."""
    total = cost.copy()
    for y in range(1, len(total)):
        pad = np.pad(total[y - 1], 1, constant_values=np.inf)
        total[y] += np.minimum(np.minimum(pad[:-2], pad[1:-1]), pad[2:])
    x = [int(total[-1].argmin())]
    for y in range(len(total) - 2, -1, -1):
        lo = max(x[-1] - 1, 0)
        x.append(lo + int(total[y, lo : x[-1] + 2].argmin()))
    return np.array(x[::-1])


def sew(colours, known):
    """Fill what is not known with overlapping pieces of clean wall, each cut out along the line where it matches best."""
    rng = np.random.default_rng(SEED)
    image, source, known = colours.astype(float), colours.astype(float), known.copy()
    dark = (colours.max(2) < 75) & known
    row, column = lambda u: int(round((HIGH - u) / CELL)), lambda t: int(round(t / CELL))
    for (t0, t1), size, clean in MEND:
        n, lap = int(size / CELL), int(size / CELL * 0.3)
        sources = [(y, x) for a, b, lo, hi in clean for y in range(row(hi), row(lo) - n, 3) for x in range(column(a), column(b) - n, 3)]
        used = []
        left, right = column(t0), min(column(t1), image.shape[1])
        first = min(np.nonzero(~known[:, x])[0].min() for x in range(left, right) if not known[:, x].all())
        for y in range(first - lap, image.shape[0], n - lap):
            for x in range(left, right, n - lap):
                y1, x1 = min(y + n, image.shape[0]), min(x + n, right)
                h, w = y1 - y, x1 - x
                have = known[y:y1, x:x1]
                if h < 3 or w < 3 or have.all():
                    continue
                want = image[y:y1, x:x1]
                picks = [sources[k] for k in rng.permutation(len(sources))[:900]]
                errors = np.array([
                    (((source[a : a + h : 2, b : b + w : 2] - want[::2, ::2]) ** 2).sum(-1) * have[::2, ::2]).sum() / max(have[::2, ::2].sum(), 1)
                    + 6000 * max(0, dark[a : a + h, b : b + w].mean() - (dark[y:y1, x:x1] & have).sum() / max(have.sum(), 1))  # water stains start at the top
                    + sum(700 for c, d in used if abs(a - c) < n / 2 and abs(b - d) < n / 2)
                    for a, b in picks
                ])
                a, b = picks[int(errors.argmin())]
                used.append((a, b))
                piece = source[a : a + h, b : b + w]
                off = ((piece - want) ** 2).sum(-1)
                take = np.ones((h, w), bool)
                if have[:, : min(lap, w)].mean() > 0.6 and w > lap:
                    take &= np.arange(w) >= seam(off[:, :lap] + 1)[:, None]
                if have[: min(lap, h)].mean() > 0.6 and h > lap:
                    take &= np.arange(h)[:, None] >= seam(off[:lap].T + 1)[None]
                take |= ~have
                soft = np.asarray(Image.fromarray((take * 255).astype(np.uint8)).resize((w, h)).reduce(2).resize((w, h), Image.BILINEAR)) / 255
                soft = np.where(have, soft, 1)[..., None]
                image[y:y1, x:x1] = want * (1 - soft) + piece * soft
                known[y:y1, x:x1] = True
    return image.clip(0, 255).astype(np.uint8)


def blend(scan, sewn, above):
    """Fade from the scan's picture into the sewn one just above the edge, after giving the sewn stones the tone found there."""
    band = ((above > 0) & (above < 0.55))[..., None]
    off = ((scan.astype(float) - sewn) * band).sum(0) / np.maximum(band.sum(0), 1)
    size = int(1.2 / CELL)
    off = np.stack([np.convolve(np.pad(off[:, c], size, mode="edge"), np.ones(2 * size + 1) / (2 * size + 1), "valid") for c in range(3)], -1)
    toned = sewn + off * np.exp(-np.maximum(-above, 0) / 1.5)[..., None]
    share = np.clip(above / 0.5, 0, 1)[..., None]
    share = share * share * (3 - 2 * share)
    return (scan * share + toned * (1 - share)).clip(0, 255).astype(np.uint8)


def mend(parts):
    """Take the torn pieces out of the scan and return (remaining parts, panel mesh with its picture)."""
    colours, front = picture(parts)
    t = np.arange(colours.shape[1]) * CELL
    height = HIGH - (np.arange(colours.shape[0]) + 0.5) * CELL
    edge = np.interp(t, SOUND[:, 0], SOUND[:, 1])
    whole = blend(colours, sew(colours, (height[:, None] > edge) | (t < START)), height[:, None] - edge)

    rest = []
    for v, faces, uv, material in parts:
        q = place(v)[faces].mean(1)
        inside = (q[:, 0] > START) & (q[:, 0] < END + 6) & (q[:, 1] < np.interp(q[:, 0], SOUND[:, 0], SOUND[:, 1])) & (q[:, 2] > -1.3)
        before = (q[:, 0] > START - 3) & (q[:, 0] <= START) & (q[:, 2] > -0.12)  # people and pavement at the corner
        after = (q[:, 0] > END - 0.03) & (q[:, 0] < END + 8) & (q[:, 2] > -1.6)  # a torn strip of the next house, which is drawn
        rest.append((v, faces[~(inside | before | after)], uv, material))

    band = (height > 7.6) & (height < 9.6)

    def face(t):
        """How far the wall stands in front of the line."""
        at = np.arange(START + 0.4, END - 0.4, 0.5)
        seen = [front[band][:, int((s - 0.4) / CELL) : int((s + 0.4) / CELL)] for s in at]
        return np.interp(t, at[2:-2], np.convolve([np.median(d[d > -9]) for d in seen], np.ones(5) / 5, "valid"))

    points, corners, triangles = [], [], []

    def sheet(t, low, high, depth, shown=None):
        flat = A + np.asarray(t)[:, None] * ALONG + np.asarray(depth)[:, None] * OUT
        k, n, shown = sum(map(len, points)), len(t), t if shown is None else shown
        for u in (low, high):
            points.append(np.column_stack([flat[:, 0], u, flat[:, 1]]))
            corners.append(np.column_stack([(np.asarray(shown) - START) / (END - START), (u - LOW) / (HIGH - LOW)]))
        i = k + np.arange(n - 1)
        triangles.extend([np.column_stack([i, i + 1, i + n]), np.column_stack([i + 1, i + n + 1, i + n])])

    marks = np.append(np.arange(START, CORNER, 0.5), CORNER)
    top = np.interp(marks, SOUND[:, 0], SOUND[:, 1]) + OVERLAP
    where = marks - 0.17 * (marks == START)
    sheet(where, street(marks) - 0.45, top, face(marks) + 0.015, marks)
    # Round the corner of the yard, where the scan is torn as well.
    turn, depth = np.array([1.3, 0]), face(START) + 0.015
    sheet(where[[0, 0]], street(START) * np.ones(2) - 0.45, top[[0, 0]], depth - turn, START + turn)
    # Behind the cracks of the scan, so that they show wall and not sky.
    behind = np.append(np.arange(15.4, CORNER, 0.5), CORNER)
    sheet(behind, np.interp(behind, SOUND[:, 0], SOUND[:, 1]), np.full(len(behind), 13.2), face(behind) - 0.14)
    behind = np.linspace(CORNER, END - 0.1, 12)
    sheet(behind, np.full(12, FOOT), np.full(12, 11.7), face(behind) - 0.14)
    x0, x1 = int(START / CELL), int(END / CELL)
    return rest, (np.concatenate(points), np.concatenate(triangles), np.concatenate(corners), whole[:, x0:x1])
