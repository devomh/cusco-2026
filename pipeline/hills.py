"""The hills around the city: satellite terrain and colours, with the houses and trees on the slopes."""
import numpy as np
import trimesh
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from build import RAW

INNER = 460  # the detailed city covers the middle
SKYLINE = 0.03  # houses lower than this slope are hidden behind the plaza's buildings


def material(**more):
    return trimesh.visual.material.PBRMaterial(metallicFactor=0.0, roughnessFactor=1.0, **more)


def picture():
    """Satellite colours, brightened from raw reflectance to daylight and a little greener than in dry July."""
    image = np.asarray(Image.open(RAW / "hills.jpg"), float) / 255
    image = np.clip(image * [0.98, 1.2, 1.04], 0, 1) ** 0.92
    grey = image.mean(2, keepdims=True)
    image = np.clip(grey + (image - grey) * 0.85, 0, 1)
    return np.where(image > 0.5, 0.5 + (image - 0.5) * 0.45, image)  # tame bare soil and tin roofs


def ground(height, step, near, far, sunk):
    """Square ring of terrain from near to far."""
    axis = np.arange(-far, far + 1, step, dtype=float)
    x, n = np.meshgrid(axis, axis)
    z = height(np.column_stack([n.ravel(), x.ravel()])).reshape(x.shape)
    z = z - sunk * (np.maximum(abs(x), abs(n)) < near + 2 * step)
    k = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (q.ravel() for q in (k[:-1, :-1], k[:-1, 1:], k[1:, :-1], k[1:, 1:]))
    faces = np.concatenate([np.column_stack([a, b, c]), np.column_stack([b, d, c])])
    middle = np.column_stack([x.ravel(), n.ravel()])[faces].mean(1)
    return np.column_stack([x.ravel(), z.ravel(), -n.ravel()]), faces[np.abs(middle).max(1) > near]


def build(base):
    data = np.load(RAW / "hills.npz")
    axis = data["axis"]
    z = gaussian_filter(data["z"].astype(float), 0.7) - base
    height = RegularGridInterpolator((axis, axis), z, bounds_error=False, fill_value=None)
    colours = picture()
    reach = axis[-1]
    scene, random = {}, np.random.default_rng(4)

    texture = Image.fromarray((colours * 255).astype(np.uint8))
    for name, step, near, far, sunk in (("near", 60, INNER, 3000, 6), ("far", 200, 2800, 12000, 30)):
        v, faces = ground(height, step, near, far, sunk)
        mesh = trimesh.Trimesh(v, faces, process=False)
        uv = np.column_stack([(v[:, 0] + reach) / (2 * reach), (-v[:, 2] + reach) / (2 * reach)])
        if name == "near":  # a sharper cut-out for the closest slopes
            size = colours.shape[0]
            i0, i1 = int(size * (0.5 - 3000 / (2 * reach))), int(size * (0.5 + 3000 / (2 * reach)))
            close = Image.fromarray((colours[i0:i1, i0:i1] * 255).astype(np.uint8)).resize((1024, 1024), Image.BICUBIC)
            uv = np.column_stack([(v[:, 0] + 3000) / 6000, (-v[:, 2] + 3000) / 6000])
            mesh.visual = trimesh.visual.TextureVisuals(uv, material=material(name="hills_near", baseColorTexture=close))
        else:
            mesh.visual = trimesh.visual.TextureVisuals(uv, material=material(name="hills_far", baseColorTexture=texture.resize((1024, 1024), Image.LANCZOS)))
        mesh.vertex_normals  # noqa: B018
        scene[f"hills_{name}"] = mesh

    # Houses: real outlines reduced to rectangles; storeys and colours are invented.
    x, n, long, wide, angle = np.load(RAW / "town.npz")["houses"].T.astype(float)
    far = np.hypot(x, n)
    floor = height(np.column_stack([n, x])) - 2.0
    storeys = random.choice([1, 2, 3], len(x), p=[0.25, 0.5, 0.25])
    walls = 2.0 + storeys * 2.7
    keep = ((floor + walls) / far > SKYLINE) & (np.hypot(x, n) > INNER)
    x, n, long, wide, angle, floor, walls = (q[keep] for q in (x, n, long, wide, angle, floor, walls))
    long, wide = np.minimum(long, 40), np.minimum(wide, 14)
    count, h = len(x), wide * 0.22
    a, b = np.column_stack([np.cos(angle), np.sin(angle)]) * long[:, None] / 2, np.column_stack([-np.sin(angle), np.cos(angle)]) * wide[:, None] / 2
    p = np.column_stack([x, n])
    corner = lambda i, j, u: np.column_stack([(p + a * i + b * j)[:, 0], u, -(p + a * i + b * j)[:, 1]])
    top = floor + walls
    wall_colour = np.array([[205, 192, 172], [222, 214, 200], [182, 126, 100], [196, 156, 126], [170, 116, 94]])[random.integers(0, 5, count)]
    roof_colour = np.array([[186, 130, 102], [196, 144, 116], [168, 116, 94], [176, 172, 168]])[random.choice(4, count, p=[0.35, 0.3, 0.25, 0.1])]
    out_v, out_c, out_f, used = [], [], [], 0
    quads = [
        ([(-1, -1, floor), (1, -1, floor), (1, -1, top), (-1, -1, top)], wall_colour), ([(1, 1, floor), (-1, 1, floor), (-1, 1, top), (1, 1, top)], wall_colour),
        ([(1, -1, floor), (1, 1, floor), (1, 0, top + h), (1, -1, top)], wall_colour), ([(-1, 1, floor), (-1, -1, floor), (-1, 0, top + h), (-1, 1, top)], wall_colour),
        ([(-1.05, -1.12, top - 0.1), (1.05, -1.12, top - 0.1), (1.05, 0, top + h), (-1.05, 0, top + h)], roof_colour), ([(1.05, 1.12, top - 0.1), (-1.05, 1.12, top - 0.1), (-1.05, 0, top + h), (1.05, 0, top + h)], roof_colour),
    ]
    for corners, colour in quads:
        out_v.append(np.stack([corner(*c) for c in corners], 1).reshape(-1, 3))
        out_c.append(np.repeat((colour / 255.0) ** 2.2, 4, 0) * np.repeat(random.uniform(0.8, 1.1, (count, 1)), 4, 0))
        k = np.arange(count)[:, None] * 4 + used
        out_f.append(np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]))
        used += 4 * count
    town = trimesh.Trimesh(np.concatenate(out_v), np.concatenate(out_f), process=False)
    rgba = np.c_[(np.concatenate(out_c) * 255).clip(0, 255), np.full(used, 255)].astype(np.uint8)
    town.visual = trimesh.visual.ColorVisuals(town, vertex_colors=rgba)
    scene["town"] = town

    # Eucalyptus where the satellite sees dark green.
    size = colours.shape[0]
    raw = np.asarray(Image.open(RAW / "hills.jpg"), float)
    q = random.uniform(-2600, 2600, (90000, 2))
    row, column = ((q[:, ::-1] + reach) / (2 * reach) * size).astype(int).T
    r, g, bl = raw[size - 1 - row, column].T
    slope = (height(q[:, ::-1]) + 12) / np.hypot(*q.T)
    wooded = (g > r * 1.03) & (g + r + bl < 175) & (np.abs(q).max(1) > INNER + 20) & (slope > SKYLINE)
    q = q[wooded][:9000]
    z0, tall = height(q[:, ::-1]) - 3, random.uniform(12, 24, len(q))
    turn, radius = random.uniform(0, np.pi, len(q)), tall * random.uniform(0.17, 0.27, len(q))
    vertices, faces, shades = [], [], []
    ring = np.arange(5) * 2 * np.pi / 5
    base_colour = np.array([0.030, 0.052, 0.018]) * random.uniform(0.7, 1.5, (len(q), 1))
    for level, size_, light in ((0.18, 0.75, 0.55), (0.55, 1.0, 0.9)):
        w = ring[None] + turn[:, None]
        vertices.append(np.stack([q[:, [0]] + radius[:, None] * size_ * np.cos(w), np.repeat((z0 + tall * level)[:, None], 5, 1), -(q[:, [1]] + radius[:, None] * size_ * np.sin(w))], 2))
        shades.append(np.repeat(base_colour[:, None] * light, 5, 1))
    vertices.append(np.column_stack([q[:, 0], z0 + tall, -q[:, 1]])[:, None])
    shades.append(base_colour[:, None] * 1.25)
    v, c = np.concatenate(vertices, 1), np.concatenate(shades, 1)
    for i in range(5):
        j = (i + 1) % 5
        faces += [[i, j, 5 + j], [i, 5 + j, 5 + i], [5 + i, 5 + j, 10]]
    f = (np.arange(len(q))[:, None, None] * 11 + np.array(faces)[None]).reshape(-1, 3)
    woods = trimesh.Trimesh(v.reshape(-1, 3), f, process=False)
    woods.visual = trimesh.visual.ColorVisuals(woods, vertex_colors=np.c_[(c.reshape(-1, 3) * 255).clip(0, 255), np.full(v.shape[0] * 11, 255)].astype(np.uint8))
    scene["woods"] = woods
    print(f"hills: {count} houses and {len(q)} trees in sight of the plaza")
    return scene
